"""Native Google Gemini & GCP Vertex AI REST SSE streaming adapter.

Supports:
- GCP Vertex AI Global / Regional / Express Mode (`aiplatform.googleapis.com`)
  - Vertex AI API Key (`x-goog-api-key`, e.g. `AQ...` / `AIza...`)
  - GCP Service Account JSON / ADC (`Authorization: Bearer <token>` via google-auth, auto-refresh)
  - Raw OAuth2 Bearer token (`ya29....`)
- Google AI Studio (`generativelanguage.googleapis.com`) fallback
- Forced IPv4 transport so broken IPv6 routes on LAN/TUN hosts never blackhole requests
- Smart thinkingConfig (`MINIMAL` for gemini-3-flash voice speed, `LOW`/`MEDIUM` for gemini-4/pro),
  tool calling, and thoughtSignature preservation.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import threading
import time
import uuid
from typing import Any, AsyncIterator, Optional
from urllib.parse import urlparse

import httpx

_PROJECT_RE = re.compile(r"/projects/([^/]+)/", re.IGNORECASE)
_VERTEX_AUTH_CACHE: dict[str, tuple[Any, float]] = {}
_VERTEX_AUTH_LOCK = threading.Lock()
_SHARED_IPV4_CLIENT: Optional[httpx.AsyncClient] = None


def is_vertex_ai_endpoint(base_url: str) -> bool:
    raw = (base_url or "").strip()
    if not raw:
        return False
    p = urlparse(raw)
    if (p.scheme or "").lower() != "https":
        return False
    host = (p.hostname or "").lower().rstrip(".")
    if not host:
        return False
    if host == "aiplatform.googleapis.com":
        return True
    if host.endswith("-aiplatform.googleapis.com") and len(host) > len("-aiplatform.googleapis.com") and not host.startswith("-"):
        return True
    if host.endswith(".aiplatform.googleapis.com") and len(host) > len(".aiplatform.googleapis.com") and not host.startswith("."):
        return True
    return False


def is_google_gemini_endpoint(base_url: str) -> bool:
    if is_vertex_ai_endpoint(base_url):
        return True
    raw = (base_url or "").strip()
    if not raw:
        return False
    p = urlparse(raw)
    if (p.scheme or "").lower() != "https":
        return False
    host = (p.hostname or "").lower().rstrip(".")
    return host == "generativelanguage.googleapis.com"


def make_ipv4_httpx_client(timeout: float = 90.0) -> httpx.AsyncClient:
    """Force IPv4 transport so broken IPv6 routes on LAN/TUN hosts never blackhole requests."""
    transport = httpx.AsyncHTTPTransport(local_address="0.0.0.0")
    return httpx.AsyncClient(
        transport=transport,
        timeout=timeout,
        limits=httpx.Limits(max_keepalive_connections=16, max_connections=32, keepalive_expiry=180.0),
    )


def get_shared_ipv4_httpx_client() -> httpx.AsyncClient:
    """Reuse a persistent IPv4 Keep-Alive pool -> eliminates ~700-800ms cold TCP+TLS handshake per turn!"""
    global _SHARED_IPV4_CLIENT
    if _SHARED_IPV4_CLIENT is None or _SHARED_IPV4_CLIENT.is_closed:
        _SHARED_IPV4_CLIENT = make_ipv4_httpx_client(timeout=90.0)
    return _SHARED_IPV4_CLIENT


async def close_shared_ipv4_client() -> None:
    """Close persistent shared IPv4 HTTP client cleanly on server shutdown."""
    global _SHARED_IPV4_CLIENT
    if _SHARED_IPV4_CLIENT is not None and not _SHARED_IPV4_CLIENT.is_closed:
        await _SHARED_IPV4_CLIENT.aclose()
    _SHARED_IPV4_CLIENT = None


async def warm_google_connection(base_url: str) -> None:
    """Pre-establish TLS 1.3 keep-alive socket to GCP Vertex AI on session connect (zero billable tokens)."""
    if not is_google_gemini_endpoint(base_url):
        return
    try:
        from urllib.parse import urlparse

        p = urlparse(base_url)
        if not p.scheme or not p.netloc:
            return
        client = get_shared_ipv4_httpx_client()
        await client.head(f"{p.scheme}://{p.netloc}/", timeout=5.0)
    except Exception:
        pass


def build_google_gemini_url(base_url: str, model: str, stream: bool = True) -> str:
    """Resolve Vertex AI (Global / Regional / Express) or AI Studio native REST URL."""
    clean_model = model.removeprefix("models/").removeprefix("publishers/google/models/").strip()
    suffix = ":streamGenerateContent?alt=sse" if stream else ":generateContent"

    raw = (base_url or "").strip().rstrip("/")
    if is_vertex_ai_endpoint(raw):
        # Strip accidental OpenAI shim or model suffix
        for trim in ("/chat/completions", "/endpoints/openapi", "/openai"):
            if raw.lower().endswith(trim):
                raw = raw[: -len(trim)].rstrip("/")
        if "/models/" in raw:
            raw = raw.split("/models/", 1)[0].rstrip("/")
        if raw.endswith("/models"):
            return f"{raw}/{clean_model}{suffix}"
        if "/publishers/" in raw:
            return f"{raw}/models/{clean_model}{suffix}"
        # Handle bare host or versioned host -> Vertex AI Express Mode / global publisher path
        if re.search(r"/v1(beta1)?$", raw):
            return f"{raw}/publishers/google/models/{clean_model}{suffix}"
        return f"{raw}/v1/publishers/google/models/{clean_model}{suffix}"

    return f"https://generativelanguage.googleapis.com/v1beta/models/{clean_model}{suffix}"


def _extract_project_from_url(base_url: str) -> Optional[str]:
    m = _PROJECT_RE.search(base_url or "")
    return m.group(1) if m else None


def _get_gcp_bearer_token_sync(credential_spec: str) -> str:
    """Mint or refresh a short-lived GCP OAuth2 Bearer token from SA JSON, JSON file path, or ADC."""
    spec = credential_spec.strip()
    if spec.startswith("ya29."):
        return spec

    with _VERTEX_AUTH_LOCK:
        now = time.time()
        cached = _VERTEX_AUTH_CACHE.get(spec)
        if cached is not None:
            creds, exp_ts = cached
            if creds.valid and creds.token and now < exp_ts - 90:
                return str(creds.token)

        try:
            import google.auth
            from google.auth.transport.requests import Request as GoogleAuthRequest
            from google.oauth2 import service_account
            import requests
            import urllib3.util.connection as urllib3_cn
        except ImportError as exc:
            raise RuntimeError(
                "使用 GCP Service Account JSON / ADC 凭证需要安装 google-auth 与 requests；"
                "或者直接改用 GCP Vertex AI API Key（x-goog-api-key）。"
            ) from exc

        scopes = ["https://www.googleapis.com/auth/cloud-platform"]
        if cached is not None:
            creds = cached[0]
        elif spec.startswith("{"):
            info = json.loads(spec)
            if info.get("type") == "service_account":
                creds = service_account.Credentials.from_service_account_info(info, scopes=scopes)
            else:
                creds, _ = google.auth.load_credentials_from_dict(info, scopes=scopes)
        elif spec.upper() == "ADC":
            creds, _ = google.auth.default(scopes=scopes)
        elif os.path.exists(spec):
            creds, _ = google.auth.load_credentials_from_file(spec, scopes=scopes)
        else:
            raise RuntimeError(f"无法识别的 GCP 凭证格式或文件不存在: {spec[:64]}")

        # Force IPv4 during OAuth token exchange on networks with broken IPv6 routes (serialized via _VERTEX_AUTH_LOCK)
        orig_family = urllib3_cn.allowed_gai_family
        try:
            urllib3_cn.allowed_gai_family = lambda: 2  # socket.AF_INET
            session = requests.Session()
            creds.refresh(GoogleAuthRequest(session=session))
        finally:
            urllib3_cn.allowed_gai_family = orig_family

        if not creds.token:
            raise RuntimeError("GCP OAuth2 令牌刷新失败（未返回 access_token）")
        exp_ts = creds.expiry.timestamp() if getattr(creds, "expiry", None) else (now + 3000)
        _VERTEX_AUTH_CACHE[spec] = (creds, exp_ts)
        return str(creds.token)


async def build_google_auth_headers(base_url: str, api_key: str) -> dict[str, str]:
    """Build auth headers for Vertex AI API Key, SA/ADC JSON, or OAuth2 Bearer token."""
    headers: dict[str, str] = {"Content-Type": "application/json"}
    cred = (api_key or "").strip()
    if not cred:
        raise RuntimeError("未配置 GCP Vertex AI API Key 或凭证")

    is_oauth_spec = (
        cred.startswith("{")
        or cred.startswith("ya29.")
        or cred.upper() == "ADC"
        or (cred.endswith(".json") and ("/" in cred or "\\" in cred or os.path.exists(cred)))
    )
    if is_oauth_spec:
        token = await asyncio.to_thread(_get_gcp_bearer_token_sync, cred)
        headers["Authorization"] = f"Bearer {token}"
        proj = _extract_project_from_url(base_url)
        if proj:
            headers["X-Goog-User-Project"] = proj
    else:
        # Standard GCP Vertex AI API Key (Express / SA-bound / AI Studio)
        headers["x-goog-api-key"] = cred
    return headers


def _build_thinking_config(clean_model: str, requested_level: str) -> Optional[dict[str, Any]]:
    low_m = clean_model.lower()
    lvl = (requested_level or "LOW").upper()

    if "gemini-2.5-flash" in low_m:
        if lvl == "MINIMAL":
            return {"thinkingBudget": 0}
        if lvl == "LOW":
            return {"thinkingBudget": 512}
        return {"thinkingBudget": 2048}

    if "gemini-2.5-pro" in low_m:
        return {"thinkingBudget": 256 if lvl in ("MINIMAL", "LOW") else 2048}

    if "gemini-3-flash" in low_m:
        return {"thinkingLevel": lvl if lvl in ("MINIMAL", "LOW", "MEDIUM", "HIGH") else "MINIMAL"}

    if any(tag in low_m for tag in ("hydrogen", "neon", "carbon", "helium", "gemini-4", "gemini-3")):
        # gemini-4-* and gemini-3.1-pro work most reliably at LOW/MEDIUM
        safe_lvl = "LOW" if lvl == "MINIMAL" else lvl
        return {"thinkingLevel": safe_lvl}

    return None


_GEMINI_VALID_TYPES = frozenset({"STRING", "NUMBER", "INTEGER", "BOOLEAN", "ARRAY", "OBJECT"})


def _clean_gemini_schema(schema: Any) -> Any:
    if not isinstance(schema, dict):
        return schema

    working = dict(schema)
    nullable = bool(working.get("nullable", False))

    # Normalize Pydantic v2 / FastMCP anyOf / oneOf union schemas (e.g. [{"type": "string"}, {"type": "null"}])
    for union_key in ("anyOf", "oneOf"):
        branches = working.get(union_key)
        if isinstance(branches, list) and branches:
            non_null: list[dict[str, Any]] = []
            for br in branches:
                if isinstance(br, dict):
                    br_type = br.get("type")
                    if br_type == "null" or (isinstance(br_type, list) and br_type == ["null"]):
                        nullable = True
                    else:
                        non_null.append(br)
            chosen = dict(non_null[0]) if non_null else {"type": "string"}
            # Preserve outer description if branch lacks one
            if "description" in working and "description" not in chosen:
                chosen["description"] = working["description"]
            working = chosen
            break

    allowed = {"type", "description", "enum", "items", "properties", "required", "nullable"}
    cleaned: dict[str, Any] = {}
    for k, v in working.items():
        if k not in allowed:
            continue
        if k == "type":
            if isinstance(v, list):
                non_null_types = [str(t).upper() for t in v if str(t).lower() != "null"]
                if any(str(t).lower() == "null" for t in v):
                    nullable = True
                chosen_type = next((t for t in non_null_types if t in _GEMINI_VALID_TYPES), "STRING")
                cleaned["type"] = chosen_type
            elif isinstance(v, str):
                up = v.upper()
                if up == "NULL":
                    nullable = True
                    cleaned["type"] = "STRING"
                elif up in _GEMINI_VALID_TYPES:
                    cleaned["type"] = up
                else:
                    cleaned["type"] = "STRING"
        elif k == "properties" and isinstance(v, dict):
            cleaned["properties"] = {pk: _clean_gemini_schema(pv) for pk, pv in v.items()}
        elif k == "items":
            cleaned["items"] = _clean_gemini_schema(v)
        elif k == "required" and isinstance(v, list):
            cleaned["required"] = [str(r) for r in v if isinstance(r, str)]
        elif k == "nullable":
            nullable = nullable or bool(v)
        else:
            cleaned[k] = v

    if nullable:
        cleaned["nullable"] = True

    # Ensure ARRAY always has items
    if cleaned.get("type") == "ARRAY" and "items" not in cleaned:
        cleaned["items"] = {"type": "STRING"}

    # Ensure OBJECT does not carry empty properties or dangling required keys
    if cleaned.get("type") == "OBJECT" or "properties" in cleaned:
        props = cleaned.get("properties")
        if isinstance(props, dict) and props:
            if "required" in cleaned:
                valid_req = [r for r in cleaned["required"] if r in props]
                if valid_req:
                    cleaned["required"] = valid_req
                else:
                    cleaned.pop("required", None)
        else:
            cleaned.pop("properties", None)
            cleaned.pop("required", None)
    else:
        cleaned.pop("required", None)

    return cleaned


def openai_tools_to_gemini_declarations(tool_schemas: list[dict[str, Any]]) -> list[dict[str, Any]]:
    decls: list[dict[str, Any]] = []
    for item in tool_schemas:
        fn = item.get("function") or {}
        name = fn.get("name")
        if not name:
            continue
        decl: dict[str, Any] = {
            "name": name,
            "description": fn.get("description") or name,
        }
        params = fn.get("parameters") or {}
        cleaned_params = _clean_gemini_schema(params)
        if isinstance(cleaned_params, dict) and cleaned_params.get("properties"):
            decl["parameters"] = cleaned_params
        decls.append(decl)
    return decls


def openai_messages_to_gemini(messages: list[dict[str, Any]]) -> tuple[Optional[str], list[dict[str, Any]]]:
    system_parts: list[str] = []
    contents: list[dict[str, Any]] = []
    call_id_to_name: dict[str, str] = {}

    for msg in messages:
        role = msg.get("role")
        if role == "system":
            txt = (msg.get("content") or "").strip()
            if txt:
                system_parts.append(txt)
            continue

        if role == "user":
            txt = (msg.get("content") or "").strip()
            if txt:
                contents.append({"role": "user", "parts": [{"text": txt}]})
            continue

        if role == "assistant":
            # Reuse stashed raw Gemini model parts (preserving thoughtSignature) verbatim
            if msg.get("_gemini_parts"):
                for p in msg["_gemini_parts"]:
                    if "functionCall" in p and p.get("_call_id"):
                        call_id_to_name[p["_call_id"]] = p["functionCall"]["name"]
                clean_parts = [
                    {k: v for k, v in p.items() if not k.startswith("_")}
                    for p in msg["_gemini_parts"]
                ]
                if clean_parts:
                    contents.append({"role": "model", "parts": clean_parts})
                continue

            parts: list[dict[str, Any]] = []
            if msg.get("content"):
                parts.append({"text": str(msg["content"])})
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function") or {}
                tname = fn.get("name") or ""
                cid = tc.get("id") or ""
                if cid and tname:
                    call_id_to_name[cid] = tname
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except Exception:
                    args = {}
                parts.append({"functionCall": {"name": tname, "args": args}})
            if parts:
                contents.append({"role": "model", "parts": parts})
            continue

        if role == "tool":
            cid = msg.get("tool_call_id") or ""
            tname = msg.get("name") or call_id_to_name.get(cid) or "tool"
            raw_content = msg.get("content") or ""
            try:
                parsed = json.loads(raw_content)
                resp_obj = parsed if isinstance(parsed, dict) else {"result": parsed}
            except Exception:
                resp_obj = {"result": str(raw_content)}
            part = {"functionResponse": {"name": tname, "response": resp_obj}}
            # Merge consecutive tool responses into a single user turn per Gemini API spec
            if contents and contents[-1]["role"] == "user" and all(
                "functionResponse" in p for p in contents[-1]["parts"]
            ):
                contents[-1]["parts"].append(part)
            else:
                contents.append({"role": "user", "parts": [part]})

    system_text = "\n\n".join(system_parts) if system_parts else None
    return system_text, contents


def _parse_google_error(status_code: int, raw_text: str, is_vertex: bool) -> str:
    prefix = "GCP Vertex AI" if is_vertex else "Gemini API"
    try:
        j = json.loads(raw_text)
        if isinstance(j, list) and j:
            j = j[0]
        msg = j.get("error", {}).get("message") or raw_text[:260]
    except Exception:
        msg = raw_text[:260]
    return f"{prefix} HTTP {status_code}: {msg}"


async def stream_gemini_native(
    api_key: str,
    model: str,
    messages: list[dict[str, Any]],
    tool_schemas: list[dict[str, Any]],
    thinking_level: str = "LOW",
    temperature: float = 0.65,
    cancel_event: Optional[asyncio.Event] = None,
    base_url: str = "",
) -> AsyncIterator[dict[str, Any]]:
    """Stream events: {'type': 'text', 'delta': str} or {'type': 'function_call', ...}."""
    clean_model = model.removeprefix("models/").removeprefix("publishers/google/models/").strip()
    url = build_google_gemini_url(base_url, clean_model, stream=True)
    is_vertex = is_vertex_ai_endpoint(base_url)
    headers = await build_google_auth_headers(base_url, api_key)

    sys_text, contents = openai_messages_to_gemini(messages)

    gen_cfg: dict[str, Any] = {"temperature": temperature}
    t_cfg = _build_thinking_config(clean_model, thinking_level)
    if t_cfg is not None:
        gen_cfg["thinkingConfig"] = t_cfg

    body: dict[str, Any] = {
        "contents": contents,
        "generationConfig": gen_cfg,
    }
    if sys_text:
        body["systemInstruction"] = {"parts": [{"text": sys_text}]}
    if tool_schemas:
        decls = openai_tools_to_gemini_declarations(tool_schemas)
        if decls:
            body["tools"] = [{"functionDeclarations": decls}]

    client = get_shared_ipv4_httpx_client()
    for attempt in range(2):
        async with client.stream("POST", url, headers=headers, json=body) as resp:
            if resp.status_code != 200:
                err_bytes = await resp.aread()
                err_txt = err_bytes.decode("utf-8", errors="ignore")
                # Retry once if MINIMAL thinkingLevel was rejected or transient 429 occurred
                if attempt == 0 and resp.status_code == 400 and "thinking" in err_txt.lower():
                    body["generationConfig"].pop("thinkingConfig", None)
                    continue
                if attempt == 0 and resp.status_code == 429 and not (cancel_event and cancel_event.is_set()):
                    await asyncio.sleep(0.6)
                    continue
                raise RuntimeError(_parse_google_error(resp.status_code, err_txt, is_vertex))

            async for line in resp.aiter_lines():
                if cancel_event and cancel_event.is_set():
                    break
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if not data_str or data_str == "[DONE]":
                    continue
                try:
                    chunk = json.loads(data_str)
                except Exception:
                    continue
                cands = chunk.get("candidates") or []
                if not cands:
                    continue
                parts = (cands[0].get("content") or {}).get("parts") or []
                for part in parts:
                    if part.get("thought") is True:
                        continue
                    if "text" in part and part["text"]:
                        yield {"type": "text", "delta": part["text"], "raw_part": part}
                    elif "functionCall" in part:
                        fc = part["functionCall"]
                        cid = f"call_{uuid.uuid4().hex[:10]}"
                        raw_copy = dict(part)
                        raw_copy["_call_id"] = cid
                        yield {
                            "type": "function_call",
                            "id": cid,
                            "name": fc.get("name", ""),
                            "arguments": json.dumps(fc.get("args") or {}, ensure_ascii=False),
                            "raw_part": raw_copy,
                        }
            return


async def generate_gemini_json(
    api_key: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    base_url: str = "",
) -> str:
    """Single non-streaming JSON generation via GCP Vertex AI or Gemini REST API."""
    clean_model = model.removeprefix("models/").removeprefix("publishers/google/models/").strip()
    url = build_google_gemini_url(base_url, clean_model, stream=False)
    headers = await build_google_auth_headers(base_url, api_key)

    gen_cfg: dict[str, Any] = {
        "temperature": 0.1,
        "responseMimeType": "application/json",
    }
    t_cfg = _build_thinking_config(clean_model, "MINIMAL")
    if t_cfg is not None:
        gen_cfg["thinkingConfig"] = t_cfg

    body = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": gen_cfg,
    }
    client = get_shared_ipv4_httpx_client()
    r = await client.post(url, headers=headers, json=body, timeout=40.0)
    r.raise_for_status()
    data = r.json()
    parts = ((data.get("candidates") or [{}])[0].get("content") or {}).get("parts") or []
    texts = [p.get("text", "") for p in parts if not p.get("thought") and p.get("text")]
    return "".join(texts).strip() or "{}"


async def test_google_gemini_connection(
    base_url: str,
    api_key: str,
    model: str,
) -> dict[str, Any]:
    """Quick live connectivity & latency probe for the Settings UI."""
    t0 = time.perf_counter()
    ttft_ms = 0.0
    out_parts: list[str] = []
    async for ev in stream_gemini_native(
        api_key=api_key,
        model=model,
        messages=[{"role": "user", "content": "只回复两个字：联通"}],
        tool_schemas=[],
        thinking_level="MINIMAL",
        temperature=0.0,
        base_url=base_url,
    ):
        if ev["type"] == "text":
            if ttft_ms == 0.0:
                ttft_ms = round((time.perf_counter() - t0) * 1000, 1)
            out_parts.append(ev["delta"])
    total_ms = round((time.perf_counter() - t0) * 1000, 1)
    return {
        "ok": True,
        "provider": "gcp_vertex_ai" if is_vertex_ai_endpoint(base_url) else "google_ai_studio",
        "model": model,
        "ttft_ms": ttft_ms,
        "total_ms": total_ms,
        "reply": "".join(out_parts).strip()[:80],
    }

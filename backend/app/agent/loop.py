"""Streaming Cloud LLM Agent Loop with fast/strong routing, parallel tool calling, and confirm gates."""

from __future__ import annotations

import asyncio
import dataclasses
import json
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional

import httpx
from openai import AsyncOpenAI
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.gemini_native import (
    is_google_gemini_endpoint,
    make_ipv4_httpx_client,
    stream_gemini_native,
)
from app.db.database import AsyncSessionLocal

# Shared keep-alive HTTP client for local llama-server (:8104) -> zero localhost TCP setup overhead
_LOCAL_LLM_HTTP_CLIENT: Optional[httpx.AsyncClient] = None


def _get_local_llm_http_client() -> httpx.AsyncClient:
    global _LOCAL_LLM_HTTP_CLIENT
    if _LOCAL_LLM_HTTP_CLIENT is None or _LOCAL_LLM_HTTP_CLIENT.is_closed:
        _LOCAL_LLM_HTTP_CLIENT = httpx.AsyncClient(
            timeout=90.0,
            limits=httpx.Limits(max_keepalive_connections=8, max_connections=16, keepalive_expiry=300.0),
        )
    return _LOCAL_LLM_HTTP_CLIENT


async def close_local_llm_http_client() -> None:
    """Close shared local llama-server HTTP client cleanly on shutdown."""
    global _LOCAL_LLM_HTTP_CLIENT
    if _LOCAL_LLM_HTTP_CLIENT is not None and not _LOCAL_LLM_HTTP_CLIENT.is_closed:
        await _LOCAL_LLM_HTTP_CLIENT.aclose()
    _LOCAL_LLM_HTTP_CLIENT = None


class _ThinkTagFilter:
    """Streaming safety filter that strips any accidental <think>...</think> block before TTS."""

    def __init__(self) -> None:
        self._in_think = False
        self._buf = ""
        self._think_buf = ""
        self._emitted_any = False

    def push(self, chunk: str) -> str:
        self._buf += chunk
        out: list[str] = []
        while self._buf:
            if self._in_think:
                end = self._buf.find("</think>")
                if end == -1:
                    # Keep last 8 chars in _buf in case </think> spans chunk boundary;
                    # stash stripped think text (bounded) so unclosed <think> is recoverable if nothing else emitted
                    if len(self._buf) > 8:
                        if len(self._think_buf) < 4096:
                            self._think_buf += self._buf[:-8]
                        self._buf = self._buf[-8:]
                    break
                self._buf = self._buf[end + 8 :]
                self._think_buf = ""
                self._in_think = False
            else:
                start = self._buf.find("<think>")
                if start == -1:
                    # Guard partial "<think" at tail
                    keep = 0
                    for k in range(1, min(7, len(self._buf)) + 1):
                        if "<think>".startswith(self._buf[-k:]):
                            keep = k
                    if keep:
                        out.append(self._buf[:-keep])
                        self._buf = self._buf[-keep:]
                    else:
                        out.append(self._buf)
                        self._buf = ""
                    break
                if start > 0:
                    out.append(self._buf[:start])
                self._buf = self._buf[start + 7 :]
                self._think_buf = ""
                self._in_think = True
        emitted = "".join(out)
        if emitted:
            self._emitted_any = True
        return emitted

    def flush(self) -> str:
        if self._in_think:
            fallback = (self._think_buf + self._buf).strip()
            self._buf = ""
            self._think_buf = ""
            self._in_think = False
            if not self._emitted_any and fallback:
                self._emitted_any = True
                return fallback
            return ""
        rem = self._buf
        self._buf = ""
        self._think_buf = ""
        if rem:
            self._emitted_any = True
        return rem

from app.db.models import Conversation, Message, Persona, User
from app.kb.engine import hybrid_search_kb
from app.memory.service import format_memories_for_prompt, recall_memories_for_turn
from app.persona.service import compile_persona_system_prompt, serialize_persona
from app.settings_service import resolve_user_llm_config
from app.tools.registry import (
    ToolContext,
    get_available_tools_for_user,
    invoke_registered_tool,
)


@dataclass
class AgentCallbacks:
    on_text_delta: Callable[[str], Awaitable[None]]
    on_tool_start: Callable[[dict[str, Any]], Awaitable[None]]
    on_tool_done: Callable[[dict[str, Any]], Awaitable[None]]
    request_confirmation: Callable[[str, str, dict[str, Any]], Awaitable[bool]]


@dataclass
class AgentResult:
    text: str
    model: str
    route: str
    ttft_ms: float = 0.0
    total_ms: float = 0.0
    tool_events: list[dict[str, Any]] = field(default_factory=list)
    kb_hits: list[dict[str, Any]] = field(default_factory=list)
    cancelled: bool = False


# Safety net: never strip tools when user asks for live weather/news/time/search/math/smart-home/robot!
_LIVE_TOOL_SAFETY_RE = re.compile(
    r"(天气|气温|温度|几度|多少度|下雨|下雪|刮风|空气质量|"
    r"新闻|热点|热搜|最新消息|股价|股票|汇率|金价|比分|"
    r"几点|几号|星期几|周几|查一下|查下|查一查|搜一下|搜下|搜索|上网查|联网|去查|帮我查|核实|算一下|"
    r"开灯|关灯|打开.*灯|关闭.*灯|关掉.*灯|开空调|关空调|打开.*空调|关闭.*空调|窗帘|扫地|家居|mqtt|"
    r"机器人|前进|后退|左转|右转|横移|巡检|建图|定位|急停|去找)",
    re.IGNORECASE,
)


async def run_agent_turn(
    db: AsyncSession,
    user: User,
    persona: Optional[Persona],
    conversation: Conversation,
    user_text: str,
    route: str,
    callbacks: AgentCallbacks,
    cancel_event: asyncio.Event,
    is_voice_mode: bool = True,
    attachments: Optional[list[dict[str, str]]] = None,
    max_iterations: int = 6,
) -> AgentResult:
    t_start = time.perf_counter()
    llm_cfg = await resolve_user_llm_config(db, user)
    llm_mode = llm_cfg.get("llm_mode") or "auto"  # cloud | auto | local
    local_base_url = llm_cfg.get("local_llm_base_url") or "http://127.0.0.1:8104/v1"
    local_model = llm_cfg.get("local_llm_model") or "qwen3.5-2b-offline"

    cloud_api_key = (llm_cfg.get("api_key") or "").strip()
    cloud_base_url = (llm_cfg.get("base_url") or "").strip()
    fast_model = llm_cfg.get("fast_model") or "gemini-3-flash-preview"
    strong_model = llm_cfg.get("strong_model") or fast_model

    # Anti-hallucination safety net: if user asks live weather/search/time/math, ALWAYS enable tools!
    if route == "FAST_CHAT" and _LIVE_TOOL_SAFETY_RE.search(user_text or ""):
        route = "AGENT_TOOL"

    use_local = llm_mode == "local" or (llm_mode == "auto" and (not cloud_api_key or not cloud_base_url))

    if use_local:
        api_key = "local-offline"
        base_url = local_base_url
        chosen_model = local_model
    else:
        api_key = cloud_api_key
        base_url = cloud_base_url
        use_strong = route in ("AGENT_TOOL", "KB_QUERY")
        chosen_model = strong_model if use_strong else fast_model

    if not api_key or not base_url:
        msg = "尚未配置云端大模型 API Key，请先在“系统设置”中填写密钥或切换为本地离线模型 Qwen3.5-2B。"
        await callbacks.on_text_delta(msg)
        return AgentResult(text=msg, model="unconfigured", route=route)

    persona_dict = serialize_persona(persona) if persona else {}
    sys_prompt = compile_persona_system_prompt(persona_dict, is_voice_mode=is_voice_mode)

    # 1. Recall long-term memories (hybrid global/persona scoping)
    memories = await recall_memories_for_turn(db, user.id, persona, user_text, llm_cfg, limit=8)
    mem_block = format_memories_for_prompt(memories)
    if mem_block:
        sys_prompt += "\n\n" + mem_block

    if conversation.working_summary:
        sys_prompt += f"\n\n【本次长对话滚动摘要】\n{conversation.working_summary}"

    # 2. Pre-fetch KB hits when routed to KB_QUERY or when persona has bound KBs & query looks informational
    kb_hits: list[dict[str, Any]] = []
    bound_kbs = persona_dict.get("bound_kb_ids") or []
    if route == "KB_QUERY":
        try:
            kb_hits = await hybrid_search_kb(db, user.id, user_text, llm_cfg, kb_ids=bound_kbs, top_k=5)
            if kb_hits:
                kb_lines = ["【已自动检索到的个人知识库相关片段】"]
                for i, h in enumerate(kb_hits, 1):
                    kb_lines.append(f"[{i}] 来源《{h.get('filename', '文档')}》:\n{h['content'][:600]}")
                sys_prompt += "\n\n" + "\n\n".join(kb_lines)
        except Exception:
            pass

    # 3. Assemble strictly whitelisted tools ONLY when Jev routed beyond FAST_CHAT
    # (Skipping 6+ tool schemas on FAST_CHAT saves Gemini grammar-compilation TTFT latency!)
    catalog = {} if route == "FAST_CHAT" else await get_available_tools_for_user(db, user, persona)
    tool_schemas = [rt.to_openai_schema() for rt in catalog.values()] if catalog else []

    # 4. Build recent conversation window
    history_rows = list(
        (
            await db.execute(
                select(Message)
                .where(Message.conversation_id == conversation.id, Message.role.in_(["user", "assistant"]))
                .order_by(Message.created_at.desc())
                .limit(16)
            )
        )
        .scalars()
        .all()
    )
    history_rows.reverse()
    # Deduplicate trailing user message when caller persisted it before run_agent_turn
    if (
        history_rows
        and history_rows[-1].role == "user"
        and (history_rows[-1].content or "").strip() == (user_text or "").strip()
    ):
        history_rows.pop()

    messages: list[dict[str, Any]] = [{"role": "system", "content": sys_prompt}]
    for h in history_rows:
        if h.content:
            messages.append({"role": h.role, "content": h.content})

    final_user_content = user_text
    if attachments:
        att_blocks = [
            f"[附带内容: {a.get('name', '片段')}]\n{(a.get('text') or '')[:4000]}"
            for a in attachments
            if a.get("text")
        ]
        if att_blocks:
            final_user_content = user_text + "\n\n" + "\n\n".join(att_blocks)
    messages.append({"role": "user", "content": final_user_content})

    use_gemini_native = (not use_local) and is_google_gemini_endpoint(base_url)
    openai_http_client = None if (use_gemini_native or use_local) else make_ipv4_httpx_client(timeout=90.0)
    if use_local:
        client: Optional[AsyncOpenAI] = AsyncOpenAI(
            api_key="local-offline",
            base_url=local_base_url,
            http_client=_get_local_llm_http_client(),
            timeout=90.0,
        )
    elif use_gemini_native:
        client = None
    else:
        client = AsyncOpenAI(
            api_key=api_key, base_url=base_url, http_client=openai_http_client, timeout=90.0
        )
    tool_ctx = ToolContext(
        db=db,
        user=user,
        persona=persona,
        llm_cfg=llm_cfg,
        conversation_id=conversation.id,
        cancel_event=cancel_event,
        confirm_callback=callbacks.request_confirmation,
    )

    full_text_parts: list[str] = []
    tool_events: list[dict[str, Any]] = []
    ttft_ms = 0.0
    strong_model_failed = False

    async def _stream_openai_compat(
        oai_client: AsyncOpenAI,
        model_name: str,
        active_tools_list: list[dict[str, Any]],
        is_local_llama: bool,
    ) -> tuple[str, dict[int, dict[str, str]], bool]:
        nonlocal ttft_ms
        local_text = ""
        tc_acc: dict[int, dict[str, str]] = {}
        think_filter = _ThinkTagFilter() if is_local_llama else None
        sanitized_messages = [
            {k: v for k, v in m.items() if not k.startswith("_")}
            for m in messages
        ]
        kwargs: dict[str, Any] = {
            "model": model_name,
            "messages": sanitized_messages,
            "stream": True,
            "temperature": (0.3 if active_tools_list else 0.55) if is_local_llama else (0.35 if active_tools_list else 0.65),
        }
        if is_local_llama:
            kwargs["max_tokens"] = 420 if is_voice_mode else 1024
            kwargs["presence_penalty"] = 0.45
            kwargs["frequency_penalty"] = 0.35
            kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
        if active_tools_list:
            kwargs["tools"] = active_tools_list
            kwargs["tool_choice"] = "auto"
        stream = await oai_client.chat.completions.create(**kwargs)
        async for chunk in stream:
            if cancel_event.is_set():
                await stream.close()
                return local_text, tc_acc, True
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            if delta.content:
                clean_delta = think_filter.push(delta.content) if think_filter else delta.content
                if clean_delta:
                    if ttft_ms == 0.0:
                        ttft_ms = round((time.perf_counter() - t_start) * 1000, 1)
                    local_text += clean_delta
                    await callbacks.on_text_delta(clean_delta)
            if delta.tool_calls:
                for tc in delta.tool_calls:
                    if tc.index is not None:
                        idx = int(tc.index)
                    elif tc.id:
                        existing_idx = next((k for k, v in tc_acc.items() if v.get("id") == tc.id), None)
                        idx = existing_idx if existing_idx is not None else len(tc_acc)
                    else:
                        idx = max(tc_acc.keys(), default=0)
                    if idx not in tc_acc:
                        tc_acc[idx] = {
                            "id": tc.id or f"call_{uuid.uuid4().hex[:10]}",
                            "name": "",
                            "arguments": "",
                        }
                    if tc.id:
                        tc_acc[idx]["id"] = tc.id
                    if tc.function and tc.function.name:
                        tc_acc[idx]["name"] += tc.function.name
                    if tc.function and tc.function.arguments:
                        tc_acc[idx]["arguments"] += tc.function.arguments
        if think_filter:
            tail = think_filter.flush()
            if tail:
                if ttft_ms == 0.0:
                    ttft_ms = round((time.perf_counter() - t_start) * 1000, 1)
                local_text += tail
                await callbacks.on_text_delta(tail)
        return local_text, tc_acc, False

    try:
        for _step in range(max_iterations):
            if cancel_event.is_set():
                return AgentResult(
                    text="".join(full_text_parts),
                    model=chosen_model,
                    route=route,
                    ttft_ms=ttft_ms,
                    total_ms=round((time.perf_counter() - t_start) * 1000, 1),
                    tool_events=tool_events,
                    kb_hits=kb_hits,
                    cancelled=True,
                )

            step_text = ""
            tool_calls_acc: dict[int, dict[str, str]] = {}
            gemini_raw_parts: list[dict[str, Any]] = []
            active_tools = tool_schemas if (tool_schemas and route != "FAST_CHAT") else []

            try:
                if use_gemini_native:
                    thinking_lv = "MINIMAL" if (route == "FAST_CHAT" and is_voice_mode) else ("LOW" if is_voice_mode else "MEDIUM")
                    async for ev in stream_gemini_native(
                        api_key=api_key,
                        model=chosen_model,
                        messages=messages,
                        tool_schemas=active_tools,
                        thinking_level=thinking_lv,
                        temperature=0.35 if active_tools else 0.65,
                        cancel_event=cancel_event,
                        base_url=base_url,
                    ):
                        if cancel_event.is_set():
                            return AgentResult(
                                text="".join(full_text_parts) + step_text,
                                model=chosen_model,
                                route=route,
                                ttft_ms=ttft_ms,
                                total_ms=round((time.perf_counter() - t_start) * 1000, 1),
                                tool_events=tool_events,
                                kb_hits=kb_hits,
                                cancelled=True,
                            )
                        if ev["type"] == "text":
                            if ttft_ms == 0.0:
                                ttft_ms = round((time.perf_counter() - t_start) * 1000, 1)
                            step_text += ev["delta"]
                            await callbacks.on_text_delta(ev["delta"])
                        elif ev["type"] == "function_call":
                            idx = len(tool_calls_acc)
                            tool_calls_acc[idx] = {
                                "id": ev["id"],
                                "name": ev["name"],
                                "arguments": ev["arguments"],
                            }
                            gemini_raw_parts.append(ev["raw_part"])
                else:
                    assert client is not None
                    step_text, tool_calls_acc, was_cancelled = await _stream_openai_compat(
                        client, chosen_model, active_tools, is_local_llama=use_local
                    )
                    if was_cancelled:
                        return AgentResult(
                            text="".join(full_text_parts) + step_text,
                            model=chosen_model,
                            route=route,
                            ttft_ms=ttft_ms,
                            total_ms=round((time.perf_counter() - t_start) * 1000, 1),
                            tool_events=tool_events,
                            kb_hits=kb_hits,
                            cancelled=True,
                        )
            except Exception as exc:
                recovered = False
                last_exc: Exception = exc
                # Fallback 1: strong_model (e.g. gemini-4-hydrogen HTTP 429) -> fast_model
                if use_gemini_native and chosen_model != fast_model and not step_text and not cancel_event.is_set():
                    try:
                        tool_calls_acc.clear()
                        gemini_raw_parts.clear()
                        strong_model_failed = True
                        chosen_model = fast_model
                        async for ev in stream_gemini_native(
                            api_key=api_key,
                            model=chosen_model,
                            messages=messages,
                            tool_schemas=active_tools,
                            thinking_level="LOW" if active_tools else "MINIMAL",
                            temperature=0.65,
                            cancel_event=cancel_event,
                            base_url=base_url,
                        ):
                            if cancel_event.is_set():
                                return AgentResult(
                                    text="".join(full_text_parts) + step_text,
                                    model=chosen_model,
                                    route=route,
                                    ttft_ms=ttft_ms,
                                    total_ms=round((time.perf_counter() - t_start) * 1000, 1),
                                    tool_events=tool_events,
                                    kb_hits=kb_hits,
                                    cancelled=True,
                                )
                            if ev["type"] == "text":
                                if ttft_ms == 0.0:
                                    ttft_ms = round((time.perf_counter() - t_start) * 1000, 1)
                                step_text += ev["delta"]
                                await callbacks.on_text_delta(ev["delta"])
                            elif ev["type"] == "function_call":
                                idx = len(tool_calls_acc)
                                tool_calls_acc[idx] = {
                                    "id": ev["id"],
                                    "name": ev["name"],
                                    "arguments": ev["arguments"],
                                }
                                gemini_raw_parts.append(ev["raw_part"])
                        recovered = True
                    except Exception as exc2:
                        last_exc = exc2

                # Fallback 2 (in auto mode): seamless failover to local offline Qwen3.5-2B (:8104)!
                if (not recovered) and (not use_local) and llm_mode == "auto" and not step_text and not cancel_event.is_set():
                    try:
                        tool_calls_acc.clear()
                        gemini_raw_parts.clear()
                        use_local = True
                        use_gemini_native = False
                        chosen_model = local_model
                        client = AsyncOpenAI(
                            api_key="local-offline",
                            base_url=local_base_url,
                            http_client=_get_local_llm_http_client(),
                            timeout=90.0,
                        )
                        step_text, tool_calls_acc, was_cancelled = await _stream_openai_compat(
                            client, chosen_model, active_tools, is_local_llama=True
                        )
                        if was_cancelled:
                            return AgentResult(
                                text="".join(full_text_parts) + step_text,
                                model=chosen_model,
                                route=route,
                                ttft_ms=ttft_ms,
                                total_ms=round((time.perf_counter() - t_start) * 1000, 1),
                                tool_events=tool_events,
                                kb_hits=kb_hits,
                                cancelled=True,
                            )
                        recovered = True
                    except Exception as exc3:
                        last_exc = exc3

                if not recovered:
                    err_msg = (
                        "抱歉，刚才模型服务有点繁忙，可以再跟我说一遍吗？"
                        if is_voice_mode
                        else f"模型调用失败：{str(last_exc)[:220]}"
                    )
                    await callbacks.on_text_delta(err_msg)
                    full_text_parts.append(err_msg)
                    break

            if step_text:
                full_text_parts.append(step_text)

            if not tool_calls_acc:
                break

            # Build assistant tool_calls message for next ReAct iteration
            ordered_calls = [tool_calls_acc[i] for i in sorted(tool_calls_acc.keys())]
            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "content": step_text or None,
                "tool_calls": [
                    {
                        "id": c["id"],
                        "type": "function",
                        "function": {"name": c["name"], "arguments": c["arguments"]},
                    }
                    for c in ordered_calls
                ],
            }
            if use_gemini_native and gemini_raw_parts:
                parts_with_text = ([{"text": step_text}] if step_text else []) + gemini_raw_parts
                assistant_msg["_gemini_parts"] = parts_with_text
            messages.append(assistant_msg)

            async def _exec_one(call_obj: dict[str, str], *, dedicated_db: bool = False) -> dict[str, Any]:
                tname = call_obj["name"]
                cid = call_obj["id"]
                try:
                    args = json.loads(call_obj["arguments"] or "{}")
                except Exception:
                    args = {}

                rt = catalog.get(tname)
                ev_id = uuid.uuid4().hex[:10]
                t0 = time.perf_counter()
                await callbacks.on_tool_start({"id": ev_id, "name": tname, "arguments": args})

                if not rt:
                    out_str = json.dumps({"error": f"工具 {tname} 不在当前白名单或已被禁用"}, ensure_ascii=False)
                    ev = {"id": ev_id, "name": tname, "status": "blocked", "result": out_str, "latency_ms": 0.0}
                    await callbacks.on_tool_done(ev)
                    tool_events.append(ev)
                    return {"tool_call_id": cid, "name": tname, "content": out_str}

                if rt.require_confirm:
                    approved = await callbacks.request_confirmation(ev_id, tname, args)
                    if not approved:
                        out_str = json.dumps({"status": "rejected_by_user", "message": "用户取消了该工具操作"}, ensure_ascii=False)
                        ev = {
                            "id": ev_id,
                            "name": tname,
                            "status": "rejected",
                            "result": out_str,
                            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                        }
                        await callbacks.on_tool_done(ev)
                        tool_events.append(ev)
                        return {"tool_call_id": cid, "name": tname, "content": out_str}

                try:
                    if dedicated_db:
                        async with AsyncSessionLocal() as step_db:
                            step_ctx = dataclasses.replace(tool_ctx, db=step_db)
                            out_str = await invoke_registered_tool(rt, step_ctx, args)
                    else:
                        out_str = await invoke_registered_tool(rt, tool_ctx, args)
                    status_val = "ok"
                except Exception as exc:
                    out_str = json.dumps({"error": str(exc)}, ensure_ascii=False)
                    status_val = "error"

                ev = {
                    "id": ev_id,
                    "name": tname,
                    "status": status_val,
                    "result": out_str[:1200],
                    "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                }
                await callbacks.on_tool_done(ev)
                tool_events.append(ev)
                return {"tool_call_id": cid, "name": tname, "content": out_str[:6000]}

            needs_confirm = any(
                (catalog.get(c["name"]) and catalog[c["name"]].require_confirm) for c in ordered_calls
            )
            if needs_confirm or len(ordered_calls) <= 1:
                tool_outputs = []
                for c in ordered_calls:
                    if cancel_event.is_set():
                        break
                    tool_outputs.append(await _exec_one(c, dedicated_db=False))
            else:
                tool_outputs = await asyncio.gather(*(_exec_one(c, dedicated_db=True) for c in ordered_calls))

            for out in tool_outputs:
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": out["tool_call_id"],
                        "name": out["name"],
                        "content": out["content"],
                    }
                )

            chosen_model = local_model if use_local else (fast_model if strong_model_failed else strong_model)
    finally:
        if openai_http_client is not None:
            await openai_http_client.aclose()

    return AgentResult(
        text="".join(full_text_parts),
        model=chosen_model,
        route=route,
        ttft_ms=ttft_ms,
        total_ms=round((time.perf_counter() - t_start) * 1000, 1),
        tool_events=tool_events,
        kb_hits=kb_hits,
        cancelled=cancel_event.is_set(),
    )

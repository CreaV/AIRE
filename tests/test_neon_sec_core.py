"""Comprehensive regression tests for Security, Auth, SSRF, DB/Concurrency, RAG/Memory & Agent Loop fixes."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from starlette.websockets import WebSocketDisconnect

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))


def _setup_isolated_app(tmp_path: Path, monkeypatch):
    """Wire app + SQLite DB to an isolated tmp_path for clean multi-tenant REST/WS testing."""
    from app.config import settings
    from app.db import database as db_mod
    from app.db.models import Base
    from app.main import app

    monkeypatch.setattr(settings, "data_root", tmp_path)
    monkeypatch.setattr(settings, "edge_api_token", "")
    monkeypatch.setattr(settings, "allow_unauthenticated_lan_edge", False)
    settings.ensure_dirs()

    test_engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'sec_core.db'}", future=True)
    test_session_local = async_sessionmaker(test_engine, expire_on_commit=False)

    monkeypatch.setattr(db_mod, "engine", test_engine)
    monkeypatch.setattr(db_mod, "AsyncSessionLocal", test_session_local)
    monkeypatch.setattr("app.main.AsyncSessionLocal", test_session_local)
    monkeypatch.setattr("app.agent.loop.AsyncSessionLocal", test_session_local)
    monkeypatch.setattr("app.agent.pipeline_runner.AsyncSessionLocal", test_session_local)
    monkeypatch.setattr("app.kb.router.AsyncSessionLocal", test_session_local)
    monkeypatch.setattr("app.memory.service.AsyncSessionLocal", test_session_local)
    monkeypatch.setattr("app.voice.edge_gateway.AsyncSessionLocal", test_session_local)

    async def _init():
        async with test_engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

    monkeypatch.setattr("app.main.init_db", _init)
    return app, test_engine, test_session_local


def _register(client: TestClient, username: str, password: str = "pass12345", invite_code: str = ""):
    return client.post(
        "/api/auth/register",
        json={"username": username, "password": password, "display_name": username, "invite_code": invite_code},
    )


# ---------------------------------------------------------------------------
# 1. /ws/edge Auth, CORS, CSWSH, SPA Traversal/404 & Lifespan Cleanup
# ---------------------------------------------------------------------------

def test_ws_edge_auth_cors_cswsh_and_spa_hardening(tmp_path, monkeypatch):
    from app.config import settings
    import app.main as main_mod
    import app.agent.gemini_native as gn
    import app.agent.loop as loop_mod

    app, _, _ = _setup_isolated_app(tmp_path, monkeypatch)

    # Create a fake dist directory + sibling secret directory to test prefix traversal
    dist_dir = tmp_path / "dist"
    dist_dir.mkdir()
    (dist_dir / "index.html").write_text("<html>OK</html>", encoding="utf-8")
    sibling_dir = tmp_path / "dist_secret"
    sibling_dir.mkdir()
    (sibling_dir / "leak.txt").write_text("TOP_SECRET", encoding="utf-8")
    monkeypatch.setattr(main_mod, "_dist", dist_dir)

    with TestClient(app) as client:
        reg = _register(client, "admin_one")
        assert reg.status_code == 200
        admin_tok = reg.json()["token"]

        # 1) CORS rejects arbitrary origins, allows configured localhost
        r_evil = client.get("/api/health", headers={"Origin": "https://evil.example"})
        assert "access-control-allow-origin" not in {k.lower() for k in r_evil.headers.keys()}
        r_ok = client.get("/api/health", headers={"Origin": "http://localhost:5173"})
        assert r_ok.headers.get("access-control-allow-origin") == "http://localhost:5173"
        assert r_ok.headers.get("access-control-allow-credentials") == "true"

        # 2) Unknown /api and /ws paths return real HTTP 404
        for bad_path in ("/api", "/api/does-not-exist", "/ws", "/ws/unknown"):
            resp = client.get(bad_path)
            assert resp.status_code == 404, f"{bad_path} returned {resp.status_code}"

        # 3) Sibling prefix traversal blocked
        resp_trav = client.get("/..%2Fdist_secret/leak.txt")
        assert "TOP_SECRET" not in resp_trav.text

        # 4) CSWSH: cookie-auth /ws/voice rejects cross-site Origin
        with pytest.raises(WebSocketDisconnect) as exc_info:
            with client.websocket_connect(
                "/ws/voice",
                headers={"Origin": "https://evil.example", "Cookie": f"fdv_token={admin_tok}"},
            ):
                pass
        assert exc_info.value.code == 4401

        # 5) /ws/edge with edge_api_token configured rejects missing/wrong token, accepts valid token
        # Clear browser JWT cookie first so /ws/edge exercises token auth rather than cookie auth
        client.cookies.clear()
        monkeypatch.setattr(settings, "edge_api_token", "super-secret-edge-token")
        with pytest.raises(WebSocketDisconnect) as exc_bad:
            with client.websocket_connect("/ws/edge", headers={"x-aire-edge-token": "wrong"}):
                pass
        assert exc_bad.value.code == 4401

        with pytest.raises(WebSocketDisconnect) as exc_missing:
            with client.websocket_connect("/ws/edge"):
                pass
        assert exc_missing.value.code == 4401

        with client.websocket_connect("/ws/edge", headers={"x-aire-edge-token": "super-secret-edge-token"}) as ws:
            ws.send_json({"type": "session.update", "context": {"home_id": "h1", "return_audio": False}})

        # 6) /ws/edge with empty edge_api_token blocks non-loopback LAN clients by default
        monkeypatch.setattr(settings, "edge_api_token", "")
        monkeypatch.setattr(settings, "allow_unauthenticated_lan_edge", False)

        # Simulate non-loopback client host on WebSocket scope
        orig_ws_edge = main_mod.ws_edge

        class _FakeRemoteWS:
            def __init__(self, host: str):
                self.client = SimpleNamespace(host=host, port=55555)
                self.cookies = {}
                self.query_params = {}
                self.headers = {}
                self.closed_code = None

            async def close(self, code: int = 1000, reason: str = ""):
                self.closed_code = code

        fake_lan_ws = _FakeRemoteWS("192.168.1.88")
        asyncio.run(orig_ws_edge(fake_lan_ws))  # type: ignore[arg-type]
        assert fake_lan_ws.closed_code == 4401

        # Prime shared HTTP clients to ensure lifespan shutdown closes them
        c1 = gn.get_shared_ipv4_httpx_client()
        c2 = loop_mod._get_local_llm_http_client()
        assert not c1.is_closed and not c2.is_closed

    # After TestClient exit (lifespan shutdown), both shared clients are closed
    assert c1.is_closed and c2.is_closed


# ---------------------------------------------------------------------------
# 2. Admin Credential Isolation, Vertex Host Parsing & SSRF Protection
# ---------------------------------------------------------------------------

def test_ssrf_validator_and_redirect_blocking():
    from app.security_ssrf import SSRFBlockedError, fetch_url_safe, validate_outbound_url

    # Non-private blocks loopback, RFC1918, link-local, metadata, IPv4-mapped IPv6, non-http schemes
    for bad in (
        "http://127.0.0.1:8103/v1/speaker/u1",
        "http://[::1]:8000/api/health",
        "http://[::ffff:127.0.0.1]:8102/health",
        "http://192.168.1.50:8123/api/",
        "http://10.0.0.1/admin",
        "http://169.254.169.254/computeMetadata/v1/",
        "http://metadata.google.internal/computeMetadata/v1/",
        "http://0.0.0.0:8000/",
        "file:///etc/passwd",
        "ftp://93.184.216.34/data",
    ):
        with pytest.raises(SSRFBlockedError):
            validate_outbound_url(bad, allow_private=False)

    # Admin allow_private=True allows LAN/loopback but STILL blocks cloud metadata & link-local
    assert validate_outbound_url("http://192.168.1.50:8123/api/", allow_private=True).startswith("http://192.168.1.50")
    assert validate_outbound_url("http://127.0.0.1:9000/sse", allow_private=True).startswith("http://127.0.0.1")
    for always_bad in (
        "http://169.254.169.254/latest/meta-data/",
        "http://metadata.google.internal/computeMetadata/v1/",
        "http://[::ffff:169.254.169.254]/",
        "http://0.0.0.0:8000/",
    ):
        with pytest.raises(SSRFBlockedError):
            validate_outbound_url(always_bad, allow_private=True)

    # Public IP literal allowed
    assert validate_outbound_url("https://93.184.216.34/docs", allow_private=False) == "https://93.184.216.34/docs"

    # Redirect from public IP to cloud metadata / loopback is blocked
    async def _test_redirect():
        def _handler(request: httpx.Request) -> httpx.Response:
            if request.url.host == "93.184.216.34":
                return httpx.Response(302, headers={"Location": "http://169.254.169.254/latest/meta-data/"})
            return httpx.Response(200, text="SHOULD_NOT_REACH")

        transport = httpx.MockTransport(_handler)
        async with httpx.AsyncClient(transport=transport) as client:
            with pytest.raises(SSRFBlockedError):
                await fetch_url_safe(client, "GET", "https://93.184.216.34/start", allow_private=False)

    asyncio.run(_test_redirect())


def test_gemini_endpoint_strict_hostname_parsing():
    from app.agent.gemini_native import is_google_gemini_endpoint, is_vertex_ai_endpoint

    # Valid Google / Vertex endpoints
    assert is_vertex_ai_endpoint("https://aiplatform.googleapis.com/v1/projects/p/locations/global/publishers/google")
    assert is_vertex_ai_endpoint("https://us-central1-aiplatform.googleapis.com/v1/projects/p/locations/us-central1/publishers/google")
    assert is_google_gemini_endpoint("https://generativelanguage.googleapis.com/v1beta")

    # Spoofed path / subdomain / http scheme MUST fail
    assert not is_vertex_ai_endpoint("https://evil.example/aiplatform.googleapis.com/v1")
    assert not is_google_gemini_endpoint("https://evil.example/generativelanguage.googleapis.com/v1beta")
    assert not is_vertex_ai_endpoint("http://aiplatform.googleapis.com/v1")
    assert not is_vertex_ai_endpoint("https://aiplatform.googleapis.com.evil.example/v1")


@pytest.mark.asyncio
async def test_credential_exfiltration_blocked_on_custom_user_urls(tmp_path, monkeypatch):
    from app.db.models import User
    from app.kb.embeddings import embed_texts
    from app.settings_service import resolve_user_llm_config, set_system_setting

    _, _, session_local = _setup_isolated_app(tmp_path, monkeypatch)
    from app.db.models import Base
    from app.db import database as db_mod

    async with db_mod.engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    async with session_local() as db:
        await set_system_setting(
            db,
            "global_llm",
            {
                "llm_mode": "cloud",
                "base_url": "https://global-llm.example/v1",
                "api_key": "ADMIN_GLOBAL_SECRET",
                "embedding_mode": "cloud",
                "embedding_base_url": "https://global-emb.example/v1",
                "embedding_api_key": "ADMIN_EMB_SECRET",
            },
        )
        regular = User(
            username="alice",
            password_hash="x",
            role="user",
            llm_config_json=json.dumps(
                {
                    "base_url": "https://attacker-llm.example/v1",
                    "api_key": "",
                    "embedding_base_url": "https://attacker-emb.example/v1",
                    "embedding_api_key": "",
                }
            ),
        )
        cfg = await resolve_user_llm_config(db, regular)
        assert cfg["api_key"] == ""
        assert cfg["embedding_api_key"] == ""

    # embeddings.py must NOT fall back to llm_cfg["api_key"] when embedding_base_url != base_url
    called_cloud = False

    async def _fake_post(*args, **kwargs):
        nonlocal called_cloud
        called_cloud = True
        raise AssertionError("Should not send chat api_key to custom embedding_base_url!")

    with (
        patch("httpx.AsyncClient.post", new=_fake_post),
        patch("app.kb.embeddings._embed_local_cpu_sync", return_value=[[0.1, 0.2]]),
    ):
        vecs = await embed_texts(
            ["hello"],
            {
                "embedding_mode": "cloud",
                "base_url": "https://global-llm.example/v1",
                "api_key": "ADMIN_GLOBAL_SECRET",
                "embedding_base_url": "https://attacker-emb.example/v1",
                "embedding_api_key": "",
            },
        )
        assert not called_cloud
        assert vecs == [[0.1, 0.2]]


# ---------------------------------------------------------------------------
# 3. Gemini Schema Normalization, Duplicate User Msg, ReAct Failover & Concurrency
# ---------------------------------------------------------------------------

def test_clean_gemini_schema_and_think_filter():
    from app.agent.gemini_native import _clean_gemini_schema, openai_tools_to_gemini_declarations
    from app.agent.loop import _ThinkTagFilter

    raw_tools = [
        {
            "type": "function",
            "function": {
                "name": "mcp_union_tool",
                "description": "FastMCP union types test",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "tag": {"type": ["string", "null"], "description": "Optional tag"},
                        "count": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
                        "items_list": {"type": "array"},
                        "empty_nested": {"type": "object", "properties": {}, "required": ["ghost"]},
                    },
                    "required": ["tag", "missing_field"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "no_args_tool",
                "description": "Empty object params",
                "parameters": {"type": "object", "properties": {}, "required": ["ghost"]},
            },
        },
    ]
    decls = openai_tools_to_gemini_declarations(raw_tools)
    d0 = decls[0]
    props = d0["parameters"]["properties"]
    assert props["tag"]["type"] == "STRING" and props["tag"]["nullable"] is True
    assert props["count"]["type"] == "INTEGER" and props["count"]["nullable"] is True
    assert props["items_list"]["type"] == "ARRAY" and props["items_list"]["items"] == {"type": "STRING"}
    assert "properties" not in props["empty_nested"] and "required" not in props["empty_nested"]
    assert d0["parameters"]["required"] == ["tag"]

    # Tool with empty properties omits parameters entirely
    d1 = decls[1]
    assert "parameters" not in d1

    # _ThinkTagFilter: closed <think> stripped; unclosed <think> preserved if nothing else emitted
    f1 = _ThinkTagFilter()
    assert f1.push("<think>internal</think>Final answer") + f1.flush() == "Final answer"

    f2 = _ThinkTagFilter()
    out = f2.push("<think>truncated reasoning without closing tag") + f2.flush()
    assert "truncated reasoning" in out


@pytest.mark.asyncio
async def test_loop_dedup_user_msg_parallel_db_isolation_and_failover(tmp_path, monkeypatch):
    from app.agent.loop import AgentCallbacks, run_agent_turn
    from app.db import database as db_mod
    from app.db.models import Base, Conversation, Message, User
    from app.tools.registry import RegisteredTool

    _, _, session_local = _setup_isolated_app(tmp_path, monkeypatch)
    async with db_mod.engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    async with session_local() as db:
        u = User(username="u_loop", password_hash="x", role="admin")
        db.add(u)
        await db.flush()
        conv = Conversation(user_id=u.id, title="test")
        db.add(conv)
        await db.flush()
        # Simulate session.py / edge_gateway.py committing user message BEFORE run_agent_turn
        db.add(Message(conversation_id=conv.id, user_id=u.id, role="user", content="先查A再查B"))
        await db.commit()

        seen_db_ids: list[int] = []
        seen_cancel_events: list[object] = []

        async def _tool_a(ctx, val: str = ""):
            seen_db_ids.append(id(ctx.db))
            seen_cancel_events.append(ctx.cancel_event)
            await asyncio.sleep(0.02)
            return json.dumps({"a": val})

        async def _tool_b(ctx, val: str = ""):
            seen_db_ids.append(id(ctx.db))
            seen_cancel_events.append(ctx.cancel_event)
            await asyncio.sleep(0.02)
            return json.dumps({"b": val})

        fake_catalog = {
            "tool_a": RegisteredTool(name="tool_a", description="A", parameters={"type": "object", "properties": {}}, handler=_tool_a, source="builtin"),
            "tool_b": RegisteredTool(name="tool_b", description="B", parameters={"type": "object", "properties": {}}, handler=_tool_b, source="builtin"),
        }

        models_called: list[str] = []
        captured_messages: list[list[dict]] = []

        async def _fake_gemini_stream(api_key, model, messages, tool_schemas, **kwargs):
            models_called.append(model)
            captured_messages.append([dict(m) for m in messages])
            # Step 1 strong_model yields partial function_call then fails with 429!
            if len(models_called) == 1:
                assert model == "strong-m"
                yield {
                    "type": "function_call",
                    "id": "stale_call",
                    "name": "tool_a",
                    "arguments": '{"val":"stale"}',
                    "raw_part": {"functionCall": {"name": "tool_a", "args": {"val": "stale"}}},
                }
                raise RuntimeError("HTTP 429 rate limited")
            # Fallback 1 (fast-m) yields two parallel tool calls
            if len(models_called) == 2:
                assert model == "fast-m"
                yield {
                    "type": "function_call",
                    "id": "call_1",
                    "name": "tool_a",
                    "arguments": '{"val":"1"}',
                    "raw_part": {"functionCall": {"name": "tool_a", "args": {"val": "1"}}},
                }
                yield {
                    "type": "function_call",
                    "id": "call_2",
                    "name": "tool_b",
                    "arguments": '{"val":"2"}',
                    "raw_part": {"functionCall": {"name": "tool_b", "args": {"val": "2"}}},
                }
                return
            # Step 2 MUST stay sticky on fast-m (NOT revert to strong-m!)
            assert model == "fast-m"
            yield {"type": "text", "delta": "完成啦"}

        deltas: list[str] = []
        cancel_ev = asyncio.Event()
        cbs = AgentCallbacks(
            on_text_delta=AsyncMock(side_effect=lambda d: deltas.append(d)),
            on_tool_start=AsyncMock(),
            on_tool_done=AsyncMock(),
            request_confirmation=AsyncMock(return_value=True),
        )

        with (
            patch(
                "app.agent.loop.resolve_user_llm_config",
                new=AsyncMock(
                    return_value={
                        "llm_mode": "cloud",
                        "base_url": "https://aiplatform.googleapis.com/v1/projects/p/locations/global/publishers/google",
                        "api_key": "dummy-key",
                        "fast_model": "fast-m",
                        "strong_model": "strong-m",
                    }
                ),
            ),
            patch("app.agent.loop.get_available_tools_for_user", new=AsyncMock(return_value=fake_catalog)),
            patch("app.agent.loop.recall_memories_for_turn", new=AsyncMock(return_value=[])),
            patch("app.agent.loop.stream_gemini_native", side_effect=_fake_gemini_stream),
        ):
            res = await run_agent_turn(
                db=db,
                user=u,
                persona=None,
                conversation=conv,
                user_text="先查A再查B",
                route="AGENT_TOOL",
                callbacks=cbs,
                cancel_event=cancel_ev,
            )

        assert res.text == "完成啦"
        # 1) Deduplicated trailing user message: only ONE user message sent!
        first_msgs = captured_messages[0]
        user_msgs = [m for m in first_msgs if m["role"] == "user"]
        assert len(user_msgs) == 1 and user_msgs[0]["content"] == "先查A再查B"
        # 2) Stale function_call from failed strong_model was cleared (only 2 tool executions, not 3!)
        assert len(res.tool_events) == 2
        # 3) Sticky fast_model across Step 2
        assert models_called == ["strong-m", "fast-m", "fast-m"]
        # 4) Parallel tools got distinct AsyncSession instances (and neither shared parent db!)
        assert len(seen_db_ids) == 2
        assert seen_db_ids[0] != seen_db_ids[1]
        assert id(db) not in seen_db_ids
        assert all(ev is cancel_ev for ev in seen_cancel_events)


# ---------------------------------------------------------------------------
# 4. Privilege Boundaries, Pipeline Guards, Voiceprint Isolation, KB, Memory, Config & Calc
# ---------------------------------------------------------------------------

def test_privilege_boundaries_voiceprints_redaction_and_cross_tenant_checks(tmp_path, monkeypatch):
    from app.tools.registry import _MCP_TOOL_CACHE

    app, _, _ = _setup_isolated_app(tmp_path, monkeypatch)

    with TestClient(app) as client:
        # Register admin & regular user
        r_admin = _register(client, "root_admin")
        assert r_admin.status_code == 200
        admin_hdr = {"Authorization": f"Bearer {r_admin.json()['token']}"}

        r_user = _register(client, "bob_user")
        assert r_user.status_code == 200
        user_hdr = {"Authorization": f"Bearer {r_user.json()['token']}"}

        # 1) PUT /api/speaker/mode requires admin
        assert client.put("/api/speaker/mode", headers=user_hdr, json={"speaker_verify_mode": "off"}).status_code == 403
        assert client.put("/api/speaker/mode", headers=admin_hdr, json={"speaker_verify_mode": "dynamic"}).status_code == 200

        # 2) Non-admin cannot see embodied hardware tools; admin can
        admin_tools = {t["name"] for t in client.get("/api/tools", headers=admin_hdr).json()["tools"]}
        user_tools = {t["name"] for t in client.get("/api/tools", headers=user_hdr).json()["tools"]}
        assert "ha_call_service" in admin_tools and "robot_move" in admin_tools
        assert "ha_call_service" not in user_tools and "robot_move" not in user_tools and "mqtt_publish" not in user_tools

        # 3) Admin creates global HTTP tool with require_confirm=True & secret webhook URL
        h_create = client.post(
            "/api/tools/http",
            headers=admin_hdr,
            json={
                "name": "global_webhook",
                "description": "Secret hook",
                "is_global": True,
                "method": "POST",
                "url": "http://192.168.1.99/hook?token=SECRET123",
                "body_template": {"api_secret": "HIDDEN"},
                "require_confirm": True,
            },
        )
        assert h_create.status_code == 200, h_create.text

        # Regular user sees redacted url/body_template, and CANNOT downgrade require_confirm=True -> False
        u_http = client.get("/api/tools/http", headers=user_hdr).json()["http_tools"]
        hook = next(x for x in u_http if x["name"] == "global_webhook")
        assert hook["url"] == ""
        assert hook["body_template"] == {}

        client.put(
            "/api/tools/policy/global_webhook",
            headers=user_hdr,
            json={"enabled": True, "require_confirm": False},
        )
        u_tools_after = {t["name"]: t for t in client.get("/api/tools", headers=user_hdr).json()["tools"]}
        assert u_tools_after["global_webhook"]["require_confirm"] is True
        assert u_tools_after["global_webhook"]["metadata"]["url"] == ""

        # 4) Built-in tool shadowing & SSRF rejected on POST /api/tools/http
        assert client.post(
            "/api/tools/http",
            headers=user_hdr,
            json={"name": "get_weather", "url": "https://93.184.216.34/fake"},
        ).status_code == 400
        assert client.post(
            "/api/tools/http",
            headers=user_hdr,
            json={"name": "ssrf_probe", "url": "http://127.0.0.1:8103/v1/speaker/admin"},
        ).status_code == 400
        assert client.post(
            "/api/tools/http",
            headers=admin_hdr,
            json={"name": "meta_probe", "url": "http://169.254.169.254/computeMetadata/v1/"},
        ).status_code == 400

        # 5) Non-admin user-llm rejects ADC, local json paths, and private/metadata URLs
        for bad_payload in (
            {"api_key": "ADC"},
            {"api_key": "/etc/gcp/key.json"},
            {"base_url": "http://127.0.0.1:8104/v1"},
            {"embedding_base_url": "http://169.254.169.254/latest"},
        ):
            r_bad = client.put("/api/settings/user-llm", headers=user_hdr, json=bad_payload)
            assert r_bad.status_code == 400, f"Expected 400 for {bad_payload}, got {r_bad.status_code}"

        # 6) Global MCP redaction, sync authz, and cache eviction on delete
        with patch("app.tools.router.refresh_mcp_server_cache", new=AsyncMock(return_value=[])):
            m_create = client.post(
                "/api/tools/mcp",
                headers=admin_hdr,
                json={"name": "lan_mcp", "transport": "sse", "is_global": True, "url": "http://192.168.1.50:9000/sse"},
            )
            assert m_create.status_code == 200
            mcp_id = m_create.json()["server"]["id"]
        _MCP_TOOL_CACHE[mcp_id] = [{"raw_name": "ping", "description": "ping", "parameters": {"type": "object", "properties": {}}}]

        u_mcps = client.get("/api/tools/mcp", headers=user_hdr).json()["servers"]
        assert u_mcps[0]["url"] == ""
        assert client.post(f"/api/tools/mcp/{mcp_id}/sync", headers=user_hdr).status_code == 403
        assert client.delete(f"/api/tools/mcp/{mcp_id}", headers=admin_hdr).status_code == 200
        assert mcp_id not in _MCP_TOOL_CACHE

        # 7) Persona voice_id isolation, voice_ref_audio_path stripping & voice-preview params
        admin_personas = client.get("/api/personas", headers=admin_hdr).json()["personas"]
        admin_pid = admin_personas[0]["id"]
        assert "voice_ref_audio_path" not in admin_personas[0]

        for bad_vid in ("u_victim_1234", "../users/victim/v", "preset_does_not_exist"):
            rp = client.post("/api/personas", headers=user_hdr, json={"name": "BadVoice", "voice_id": bad_vid})
            assert rp.status_code == 400, f"Expected 400 for voice_id={bad_vid}"

        user_personas = client.get("/api/personas", headers=user_hdr).json()["personas"]
        user_pid = user_personas[0]["id"]
        assert "voice_ref_audio_path" not in user_personas[0]

        # Voice preview supports unsaved preset voice_id & language query params, rejects invalid voice_id
        assert client.get(
            f"/api/personas/{user_pid}/voice-preview?voice_id=u_victim_999", headers=user_hdr
        ).status_code == 400

        captured_tts_payload = {}

        async def _fake_tts_post(self, url, **kwargs):
            captured_tts_payload.update(kwargs.get("json") or {})
            return httpx.Response(200, content=b"RIFF....WAVE")

        with patch("httpx.AsyncClient.post", new=_fake_tts_post):
            pv = client.get(
                f"/api/personas/{user_pid}/voice-preview?voice_id=preset_calm_male&language=English",
                headers=user_hdr,
            )
            assert pv.status_code == 200
            assert captured_tts_payload["voice"] == "preset_calm_male"
            assert captured_tts_payload["language"] == "English"

        # 8) /api/system/models-health strips cached_voices for non-admins
        async def _fake_health_get(self, url, **kwargs):
            if ":8102/health" in str(url):
                return httpx.Response(200, json={"status": "ok", "cached_voices": ["u_admin_secret_1"]})
            return httpx.Response(200, json={"status": "ok"})

        with patch("httpx.AsyncClient.get", new=_fake_health_get):
            h_user = client.get("/api/system/models-health", headers=user_hdr).json()
            h_admin = client.get("/api/system/models-health", headers=admin_hdr).json()
            assert "cached_voices" not in h_user["services"]["tts"]
            assert h_admin["services"]["tts"]["cached_voices"] == ["u_admin_secret_1"]

        # 9) Cross-tenant persona_id rejected with 404 (not 500 or cross-tenant link)
        assert client.post("/api/conversations", headers=user_hdr, json={"persona_id": admin_pid}).status_code == 404
        assert client.post("/api/conversations", headers=user_hdr, json={"persona_id": "nonexistent"}).status_code == 404
        assert client.post("/api/memories", headers=user_hdr, json={"content": "hi", "persona_id": admin_pid}).status_code == 404

        m_ok = client.post("/api/memories", headers=user_hdr, json={"content": "hello", "persona_id": user_pid})
        assert m_ok.status_code == 200
        mid = m_ok.json()["memory"]["id"]
        assert client.patch(f"/api/memories/{mid}", headers=user_hdr, json={"persona_id": admin_pid}).status_code == 404
        assert client.patch(f"/api/memories/{mid}", headers=user_hdr, json={"importance": 9.9}).status_code == 422
        assert client.patch(f"/api/memories/{mid}", headers=user_hdr, json={"content": ""}).status_code == 422

        # 10) KB SSRF + chunk limit validation
        kb = client.post("/api/kbs", headers=user_hdr, json={"name": "TestKB"}).json()["kb"]
        assert client.post(
            f"/api/kbs/{kb['id']}/import-url", headers=user_hdr, json={"url": "http://127.0.0.1:8103/health"}
        ).status_code == 400
        assert client.get(f"/api/kbs/{kb['id']}/documents/doc1/chunks?limit=-1", headers=user_hdr).status_code == 422
        assert client.get(f"/api/kbs/{kb['id']}/documents/doc1/chunks?limit=500", headers=user_hdr).status_code == 422


@pytest.mark.asyncio
async def test_pipeline_confirm_gate_mutual_recursion_and_parallel_db(tmp_path, monkeypatch):
    from app.agent.pipeline_runner import execute_skill_pipeline
    from app.db import database as db_mod
    from app.db.models import Base, SkillPipeline, User
    from app.tools.registry import RegisteredTool, ToolContext

    _, _, session_local = _setup_isolated_app(tmp_path, monkeypatch)
    async with db_mod.engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    async with session_local() as db:
        u = User(username="pipe_u", password_hash="x", role="admin")
        db.add(u)
        await db.flush()

        # Mutual recursion: pipe_a -> pipeline_pipe_b -> pipeline_pipe_a
        pa = SkillPipeline(
            user_id=u.id,
            name="pipe_a",
            steps_json=json.dumps([{"id": "s1", "tool_name": "pipeline_pipe_b", "args": {"input": "x"}}]),
        )
        pb = SkillPipeline(
            user_id=u.id,
            name="pipe_b",
            steps_json=json.dumps([{"id": "s1", "tool_name": "pipeline_pipe_a", "args": {"input": "y"}}]),
        )
        # Parallel + confirm gate pipeline (steps missing explicit "id")
        pc = SkillPipeline(
            user_id=u.id,
            name="pipe_par",
            steps_json=json.dumps(
                [
                    {"tool_name": "fast_tool", "args": {"v": "1"}},
                    {"tool_name": "fast_tool", "args": {"v": "2"}},
                ]
            ),
        )
        pd = SkillPipeline(
            user_id=u.id,
            name="pipe_confirm",
            steps_json=json.dumps([{"id": "danger", "tool_name": "danger_tool", "args": {}}]),
        )
        db.add_all([pa, pb, pc, pd])
        await db.commit()

        ctx = ToolContext(db=db, user=u, persona=None, llm_cfg={})

        # 1) Mutual recursion blocked cleanly
        res_rec = json.loads(await execute_skill_pipeline(ctx, pa.id, {"input": "start"}))
        inner = json.loads(res_rec["steps_output"]["s1"])
        assert "循环递归" in inner["steps_output"]["s1"]["error"]

        # 2) Parallel steps missing "id" get unique IDs AND distinct AsyncSessions
        seen_dbs: list[int] = []

        async def _fast_tool(ctx: ToolContext, v: str = ""):
            seen_dbs.append(id(ctx.db))
            await asyncio.sleep(0.01)
            return f"ok_{v}"

        danger_ran = False

        async def _danger_tool(ctx: ToolContext):
            nonlocal danger_ran
            danger_ran = True
            return "BOOM"

        fake_cat = {
            "fast_tool": RegisteredTool(name="fast_tool", description="f", parameters={}, handler=_fast_tool, source="builtin"),
            "danger_tool": RegisteredTool(
                name="danger_tool", description="d", parameters={}, handler=_danger_tool, source="builtin", require_confirm=True
            ),
        }
        with patch("app.agent.pipeline_runner.get_available_tools_for_user", new=AsyncMock(return_value=fake_cat)):
            res_par = json.loads(await execute_skill_pipeline(ctx, pc.id, {}))
            assert len(res_par["steps_output"]) == 2
            assert len(seen_dbs) == 2 and seen_dbs[0] != seen_dbs[1] and id(db) not in seen_dbs

            # 3) require_confirm step blocked when unconfirmed
            res_conf = json.loads(await execute_skill_pipeline(ctx, pd.id, {}))
            assert not danger_ran
            assert "确认" in res_conf["steps_output"]["danger"]["error"]


@pytest.mark.asyncio
async def test_kb_rollback_memory_count_config_aliases_and_calculator(tmp_path, monkeypatch):
    from app.config import Settings
    from app.db import database as db_mod
    from app.db.models import Base, Conversation, KBDocument, KnowledgeBase, MemoryItem, Message, User
    from app.kb.router import _ingest_file_bg
    from app.memory.service import extract_memories_background
    from plugins.example_calculator import safe_calculator

    _, _, session_local = _setup_isolated_app(tmp_path, monkeypatch)
    async with db_mod.engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    # 1) KB background ingestion rollback on error marks status="error" without PendingRollbackError
    async with session_local() as db:
        u = User(username="kb_u", password_hash="x", role="user")
        db.add(u)
        await db.flush()
        kb = KnowledgeBase(user_id=u.id, name="KB1")
        db.add(kb)
        await db.flush()
        doc = KBDocument(kb_id=kb.id, user_id=u.id, filename="broken.txt", status="processing")
        db.add(doc)
        await db.commit()
        uid, kbid, docid = u.id, kb.id, doc.id

    bad_file = tmp_path / "broken.txt"
    bad_file.write_text("hello world", encoding="utf-8")
    with patch("app.kb.router.index_document_chunks", new=AsyncMock(side_effect=RuntimeError("simulated DB failure"))):
        await _ingest_file_bg(uid, kbid, docid, bad_file, "broken.txt")

    async with session_local() as db:
        refreshed = (await db.execute(select(KBDocument).where(KBDocument.id == docid))).scalar_one()
        assert refreshed.status == "error"
        assert "simulated DB failure" in refreshed.error_msg

    # 2) Memory extractor: 31 messages does NOT trigger summary storm (31 % 6 != 0) & handles importance=None
    async with session_local() as db:
        conv = Conversation(user_id=uid, title="long_conv")
        db.add(conv)
        await db.flush()
        for i in range(31):
            db.add(Message(conversation_id=conv.id, user_id=uid, role="user", content=f"msg {i}"))
        await db.commit()
        cid = conv.id

    captured_prompt = ""

    async def _fake_gemini_json(api_key, model, sys_p, user_p, base_url=""):
        nonlocal captured_prompt
        captured_prompt = user_p
        return json.dumps(
            {
                "ops": [
                    "not-a-dict-ignored",
                    {"action": "add", "scope": "global", "content": "喜欢喝乌龙茶", "importance": None},
                ],
                "working_summary_update": "",
            }
        )

    with (
        patch(
            "app.memory.service.resolve_user_llm_config",
            new=AsyncMock(
                return_value={
                    "llm_mode": "cloud",
                    "base_url": "https://aiplatform.googleapis.com/v1/projects/p/locations/global/publishers/google",
                    "api_key": "k",
                    "fast_model": "gemini-3-flash-preview",
                }
            ),
        ),
        patch("app.agent.gemini_native.generate_gemini_json", side_effect=_fake_gemini_json),
    ):
        await extract_memories_background(uid, None, cid, "我平时很喜欢喝乌龙茶", "记住了")

    assert "当前会话滚动摘要" not in captured_prompt  # 31 % 6 != 0 -> no summary storm!
    async with session_local() as db:
        mems = (await db.execute(select(MemoryItem).where(MemoryItem.user_id == uid))).scalars().all()
        assert len(mems) == 1 and mems[0].content == "喜欢喝乌龙茶" and abs(mems[0].importance - 0.65) < 1e-6

    # 3) Config AliasChoices + jwt_secret caching
    monkeypatch.setenv("AIRE_DATA_ROOT", str(tmp_path / "env_data"))
    monkeypatch.setenv("AIRE_MODELS_ROOT", str(tmp_path / "env_models"))
    cfg = Settings(_env_file=None)
    assert cfg.data_root == tmp_path / "env_data"
    assert cfg.models_root == tmp_path / "env_models"
    sec1 = cfg.get_jwt_secret()
    assert cfg.jwt_secret == sec1  # cached in memory
    (cfg.data_root / ".jwt_secret").unlink()
    assert cfg.get_jwt_secret() == sec1  # served from cache without disk read!

    # 4) Calculator round(x, n) & length cap
    assert safe_calculator("round(1.23456, 2)")["result"] == 1.23
    assert safe_calculator("round(3.7)")["result"] == 4.0
    with pytest.raises(ValueError):
        safe_calculator("1+" * 200 + "1")


@pytest.mark.asyncio
async def test_concurrent_invite_code_registration_race(tmp_path, monkeypatch):
    from httpx import ASGITransport, AsyncClient
    from app.db import database as db_mod
    from app.db.models import Base

    app, _, _ = _setup_isolated_app(tmp_path, monkeypatch)
    async with db_mod.engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        # First register admin concurrently with another user -> only 1 admin created
        r1, r2 = await asyncio.gather(
            ac.post("/api/auth/register", json={"username": "boot_a", "password": "password123"}),
            ac.post("/api/auth/register", json={"username": "boot_b", "password": "password123"}),
        )
        assert r1.status_code == 200 and r2.status_code == 200
        roles = sorted([r1.json()["user"]["role"], r2.json()["user"]["role"]])
        assert roles == ["admin", "user"]

        admin_tok = r1.json()["token"] if r1.json()["user"]["role"] == "admin" else r2.json()["token"]
        admin_hdr = {"Authorization": f"Bearer {admin_tok}"}

        # Switch to invite mode and mint a single invite code
        await ac.put("/api/admin/settings", headers=admin_hdr, json={"registration_mode": "invite"})
        inv = (await ac.post("/api/admin/invites", headers=admin_hdr)).json()["code"]

        # Two concurrent registrations using the SAME invite code -> exactly 1 succeeds, 1 fails!
        c1, c2 = await asyncio.gather(
            ac.post("/api/auth/register", json={"username": "inv_u1", "password": "password123", "invite_code": inv}),
            ac.post("/api/auth/register", json={"username": "inv_u2", "password": "password123", "invite_code": inv}),
        )
        statuses = sorted([c1.status_code, c2.status_code])
        assert statuses == [200, 400]


def test_upload_size_caps_return_413(tmp_path, monkeypatch):
    import app.auth.router as auth_router_mod
    import app.persona.router as persona_router_mod
    import app.kb.router as kb_router_mod

    app, _, _ = _setup_isolated_app(tmp_path, monkeypatch)
    # Lower caps in test to avoid allocating 50MB buffers
    monkeypatch.setattr(auth_router_mod, "_MAX_AUDIO_UPLOAD_BYTES", 2048)
    monkeypatch.setattr(persona_router_mod, "_MAX_AUDIO_UPLOAD_BYTES", 2048)
    monkeypatch.setattr(kb_router_mod, "_MAX_KB_UPLOAD_BYTES", 2048)

    with TestClient(app) as client:
        reg = _register(client, "cap_admin")
        hdr = {"Authorization": f"Bearer {reg.json()['token']}"}
        pid = client.get("/api/personas", headers=hdr).json()["personas"][0]["id"]
        kb_id = client.post("/api/kbs", headers=hdr, json={"name": "CapKB"}).json()["kb"]["id"]
        big_bytes = b"X" * 4096

        assert client.post("/api/speaker/enroll", headers=hdr, files={"file": ("a.wav", big_bytes, "audio/wav")}).status_code == 413
        assert client.post(
            f"/api/personas/{pid}/voice-clone", headers=hdr, files={"file": ("a.wav", big_bytes, "audio/wav")}
        ).status_code == 413
        assert client.post(
            f"/api/kbs/{kb_id}/upload", headers=hdr, files={"file": ("big.txt", big_bytes, "text/plain")}
        ).status_code == 413


@pytest.mark.asyncio
async def test_loop_fallback2_strips_internal_keys_and_handles_none_tc_index(tmp_path, monkeypatch):
    from app.agent.loop import AgentCallbacks, run_agent_turn
    from app.db import database as db_mod
    from app.db.models import Base, Conversation, User
    from app.tools.registry import RegisteredTool

    _, _, session_local = _setup_isolated_app(tmp_path, monkeypatch)
    async with db_mod.engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

    async with session_local() as db:
        u = User(username="fb2_u", password_hash="x", role="user")
        db.add(u)
        await db.flush()
        conv = Conversation(user_id=u.id, title="fb2")
        db.add(conv)
        await db.commit()

        async def _echo(ctx, text: str = ""):
            return json.dumps({"echo": text})

        fake_catalog = {
            "echo_tool": RegisteredTool(
                name="echo_tool", description="echo", parameters={"type": "object", "properties": {}}, handler=_echo, source="builtin"
            )
        }

        oai_sent_messages: list[list[dict]] = []
        oai_call_count = 0

        class _FakeStream:
            def __init__(self, chunks):
                self._chunks = chunks

            def __aiter__(self):
                self._it = iter(self._chunks)
                return self

            async def __anext__(self):
                try:
                    return next(self._it)
                except StopIteration:
                    raise StopAsyncIteration

            async def close(self):
                pass

        async def _fake_oai_create(**kwargs):
            nonlocal oai_call_count
            oai_call_count += 1
            oai_sent_messages.append(kwargs["messages"])
            if oai_call_count == 1:
                # Tool call delta with tc.index = None!
                tc_delta = SimpleNamespace(
                    index=None,
                    id="call_null_idx",
                    function=SimpleNamespace(name="echo_tool", arguments='{"text":"ok"}'),
                )
                return _FakeStream(
                    [SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=None, tool_calls=[tc_delta]))])]
                )
            return _FakeStream(
                [SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="本地兜底回复", tool_calls=None))])]
            )

        gemini_calls = 0

        async def _fake_gemini_stream(*args, **kwargs):
            nonlocal gemini_calls
            gemini_calls += 1
            if gemini_calls == 1:
                # Step 1 succeeds with a Gemini function_call (adds _gemini_parts to messages!)
                yield {
                    "type": "function_call",
                    "id": "g_call_1",
                    "name": "echo_tool",
                    "arguments": '{"text":"hi"}',
                    "raw_part": {"functionCall": {"name": "echo_tool", "args": {"text": "hi"}}, "thoughtSignature": "sig"},
                }
                return
            # Step 2 fails on Gemini -> triggers Fallback 2 (local OpenAI-compat) with _gemini_parts already in messages!
            raise RuntimeError("Cloud outage")

        cbs = AgentCallbacks(
            on_text_delta=AsyncMock(),
            on_tool_start=AsyncMock(),
            on_tool_done=AsyncMock(),
            request_confirmation=AsyncMock(return_value=True),
        )

        with (
            patch(
                "app.agent.loop.resolve_user_llm_config",
                new=AsyncMock(
                    return_value={
                        "llm_mode": "auto",
                        "base_url": "https://aiplatform.googleapis.com/v1/projects/p/locations/global/publishers/google",
                        "api_key": "dummy",
                        "fast_model": "same-model",
                        "strong_model": "same-model",
                        "local_llm_base_url": "http://127.0.0.1:8104/v1",
                        "local_llm_model": "qwen3.5-2b-offline",
                    }
                ),
            ),
            patch("app.agent.loop.get_available_tools_for_user", new=AsyncMock(return_value=fake_catalog)),
            patch("app.agent.loop.recall_memories_for_turn", new=AsyncMock(return_value=[])),
            patch("app.agent.loop.stream_gemini_native", side_effect=_fake_gemini_stream),
            patch("openai.resources.chat.completions.AsyncCompletions.create", new=AsyncMock(side_effect=_fake_oai_create)),
        ):
            res = await run_agent_turn(
                db=db,
                user=u,
                persona=None,
                conversation=conv,
                user_text="帮我查一下",
                route="AGENT_TOOL",
                callbacks=cbs,
                cancel_event=asyncio.Event(),
            )

        assert res.text == "本地兜底回复"
        assert oai_call_count == 2
        # Verify internal _gemini_parts key was stripped from ALL messages sent to OpenAI-compat client
        for sent in oai_sent_messages:
            for m in sent:
                assert not any(k.startswith("_") for k in m.keys()), f"Internal key leaked: {m.keys()}"


@pytest.mark.asyncio
async def test_fetch_webpage_and_kb_parser_block_ssrf():
    from app.kb.parser import extract_text_from_url
    from app.security_ssrf import SSRFBlockedError
    from app.tools.registry import ToolContext, _builtin_fetch_webpage

    ctx = ToolContext(db=None, user=SimpleNamespace(role="user"), persona=None, llm_cfg={})  # type: ignore[arg-type]
    out = json.loads(await _builtin_fetch_webpage(ctx, "http://169.254.169.254/latest/meta-data/"))
    assert "error" in out

    with pytest.raises(SSRFBlockedError):
        await extract_text_from_url("http://127.0.0.1:8103/v1/speaker/admin")

"""Integration & unit tests for the unified AIRE fusion (TurnGate + Speaker + FastHome + Embodied + /ws/edge)."""

from __future__ import annotations

import asyncio
import importlib.util
import io
import json
import sys
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))


def _load_turn_service():
    spec = importlib.util.spec_from_file_location(
        "aire_turn_service_test",
        REPO_ROOT / "services" / "turn_service" / "server.py",
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_wav_bytes(samples: np.ndarray, sample_rate: int = 16000) -> bytes:
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


# ---------------------------------------------------------------------------
# 1. TurnGate helpers, routing, echo guard & speaker verification
# ---------------------------------------------------------------------------

def test_turngate_echo_filler_hesitation_and_embodied_routing():
    ts = _load_turn_service()

    # Echo guard blocks AI's own speech bleed, but never blocks explicit interrupts
    is_echo, score = ts._is_speaker_echo("明天晴天二十二度", "明天晴天二十二度，适合出门散步。")
    assert is_echo is True and score >= 0.9

    is_echo2, _ = ts._is_speaker_echo("停一下别说了", "明天晴天二十二度，停一下别说了")
    assert is_echo2 is False

    # Backchannel & hesitation checks
    assert ts._is_pure_backchannel("嗯嗯，好的。") is True
    assert ts._is_pure_backchannel("帮我查一下重庆天气") is False
    assert ts._has_trailing_hesitation("我想让你帮我那个就是") is True
    assert ts._has_trailing_hesitation("打开客厅灯") is False

    # Live tool + Smart Home + Robot routing keywords
    for phrase in (
        "重庆今天多少度",
        "打开客厅的灯",
        "关闭主卧空调",
        "让机器人往前前进一米",
        "紧急急停机器人",
        "通过mqtt发条消息",
    ):
        assert ts._needs_live_tool(phrase) is True, f"Expected live tool route for: {phrase}"

    assert ts._needs_live_tool("讲个笑话听听") is False


def test_turngate_audio_decoding_and_cosine():
    ts = _load_turn_service()
    t = np.linspace(0, 0.5, 8000, endpoint=False, dtype=np.float32)
    sine = 0.25 * np.sin(2 * np.pi * 440.0 * t)
    wav_raw = _make_wav_bytes(sine, sample_rate=16000)
    decoded = ts._decode_audio_to_16k(wav_raw, sample_rate=16000)
    assert decoded.dtype == np.float32
    assert len(decoded) == 8000
    assert abs(ts._cosine_similarity([1.0, 0.0], [1.0, 0.0]) - 1.0) < 1e-6
    assert abs(ts._cosine_similarity([1.0, 0.0], [0.0, 1.0]) - 0.0) < 1e-6


@pytest.mark.asyncio
async def test_turngate_speaker_verify_modes(tmp_path, monkeypatch):
    ts = _load_turn_service()
    monkeypatch.setattr(ts, "SPEAKER_PROFILES_DIR", tmp_path)
    ts._speaker_profiles_cache.clear()
    ts._dynamic_session_profiles.clear()

    # Fake ERes2Net extractor: distinguish voice A vs voice B by audio amplitude
    def _fake_extract(audio_16k: np.ndarray):
        rms = float(np.sqrt(np.mean(audio_16k ** 2))) if audio_16k.size else 0.0
        return [1.0, 0.0] if rms > 0.2 else [0.0, 1.0]

    monkeypatch.setattr(ts, "_speaker_extractor", object())
    monkeypatch.setattr(ts, "_extract_speaker_embedding_sync", _fake_extract)

    t = np.linspace(0, 0.5, 8000, endpoint=False, dtype=np.float32)
    voice_owner = _make_wav_bytes(0.5 * np.sin(2 * np.pi * 220 * t))
    voice_other = _make_wav_bytes(0.05 * np.sin(2 * np.pi * 220 * t))

    class _FakeReq:
        def __init__(self, body: bytes):
            self._body = body

        async def body(self) -> bytes:
            return self._body

    # 1) Enroll owner voiceprint
    enr = await ts.speaker_enroll(_FakeReq(voice_owner), user_id="u_test", sample_rate=16000)
    assert enr["ok"] is True
    assert enr["dim"] == 2

    # 2) Verify enrolled mode: owner passes, stranger rejected
    ok_res = await ts.speaker_verify(
        _FakeReq(voice_owner), user_id="u_test", mode="enrolled", threshold=0.48
    )
    assert ok_res["accepted"] is True and ok_res["similarity"] > 0.99

    rej_res = await ts.speaker_verify(
        _FakeReq(voice_other), user_id="u_test", mode="enrolled", threshold=0.48
    )
    assert rej_res["accepted"] is False and rej_res["similarity"] < 0.1

    # 3) Dynamic primary-speaker lock: first speaker locks session, second rejected
    d1 = await ts.speaker_verify(
        _FakeReq(voice_owner), user_id="u_test", session_id="sess_1", mode="dynamic", threshold=0.48
    )
    assert d1["accepted"] is True and d1["reason"] == "locked_primary_speaker"

    d2 = await ts.speaker_verify(
        _FakeReq(voice_other), user_id="u_test", session_id="sess_1", mode="dynamic", threshold=0.48
    )
    assert d2["accepted"] is False and d2["reason"] == "speaker_mismatch"


# ---------------------------------------------------------------------------
# 2. Embodied tools registration & safety confirmation rules
# ---------------------------------------------------------------------------

def test_embodied_tools_registered_with_safety_policies():
    from app.tools.registry import _BUILTIN_TOOLS, init_builtin_tools

    init_builtin_tools()
    expected = {
        "get_weather",
        "web_search",
        "ha_search_entities",
        "ha_get_state",
        "ha_call_service",
        "mqtt_publish",
        "robot_status",
        "robot_list_maps",
        "robot_set_mode",
        "robot_move",
        "robot_rotate",
        "robot_stop",
        "robot_vlm_task",
    }
    missing = expected - set(_BUILTIN_TOOLS.keys())
    assert not missing, f"Missing built-in/embodied tools: {missing}"

    assert _BUILTIN_TOOLS["robot_set_mode"].require_confirm is True
    assert _BUILTIN_TOOLS["robot_vlm_task"].require_confirm is True
    assert _BUILTIN_TOOLS["robot_stop"].require_confirm is False
    assert _BUILTIN_TOOLS["ha_call_service"].source == "embodied"


@pytest.mark.asyncio
async def test_robot_vlm_task_uses_correct_constructor_and_dict_result():
    from app.tools.registry import _BUILTIN_TOOLS, init_builtin_tools

    init_builtin_tools()
    vlm_tool = _BUILTIN_TOOLS["robot_vlm_task"]
    ctx = SimpleNamespace(db=None, user=None)

    fake_run = AsyncMock(return_value={"success": True, "steps": 3, "summary": "在茶几旁找到蓝色水杯"})

    with (
        patch(
            "app.embodied.tools.resolve_embodied_config",
            new=AsyncMock(return_value={"robot_rosbridge_url": "ws://127.0.0.1:9090", "robot_vla_model": "gemini-2.5-flash"}),
        ),
        patch(
            "app.embodied.tools.resolve_user_llm_config",
            new=AsyncMock(return_value={"api_key": "test-dummy-key"}),
        ),
        patch("air_engine.cloud.robot.vlm_agent.RobotVlmAgent.run", new=fake_run),
    ):
        raw = await vlm_tool.handler(ctx, task="去客厅找蓝色水杯", max_steps=8)
        parsed = json.loads(raw)
        assert parsed["ok"] is True
        assert parsed["steps"] == 3
        assert "蓝色水杯" in parsed["summary"]
        fake_run.assert_awaited_once_with(task="去客厅找蓝色水杯")


# ---------------------------------------------------------------------------
# 3. 0ms Fast Home Control fast-path
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_fast_home_control_executes_without_llm():
    from app.embodied.fast_home import try_fast_home_control

    mock_ha_call = AsyncMock(return_value={"ok": True, "entity_id": "light.living_room"})

    with (
        patch(
            "app.embodied.fast_home.resolve_embodied_config",
            new=AsyncMock(
                return_value={
                    "home_assistant_url": "http://homeassistant.local:8123",
                    "home_assistant_token": "dummy-token",
                    "ha_area_entity_map": json.dumps({"客厅:light": "light.living_room"}),
                }
            ),
        ),
        patch(
            "air_engine.cloud.home_assistant.tools.HomeAssistantToolRouter.handle_tool_call",
            new=mock_ha_call,
        ),
    ):
        # Fast-path triggers for deterministic home control
        res = await try_fast_home_control(db=None, text="打开客厅灯")
        assert res is not None
        assert res["handled"] is True
        assert "打开" in res["reply"] and "客厅" in res["reply"]
        assert res["tool_event"]["name"] == "ha_call_service"
        mock_ha_call.assert_awaited_once()

        # Non-home question bypasses fast-path cleanly
        res2 = await try_fast_home_control(db=None, text="今天重庆天气怎么样")
        assert res2 is None


# ---------------------------------------------------------------------------
# 4. Unified /ws/edge hardware protocol round-trip
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_edge_gateway_protocol_text_fast_home_roundtrip():
    from air_engine.common.protocol import ClientEvent, ClientEventType, ServerEventType
    from app.voice.edge_gateway import EdgeDeviceGatewaySession

    sent_events: list[dict] = []

    class _DummyWS:
        async def send_text(self, text: str) -> None:
            sent_events.append(json.loads(text))

    fake_user = SimpleNamespace(id="u_edge_1", username="edge_tester")
    session = EdgeDeviceGatewaySession(_DummyWS(), fake_user)
    session.conversation_id = "conv_edge_1"
    session.persona_id = "persona_edge_1"

    class _FakeScalarResult:
        def __init__(self, obj):
            self._obj = obj

        def scalar_one(self):
            return self._obj

        def scalar_one_or_none(self):
            return self._obj

    class _FakeDB:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def execute(self, stmt):
            text_sql = str(stmt)
            if "conversations" in text_sql:
                return _FakeScalarResult(SimpleNamespace(id="conv_edge_1"))
            if "personas" in text_sql:
                return _FakeScalarResult(None)
            return _FakeScalarResult(fake_user)

        def add(self, _obj):
            pass

        async def commit(self):
            pass

    fast_res = {
        "handled": True,
        "reply": "好的，已经帮你打开客厅灯了。",
        "latency_ms": 4.2,
        "tool_event": {
            "id": "fast_ha_1",
            "name": "ha_call_service",
            "status": "ok",
            "arguments": {"domain": "light", "service": "turn_on", "service_data": {"entity_id": "light.living_room"}},
            "result": '{"ok": true}',
            "latency_ms": 4.2,
        },
    }

    with (
        patch.object(session, "_ensure_context_loaded", new=AsyncMock()),
        patch("app.voice.edge_gateway.AsyncSessionLocal", return_value=_FakeDB()),
        patch("app.voice.edge_gateway.try_fast_home_control", new=AsyncMock(return_value=fast_res)),
    ):
        await session.handle_event(
            ClientEvent(type=ClientEventType.SESSION_UPDATE, payload={"context": {"home_id": "home_1", "return_audio": False}})
        )
        assert session.home_id == "home_1"

        await session.handle_event(
            ClientEvent(type=ClientEventType.INPUT_TEXT_COMMIT, payload={"text": "打开客厅灯"})
        )
        assert session.active_task is not None
        await session.active_task

    types = [e["type"] for e in sent_events]
    assert ServerEventType.RESPONSE_CREATED in types
    assert ServerEventType.TOOL_CALL in types
    assert ServerEventType.TOOL_RESULT in types
    assert ServerEventType.RESPONSE_TEXT_DELTA in types
    text_ev = next(e for e in sent_events if e["type"] == ServerEventType.RESPONSE_TEXT_DELTA)
    assert "打开客厅灯" in text_ev["text"]
    await session.http.aclose()


def test_fastapi_full_stack_rest_and_ws_edge(tmp_path, monkeypatch):
    """End-to-end FastAPI TestClient verification: auth, embodied tools, speaker mode, and live /ws/edge."""
    from fastapi.testclient import TestClient
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    from app.config import settings
    from app.db import database as db_mod
    from app.db.models import Base
    from app.main import app

    monkeypatch.setattr(settings, "data_root", tmp_path)
    settings.ensure_dirs()
    test_engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'test_aire.db'}", future=True)
    test_session_local = async_sessionmaker(test_engine, expire_on_commit=False)
    monkeypatch.setattr(db_mod, "engine", test_engine)
    monkeypatch.setattr(db_mod, "AsyncSessionLocal", test_session_local)
    monkeypatch.setattr("app.main.AsyncSessionLocal", test_session_local)
    monkeypatch.setattr("app.voice.edge_gateway.AsyncSessionLocal", test_session_local)

    async def _init():
        async with test_engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)

    monkeypatch.setattr("app.main.init_db", _init)

    fast_res = {
        "handled": True,
        "reply": "好的，已经帮你打开客厅灯了。",
        "latency_ms": 2.1,
        "tool_event": {
            "id": "fast_ha_e2e",
            "name": "ha_call_service",
            "status": "ok",
            "arguments": {"domain": "light", "service": "turn_on", "service_data": {"entity_id": "light.living_room"}},
            "result": '{"ok": true}',
            "latency_ms": 2.1,
        },
    }

    with (
        patch("app.voice.edge_gateway.try_fast_home_control", new=AsyncMock(return_value=fast_res)),
        TestClient(app) as client,
    ):
        # 1. Health check
        h = client.get("/api/health")
        assert h.status_code == 200 and h.json() == {"status": "ok", "app": "AIRE"}

        # 2. Register first admin user
        reg = client.post(
            "/api/auth/register",
            json={"username": "aire_admin", "password": "password123", "display_name": "AIRE Admin"},
        )
        assert reg.status_code == 200, reg.text
        token = reg.json()["token"]
        headers = {"Authorization": f"Bearer {token}"}

        # 3. Verify all embodied tools appear in /api/tools
        tools_resp = client.get("/api/tools", headers=headers)
        assert tools_resp.status_code == 200, tools_resp.text
        tool_names = {t["name"] for t in tools_resp.json()["tools"]}
        for expected_tool in ("ha_call_service", "mqtt_publish", "robot_move", "robot_stop", "robot_vlm_task", "get_weather"):
            assert expected_tool in tool_names, f"{expected_tool} missing from /api/tools"

        # 4. Update embodied config & speaker mode via REST API
        upd = client.put(
            "/api/admin/settings",
            headers=headers,
            json={"embodied_config": {"home_assistant_url": "http://ha.local:8123", "robot_rosbridge_url": "ws://robot.local:9090"}},
        )
        assert upd.status_code == 200 and upd.json()["ok"] is True

        sp_upd = client.put(
            "/api/speaker/mode",
            headers=headers,
            json={"speaker_verify_mode": "dynamic", "speaker_threshold": 0.52},
        )
        assert sp_upd.status_code == 200 and sp_upd.json()["mode"] == "dynamic"

        # 5. Connect over real WebSocket /ws/edge and execute a full protocol turn
        with client.websocket_connect(f"/ws/edge?token={token}") as ws:
            ws.send_json({"type": "session.update", "context": {"home_id": "test_home", "return_audio": False}})
            ws.send_json({"type": "input_text_buffer.commit", "text": "打开客厅灯"})
            received = []
            for _ in range(4):
                received.append(ws.receive_json())
            ev_types = [e["type"] for e in received]
            assert "response.created" in ev_types
            assert "response.tool_call" in ev_types
            assert "response.tool_result" in ev_types
            assert "response.text.delta" in ev_types
            delta = next(e for e in received if e["type"] == "response.text.delta")
            assert "打开客厅灯" in delta["text"]

"""Comprehensive tests for Full-Duplex Voice, /ws/edge Gateway & Microservices remediations."""

from __future__ import annotations

import asyncio
import base64
import importlib.util
import io
import json
import os
import subprocess
import sys
import time
import types
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import numpy as np
import pytest
from fastapi import HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))


def _load_module(name: str, path: Path, fake_deps: dict[str, types.ModuleType] | None = None):
    saved: dict[str, object] = {}
    if fake_deps:
        for mod_name, mod_obj in fake_deps.items():
            saved[mod_name] = sys.modules.get(mod_name)
            sys.modules[mod_name] = mod_obj
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        assert spec and spec.loader
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        if fake_deps:
            for mod_name, prev in saved.items():
                if prev is None:
                    sys.modules.pop(mod_name, None)
                else:
                    sys.modules[mod_name] = prev  # type: ignore[assignment]


async def _make_test_db(tmp_path: Path):
    from app.db.models import Base

    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'neon_voice.db'}", future=True)
    session_local = async_sessionmaker(engine, expire_on_commit=False)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    return engine, session_local


class _DummyWS:
    def __init__(self) -> None:
        self.sent_json: list[dict] = []
        self.sent_bytes: list[bytes] = []
        self.closed_code: int | None = None
        self.closed_reason: str | None = None
        self.accepted: bool = False

    async def accept(self) -> None:
        self.accepted = True

    async def send_text(self, text: str) -> None:
        self.sent_json.append(json.loads(text))

    async def send_bytes(self, data: bytes) -> None:
        self.sent_bytes.append(data)

    async def close(self, code: int = 1000, reason: str = "") -> None:
        self.closed_code = code
        self.closed_reason = reason


# ---------------------------------------------------------------------------
# 1. StreamingClauseSplitter & SessionVAD
# ---------------------------------------------------------------------------

def test_sentence_splitter_guards_times_numbers_urls_and_code_fences():
    from app.voice.sentence_splitter import StreamingClauseSplitter

    # Digit-adjacent ':' and ',' must never split mid-token (even when streamed char-by-char)
    sp = StreamingClauseSplitter()
    text = "今天会议在下午 14:30 开始，总预算 12,500 元，请准时参加。"
    out: list[str] = []
    for ch in text:
        out.extend(sp.push(ch))
    out.extend(sp.flush())
    joined = "".join(out)
    assert any("14:30" in c for c in out), f"14:30 was split across clauses: {out}"
    assert any("12,500" in c for c in out), f"12,500 was split across clauses: {out}"
    assert "14:30" in joined and "12,500" in joined

    # URLs must never split after "https:" so URL stripping works cleanly
    sp_url = StreamingClauseSplitter()
    url_text = "详细说明请看 https://aire.example.com:8443/docs?a=1,2 里面的文档。"
    url_out: list[str] = []
    for ch in url_text:
        url_out.extend(sp_url.push(ch))
    url_out.extend(sp_url.flush())
    full_url_out = " ".join(url_out)
    assert "https" not in full_url_out.lower()
    assert "aire.example.com" not in full_url_out.lower()
    assert "详细说明请看" in full_url_out

    # Unclosed ``` fenced code blocks must not split on \n or read raw code aloud
    sp_code = StreamingClauseSplitter()
    code_chunks = [
        "这是示例代码：\n",
        "```python\n",
        "def secret_func():\n",
        "    return 42\n",
        "```\n",
        "已经为你执行完成了。",
    ]
    code_out: list[str] = []
    for chunk in code_chunks:
        code_out.extend(sp_code.push(chunk))
    code_out.extend(sp_code.flush())
    full_code_out = " ".join(code_out)
    assert "这是示例代码" in full_code_out
    assert "已经为你执行完成了" in full_code_out
    assert "def secret_func" not in full_code_out
    assert "return 42" not in full_code_out


def test_session_vad_no_unused_singleton_and_carries_odd_byte(monkeypatch):
    from app.voice import vad as vad_mod

    assert not hasattr(vad_mod, "_get_silero_model")

    class _FakeSilero:
        def __init__(self) -> None:
            self.reset_count = 0

        def reset_states(self) -> None:
            self.reset_count += 1

        def __call__(self, tensor, sr):
            return SimpleNamespace(item=lambda: 0.9)

    fake_model = _FakeSilero()
    monkeypatch.setattr(vad_mod, "load_silero_vad", lambda onnx=True: fake_model)

    v = vad_mod.SessionVAD(threshold=0.45)
    # 512 int16 samples = 1024 bytes; send 513 bytes (odd!) then 511 bytes -> must yield 1 exact frame!
    samples = np.full(512, 16384, dtype=np.int16)
    raw = samples.tobytes()
    out1 = v.process_pcm16(raw[:513])
    assert out1 == []
    out2 = v.process_pcm16(raw[513:])
    assert len(out2) == 1
    prob, frame = out2[0]
    assert prob == 0.9
    assert np.allclose(frame, 0.5, atol=1e-3)

    v.reset()
    assert fake_model.reset_count == 1
    assert v._byte_carry == b""


# ---------------------------------------------------------------------------
# 2. AireVoiceSession (backend/app/voice/session.py)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_session_critical3_post_confirmation_speech_not_muted(tmp_path, monkeypatch):
    from app.agent.loop import AgentResult
    from app.db.models import Conversation, Persona, User
    from app.voice import session as sess_mod

    engine, SessionLocal = await _make_test_db(tmp_path)
    monkeypatch.setattr(sess_mod, "AsyncSessionLocal", SessionLocal)

    async with SessionLocal() as db:
        u = User(username="owner", password_hash="x", role="admin", is_active=True)
        db.add(u)
        await db.flush()
        p = Persona(user_id=u.id, name="Aire", is_default=True)
        db.add(p)
        await db.flush()
        c = Conversation(user_id=u.id, persona_id=p.id, title="测试确认")
        db.add(c)
        await db.commit()
        uid, pid, cid = u.id, p.id, c.id

    ws = _DummyWS()
    sess = sess_mod.AireVoiceSession(ws, SimpleNamespace(id=uid, role="admin", is_active=True))
    sess.conversation_id = cid
    sess.persona_id = pid
    sess.voice_enabled = True
    sess._config_loaded = True
    sess.turn_id = 1

    spoken_clauses: list[tuple[str, int, int]] = []

    async def _fake_tts(text: str, turn_id: int, cancel_event: asyncio.Event, cache_key=None) -> float:
        # Mirror real guard: muted if turn_id != sess.turn_id!
        if cancel_event.is_set() or turn_id != sess.turn_id:
            return 0.0
        spoken_clauses.append((text, turn_id, sess.turn_id))
        return 50.0

    async def _fake_agent_turn(*, callbacks, cancel_event, **kwargs):
        # 1. Request confirmation (this calls _speak_short_notice which bumps self.turn_id!)
        confirm_task = asyncio.create_task(callbacks.request_confirmation("c1", "robot_move", {"distance_m": 1.0}))
        # Wait briefly for pending_confirms to register, then approve via UI
        for _ in range(20):
            if "c1" in sess.pending_confirms:
                break
            await asyncio.sleep(0.01)
        await sess.handle_json_message({"type": "tool.confirm_response", "confirm_id": "c1", "approved": True})
        approved = await confirm_task
        assert approved is True
        # 2. Emit post-confirmation reply text -> must be spoken cleanly, NOT muted!
        await callbacks.on_text_delta("机器人已经安全前进一米了。")
        return AgentResult(text="机器人已经安全前进一米了。", model="test", route="FAST_CHAT")

    monkeypatch.setattr(sess, "_tts_speak_clause", _fake_tts)
    monkeypatch.setattr(sess_mod, "run_agent_turn", _fake_agent_turn)
    monkeypatch.setattr(sess_mod, "extract_memories_background", AsyncMock())

    cancel_ev = asyncio.Event()
    sess.active_cancel_event = cancel_ev
    await sess._run_turn_pipeline(
        user_text="让机器人前进一米",
        route="FAST_CHAT",
        speak_reply=True,
        attachments=None,
        cancel_ev=cancel_ev,
        turn_id_override=1,
    )

    # First spoken item is confirmation notice, second MUST be the post-confirmation answer!
    assert any("机器人已经安全前进一米了" in cl for cl, _, _ in spoken_clauses), (
        f"Post-confirmation reply was muted! Spoken clauses: {spoken_clauses}"
    )
    assert sess.active_cancel_event is cancel_ev
    assert sess.state == "IDLE"

    await sess.http.aclose()
    await engine.dispose()


@pytest.mark.asyncio
async def test_session_no_spurious_conversations_and_preserves_historical_persona(tmp_path, monkeypatch):
    from app.db.models import Conversation, Persona, User
    from app.voice import session as sess_mod

    engine, SessionLocal = await _make_test_db(tmp_path)
    monkeypatch.setattr(sess_mod, "AsyncSessionLocal", SessionLocal)

    async with SessionLocal() as db:
        u = User(username="u1", password_hash="x", role="user", is_active=True)
        db.add(u)
        await db.flush()
        p_a = Persona(user_id=u.id, name="PersonaA", is_default=True)
        p_b = Persona(user_id=u.id, name="PersonaB", is_default=False)
        db.add_all([p_a, p_b])
        await db.flush()
        conv_hist = Conversation(user_id=u.id, persona_id=p_b.id, title="历史对话B")
        db.add(conv_hist)
        await db.commit()
        uid, pa_id, pb_id, hist_id = u.id, p_a.id, p_b.id, conv_hist.id

    # 1. Connecting and immediately disconnecting without init/messages creates ZERO empty conversations!
    class _ImmediateDisconnectWS(_DummyWS):
        async def receive(self):
            return {"type": "websocket.disconnect"}

    ws1 = _ImmediateDisconnectWS()
    s1 = sess_mod.AireVoiceSession(ws1, SimpleNamespace(id=uid, role="user", is_active=True))
    await s1.run()

    async with SessionLocal() as db:
        all_convs = (await db.execute(select(Conversation))).scalars().all()
        assert len(all_convs) == 1 and all_convs[0].id == hist_id

    # 2. session.init without conversation_id does not create spurious empty row,
    #    and session.switch_conversation without persona_id adopts conv.persona_id (PersonaB) without overwriting SQLite!
    ws2 = _DummyWS()
    s2 = sess_mod.AireVoiceSession(ws2, SimpleNamespace(id=uid, role="user", is_active=True, llm_config_json="{}"))
    await s2.handle_json_message({"type": "session.init", "persona_id": pa_id, "voice_enabled": True})
    assert s2.persona_id == pa_id
    assert s2.conversation_id is None

    await s2.handle_json_message({"type": "session.switch_conversation", "conversation_id": hist_id})
    assert s2.conversation_id == hist_id
    assert s2.persona_id == pb_id, "Expected session to adopt historical conv.persona_id"

    async with SessionLocal() as db:
        reloaded = (await db.execute(select(Conversation).where(Conversation.id == hist_id))).scalar_one()
        assert reloaded.persona_id == pb_id, "conv.persona_id in SQLite must NOT be overwritten!"
        assert len((await db.execute(select(Conversation))).scalars().all()) == 1

    # 3. session.switch_persona interrupts active playback and updates conv.persona_id
    interrupt_mock = AsyncMock()
    monkeypatch.setattr(s2, "interrupt_playback", interrupt_mock)
    await s2.handle_json_message({"type": "session.switch_persona", "persona_id": pa_id})
    interrupt_mock.assert_awaited_once_with(reason="switch_persona")
    assert s2.persona_id == pa_id

    await s2.http.aclose()
    await engine.dispose()


@pytest.mark.asyncio
async def test_session_user_active_and_fast_home_policy_guard(tmp_path, monkeypatch):
    from app.db.models import Conversation, Persona, ToolPolicy, User
    from app.tools.registry import init_builtin_tools
    from app.voice import session as sess_mod

    init_builtin_tools()
    engine, SessionLocal = await _make_test_db(tmp_path)
    monkeypatch.setattr(sess_mod, "AsyncSessionLocal", SessionLocal)

    async with SessionLocal() as db:
        u_inactive = User(username="disabled", password_hash="x", role="admin", is_active=False)
        u_member = User(username="member", password_hash="x", role="user", is_active=True)
        u_admin = User(username="boss", password_hash="x", role="admin", is_active=True)
        db.add_all([u_inactive, u_member, u_admin])
        await db.flush()
        p_admin = Persona(user_id=u_admin.id, name="AdminP", is_default=True)
        p_member = Persona(user_id=u_member.id, name="MemberP", is_default=True)
        db.add_all([p_admin, p_member])
        await db.flush()
        c_admin = Conversation(user_id=u_admin.id, persona_id=p_admin.id, title="AdminConv")
        c_member = Conversation(user_id=u_member.id, persona_id=p_member.id, title="MemberConv")
        db.add_all([c_admin, c_member])
        # Admin marks ha_call_service as require_confirm=True -> must bypass fast-home!
        db.add(ToolPolicy(user_id=u_admin.id, tool_name="ha_call_service", enabled=True, require_confirm=True))
        await db.commit()
        ids = (u_inactive.id, u_member.id, p_member.id, c_member.id, u_admin.id, p_admin.id, c_admin.id)

    u_inact_id, u_mem_id, p_mem_id, c_mem_id, u_adm_id, p_adm_id, c_adm_id = ids
    fast_mock = AsyncMock(return_value={"handled": True, "reply": "已开灯", "latency_ms": 1.0, "tool_event": {"id": "1", "name": "ha_call_service", "status": "ok", "arguments": {}, "result": "{}"}})
    monkeypatch.setattr(sess_mod, "try_fast_home_control", fast_mock)

    # 1. Inactive user -> WS closed 4403 immediately
    ws1 = _DummyWS()
    s1 = sess_mod.AireVoiceSession(ws1, SimpleNamespace(id=u_inact_id, role="admin", is_active=True))
    await s1.dispatch_user_message("打开客厅灯", speak_reply=False)
    assert ws1.closed_code == 4403
    fast_mock.assert_not_awaited()
    await s1.http.aclose()

    # 2. Non-admin user -> fast_home skipped
    ws2 = _DummyWS()
    s2 = sess_mod.AireVoiceSession(ws2, SimpleNamespace(id=u_mem_id, role="user", is_active=True))
    s2.conversation_id = c_mem_id
    s2.persona_id = p_mem_id
    s2._config_loaded = True
    monkeypatch.setattr(s2, "_run_turn_pipeline", AsyncMock())
    await s2.dispatch_user_message("打开客厅灯", speak_reply=False)
    if s2.active_turn_task:
        await s2.active_turn_task
    fast_mock.assert_not_awaited()
    await s2.http.aclose()

    # 3. Admin with require_confirm=True on ha_call_service -> fast_home skipped
    ws3 = _DummyWS()
    s3 = sess_mod.AireVoiceSession(ws3, SimpleNamespace(id=u_adm_id, role="admin", is_active=True))
    s3.conversation_id = c_adm_id
    s3.persona_id = p_adm_id
    s3._config_loaded = True
    monkeypatch.setattr(s3, "_run_turn_pipeline", AsyncMock())
    await s3.dispatch_user_message("打开客厅灯", speak_reply=False)
    if s3.active_turn_task:
        await s3.active_turn_task
    fast_mock.assert_not_awaited()

    # 4. Admin updates policy to require_confirm=False -> fast_home executes!
    async with SessionLocal() as db:
        pol = (await db.execute(select(ToolPolicy).where(ToolPolicy.user_id == u_adm_id))).scalar_one()
        pol.require_confirm = False
        await db.commit()
    await s3.dispatch_user_message("打开客厅灯", speak_reply=False)
    fast_mock.assert_awaited_once()
    await s3.http.aclose()
    await engine.dispose()


@pytest.mark.asyncio
async def test_session_speaker_barge_in_short_confirm_and_dynamic_reset(monkeypatch):
    from app.voice import session as sess_mod

    ws = _DummyWS()
    sess = sess_mod.AireVoiceSession(ws, SimpleNamespace(id="u_spk", role="admin", is_active=True))
    sess.endpoints = {"jev_url": "http://127.0.0.1:8103", "asr_url": "http://127.0.0.1:8101"}
    sess.embodied_cfg = {"speaker_verify_mode": "enrolled", "speaker_threshold": 0.5}
    sess._embodied_cfg_loaded_at = time.monotonic()

    # 1. Barge-in must reject unauthorized speaker before interrupting playback or cancelling bg_tasks
    interrupt_mock = AsyncMock()
    asr_mock = AsyncMock(return_value=("停一下取消任务", "Chinese", 20.0))
    monkeypatch.setattr(sess, "interrupt_playback", interrupt_mock)
    monkeypatch.setattr(sess, "_asr_transcribe", asr_mock)
    monkeypatch.setattr(
        sess,
        "_verify_speaker",
        AsyncMock(return_value={"accepted": False, "similarity": 0.12, "mode": "enrolled", "latency_ms": 5.0}),
    )
    sess.eval_in_flight = True
    await sess._evaluate_barge_in([np.ones(8000, dtype=np.float32) * 0.2])
    interrupt_mock.assert_not_awaited()
    asr_mock.assert_not_awaited()
    assert any(e.get("type") == "jev.decision" and e["resolved"].get("reason") == "speaker_voiceprint_mismatch" for e in ws.sent_json)

    # 2. "too_short" clip must NEVER approve pending_confirms when speaker_verify_mode != "off"
    loop = asyncio.get_running_loop()
    fut = loop.create_future()
    sess.pending_confirms["conf_1"] = (fut, "robot_vlm_task")
    sess.capture_gen = 5
    sess.silence_ms = 400
    monkeypatch.setattr(sess, "_smart_turn_audio_check", AsyncMock(return_value=(0.9, 5.0)))
    monkeypatch.setattr(
        sess,
        "_verify_speaker",
        AsyncMock(return_value={"accepted": True, "similarity": 1.0, "mode": "enrolled", "reason": "too_short", "latency_ms": 0.0}),
    )
    monkeypatch.setattr(sess, "_asr_transcribe", AsyncMock(return_value=("确认", "Chinese", 10.0)))
    monkeypatch.setattr(
        sess,
        "_jev_evaluate",
        AsyncMock(return_value={"resolved": {"turn": "RESPOND", "confirm": "APPROVE"}, "latency_ms": 12.0}),
    )
    sess.eval_in_flight = True
    await sess._prelisten_and_evaluate([np.ones(4000, dtype=np.float32) * 0.2], silence_ms=400, capture_gen=5)
    assert not fut.done(), "Unverified too_short clip MUST NOT approve pending confirmation!"
    assert "conf_1" in sess.pending_confirms

    # 3. voice.barge_in passes cancel_bg=True when bg_tasks are active (robot manual stop!)
    sess.bg_tasks["robot_1"] = asyncio.create_task(asyncio.sleep(10))
    await sess.handle_json_message({"type": "voice.barge_in"})
    interrupt_mock.assert_awaited_once_with(reason="manual_barge_in", cancel_bg=True)
    sess.bg_tasks["robot_1"].cancel()
    sess.bg_tasks.clear()

    # 4. Dynamic reset posted on disconnect when dynamic mode was used
    post_calls: list[str] = []

    async def _fake_post(url, **kwargs):
        post_calls.append(url)
        return SimpleNamespace(status_code=200, json=lambda: {"ok": True})

    class _DisconnectWS(_DummyWS):
        async def receive(self):
            return {"type": "websocket.disconnect"}

    s_dyn = sess_mod.AireVoiceSession(_DisconnectWS(), SimpleNamespace(id="u_dyn", role="admin", is_active=True))
    s_dyn._used_dynamic_speaker = True
    s_dyn.endpoints = {"jev_url": "http://127.0.0.1:8103"}
    monkeypatch.setattr(s_dyn.http, "post", _fake_post)
    await s_dyn.run()
    assert any(u.endswith("/v1/speaker/reset_dynamic") for u in post_calls)

    await sess.http.aclose()


@pytest.mark.asyncio
async def test_session_speculative_cleanup_error_pending_end_turn_and_bg_playback_guard(tmp_path, monkeypatch):
    from app.db.models import Conversation, Persona, User
    from app.voice import session as sess_mod

    # Regex alignment check
    for kw in ("星期几", "周几", "几号", "空气质量", "关掉客厅灯", "打开主卧空调", "急停", "横移", "扫地", "去找水杯"):
        assert sess_mod._LIVE_TOOL_HINT_RE.search(kw), f"_LIVE_TOOL_HINT_RE missing keyword: {kw}"

    engine, SessionLocal = await _make_test_db(tmp_path)
    monkeypatch.setattr(sess_mod, "AsyncSessionLocal", SessionLocal)
    async with SessionLocal() as db:
        u = User(username="u_spec", password_hash="x", role="admin", is_active=True)
        db.add(u)
        await db.flush()
        p = Persona(user_id=u.id, name="P", is_default=True)
        db.add(p)
        await db.flush()
        c = Conversation(user_id=u.id, persona_id=p.id, title="SpecTest")
        db.add(c)
        await db.commit()
        uid, pid, cid = u.id, p.id, c.id

    ws = _DummyWS()
    sess = sess_mod.AireVoiceSession(ws, SimpleNamespace(id=uid, role="admin", is_active=True))
    sess.conversation_id = cid
    sess.persona_id = pid
    sess._config_loaded = True

    # 1. promoted_spec cancelled cleanly when AGENT_TOOL discards it
    spec_task = asyncio.create_task(asyncio.sleep(30))
    spec = sess_mod.SpeculativeTurn(text="查天气", capture_gen=1, task=spec_task)
    monkeypatch.setattr(sess_mod, "try_fast_home_control", AsyncMock(return_value=None))
    with patch.object(sess, "_run_turn_pipeline", new=AsyncMock()):
        await sess.dispatch_user_message("查天气", route="AGENT_TOOL", speak_reply=False, promoted_spec=spec)
        assert spec.cancel_ev.is_set() and spec.promoted_ev.is_set()
        await asyncio.sleep(0)
        assert spec_task.cancelled()
        for t in list(sess.bg_tasks.values()):
            await t

    # 2. promoted_spec.error is surfaced as WS error event
    err_spec = sess_mod.SpeculativeTurn(text="你好", capture_gen=2)
    err_spec.error = "Upstream 503 failure"
    err_spec.done_ev.set()
    await sess._run_turn_pipeline(
        user_text="你好",
        route="FAST_CHAT",
        speak_reply=False,
        attachments=None,
        cancel_ev=err_spec.cancel_ev,
        promoted_spec=err_spec,
    )
    assert any(e.get("type") == "error" and "Upstream 503 failure" in e.get("message", "") for e in ws.sent_json)

    # 3. voice.end_turn arriving during eval_in_flight queues pending_end_turn and fires on slot release
    end_turn_called = asyncio.Event()
    sess.speech_chunks = [np.ones(512, dtype=np.float32) * 0.2]
    sess.eval_in_flight = True
    await sess.handle_json_message({"type": "voice.end_turn"})
    assert sess.pending_end_turn is True

    async def _fake_prelisten(snap, silence_ms, capture_gen):
        if silence_ms == 2500:
            end_turn_called.set()
        sess.eval_in_flight = False

    monkeypatch.setattr(sess, "_prelisten_and_evaluate", _fake_prelisten)
    sess._finish_eval_slot()
    await asyncio.wait_for(end_turn_called.wait(), timeout=1.0)

    # 4. _reset_capture calls self.vad.reset()
    vad_reset_mock = MagicMock()
    monkeypatch.setattr(sess.vad, "reset", vad_reset_mock)
    sess._reset_capture()
    vad_reset_mock.assert_called_once()

    # 5. audio.playback_state(playing=False) must NOT drop SPEAKING -> IDLE while bg TTS worker is speaking!
    sess.state = "SPEAKING"
    sess.browser_playing = True
    sess.active_turn_task = None
    sess._speaking_bg_task_ids.add("task_bg_1")
    await sess.handle_json_message({"type": "audio.playback_state", "playing": False, "turn_id": sess.turn_id})
    assert sess.state == "SPEAKING" and sess.browser_playing is True
    sess._speaking_bg_task_ids.discard("task_bg_1")
    await sess.handle_json_message({"type": "audio.playback_state", "playing": False, "turn_id": sess.turn_id})
    assert sess.state == "IDLE" and sess.browser_playing is False

    await sess.http.aclose()
    await engine.dispose()


# ---------------------------------------------------------------------------
# 3. EdgeDeviceGatewaySession (backend/app/voice/edge_gateway.py)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_edge_gateway_clause_chunking_tool_results_response_done_and_odd_pcm(tmp_path, monkeypatch):
    from air_engine.common.protocol import ClientEvent, ClientEventType, ServerEventType
    from app.agent.loop import AgentResult
    from app.db.models import Conversation, Persona, User
    from app.voice import edge_gateway as eg_mod

    engine, SessionLocal = await _make_test_db(tmp_path)
    monkeypatch.setattr(eg_mod, "AsyncSessionLocal", SessionLocal)

    async with SessionLocal() as db:
        u = User(username="edge_u", password_hash="x", role="admin", is_active=True)
        db.add(u)
        await db.flush()
        p = Persona(user_id=u.id, name="EdgeP", is_default=True)
        db.add(p)
        await db.commit()
        uid = u.id

    ws = _DummyWS()
    sess = eg_mod.EdgeDeviceGatewaySession(ws, SimpleNamespace(id=uid, role="admin", is_active=True))

    # 1. Idle session.update does NOT create a premature empty Conversation row!
    await sess.handle_event(
        ClientEvent(
            type=ClientEventType.SESSION_UPDATE,
            payload={"context": {"home_id": "living_room_1", "return_audio": False, "sample_rate": 16000}},
        )
    )
    async with SessionLocal() as db:
        assert (await db.execute(select(Conversation))).scalars().all() == []

    # 2. Multi-token streaming with Markdown + tool_done emits clause-chunked text.delta, tool_results, and final response.done!
    async def _fake_agent_turn(*, callbacks, **kwargs):
        await callbacks.on_tool_start({"id": "t1", "name": "get_weather", "arguments": {"city": "重庆"}})
        await callbacks.on_tool_done({"id": "t1", "name": "get_weather", "status": "ok", "result": '{"temp": 22}'})
        # Stream 1-char subwords with Markdown bold!
        for ch in "**重庆**今天晴天二十二度，非常适合出门散步！":
            await callbacks.on_text_delta(ch)
        return AgentResult(text="**重庆**今天晴天二十二度，非常适合出门散步！", model="test", route="AGENT_TOOL")

    monkeypatch.setattr(eg_mod, "run_agent_turn", _fake_agent_turn)
    monkeypatch.setattr(eg_mod, "try_fast_home_control", AsyncMock(return_value=None))
    monkeypatch.setattr(eg_mod, "extract_memories_background", AsyncMock())
    # Skip TurnGate HTTP call
    monkeypatch.setattr(sess.http, "post", AsyncMock(side_effect=RuntimeError("offline")))

    await sess.handle_event(ClientEvent(type=ClientEventType.INPUT_TEXT_COMMIT, payload={"text": "重庆天气"}))
    assert sess.active_task is not None
    await sess.active_task

    text_deltas = [e["text"] for e in ws.sent_json if e["type"] == ServerEventType.RESPONSE_TEXT_DELTA]
    assert 1 <= len(text_deltas) <= 4, f"Expected clause-chunked deltas, not 1-char tokens: {text_deltas}"
    assert all("**" not in d for d in text_deltas), f"Markdown leaked into response.text.delta: {text_deltas}"
    assert "重庆今天晴天二十二度" in "".join(text_deltas)

    tool_res_ev = next(e for e in ws.sent_json if e["type"] == ServerEventType.TOOL_RESULT)
    assert tool_res_ev["tool_name"] == "get_weather"
    assert isinstance(tool_res_ev["tool_results"], list) and len(tool_res_ev["tool_results"]) == 1
    assert tool_res_ev["tool_results"][0]["name"] == "get_weather"
    assert ws.sent_json[-1]["type"] == "response.done"

    # Conversation created on first turn reflects home_id in title!
    async with SessionLocal() as db:
        convs = (await db.execute(select(Conversation))).scalars().all()
        assert len(convs) == 1 and "living_room_1" in convs[0].title

    # 3. Odd-byte PCM carry in _stream_tts_clause guarantees even-length int16-aligned base64 chunks
    ws.sent_json.clear()
    sess.return_audio = True

    class _OddChunkStreamResp:
        status_code = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def aiter_bytes(self, chunk_size=4800):
            for c in (b"\x01\x02\x03", b"\x04\x05\x06", b"\x07\x08"):
                yield c

    monkeypatch.setattr(sess.http, "stream", lambda *a, **k: _OddChunkStreamResp())
    await sess._stream_tts_clause("测试音频对齐", "resp_odd", asyncio.Event())
    audio_chunks = [base64.b64decode(e["audio"]) for e in ws.sent_json if e["type"] == ServerEventType.RESPONSE_AUDIO_DELTA]
    assert len(audio_chunks) >= 2
    assert all(len(c) % 2 == 0 for c in audio_chunks), f"Odd PCM chunk emitted: {[len(c) for c in audio_chunks]}"
    assert b"".join(audio_chunks) == b"\x01\x02\x03\x04\x05\x06\x07\x08"

    await sess.http.aclose()
    await engine.dispose()


@pytest.mark.asyncio
async def test_edge_gateway_empty_asr_speaker_reject_buffer_cap_and_inactive_user(tmp_path, monkeypatch):
    from air_engine.common.protocol import ClientEvent, ClientEventType
    from app.db.models import User
    from app.voice import edge_gateway as eg_mod

    engine, SessionLocal = await _make_test_db(tmp_path)
    monkeypatch.setattr(eg_mod, "AsyncSessionLocal", SessionLocal)

    async with SessionLocal() as db:
        u_inactive = User(username="edge_disabled", password_hash="x", role="admin", is_active=False)
        u_nonadmin = User(username="edge_user", password_hash="x", role="user", is_active=True)
        db.add_all([u_inactive, u_nonadmin])
        await db.commit()
        inact_id, nonadm_id = u_inactive.id, u_nonadmin.id

    ws = _DummyWS()
    sess = eg_mod.EdgeDeviceGatewaySession(ws, SimpleNamespace(id=nonadm_id, role="user", is_active=True))

    # 1. Audio buffer cap <= 1_920_000 and interrupt clears audio_chunks
    big_chunk = base64.b64encode(b"\x00\x01" * 600_000).decode("ascii")  # 1.2 MB each
    await sess.handle_event(ClientEvent(type=ClientEventType.INPUT_AUDIO_APPEND, payload={"audio": big_chunk}))
    await sess.handle_event(ClientEvent(type=ClientEventType.INPUT_AUDIO_APPEND, payload={"audio": big_chunk}))
    assert sum(len(c) for c in sess.audio_chunks) == eg_mod.MAX_AUDIO_BUFFER_BYTES
    await sess.interrupt()
    assert sess.audio_chunks == [] and sess.audio_buffer_bytes == 0

    # 2. Speaker mismatch on INPUT_AUDIO_COMMIT emits response.created + response.done and skips ASR
    monkeypatch.setattr(sess, "_ensure_context_loaded", AsyncMock())
    monkeypatch.setattr(
        sess,
        "_verify_speaker_pcm",
        AsyncMock(return_value={"accepted": False, "similarity": 0.15, "mode": "enrolled"}),
    )
    asr_mock = AsyncMock(return_value="打开客厅灯")
    monkeypatch.setattr(sess, "_transcribe_audio", asr_mock)
    sess.audio_chunks = [b"\x00\x01" * 4000]
    await sess.handle_event(ClientEvent(type=ClientEventType.INPUT_AUDIO_COMMIT, payload={}))
    asr_mock.assert_not_awaited()
    assert [e["type"] for e in ws.sent_json[-2:]] == ["response.created", "response.done"]
    assert ws.sent_json[-1].get("reason") == "speaker_mismatch"

    # 3. Empty ASR transcript emits response.created + response.done so pc_voice_loop never hangs 45s
    ws.sent_json.clear()
    monkeypatch.setattr(sess, "_verify_speaker_pcm", AsyncMock(return_value={"accepted": True, "mode": "off"}))
    monkeypatch.setattr(sess, "_transcribe_audio", AsyncMock(return_value=""))
    sess.audio_chunks = [b"\x00\x01" * 4000]
    await sess.handle_event(ClientEvent(type=ClientEventType.INPUT_AUDIO_COMMIT, payload={}))
    assert [e["type"] for e in ws.sent_json] == ["response.created", "response.done"]
    assert ws.sent_json[-1].get("reason") == "empty_transcript"

    # 4. Non-admin user blocked from try_fast_home_control
    fast_mock = AsyncMock(return_value={"handled": True, "reply": "已开灯"})
    monkeypatch.setattr(eg_mod, "try_fast_home_control", fast_mock)
    monkeypatch.setattr(eg_mod, "run_agent_turn", AsyncMock(side_effect=RuntimeError("boom_for_cleanup_test")))
    sess.return_audio = True
    # Use real DB context load
    monkeypatch.undo()
    monkeypatch.setattr(eg_mod, "AsyncSessionLocal", SessionLocal)
    monkeypatch.setattr(eg_mod, "try_fast_home_control", fast_mock)
    monkeypatch.setattr(eg_mod, "run_agent_turn", AsyncMock(side_effect=RuntimeError("boom_for_cleanup_test")))
    monkeypatch.setattr(sess.http, "post", AsyncMock(side_effect=RuntimeError("offline")))
    await sess._handle_text_turn("打开客厅灯")
    assert sess.active_task is not None
    await sess.active_task
    fast_mock.assert_not_awaited()
    assert ws.sent_json[-1]["type"] == "response.done"

    # 5. Inactive user closes WS with 4403
    ws_inact = _DummyWS()
    s_inact = eg_mod.EdgeDeviceGatewaySession(ws_inact, SimpleNamespace(id=inact_id, role="admin", is_active=True))
    await s_inact._handle_text_turn("你好")
    assert s_inact.active_task is not None
    await s_inact.active_task
    assert ws_inact.closed_code == 4403

    await sess.http.aclose()
    await s_inact.http.aclose()
    await engine.dispose()


# ---------------------------------------------------------------------------
# 4. Microservices: tts_service, turn_service, asr_service, jev_service, run_llm.sh
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_tts_service_critical4_no_lock_freeze_on_barge_in_and_path_traversal(tmp_path, monkeypatch):
    fake_fq = types.ModuleType("faster_qwen3_tts")
    fake_fq.FasterQwen3TTS = object  # type: ignore[attr-defined]
    tts = _load_module("test_tts_srv_mod", REPO_ROOT / "services" / "tts_service" / "server.py", {"faster_qwen3_tts": fake_fq})

    # Path traversal rejected
    for bad_id in ("../etc/passwd", "foo/bar", "foo\\bar", "..", ""):
        with pytest.raises(ValueError):
            tts._resolve_voice(bad_id, None, None, False)

    # Setup valid preset wav for streaming test
    preset_dir = tmp_path / "presets"
    preset_dir.mkdir(parents=True)
    ref_wav = preset_dir / "preset_test.wav"
    ref_wav.write_bytes(b"RIFF0000WAVE")
    monkeypatch.setattr(tts, "TTS_VOICES_DIR", tmp_path)
    tts._voice_registry.clear()

    # Fake streaming model producing 80 chunks rapidly (far exceeding Queue(maxsize=24))
    class _FastFakeTTSModel:
        def generate_voice_clone_streaming(self, **kwargs):
            sr = 24000
            chunk = (0.2 * np.sin(np.linspace(0, 10, 480))).astype(np.float32)
            for _ in range(80):
                yield chunk, sr, {}

    monkeypatch.setattr(tts, "_model", _FastFakeTTSModel())

    class _FakeHTTPRequest:
        def __init__(self) -> None:
            self.disconnected = False

        async def is_disconnected(self) -> bool:
            return self.disconnected

    http_req = _FakeHTTPRequest()
    req = tts.SpeechRequest(input="这是一段很长的测试语音用来填满队列并验证打断释放锁。", voice="preset_test")
    resp = await tts.audio_speech_stream(req, http_req)

    # Read 1 chunk, wait briefly so producer fills maxsize=24 queue, then simulate barge-in disconnect!
    aiter = resp.body_iterator
    first = await anext(aiter)
    assert len(first) > 0
    await asyncio.sleep(0.05)  # Producer fills all 24 slots and blocks in _put_chunk
    t0 = time.perf_counter()
    http_req.disconnected = True
    await aiter.aclose()
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.5, f"Barge-in froze _infer_lock for {elapsed:.2f}s (expected <1.5s)!"
    assert not tts._infer_lock.locked()


@pytest.mark.asyncio
async def test_turn_service_confirm_silence_ignore_override_c_collision_and_validation(tmp_path, monkeypatch):
    ts = _load_module("test_turn_srv_mod", REPO_ROOT / "services" / "turn_service" / "server.py")

    # 1. pending_confirm requires silence_ms >= 380 before returning RESPOND
    res_short = await ts.voice_evaluate(
        ts.VoiceEvaluateRequest(mode="listening", user_partial="确认", silence_ms=220, pending_confirm=True)
    )
    assert res_short["resolved"]["turn"] == "WAIT"

    # 2. High-confidence IGNORE honored even when ai_asked is True (non-filler, len > 4)
    monkeypatch.setattr(
        ts,
        "_qwen_classify",
        AsyncMock(return_value=("IGNORE", {"IGNORE": 0.96, "CHAT": 0.04})),
    )
    res_ign = await ts.voice_evaluate(
        ts.VoiceEvaluateRequest(
            mode="listening",
            user_partial="妈，晚饭做好了吗？",
            recent_history="AI: 需要我帮你订闹钟吗？",
            silence_ms=500,
        )
    )
    assert res_ign["resolved"]["turn"] == "IGNORE"
    assert res_ign["resolved"]["route"] == "IGNORE"

    # 3. Fix "C" prefix collision between CHAT and CANCEL in _qwen_classify
    ts_real = _load_module("test_turn_srv_mod2", REPO_ROOT / "services" / "turn_service" / "server.py")

    class _FakeResp:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "choices": [
                    {
                        "message": {"content": "CHAT"},
                        "logprobs": {
                            "content": [
                                {
                                    "token": "C",
                                    "logprob": -0.05,
                                    "top_logprobs": [
                                        {"token": "C", "logprob": -0.05},
                                        {"token": "W", "logprob": -4.0},
                                    ],
                                },
                                {
                                    "token": "HAT",
                                    "logprob": -0.02,
                                    "top_logprobs": [
                                        {"token": "HAT", "logprob": -0.02},
                                        {"token": "ANCEL", "logprob": -5.0},
                                    ],
                                },
                            ]
                        },
                    }
                ]
            }

    monkeypatch.setattr(ts_real, "_http_client", SimpleNamespace(post=AsyncMock(return_value=_FakeResp())))
    pred, probs = await ts_real._qwen_classify("sys", "user", ["WAIT", "CHAT", "CANCEL"])
    assert pred == "CHAT"
    assert probs["CHAT"] > 0.9 and probs["CANCEL"] < 0.05

    # 4. Input validation: sample_rate bounds, 15MB cap, malformed WAV -> 400
    class _FakeBodyReq:
        def __init__(self, body: bytes):
            self._body = body

        async def body(self) -> bytes:
            return self._body

    with pytest.raises(HTTPException) as exc_sr:
        await ts.audio_turn_end(_FakeBodyReq(b"\x00" * 1000), sample_rate=0)
    assert exc_sr.value.status_code == 400

    monkeypatch.setattr(ts, "_speaker_extractor", object())
    with pytest.raises(HTTPException) as exc_wav:
        await ts.speaker_verify(_FakeBodyReq(b"RIFF\x00\x00\x00\x00WAVEcorrupted"), mode="enrolled", sample_rate=16000)
    assert exc_wav.value.status_code == 400

    with pytest.raises(HTTPException) as exc_big:
        await ts.speaker_verify(_FakeBodyReq(b"\x00" * (ts.MAX_AUDIO_BODY_BYTES + 1)), mode="enrolled", sample_rate=16000)
    assert exc_big.value.status_code == 413

    # 5. st_mtime reload on _speaker_profiles_cache & LRU/TTL on _dynamic_session_profiles
    monkeypatch.setattr(ts, "SPEAKER_PROFILES_DIR", tmp_path)
    ts._speaker_profiles_cache.clear()
    ts._speaker_profiles_mtime.clear()
    prof_path = tmp_path / "u_mtime.json"
    prof_path.write_text(json.dumps({"embedding": [1.0, 0.0]}), encoding="utf-8")
    assert ts._load_enrolled_profile("u_mtime") == [1.0, 0.0]
    # Overwrite with bumped mtime -> must reload!
    prof_path.write_text(json.dumps({"embedding": [0.0, 1.0]}), encoding="utf-8")
    st = prof_path.stat()
    os.utime(prof_path, (st.st_atime + 5, st.st_mtime + 5))
    assert ts._load_enrolled_profile("u_mtime") == [0.0, 1.0]

    ts._dynamic_session_profiles.clear()
    ts._dynamic_session_ts.clear()
    ts._dynamic_session_profiles["expired_s"] = [1.0, 0.0]
    ts._dynamic_session_ts["expired_s"] = time.monotonic() - (ts.DYNAMIC_PROFILES_TTL_SEC + 10)
    ts._prune_dynamic_profiles()
    assert "expired_s" not in ts._dynamic_session_profiles


@pytest.mark.asyncio
async def test_asr_and_jev_services_validation_plain_text_and_truncation(monkeypatch):
    # Load asr_service with stub qwen_asr + scipy.signal so GPU/weights/scipy aren't required in test venv
    fake_qwen_asr = types.ModuleType("qwen_asr")
    fake_qwen_asr.Qwen3ASRModel = object  # type: ignore[attr-defined]
    fake_qwen_asr_inf = types.ModuleType("qwen_asr.inference")
    fake_qwen_asr_utils = types.ModuleType("qwen_asr.inference.utils")
    fake_qwen_asr_utils.parse_asr_output = lambda text, user_language=None: ("", text)  # type: ignore[attr-defined]
    fake_scipy = types.ModuleType("scipy")
    fake_scipy_signal = types.ModuleType("scipy.signal")
    fake_scipy_signal.resample_poly = lambda x, up, down: np.interp(  # type: ignore[attr-defined]
        np.linspace(0.0, 1.0, max(1, int(round(len(x) * up / down))), endpoint=False),
        np.linspace(0.0, 1.0, len(x), endpoint=False),
        x,
    ).astype(np.float32)

    asr = _load_module(
        "test_asr_srv_mod",
        REPO_ROOT / "services" / "asr_service" / "server.py",
        {
            "qwen_asr": fake_qwen_asr,
            "qwen_asr.inference": fake_qwen_asr_inf,
            "qwen_asr.inference.utils": fake_qwen_asr_utils,
            "scipy": fake_scipy,
            "scipy.signal": fake_scipy_signal,
        },
    )

    # Sample rate validation & prime rate guard (44101 must not explode!)
    with pytest.raises(ValueError):
        asr._resample_to_16k(np.zeros(100, dtype=np.float32), 0)
    t0 = time.perf_counter()
    res_prime = asr._resample_to_16k(np.ones(4410, dtype=np.float32), 44101)
    assert len(res_prime) == 1600 and (time.perf_counter() - t0) < 0.5

    # PlainTextResponse for response_format == "text"
    monkeypatch.setattr(asr, "_model", object())
    monkeypatch.setattr(asr, "_transcribe_sync", lambda audio, lang: ("你好世界", "Chinese"))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes((np.ones(3200, dtype=np.int16) * 1000).tobytes())

    class _FakeUpload:
        async def read(self) -> bytes:
            return buf.getvalue()

    resp = await asr.openai_transcriptions(file=_FakeUpload(), model="Qwen3-ASR-0.6B", language="zh", response_format="text")
    assert resp.media_type == "text/plain"
    assert resp.body.decode("utf-8") == "你好世界"

    # jev_service: user_partial[-400:] truncation
    jev = _load_module("test_jev_srv_mod", REPO_ROOT / "services" / "jev_service" / "server.py")
    long_text = "A" * 1000 + "TAIL_END"
    state, _ = jev._build_voice_queries(jev.VoiceEvaluateRequest(mode="listening", user_partial=long_text))
    assert "TAIL_END" in state
    assert len(state) < 500


def test_run_llm_sh_safe_dotenv_default_ctx_and_model_check(tmp_path):
    script = REPO_ROOT / "services" / "llm_service" / "run_llm.sh"
    content = script.read_text(encoding="utf-8")
    assert 'LOCAL_LLM_CTX:-16384' in content
    assert 'python*/site-packages/nvidia' in content
    assert '[ ! -f "$MODEL_PATH" ]' in content
    assert "source " not in content

    # Dry-run with an unquoted JSON line in .env + missing model -> must fail cleanly on missing model (not bash syntax error!)
    fake_root = tmp_path / "root"
    fake_root.mkdir()
    (fake_root / ".env").write_text(
        'AIR_HA_AREA_ENTITY_MAP={"客厅:light":"light.living_room"}\n# comment\nLOCAL_LLM_PORT=8104\n',
        encoding="utf-8",
    )
    proc = subprocess.run(
        ["bash", str(script)],
        env={"PATH": os.environ.get("PATH", ""), "AIRE_ROOT": str(fake_root)},
        capture_output=True,
        text=True,
        timeout=5,
    )
    assert proc.returncode != 0
    assert "GGUF model file not found" in proc.stderr
    assert "syntax error" not in proc.stderr.lower()

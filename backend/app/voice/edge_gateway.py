"""AIRE Hardware Edge WebSocket Gateway (/ws/edge).

Protocol-compatible with air_engine.common.protocol (ClientEventType / ServerEventType) so
AIRE hardware edge devices (PC voice loop, Raspberry Pi smart speaker with openWakeWord + ALSA,
MentorPi onboard mic) seamlessly share the exact same AIRE Central Brain:
  - Qwen3-ASR-0.6B (:8101) for cloud/edge audio fallback transcription
  - TurnGate (:8103) routing + Speaker Verification + 0ms Fast Home Control
  - Cloud (GCP Vertex AI) / Offline (Qwen3.5-2B) Agent Loop with 3-tier Memory, KB RAG,
    Persona, Weather/Search, Home Assistant, MQTT, Robot ROSBridge/VLM, MCP & DAG tools
  - Clause-chunked response.text.delta for Edge Sherpa-ONNX TTS (return_audio=False) and
    int16-aligned Qwen3-TTS-0.6B (:8102) cloned-voice PCM streaming (return_audio=True)!
"""

from __future__ import annotations

import asyncio
import base64
import json
import time
import uuid
from typing import Any, Optional

import httpx
from fastapi import WebSocket, WebSocketDisconnect
from sqlalchemy import select

from air_engine.common.protocol import ClientEvent, ClientEventType, ServerEventType
from app.agent.loop import AgentCallbacks, run_agent_turn
from app.db.database import AsyncSessionLocal
from app.db.models import Conversation, Message, Persona, User
from app.embodied.fast_home import try_fast_home_control
from app.memory.service import extract_memories_background
from app.persona.service import serialize_persona
from app.settings_service import resolve_embodied_config, resolve_model_endpoints
from app.tools.registry import get_available_tools_for_user
from app.voice.sentence_splitter import StreamingClauseSplitter

MAX_AUDIO_BUFFER_BYTES = 1_920_000  # 60s @ 16kHz int16 mono
_RESPONSE_DONE_EVENT = getattr(ServerEventType, "RESPONSE_DONE", "response.done")


class EdgeDeviceGatewaySession:
    """Handles one AIRE Edge device connection over /ws/edge using AIRE's JSON event protocol."""

    def __init__(self, websocket: WebSocket, user: User):
        self.ws = websocket
        self.user = user
        self.session_id = f"edge_{uuid.uuid4().hex[:10]}"
        self.http = httpx.AsyncClient(timeout=45.0)
        self.ws_lock = asyncio.Lock()

        self.home_id: Optional[str] = None
        self.locale: str = "zh-CN"
        self.sample_rate: int = 16000
        self.return_audio: bool = False  # False -> stream clauses for Edge TTS; True -> stream Qwen3-TTS PCM
        self.persona_id: Optional[str] = None
        self.persona_cache: dict[str, Any] = {}
        self.conversation_id: Optional[str] = None
        self.endpoints: dict[str, str] = {}
        self.embodied_cfg: dict[str, Any] = {}
        self._embodied_cfg_loaded_at: float = 0.0
        self._used_dynamic_speaker: bool = False
        self._closed: bool = False

        self.audio_chunks: list[bytes] = []
        self.audio_buffer_bytes: int = 0
        self.active_task: Optional[asyncio.Task] = None
        self.cancel_event: Optional[asyncio.Event] = None
        self._bg_tasks: set[asyncio.Task] = set()

    def _spawn_bg(self, coro: Any) -> asyncio.Task:
        t = asyncio.create_task(coro)
        self._bg_tasks.add(t)
        t.add_done_callback(self._bg_tasks.discard)
        return t

    async def send_event(self, payload: dict[str, Any]) -> None:
        async with self.ws_lock:
            try:
                await self.ws.send_text(json.dumps(payload, ensure_ascii=False))
            except Exception:
                pass

    async def _refresh_embodied_cfg(self, force: bool = False) -> dict[str, Any]:
        now = time.monotonic()
        if not force and self.embodied_cfg and (now - self._embodied_cfg_loaded_at) < 3.0:
            return self.embodied_cfg
        async with AsyncSessionLocal() as db:
            self.embodied_cfg = await resolve_embodied_config(db)
            if not self.endpoints:
                self.endpoints = await resolve_model_endpoints(db)
        self._embodied_cfg_loaded_at = now
        if str(self.embodied_cfg.get("speaker_verify_mode") or "off") == "dynamic":
            self._used_dynamic_speaker = True
        return self.embodied_cfg

    async def _ensure_context_loaded(self, create_conversation: bool = True) -> None:
        async with AsyncSessionLocal() as db:
            self.endpoints = await resolve_model_endpoints(db)
            self.embodied_cfg = await resolve_embodied_config(db)
            self._embodied_cfg_loaded_at = time.monotonic()
            if str(self.embodied_cfg.get("speaker_verify_mode") or "off") == "dynamic":
                self._used_dynamic_speaker = True

            persona: Optional[Persona] = None
            if self.persona_id:
                persona = (
                    await db.execute(
                        select(Persona).where(Persona.id == self.persona_id, Persona.user_id == self.user.id)
                    )
                ).scalar_one_or_none()
            if not persona:
                persona = (
                    await db.execute(
                        select(Persona)
                        .where(Persona.user_id == self.user.id)
                        .order_by(Persona.is_default.desc(), Persona.created_at.asc())
                        .limit(1)
                    )
                ).scalar_one_or_none()
            if persona:
                self.persona_id = persona.id
                self.persona_cache = serialize_persona(persona)

            if self.conversation_id:
                if self.home_id:
                    conv = (
                        await db.execute(select(Conversation).where(Conversation.id == self.conversation_id))
                    ).scalar_one_or_none()
                    if conv and conv.title == "Edge 终端 (硬件接入)":
                        conv.title = f"Edge 终端 ({self.home_id})"
                        await db.commit()
            elif create_conversation:
                conv = Conversation(
                    user_id=self.user.id,
                    persona_id=self.persona_id,
                    title=f"Edge 终端 ({self.home_id or '硬件接入'})",
                )
                db.add(conv)
                await db.commit()
                await db.refresh(conv)
                self.conversation_id = conv.id

    async def interrupt(self) -> None:
        self.audio_chunks.clear()
        self.audio_buffer_bytes = 0
        if self.cancel_event:
            self.cancel_event.set()
        if self.active_task and not self.active_task.done():
            self.active_task.cancel()

    async def _verify_speaker_pcm(self, pcm: bytes) -> dict[str, Any]:
        cfg = await self._refresh_embodied_cfg()
        mode = str(cfg.get("speaker_verify_mode") or "off")
        if mode == "off" or not pcm:
            return {"accepted": True, "similarity": 1.0, "mode": "off", "latency_ms": 0.0}
        if mode == "dynamic":
            self._used_dynamic_speaker = True
        max_bytes = self.sample_rate * 2 * 6  # last 6s
        if len(pcm) > max_bytes:
            pcm = pcm[-max_bytes:]
        if len(pcm) % 2 == 1:
            pcm = pcm[:-1]
        if not pcm:
            return {"accepted": True, "similarity": 1.0, "mode": mode, "reason": "too_short", "latency_ms": 0.0}
        url = self.endpoints.get("jev_url", "http://127.0.0.1:8103").rstrip("/") + "/v1/speaker/verify"
        threshold = float(cfg.get("speaker_threshold") or 0.48)
        try:
            r = await self.http.post(
                url,
                params={
                    "user_id": self.user.id,
                    "mode": mode,
                    "session_id": self.session_id,
                    "threshold": threshold,
                    "sample_rate": self.sample_rate,
                },
                content=pcm,
                headers={"Content-Type": "application/octet-stream"},
                timeout=3.0,
            )
            if r.status_code == 200:
                return r.json()
        except Exception:
            pass
        return {"accepted": True, "similarity": 1.0, "mode": mode, "latency_ms": 0.0}

    async def _transcribe_audio(self, pcm: bytes) -> str:
        if len(pcm) < 1600:
            return ""
        url = self.endpoints.get("asr_url", "http://127.0.0.1:8101").rstrip("/") + "/v1/transcribe_pcm"
        try:
            r = await self.http.post(
                url,
                params={"sample_rate": self.sample_rate, "encoding": "int16", "language": "auto"},
                content=pcm,
                headers={"Content-Type": "application/octet-stream"},
                timeout=15.0,
            )
            if r.status_code == 200:
                return (r.json().get("text") or "").strip()
        except Exception as exc:
            await self.send_event({"type": ServerEventType.ERROR, "error": f"ASR error: {str(exc)[:120]}"})
        return ""

    async def _stream_tts_clause(self, text: str, response_id: str, cancel_ev: asyncio.Event) -> None:
        if not self.return_audio or not text.strip() or cancel_ev.is_set():
            return
        url = self.endpoints.get("tts_url", "http://127.0.0.1:8102").rstrip("/") + "/v1/audio/speech_stream"
        payload: dict[str, Any] = {
            "input": text,
            "voice": self.persona_cache.get("voice_id") or "preset_warm_female",
            "response_format": "pcm",
            "language": self.persona_cache.get("voice_language") or "auto",
            "chunk_size": 8,
        }
        if self.persona_cache.get("voice_ref_audio_path"):
            payload["ref_audio_path"] = self.persona_cache["voice_ref_audio_path"]
            payload["ref_text"] = self.persona_cache.get("voice_ref_text") or ""
        carry = b""
        try:
            async with self.http.stream("POST", url, json=payload, timeout=30.0) as r:
                if r.status_code != 200:
                    return
                async for raw_chunk in r.aiter_bytes(chunk_size=4800):
                    if cancel_ev.is_set():
                        break
                    if not raw_chunk:
                        continue
                    data = carry + raw_chunk
                    if len(data) % 2 == 1:
                        carry = data[-1:]
                        data = data[:-1]
                    else:
                        carry = b""
                    if data:
                        await self.send_event(
                            {
                                "type": ServerEventType.RESPONSE_AUDIO_DELTA,
                                "response_id": response_id,
                                "audio": base64.b64encode(data).decode("ascii"),
                                "sample_rate": 24000,
                            }
                        )
        except Exception:
            pass

    async def _handle_text_turn(self, user_text: str) -> None:
        text = user_text.strip()
        if not text:
            return
        await self.interrupt()
        await self._ensure_context_loaded(create_conversation=True)

        cancel_ev = asyncio.Event()
        self.cancel_event = cancel_ev
        response_id = f"resp_{uuid.uuid4().hex[:10]}"

        async def _run() -> None:
            emit_done = True
            tts_task: Optional[asyncio.Task] = None
            tts_queue: asyncio.Queue[Optional[str]] = asyncio.Queue()
            try:
                async with AsyncSessionLocal() as db:
                    fresh_user = (
                        await db.execute(select(User).where(User.id == self.user.id))
                    ).scalar_one_or_none()
                    if fresh_user is None or getattr(fresh_user, "is_active", True) is False:
                        emit_done = False
                        self._closed = True
                        await self.send_event(
                            {
                                "type": ServerEventType.ERROR,
                                "response_id": response_id,
                                "error": "User account is inactive",
                            }
                        )
                        try:
                            await self.ws.close(code=4403, reason="User account inactive")
                        except Exception:
                            pass
                        return

                    await self.send_event({"type": ServerEventType.RESPONSE_CREATED, "response_id": response_id})

                    conv = (
                        await db.execute(select(Conversation).where(Conversation.id == self.conversation_id))
                    ).scalar_one()
                    persona = (
                        await db.execute(select(Persona).where(Persona.id == self.persona_id))
                    ).scalar_one_or_none()

                    db.add(
                        Message(
                            conversation_id=conv.id,
                            user_id=fresh_user.id,
                            role="user",
                            content=text,
                            metadata_json=json.dumps({"source": "edge", "home_id": self.home_id}, ensure_ascii=False),
                        )
                    )
                    await db.commit()

                    # 1. Try 0ms Fast Home Control first (strictly gated for admin & ha_call_service policy!)
                    can_fast_home = (fresh_user.role == "admin") if hasattr(fresh_user, "role") else True
                    if can_fast_home and isinstance(fresh_user, User):
                        avail_tools = await get_available_tools_for_user(db, fresh_user, persona=persona)
                        ha_tool = avail_tools.get("ha_call_service")
                        can_fast_home = ha_tool is not None and not ha_tool.require_confirm

                    fast_home = await try_fast_home_control(db, text) if can_fast_home else None
                    if fast_home and fast_home.get("handled"):
                        reply = fast_home["reply"]
                        ev = fast_home.get("tool_event")
                        if ev:
                            await self.send_event(
                                {
                                    "type": ServerEventType.TOOL_CALL,
                                    "response_id": response_id,
                                    "tool_calls": [{"id": ev["id"], "name": ev["name"], "arguments": ev["arguments"]}],
                                }
                            )
                            await self.send_event(
                                {
                                    "type": ServerEventType.TOOL_RESULT,
                                    "response_id": response_id,
                                    "tool_name": ev["name"],
                                    "status": ev.get("status", "ok"),
                                    "result": ev["result"],
                                    "tool_results": [
                                        {
                                            "id": ev.get("id"),
                                            "name": ev["name"],
                                            "status": ev.get("status", "ok"),
                                            "result": ev["result"],
                                        }
                                    ],
                                }
                            )
                        db.add(
                            Message(
                                conversation_id=conv.id,
                                user_id=fresh_user.id,
                                role="assistant",
                                content=reply,
                                metadata_json=json.dumps(
                                    {"model": "fast_home_control", "route": "FAST_HOME", "source": "edge"},
                                    ensure_ascii=False,
                                ),
                            )
                        )
                        await db.commit()
                        await self.send_event(
                            {
                                "type": ServerEventType.RESPONSE_TEXT_DELTA,
                                "response_id": response_id,
                                "text": reply,
                                "is_final": True,
                            }
                        )
                        if self.return_audio:
                            await self._stream_tts_clause(reply, response_id, cancel_ev)
                        return

                    # 2. Ask TurnGate (:8103) for intent route
                    route = "FAST_CHAT"
                    try:
                        tg_url = self.endpoints.get("jev_url", "http://127.0.0.1:8103").rstrip("/") + "/v1/voice/evaluate"
                        r = await self.http.post(
                            tg_url,
                            json={
                                "mode": "listening",
                                "user_partial": text,
                                "silence_ms": 1500,
                                "has_kb": True,
                                "has_tools": True,
                            },
                            timeout=6.0,
                        )
                        if r.status_code == 200:
                            route = (r.json().get("resolved") or {}).get("route") or "FAST_CHAT"
                    except Exception:
                        pass

                    splitter = StreamingClauseSplitter()

                    async def _tts_worker() -> None:
                        while True:
                            cl = await tts_queue.get()
                            if cl is None or cancel_ev.is_set():
                                break
                            await self._stream_tts_clause(cl, response_id, cancel_ev)

                    tts_task = asyncio.create_task(_tts_worker()) if self.return_audio else None

                    async def _emit_clause(clause: str) -> None:
                        if cancel_ev.is_set() or not clause:
                            return
                        await self.send_event(
                            {
                                "type": ServerEventType.RESPONSE_TEXT_DELTA,
                                "response_id": response_id,
                                "text": clause,
                            }
                        )
                        if self.return_audio and not cancel_ev.is_set():
                            await tts_queue.put(clause)

                    async def on_delta(delta: str) -> None:
                        if cancel_ev.is_set():
                            return
                        for cl in splitter.push(delta):
                            await _emit_clause(cl)

                    async def on_tool_start(ev: dict[str, Any]) -> None:
                        await self.send_event(
                            {
                                "type": ServerEventType.TOOL_CALL,
                                "response_id": response_id,
                                "tool_calls": [
                                    {"id": ev.get("id"), "name": ev.get("name"), "arguments": ev.get("arguments", {})}
                                ],
                            }
                        )

                    async def on_tool_done(ev: dict[str, Any]) -> None:
                        await self.send_event(
                            {
                                "type": ServerEventType.TOOL_RESULT,
                                "response_id": response_id,
                                "tool_name": ev.get("name"),
                                "status": ev.get("status", "ok"),
                                "result": ev.get("result"),
                                "tool_results": [
                                    {
                                        "id": ev.get("id"),
                                        "name": ev.get("name"),
                                        "status": ev.get("status", "ok"),
                                        "result": ev.get("result"),
                                    }
                                ],
                            }
                        )

                    async def auto_confirm(_cid: str, _tname: str, _args: dict[str, Any]) -> bool:
                        # Edge hardware devices without visual confirm dialog reject unapproved high-risk tools by default
                        return False

                    result = await run_agent_turn(
                        db=db,
                        user=fresh_user,
                        persona=persona,
                        conversation=conv,
                        user_text=text,
                        route=route,
                        callbacks=AgentCallbacks(
                            on_text_delta=on_delta,
                            on_tool_start=on_tool_start,
                            on_tool_done=on_tool_done,
                            request_confirmation=auto_confirm,
                        ),
                        cancel_event=cancel_ev,
                        is_voice_mode=True,
                    )
                    if not cancel_ev.is_set():
                        for cl in splitter.flush():
                            await _emit_clause(cl)
                    if tts_task is not None:
                        await tts_queue.put(None)
                        await tts_task
                        tts_task = None

                    if result.text:
                        db.add(
                            Message(
                                conversation_id=conv.id,
                                user_id=fresh_user.id,
                                role="assistant",
                                content=result.text,
                                metadata_json=json.dumps(
                                    {
                                        "model": result.model,
                                        "route": result.route,
                                        "source": "edge",
                                        "tool_events": result.tool_events,
                                    },
                                    ensure_ascii=False,
                                ),
                            )
                        )
                        await db.commit()
                        if not result.cancelled:
                            self._spawn_bg(
                                extract_memories_background(
                                    user_id=fresh_user.id,
                                    persona_id=self.persona_id,
                                    conversation_id=conv.id,
                                    user_text=text,
                                    assistant_text=result.text,
                                )
                            )
            except asyncio.CancelledError:
                cancel_ev.set()
            except Exception as exc:
                await self.send_event(
                    {"type": ServerEventType.ERROR, "response_id": response_id, "error": str(exc)[:200]}
                )
            finally:
                if tts_task is not None:
                    if not tts_task.done():
                        cancel_ev.set()
                        try:
                            tts_queue.put_nowait(None)
                        except Exception:
                            pass
                        tts_task.cancel()
                        try:
                            await tts_task
                        except (asyncio.CancelledError, Exception):
                            pass
                if emit_done:
                    await self.send_event({"type": _RESPONSE_DONE_EVENT, "response_id": response_id})

        self.active_task = asyncio.create_task(_run())

    async def handle_event(self, event: ClientEvent) -> None:
        if self._closed:
            return
        if event.type == ClientEventType.SESSION_UPDATE:
            raw_ctx = event.payload.get("context")
            ctx = raw_ctx if isinstance(raw_ctx, dict) else {}
            if "home_id" in ctx:
                self.home_id = str(ctx["home_id"]) if ctx["home_id"] is not None else None
            if "locale" in ctx and isinstance(ctx["locale"], str):
                self.locale = ctx["locale"]
            if "sample_rate" in ctx:
                try:
                    sr = int(ctx.get("sample_rate") or 16000)
                    if 8000 <= sr <= 96000:
                        self.sample_rate = sr
                    else:
                        await self.send_event(
                            {"type": ServerEventType.ERROR, "error": "sample_rate must be between 8000 and 96000"}
                        )
                except (TypeError, ValueError):
                    await self.send_event({"type": ServerEventType.ERROR, "error": "Invalid sample_rate"})
            if "return_audio" in ctx:
                self.return_audio = bool(ctx.get("return_audio"))
            if ctx.get("persona_id"):
                self.persona_id = str(ctx["persona_id"])
            await self._ensure_context_loaded(create_conversation=False)
        elif event.type == ClientEventType.INPUT_AUDIO_APPEND:
            b64 = event.payload.get("audio")
            if isinstance(b64, str) and self.audio_buffer_bytes < MAX_AUDIO_BUFFER_BYTES:
                try:
                    raw = base64.b64decode(b64)
                    if raw:
                        remaining = MAX_AUDIO_BUFFER_BYTES - self.audio_buffer_bytes
                        if len(raw) > remaining:
                            raw = raw[: (remaining & ~1)]
                        if raw:
                            self.audio_chunks.append(raw)
                            self.audio_buffer_bytes += len(raw)
                except Exception:
                    pass
        elif event.type == ClientEventType.INPUT_AUDIO_COMMIT:
            chunks = self.audio_chunks
            self.audio_chunks = []
            self.audio_buffer_bytes = 0
            if not chunks:
                empty_id = f"resp_{uuid.uuid4().hex[:10]}"
                await self.send_event({"type": ServerEventType.RESPONSE_CREATED, "response_id": empty_id})
                await self.send_event({"type": _RESPONSE_DONE_EVENT, "response_id": empty_id, "reason": "empty_audio"})
                return
            await self._ensure_context_loaded(create_conversation=False)
            pcm = b"".join(chunks)
            spk_res = await self._verify_speaker_pcm(pcm)
            if not spk_res.get("accepted", True):
                rej_id = f"resp_{uuid.uuid4().hex[:10]}"
                await self.send_event({"type": ServerEventType.RESPONSE_CREATED, "response_id": rej_id})
                await self.send_event(
                    {
                        "type": _RESPONSE_DONE_EVENT,
                        "response_id": rej_id,
                        "reason": "speaker_mismatch",
                        "similarity": spk_res.get("similarity", 0.0),
                    }
                )
                return
            text = await self._transcribe_audio(pcm)
            if text:
                await self._handle_text_turn(text)
            else:
                empty_id = f"resp_{uuid.uuid4().hex[:10]}"
                await self.send_event({"type": ServerEventType.RESPONSE_CREATED, "response_id": empty_id})
                await self.send_event(
                    {"type": _RESPONSE_DONE_EVENT, "response_id": empty_id, "reason": "empty_transcript"}
                )
        elif event.type == ClientEventType.INPUT_TEXT_COMMIT:
            raw_text = str(event.payload.get("text") or "")
            if not raw_text.strip():
                empty_id = f"resp_{uuid.uuid4().hex[:10]}"
                await self.send_event({"type": ServerEventType.RESPONSE_CREATED, "response_id": empty_id})
                await self.send_event({"type": _RESPONSE_DONE_EVENT, "response_id": empty_id, "reason": "empty_text"})
                return
            await self._handle_text_turn(raw_text)
        elif event.type == ClientEventType.INTERRUPT:
            await self.interrupt()

    async def run(self) -> None:
        await self.ws.accept()
        try:
            while not self._closed:
                raw = await self.ws.receive_text()
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                await self.handle_event(ClientEvent.from_json(msg))
        except WebSocketDisconnect:
            pass
        finally:
            self._closed = True
            await self.interrupt()
            pending: list[asyncio.Task] = []
            if self.active_task is not None and not self.active_task.done():
                pending.append(self.active_task)
            for t in list(self._bg_tasks):
                if not t.done():
                    t.cancel()
                    pending.append(t)
            if pending:
                try:
                    await asyncio.wait_for(asyncio.gather(*pending, return_exceptions=True), timeout=2.0)
                except (asyncio.TimeoutError, Exception):
                    pass
            if self._used_dynamic_speaker:
                try:
                    url = self.endpoints.get("jev_url", "http://127.0.0.1:8103").rstrip("/") + "/v1/speaker/reset_dynamic"
                    await self.http.post(url, params={"session_id": self.session_id}, timeout=1.5)
                except Exception:
                    pass
            await self.http.aclose()

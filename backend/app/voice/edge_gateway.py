"""AIRE Hardware Edge WebSocket Gateway (/ws/edge).

Protocol-compatible with air_engine.common.protocol (ClientEventType / ServerEventType) so
AIRE hardware edge devices (PC voice loop, Raspberry Pi smart speaker with openWakeWord + ALSA,
MentorPi onboard mic) seamlessly share the exact same AIRE Central Brain:
  - Qwen3-ASR-0.6B (:8101) for cloud/edge audio fallback transcription
  - TurnGate (:8103) routing + 0ms Fast Home Control
  - Cloud (GCP Vertex AI) / Offline (Qwen3.5-2B) Agent Loop with 3-tier Memory, KB RAG,
    Persona, Weather/Search, Home Assistant, MQTT, Robot ROSBridge/VLM, MCP & DAG tools
  - Optional Qwen3-TTS-0.6B (:8102) cloned-voice PCM streaming (return_audio=True) or direct
    text streaming (response.text.delta) for edge Sherpa-ONNX TTS!
"""

from __future__ import annotations

import asyncio
import base64
import json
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
from app.settings_service import resolve_model_endpoints
from app.voice.sentence_splitter import StreamingClauseSplitter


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
        self.return_audio: bool = False  # False -> stream text for Edge TTS; True -> stream Qwen3-TTS PCM
        self.persona_id: Optional[str] = None
        self.persona_cache: dict[str, Any] = {}
        self.conversation_id: Optional[str] = None
        self.endpoints: dict[str, str] = {}

        self.audio_chunks: list[bytes] = []
        self.active_task: Optional[asyncio.Task] = None
        self.cancel_event: Optional[asyncio.Event] = None

    async def send_event(self, payload: dict[str, Any]) -> None:
        async with self.ws_lock:
            try:
                await self.ws.send_text(json.dumps(payload, ensure_ascii=False))
            except Exception:
                pass

    async def _ensure_context_loaded(self) -> None:
        async with AsyncSessionLocal() as db:
            self.endpoints = await resolve_model_endpoints(db)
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

            if not self.conversation_id:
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
        if self.cancel_event:
            self.cancel_event.set()
        if self.active_task and not self.active_task.done():
            self.active_task.cancel()

    async def _transcribe_audio(self, chunks: list[bytes]) -> str:
        pcm = b"".join(chunks)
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
        try:
            async with self.http.stream("POST", url, json=payload, timeout=30.0) as r:
                if r.status_code != 200:
                    return
                async for chunk in r.aiter_bytes(chunk_size=4800):
                    if cancel_ev.is_set():
                        break
                    if chunk:
                        await self.send_event(
                            {
                                "type": ServerEventType.RESPONSE_AUDIO_DELTA,
                                "response_id": response_id,
                                "audio": base64.b64encode(chunk).decode("ascii"),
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
        await self._ensure_context_loaded()

        cancel_ev = asyncio.Event()
        self.cancel_event = cancel_ev
        response_id = f"resp_{uuid.uuid4().hex[:10]}"

        async def _run() -> None:
            await self.send_event({"type": ServerEventType.RESPONSE_CREATED, "response_id": response_id})
            async with AsyncSessionLocal() as db:
                conv = (
                    await db.execute(select(Conversation).where(Conversation.id == self.conversation_id))
                ).scalar_one()
                persona = (
                    await db.execute(select(Persona).where(Persona.id == self.persona_id))
                ).scalar_one_or_none()
                fresh_user = (await db.execute(select(User).where(User.id == self.user.id))).scalar_one()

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

                # 1. Try 0ms Fast Home Control first!
                fast_home = await try_fast_home_control(db, text)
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
                                "result": ev["result"],
                            }
                        )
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
                tts_queue: asyncio.Queue[Optional[str]] = asyncio.Queue()

                async def _tts_worker() -> None:
                    while True:
                        cl = await tts_queue.get()
                        if cl is None or cancel_ev.is_set():
                            break
                        await self._stream_tts_clause(cl, response_id, cancel_ev)

                tts_task = asyncio.create_task(_tts_worker()) if self.return_audio else None

                async def on_delta(delta: str) -> None:
                    await self.send_event(
                        {
                            "type": ServerEventType.RESPONSE_TEXT_DELTA,
                            "response_id": response_id,
                            "text": delta,
                        }
                    )
                    if self.return_audio and not cancel_ev.is_set():
                        for cl in splitter.push(delta):
                            await tts_queue.put(cl)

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
                            "status": ev.get("status"),
                            "result": ev.get("result"),
                        }
                    )

                async def auto_confirm(_cid: str, _tname: str, _args: dict[str, Any]) -> bool:
                    # Edge hardware devices without visual confirm dialog reject unapproved high-risk tools by default
                    return False

                try:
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
                    if tts_task:
                        if not cancel_ev.is_set():
                            for cl in splitter.flush():
                                await tts_queue.put(cl)
                        await tts_queue.put(None)
                        await tts_task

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
                            asyncio.create_task(
                                extract_memories_background(
                                    user_id=fresh_user.id,
                                    persona_id=self.persona_id,
                                    conversation_id=conv.id,
                                    user_text=text,
                                    assistant_text=result.text,
                                )
                            )
                except asyncio.CancelledError:
                    if tts_task:
                        await tts_queue.put(None)
                        tts_task.cancel()
                except Exception as exc:
                    await self.send_event({"type": ServerEventType.ERROR, "error": str(exc)[:200]})

        self.active_task = asyncio.create_task(_run())

    async def handle_event(self, event: ClientEvent) -> None:
        if event.type == ClientEventType.SESSION_UPDATE:
            ctx = event.payload.get("context") or {}
            self.home_id = ctx.get("home_id", self.home_id)
            self.locale = ctx.get("locale", self.locale)
            if "sample_rate" in ctx:
                self.sample_rate = int(ctx.get("sample_rate") or 16000)
            if "return_audio" in ctx:
                self.return_audio = bool(ctx.get("return_audio"))
            if ctx.get("persona_id"):
                self.persona_id = str(ctx["persona_id"])
            await self._ensure_context_loaded()
        elif event.type == ClientEventType.INPUT_AUDIO_APPEND:
            b64 = event.payload.get("audio")
            if isinstance(b64, str):
                try:
                    self.audio_chunks.append(base64.b64decode(b64))
                except Exception:
                    pass
        elif event.type == ClientEventType.INPUT_AUDIO_COMMIT:
            chunks = self.audio_chunks
            self.audio_chunks = []
            if not chunks:
                return
            await self._ensure_context_loaded()
            text = await self._transcribe_audio(chunks)
            if text:
                await self._handle_text_turn(text)
        elif event.type == ClientEventType.INPUT_TEXT_COMMIT:
            raw_text = str(event.payload.get("text") or "")
            await self._handle_text_turn(raw_text)
        elif event.type == ClientEventType.INTERRUPT:
            await self.interrupt()

    async def run(self) -> None:
        await self.ws.accept()
        await self._ensure_context_loaded()
        try:
            while True:
                raw = await self.ws.receive_text()
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                await self.handle_event(ClientEvent.from_json(msg))
        except WebSocketDisconnect:
            pass
        finally:
            await self.interrupt()
            await self.http.aclose()

"""Full-Duplex Voice WebSocket Session Engine with Speculative Pre-Listening ("Jev 前置预判聆听")."""

from __future__ import annotations

import asyncio
import json
import random
import re
import struct
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional

import httpx
import numpy as np
from fastapi import WebSocket, WebSocketDisconnect
from sqlalchemy import func, select

from app.agent.gemini_native import warm_google_connection
from app.agent.loop import AgentCallbacks, AgentResult, run_agent_turn
from app.db.database import AsyncSessionLocal
from app.db.models import Conversation, KnowledgeBase, Message, Persona, User
from app.embodied.fast_home import try_fast_home_control
from app.memory.service import extract_memories_background
from app.persona.service import serialize_persona
from app.settings_service import resolve_embodied_config, resolve_model_endpoints, resolve_user_llm_config
from app.tools.registry import get_available_tools_for_user
from app.voice.sentence_splitter import StreamingClauseSplitter
from app.voice.vad import SessionVAD

# Process-wide bounded LRU cache of short persona filler PCM bytes -> <10ms playback before slow tools!
_FILLER_PCM_CACHE: OrderedDict[tuple[str, str], bytes] = OrderedDict()
_FILLER_PCM_CACHE_MAX = 128
_PUNCT_STRIP_RE = re.compile(r"[\s。？！，、,.!?;；:：…~～\-—·\"'“”‘’()（）]+")
_QUICK_FILLERS = {
    "嗯", "嗯嗯", "嗯哼", "哦", "哦哦", "喔", "啊", "啊啊", "呃", "额", "唉", "哎",
    "唔", "呵", "呵呵", "哈哈", "哈哈哈", "好吧", "行吧", "系咯", "是咯", "好", "好的",
    "行", "对", "对对", "uh", "um", "hm", "hmm", "oh", "ah", "ok", "okay", "haha",
}


_LIVE_TOOL_HINT_RE = re.compile(
    r"(天气|气温|温度|几度|多少度|冷不冷|热不热|下雨|下雪|刮风|晴天|阴天|空气质量|雾霾|穿什么|"
    r"新闻|热点|热搜|最新消息|发生了什么|股价|股票|汇率|金价|比特币|比分|赛程|"
    r"几点|几号|星期几|周几|今天日期|"
    r"查一下|查下|查一查|搜一下|搜下|搜一搜|搜索|上网查|上网|联网|去查|帮我查|帮我看下|核实一下|核实|重新查|"
    r"乘以|除以|等于多少|算一下|计算一下|"
    r"开灯|关灯|打开.*灯|关闭.*灯|关掉.*灯|开空调|关空调|打开.*空调|关闭.*空调|窗帘|扫地|家居|设备状态|mqtt|"
    r"机器人|前进|后退|左转|右转|横移|巡检|建图|定位|急停|停下来|去找)",
    re.IGNORECASE,
)


def _looks_like_pure_filler(text: str) -> bool:
    c = _PUNCT_STRIP_RE.sub("", text).lower()
    if len(c) <= 1:
        return True
    if c in _QUICK_FILLERS:
        return True
    if len(set(c)) == 1 and c[0] in ("嗯", "哦", "喔", "啊", "呃", "额", "哈", "呵", "唔", "哎", "唉"):
        return True
    return False


@dataclass
class SpeculativeTurn:
    """Speculatively pre-launched Cloud LLM stream started in parallel with Jev before turn commit."""

    text: str
    capture_gen: int
    cancel_ev: asyncio.Event = field(default_factory=asyncio.Event)
    promoted_ev: asyncio.Event = field(default_factory=asyncio.Event)
    done_ev: asyncio.Event = field(default_factory=asyncio.Event)
    deltas: list[str] = field(default_factory=list)
    live_on_delta: Optional[Callable[[str], Awaitable[None]]] = None
    live_on_tool_start: Optional[Callable[[dict[str, Any]], Awaitable[None]]] = None
    live_on_tool_done: Optional[Callable[[dict[str, Any]], Awaitable[None]]] = None
    live_request_confirm: Optional[Callable[[str, str, dict[str, Any]], Awaitable[bool]]] = None
    result: Optional[AgentResult] = None
    error: Optional[str] = None
    task: Optional[asyncio.Task] = None
    started_at: float = field(default_factory=time.perf_counter)
    _drain_lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class AireVoiceSession:
    """Manages one live bidirectional AIRE WebSocket voice + text session."""

    def __init__(self, websocket: WebSocket, user: User):
        self.ws = websocket
        self.user = user
        self.vad = SessionVAD(threshold=0.45)
        self.http = httpx.AsyncClient(timeout=45.0)
        self.ws_send_lock = asyncio.Lock()

        # Session state: IDLE | LISTENING | PRELISTENING | EVALUATING | THINKING | SPEAKING
        self.state: str = "IDLE"
        self.voice_enabled: bool = True
        self.conversation_id: Optional[str] = None
        self.persona_id: Optional[str] = None
        self.persona_cache: dict[str, Any] = {}
        self.endpoints: dict[str, str] = {}
        self.embodied_cfg: dict[str, Any] = {}
        self._embodied_cfg_loaded_at: float = 0.0
        self._config_loaded: bool = False
        self._used_dynamic_speaker: bool = False
        self._closed: bool = False
        self.session_uid: str = f"web_{uuid.uuid4().hex[:10]}"

        # Turn / cancellation / speculative / browser-playback sync tracking
        self.turn_id: int = 0
        self.active_turn_task: Optional[asyncio.Task] = None
        self.active_cancel_event: Optional[asyncio.Event] = None
        self.ai_spoken_text: str = ""
        self.bg_tasks: dict[str, asyncio.Task] = {}
        self.bg_cancel_events: dict[str, asyncio.Event] = {}
        self._speaking_bg_task_ids: set[str] = set()
        self._internal_tasks: set[asyncio.Task] = set()
        self.pending_confirms: dict[str, tuple[asyncio.Future, str]] = {}
        self.spec_turn: Optional[SpeculativeTurn] = None
        self._pending_promoted_spec: Optional[SpeculativeTurn] = None
        self._active_promoted_spec: Optional[SpeculativeTurn] = None
        self.browser_playing: bool = False
        self.playback_est_end: float = 0.0
        self.playback_ended_at: float = 0.0
        self._playback_watcher_task: Optional[asyncio.Task] = None

        # Audio capture buffers (16kHz float32)
        self.speech_chunks: list[np.ndarray] = []
        self.pre_roll: list[np.ndarray] = []  # last 5 frames (~160ms) before VAD triggers
        self.in_speech: bool = False
        self.speech_ms: int = 0
        self.silence_ms: int = 0
        self.capture_gen: int = 0  # Increments whenever voiced speech arrives
        self.last_eval_silence_ms: int = -1000
        self.last_asr_gen: int = -1
        self.last_asr_text: str = ""
        self.last_asr_lang: str = ""
        self.last_asr_ms: float = 0.0
        self.last_partial_time: float = 0.0
        self.last_barge_check_time: float = 0.0
        self.last_partial_text: str = ""
        self.eval_in_flight: bool = False
        self.pending_end_turn: bool = False

    def _spawn_bg(self, coro: Any) -> asyncio.Task:
        t = asyncio.create_task(coro)
        self._internal_tasks.add(t)
        t.add_done_callback(self._internal_tasks.discard)
        return t

    def _has_active_speech_producer(self) -> bool:
        if self.active_turn_task is not None and not self.active_turn_task.done():
            return True
        return bool(self._speaking_bg_task_ids)

    async def send_json(self, payload: dict[str, Any]) -> None:
        async with self.ws_send_lock:
            try:
                await self.ws.send_text(json.dumps(payload, ensure_ascii=False))
            except Exception:
                pass

    async def send_audio_pcm(self, turn_id: int, pcm_bytes: bytes) -> None:
        if not pcm_bytes or turn_id != self.turn_id:
            return
        if len(pcm_bytes) % 2 == 1:
            pcm_bytes = pcm_bytes[:-1]
            if not pcm_bytes:
                return
        # Track exact unplayed audio horizon in browser ring buffer (24kHz * 2B = 48000 B/s)
        dur_s = len(pcm_bytes) / 48000.0
        now = time.monotonic()
        self.playback_est_end = max(self.playback_est_end, now) + dur_s
        self.browser_playing = True
        header = struct.pack("<I", turn_id)
        async with self.ws_send_lock:
            try:
                await self.ws.send_bytes(header + pcm_bytes)
            except Exception:
                pass

    def _is_actively_speaking(self) -> bool:
        return self.state == "SPEAKING" or self.browser_playing or (time.monotonic() < self.playback_est_end)

    def _cancel_playback_watcher(self) -> None:
        if self._playback_watcher_task and not self._playback_watcher_task.done():
            self._playback_watcher_task.cancel()
        self._playback_watcher_task = None

    def _schedule_playback_watcher(self, tid: int) -> None:
        self._cancel_playback_watcher()

        async def _watch() -> None:
            try:
                while tid == self.turn_id:
                    rem = self.playback_est_end - time.monotonic()
                    if not self.browser_playing and rem <= 0:
                        break
                    # Wait until estimated audio finish (+0.35s network/jitter cushion) or browser callback
                    await asyncio.sleep(min(max(rem + 0.35, 0.2), 1.0))
                    if time.monotonic() >= self.playback_est_end + 0.35:
                        break
                if tid == self.turn_id:
                    self.browser_playing = False
                    self.playback_est_end = 0.0
                    self.playback_ended_at = time.monotonic()
                    if self.state == "SPEAKING" and not self._has_active_speech_producer():
                        await self.set_state("LISTENING" if self.in_speech else "IDLE")
            except asyncio.CancelledError:
                pass

        self._playback_watcher_task = asyncio.create_task(_watch())

    async def set_state(self, new_state: str) -> None:
        if new_state != self.state:
            self.state = new_state
            await self.send_json(
                {
                    "type": "state.change",
                    "state": self.state,
                    "active_tasks": list(self.bg_tasks.keys()),
                }
            )

    @staticmethod
    def _cancel_spec_obj(spec: Optional[SpeculativeTurn]) -> None:
        if spec is None:
            return
        spec.cancel_ev.set()
        spec.promoted_ev.set()  # Unblock any waiting gate so task exits immediately
        if spec.task and not spec.task.done():
            spec.task.cancel()

    def _cancel_speculative(self) -> None:
        spec = self.spec_turn
        self.spec_turn = None
        self._cancel_spec_obj(spec)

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

    async def _ensure_config_loaded(self) -> None:
        if self._config_loaded:
            return
        await self._load_persona_and_conversation(
            conversation_id=self.conversation_id,
            persona_id=self.persona_id,
            update_conv_persona=False,
            create_if_missing=False,
            emit_ready=False,
        )

    async def _verify_user_active(self, db: Any) -> Optional[User]:
        fresh_user = (await db.execute(select(User).where(User.id == self.user.id))).scalar_one_or_none()
        if fresh_user is None or not getattr(fresh_user, "is_active", True):
            self._closed = True
            await self.send_json({"type": "error", "message": "账号已被禁用，连接将断开"})
            try:
                await self.ws.close(code=4403, reason="User account inactive")
            except Exception:
                pass
            return None
        self.user = fresh_user
        return fresh_user

    async def _load_persona_and_conversation(
        self,
        conversation_id: Optional[str] = None,
        persona_id: Optional[str] = None,
        *,
        update_conv_persona: bool = False,
        create_if_missing: bool = False,
        initial_title: Optional[str] = None,
        emit_ready: bool = True,
    ) -> None:
        async with AsyncSessionLocal() as db:
            self.endpoints = await resolve_model_endpoints(db)
            self.embodied_cfg = await resolve_embodied_config(db)
            self._embodied_cfg_loaded_at = time.monotonic()
            if str(self.embodied_cfg.get("speaker_verify_mode") or "off") == "dynamic":
                self._used_dynamic_speaker = True
            llm_cfg = await resolve_user_llm_config(db, self.user)
            if llm_cfg.get("llm_mode") != "local" and llm_cfg.get("base_url"):
                self._spawn_bg(warm_google_connection(llm_cfg["base_url"]))

            conv: Optional[Conversation] = None
            if conversation_id:
                conv = (
                    await db.execute(
                        select(Conversation).where(
                            Conversation.id == conversation_id, Conversation.user_id == self.user.id
                        )
                    )
                ).scalar_one_or_none()

            # Preserve historical conv.persona_id when persona_id is omitted/None!
            target_persona_id = persona_id or (conv.persona_id if conv and conv.persona_id else self.persona_id)
            persona: Optional[Persona] = None
            if target_persona_id:
                persona = (
                    await db.execute(
                        select(Persona).where(Persona.id == target_persona_id, Persona.user_id == self.user.id)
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

            if conv is not None:
                if update_conv_persona and persona and conv.persona_id != persona.id:
                    conv.persona_id = persona.id
                    await db.commit()
                self.conversation_id = conv.id
            elif create_if_missing:
                conv = Conversation(
                    user_id=self.user.id,
                    persona_id=self.persona_id,
                    title=(initial_title or "新全双工对话")[:128],
                )
                db.add(conv)
                await db.commit()
                await db.refresh(conv)
                self.conversation_id = conv.id
            else:
                self.conversation_id = None

        self._config_loaded = True
        if emit_ready:
            await self.send_json(
                {
                    "type": "session.ready",
                    "conversation_id": self.conversation_id,
                    "persona": self.persona_cache,
                    "sample_rate": 24000,
                    "state": self.state,
                }
            )

    async def _asr_transcribe(self, frames: list[np.ndarray]) -> tuple[str, str, float]:
        if not frames:
            return "", "", 0.0
        audio = np.concatenate(frames)
        if len(audio) < 1600:  # < 100ms
            return "", "", 0.0
        pcm16 = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
        url = self.endpoints.get("asr_url", "http://127.0.0.1:8101").rstrip("/") + "/v1/transcribe_pcm"
        # Use auto language detection: only +4ms with CUDA Graph, prevents forced-Chinese '嗯。' hallucination on silence!
        try:
            r = await self.http.post(
                url,
                params={"sample_rate": 16000, "encoding": "int16", "language": "auto"},
                content=pcm16,
                headers={"Content-Type": "application/octet-stream"},
                timeout=15.0,
            )
            if r.status_code == 200:
                d = r.json()
                return (d.get("text") or "").strip(), d.get("language") or "", float(d.get("latency_ms") or 0.0)
        except Exception as exc:
            await self.send_json({"type": "error", "message": f"ASR 服务异常: {str(exc)[:120]}"})
        return "", "", 0.0

    async def _verify_speaker(self, frames: list[np.ndarray]) -> dict[str, Any]:
        """AIRE Acoustic Speaker Verification (static owner voiceprint or dynamic primary-speaker lock, 0 VRAM)."""
        cfg = await self._refresh_embodied_cfg()
        mode = str(cfg.get("speaker_verify_mode") or "off")
        if mode == "off" or not frames:
            return {"accepted": True, "similarity": 1.0, "mode": "off", "latency_ms": 0.0}
        if mode == "dynamic":
            self._used_dynamic_speaker = True
        audio = np.concatenate(frames)
        if len(audio) < 7200:  # < 0.45s
            return {"accepted": True, "similarity": 1.0, "mode": mode, "reason": "too_short", "latency_ms": 0.0}
        if len(audio) > 96000:  # last 6s
            audio = audio[-96000:]
        pcm16 = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
        url = self.endpoints.get("jev_url", "http://127.0.0.1:8103").rstrip("/") + "/v1/speaker/verify"
        threshold = float(cfg.get("speaker_threshold") or 0.48)
        try:
            r = await self.http.post(
                url,
                params={
                    "user_id": self.user.id,
                    "mode": mode,
                    "session_id": self.session_uid,
                    "threshold": threshold,
                    "sample_rate": 16000,
                },
                content=pcm16,
                headers={"Content-Type": "application/octet-stream"},
                timeout=3.0,
            )
            if r.status_code == 200:
                return r.json()
        except Exception:
            pass
        return {"accepted": True, "similarity": 1.0, "mode": mode, "latency_ms": 0.0}

    async def _smart_turn_audio_check(self, frames: list[np.ndarray]) -> tuple[Optional[float], float]:
        """Audio-native prosody/intonation turn completion via Smart Turn v3.2 (~15ms CPU, 0 VRAM)."""
        if not frames:
            return None, 0.0
        audio = np.concatenate(frames)
        if len(audio) < 3200:  # < 200ms
            return None, 0.0
        # Send last <= 8s (matches Smart Turn v3 8-second window)
        if len(audio) > 128000:
            audio = audio[-128000:]
        pcm16 = (np.clip(audio, -1.0, 1.0) * 32767.0).astype(np.int16).tobytes()
        url = self.endpoints.get("jev_url", "http://127.0.0.1:8103").rstrip("/") + "/v1/audio/turn_end"
        try:
            r = await self.http.post(
                url,
                params={"sample_rate": 16000},
                content=pcm16,
                headers={"Content-Type": "application/octet-stream"},
                timeout=3.0,
            )
            if r.status_code == 200:
                d = r.json()
                return float(d.get("probability", 0.5)), float(d.get("latency_ms", 0.0))
        except Exception:
            pass
        return None, 0.0

    async def _jev_evaluate(
        self,
        mode: str,
        user_partial: str,
        silence_ms: int = 0,
        audio_turn_prob: Optional[float] = None,
    ) -> dict[str, Any]:
        jev_cfg = self.persona_cache.get("jev_config") or {}
        async with AsyncSessionLocal() as db:
            kb_count = (
                await db.execute(select(func.count()).select_from(KnowledgeBase).where(KnowledgeBase.user_id == self.user.id))
            ).scalar_one()
            recent_msgs = []
            if self.conversation_id:
                recent_msgs = list(
                    (
                        await db.execute(
                            select(Message)
                            .where(Message.conversation_id == self.conversation_id)
                            .order_by(Message.created_at.desc())
                            .limit(3)
                        )
                    ).scalars().all()
                )
        recent_msgs.reverse()
        recent_str = "\n".join(f"{'用户' if m.role == 'user' else 'AI'}: {m.content[:100]}" for m in recent_msgs)

        pending_desc = ""
        if self.pending_confirms:
            pending_desc = next(iter(self.pending_confirms.values()))[1]

        payload: dict[str, Any] = {
            "mode": mode,
            "user_partial": user_partial,
            "ai_spoken": self.ai_spoken_text[-260:],
            "recent_history": recent_str,
            "silence_ms": silence_ms,
            "has_active_tasks": len(self.bg_tasks) > 0,
            "pending_confirm": len(self.pending_confirms) > 0,
            "pending_confirm_desc": pending_desc,
            "has_kb": kb_count > 0,
            "has_tools": True,
            "persona_barge_in_sensitivity": float(jev_cfg.get("barge_in_sensitivity", 0.55)),
            "persona_pause_patience": float(jev_cfg.get("pause_patience", 0.45)),
        }
        if audio_turn_prob is not None:
            payload["audio_turn_prob"] = audio_turn_prob
        url = self.endpoints.get("jev_url", "http://127.0.0.1:8103").rstrip("/") + "/v1/voice/evaluate"
        try:
            r = await self.http.post(url, json=payload, timeout=10.0)
            if r.status_code == 200:
                res = r.json()
                await self.send_json({"type": "jev.decision", **res, "timestamp": time.time()})
                return res
        except Exception as exc:
            await self.send_json({"type": "error", "message": f"话轮决策服务异常，已回退默认规则: {str(exc)[:100]}"})

        if mode == "speaking":
            action = "YIELD" if len(user_partial) >= 4 else "CONTINUE"
            return {"mode": mode, "resolved": {"action": action}, "latency_ms": 0.0}
        return {"mode": mode, "resolved": {"turn": "RESPOND", "route": "FAST_CHAT"}, "latency_ms": 0.0}

    async def _tts_speak_clause(
        self, text: str, turn_id: int, cancel_event: asyncio.Event, cache_key: Optional[tuple[str, str]] = None
    ) -> float:
        """Stream PCM chunks live from FasterQwen3TTS (/v1/audio/speech_stream, chunk_size=8 -> ~75ms TTFA)."""
        if not self.voice_enabled or not text.strip() or cancel_event.is_set() or turn_id != self.turn_id:
            return 0.0

        # Instant 0ms playback if filler PCM is already cached in memory!
        if cache_key and cache_key in _FILLER_PCM_CACHE:
            _FILLER_PCM_CACHE.move_to_end(cache_key)
            pcm = _FILLER_PCM_CACHE[cache_key]
            t0 = time.perf_counter()
            for off in range(0, len(pcm), 4800):
                if cancel_event.is_set() or turn_id != self.turn_id:
                    break
                await self.send_audio_pcm(turn_id, pcm[off : off + 4800])
            return round((time.perf_counter() - t0) * 1000, 1)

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

        url = self.endpoints.get("tts_url", "http://127.0.0.1:8102").rstrip("/") + "/v1/audio/speech_stream"
        t0 = time.perf_counter()
        ttfa_ms = 0.0
        recorded_chunks: list[bytes] = []
        carry = b""
        try:
            async with self.http.stream("POST", url, json=payload, timeout=45.0) as r:
                if r.status_code != 200:
                    return 0.0
                async for raw_chunk in r.aiter_bytes(chunk_size=4800):
                    if cancel_event.is_set() or turn_id != self.turn_id:
                        break
                    if not raw_chunk:
                        continue
                    data = carry + raw_chunk
                    if len(data) % 2 == 1:
                        carry = data[-1:]
                        data = data[:-1]
                    else:
                        carry = b""
                    if not data:
                        continue
                    if ttfa_ms == 0.0:
                        ttfa_ms = round((time.perf_counter() - t0) * 1000, 1)
                    if cache_key:
                        recorded_chunks.append(data)
                    await self.send_audio_pcm(turn_id, data)
            if cache_key and recorded_chunks and not cancel_event.is_set():
                _FILLER_PCM_CACHE[cache_key] = b"".join(recorded_chunks)
                _FILLER_PCM_CACHE.move_to_end(cache_key)
                while len(_FILLER_PCM_CACHE) > _FILLER_PCM_CACHE_MAX:
                    _FILLER_PCM_CACHE.popitem(last=False)
            return ttfa_ms
        except Exception as exc:
            if not cancel_event.is_set():
                await self.send_json({"type": "error", "message": f"TTS 合成异常: {str(exc)[:120]}"})
        return 0.0

    async def interrupt_playback(self, reason: str = "jev_yield", cancel_bg: bool = False) -> None:
        self._cancel_speculative()
        if self._pending_promoted_spec is not None:
            self._cancel_spec_obj(self._pending_promoted_spec)
            self._pending_promoted_spec = None
        if self._active_promoted_spec is not None:
            self._cancel_spec_obj(self._active_promoted_spec)
            self._active_promoted_spec = None
        self._cancel_playback_watcher()
        self.browser_playing = False
        self.playback_est_end = 0.0
        self.playback_ended_at = time.monotonic()
        self.turn_id += 1
        if self.active_cancel_event:
            self.active_cancel_event.set()
        if self.active_turn_task and not self.active_turn_task.done():
            self.active_turn_task.cancel()
        await self.send_json({"type": "audio.flush", "turn_id": self.turn_id, "reason": reason})
        self.ai_spoken_text = ""

        if cancel_bg:
            for tid, ev in list(self.bg_cancel_events.items()):
                ev.set()
            for tid, t in list(self.bg_tasks.items()):
                if not t.done():
                    t.cancel()
                await self.send_json({"type": "task.update", "task_id": tid, "status": "cancelled"})
            self.bg_tasks.clear()
            self.bg_cancel_events.clear()
            self._speaking_bg_task_ids.clear()

        await self.set_state("LISTENING" if self.in_speech else "IDLE")

    async def _speak_short_notice(self, text: str, cache_filler: bool = False) -> None:
        self.turn_id += 1
        tid = self.turn_id
        cancel_ev = asyncio.Event()
        self.active_cancel_event = cancel_ev
        self.ai_spoken_text = text
        await self.set_state("SPEAKING")
        await self.send_json({"type": "assistant.notice", "turn_id": tid, "text": text})
        vid = self.persona_cache.get("voice_id") or "preset_warm_female"
        ckey = (vid, text) if cache_filler else None
        await self._tts_speak_clause(text, tid, cancel_ev, cache_key=ckey)
        if tid == self.turn_id:
            if self.browser_playing or time.monotonic() < self.playback_est_end - 0.05:
                self._schedule_playback_watcher(tid)
            elif not self.in_speech:
                await self.set_state("IDLE")

    def _reset_capture(self) -> None:
        self.speech_chunks.clear()
        self.in_speech = False
        self.speech_ms = 0
        self.silence_ms = 0
        self.last_eval_silence_ms = -1000
        self.last_asr_gen = -1
        self.last_asr_text = ""
        self.last_partial_text = ""
        self.vad.reset()

    def _start_speculative_llm(self, text: str, capture_gen: int) -> SpeculativeTurn:
        """Start streaming Cloud LLM speculatively in parallel with Jev (zero audio/DB side effects until promoted!)."""
        if self.spec_turn and self.spec_turn.text == text and not self.spec_turn.cancel_ev.is_set():
            return self.spec_turn

        self._cancel_speculative()
        spec = SpeculativeTurn(text=text, capture_gen=capture_gen)
        self.spec_turn = spec

        async def _run_spec() -> None:
            try:
                async with AsyncSessionLocal() as db:
                    conv = (
                        await db.execute(select(Conversation).where(Conversation.id == self.conversation_id))
                    ).scalar_one_or_none()
                    if not conv:
                        return
                    persona = (
                        await db.execute(select(Persona).where(Persona.id == self.persona_id))
                    ).scalar_one_or_none()
                    fresh_user = (
                        await db.execute(select(User).where(User.id == self.user.id))
                    ).scalar_one_or_none()
                    if fresh_user is None or not getattr(fresh_user, "is_active", True):
                        return

                    async def _on_delta(delta: str) -> None:
                        async with spec._drain_lock:
                            if spec.cancel_ev.is_set():
                                return
                            if spec.live_on_delta is not None:
                                await spec.live_on_delta(delta)
                            else:
                                spec.deltas.append(delta)

                    async def _wait_until_promoted() -> bool:
                        await spec.promoted_ev.wait()
                        return not spec.cancel_ev.is_set()

                    async def _on_tool_start(ev: dict[str, Any]) -> None:
                        # Safety gate: NEVER execute any tool before Jev commits the turn!
                        if not await _wait_until_promoted():
                            return
                        if spec.live_on_tool_start:
                            await spec.live_on_tool_start(ev)

                    async def _on_tool_done(ev: dict[str, Any]) -> None:
                        if spec.cancel_ev.is_set():
                            return
                        if spec.live_on_tool_done:
                            await spec.live_on_tool_done(ev)

                    async def _req_confirm(cid: str, tname: str, args: dict[str, Any]) -> bool:
                        if not await _wait_until_promoted():
                            return False
                        if spec.live_request_confirm:
                            return await spec.live_request_confirm(cid, tname, args)
                        return False

                    spec.result = await run_agent_turn(
                        db=db,
                        user=fresh_user,
                        persona=persona,
                        conversation=conv,
                        user_text=text,
                        route="FAST_CHAT",
                        callbacks=AgentCallbacks(
                            on_text_delta=_on_delta,
                            on_tool_start=_on_tool_start,
                            on_tool_done=_on_tool_done,
                            request_confirmation=_req_confirm,
                        ),
                        cancel_event=spec.cancel_ev,
                        is_voice_mode=self.voice_enabled,
                    )
            except asyncio.CancelledError:
                pass
            except Exception as exc:
                spec.error = str(exc)
            finally:
                spec.done_ev.set()

        spec.task = asyncio.create_task(_run_spec())
        return spec

    async def handle_pcm_frame(self, pcm16_bytes: bytes) -> None:
        if self._closed:
            return
        if not self._config_loaded:
            await self._ensure_config_loaded()
        frames = self.vad.process_pcm16(pcm16_bytes)
        now = time.monotonic()
        speaking_now = self._is_actively_speaking()
        in_echo_cooldown = (not speaking_now) and (now - self.playback_ended_at) < 0.22
        # Stricter VAD threshold during AI speaker playback / echo tail to avoid speaker bleed false triggers
        eff_thresh = 0.62 if speaking_now else (0.64 if in_echo_cooldown else self.vad.threshold)

        for prob, frame in frames:
            is_voiced = prob >= eff_thresh
            if is_voiced:
                if not self.in_speech:
                    self.in_speech = True
                    self.speech_chunks = list(self.pre_roll)
                    self.speech_ms = 0
                    self.silence_ms = 0
                    self.last_eval_silence_ms = -1000
                    if self.state == "IDLE" and not speaking_now:
                        await self.set_state("LISTENING")
                # User resumed talking -> instantly abort any speculative pre-listen turn!
                if self.spec_turn is not None:
                    self._cancel_speculative()
                    if self.state == "PRELISTENING":
                        await self.set_state("LISTENING")
                if len(self.speech_chunks) < 750:  # Cap ~24s
                    self.speech_chunks.append(frame)
                self.speech_ms += 32
                self.silence_ms = 0
                self.capture_gen += 1
                self.last_eval_silence_ms = -1000
            else:
                self.pre_roll.append(frame)
                if len(self.pre_roll) > 5:
                    self.pre_roll.pop(0)
                if self.in_speech:
                    if self.silence_ms < 288 and len(self.speech_chunks) < 750:
                        self.speech_chunks.append(frame)
                    self.silence_ms += 32

        # 1) Full-Duplex Barge-In check while AI is SPEAKING (including browser ring buffer!) or THINKING
        if (speaking_now or self.state == "THINKING") and self.in_speech and self.speech_ms >= 384:
            if (now - self.last_barge_check_time) >= 0.42 and not self.eval_in_flight:
                self.last_barge_check_time = now
                self.eval_in_flight = True
                snapshot = list(self.speech_chunks)
                self._spawn_bg(self._evaluate_barge_in(snapshot))
            return

        # Drop stale short echo bursts that finished while AI is still speaking
        if speaking_now and self.in_speech and self.silence_ms >= 320 and self.speech_ms < 384:
            self._reset_capture()
            return

        # 2) Live partial ASR captions while user is actively speaking
        if self.state == "LISTENING" and self.in_speech and self.speech_ms >= 500:
            if self.silence_ms < 160 and (now - self.last_partial_time) >= 0.70 and not self.eval_in_flight:
                self.last_partial_time = now
                snapshot = list(self.speech_chunks)
                self._spawn_bg(self._emit_partial_caption(snapshot))

        # 3) SPECULATIVE PRE-LISTENING ("在 Jev 之前预判聆听") at 220ms silence (polite commit waits for ~450-550ms!)
        if (
            not speaking_now
            and self.state in ("LISTENING", "PRELISTENING")
            and self.in_speech
            and self.speech_ms >= 224
            and self.silence_ms >= 220
        ):
            if not self.eval_in_flight and (self.silence_ms - self.last_eval_silence_ms) >= 200:
                self.last_eval_silence_ms = self.silence_ms
                self.eval_in_flight = True
                snapshot = list(self.speech_chunks)
                sil = self.silence_ms
                gen_id = self.capture_gen
                self._spawn_bg(self._prelisten_and_evaluate(snapshot, sil, gen_id))

        # Discard tiny <224ms coughs/clicks once silence settles
        if not speaking_now and self.in_speech and self.speech_ms < 224 and self.silence_ms >= 480:
            self._reset_capture()
            if self.state in ("LISTENING", "PRELISTENING"):
                await self.set_state("IDLE")

    def _finish_eval_slot(self) -> None:
        if self.pending_end_turn and self.speech_chunks and not self._closed:
            self.pending_end_turn = False
            snapshot = list(self.speech_chunks)
            gen_id = self.capture_gen
            self.eval_in_flight = True
            self._spawn_bg(self._prelisten_and_evaluate(snapshot, silence_ms=2500, capture_gen=gen_id))
        else:
            self.pending_end_turn = False
            self.eval_in_flight = False

    async def _emit_partial_caption(self, snapshot: list[np.ndarray]) -> None:
        text, lang, lat = await self._asr_transcribe(snapshot)
        if text and text != self.last_partial_text and self.in_speech:
            self.last_partial_text = text
            await self.send_json({"type": "asr.partial", "text": text, "language": lang, "latency_ms": lat})

    async def _evaluate_barge_in(self, snapshot: list[np.ndarray]) -> None:
        try:
            # Verify speaker identity BEFORE allowing barge-in / active task cancellation!
            spk_res = await self._verify_speaker(snapshot)
            if not spk_res.get("accepted", True):
                sim_val = float(spk_res.get("similarity", 0.0))
                await self.send_json(
                    {
                        "type": "jev.decision",
                        "mode": "speaking",
                        "resolved": {
                            "action": "CONTINUE",
                            "reason": "speaker_voiceprint_mismatch",
                            "speaker_similarity": sim_val,
                        },
                        "raw": [
                            {
                                "id": "speaker_verify",
                                "choice": "REJECT",
                                "probabilities": {"OWNER": sim_val, "OTHER": round(max(0.0, 1.0 - sim_val), 4)},
                            }
                        ],
                        "latency_ms": float(spk_res.get("latency_ms", 0.0)),
                        "model": "eres2net-speaker",
                        "timestamp": time.time(),
                    }
                )
                if self.silence_ms >= 220:
                    self._reset_capture()
                return

            text, lang, asr_ms = await self._asr_transcribe(snapshot)
            if not text:
                return
            await self.send_json({"type": "asr.partial", "text": text, "language": lang, "latency_ms": asr_ms})
            jev_res = await self._jev_evaluate("speaking", user_partial=text)
            resolved = jev_res.get("resolved") or {}
            action = resolved.get("action", "CONTINUE")
            if action == "YIELD":
                cancel_bg = bool(resolved.get("cancel_task", False))
                # Do not cancel background tasks from an unverified <450ms clip when speaker verification is active
                if spk_res.get("mode") not in (None, "off") and spk_res.get("reason") == "too_short":
                    cancel_bg = False
                await self.interrupt_playback(reason="jev_yield", cancel_bg=cancel_bg)
            else:
                if self.silence_ms >= 220 or len(text) <= 4:
                    self._reset_capture()
        finally:
            self._finish_eval_slot()

    async def _prelisten_and_evaluate(self, snapshot: list[np.ndarray], silence_ms: int, capture_gen: int) -> None:
        """Audio-native Smart Turn v3 gate (~15ms, before ASR!) -> ASR -> parallel Qwen3.5-2B Semantic Gate + Speculative LLM!"""
        released_eval = False
        try:
            await self.set_state("PRELISTENING")

            # Step 1: Audio-native Smart Turn v3 + optional AIRE SpeakerVerifier (~15ms CPU, 0 VRAM, BEFORE waking ASR!)
            (audio_prob, st_ms), spk_res = await asyncio.gather(
                self._smart_turn_audio_check(snapshot),
                self._verify_speaker(snapshot),
            )
            if capture_gen != self.capture_gen:
                await self.set_state("LISTENING")
                return
            # Acoustic Speaker Rejection: ignore non-owner / TV voices before running ASR or LLM!
            if not spk_res.get("accepted", True):
                if max(silence_ms, self.silence_ms) >= 420:
                    self._reset_capture()
                    sim_val = float(spk_res.get("similarity", 0.0))
                    await self.send_json(
                        {
                            "type": "jev.decision",
                            "mode": "listening",
                            "resolved": {
                                "turn": "IGNORE",
                                "engage": "IGNORE",
                                "ignore_reason": "speaker_voiceprint_mismatch",
                                "speaker_similarity": sim_val,
                            },
                            "raw": [
                                {
                                    "id": "speaker_verify",
                                    "choice": "REJECT",
                                    "probabilities": {"OWNER": sim_val, "OTHER": round(max(0.0, 1.0 - sim_val), 4)},
                                }
                            ],
                            "latency_ms": float(spk_res.get("latency_ms", 0.0)),
                            "model": "eres2net-speaker",
                            "timestamp": time.time(),
                        }
                    )
                    await self.send_json({"type": "asr.ignored", "text": "", "reason": "speaker_mismatch"})
                    await self.set_state("IDLE")
                return
            # If user's raw intonation is strongly mid-sentence (<0.22) and silence is brief (<460ms),
            # immediately WAIT in ~15ms without running ASR or Speculative LLM!
            if audio_prob is not None and audio_prob < 0.22 and max(silence_ms, self.silence_ms) < 460:
                await self.send_json(
                    {
                        "type": "jev.decision",
                        "mode": "listening",
                        "resolved": {"turn": "WAIT", "audio_turn_prob": audio_prob, "reason": "smart_turn_mid_sentence"},
                        "raw": [
                            {
                                "id": "smart_turn_audio",
                                "choice": "INCOMPLETE",
                                "probabilities": {"COMPLETE": audio_prob, "INCOMPLETE": round(1.0 - audio_prob, 4)},
                            }
                        ],
                        "latency_ms": st_ms,
                        "model": "smart-turn-v3.2-cpu",
                        "timestamp": time.time(),
                    }
                )
                return

            # Step 2: Reuse ASR text if no new speech arrived since last pre-listen tick (0ms ASR on WAIT->RESPOND!)
            if capture_gen == self.last_asr_gen and self.last_asr_text:
                text, lang, asr_ms = self.last_asr_text, self.last_asr_lang, self.last_asr_ms
            else:
                text, lang, asr_ms = await self._asr_transcribe(snapshot)
                if capture_gen != self.capture_gen:
                    # User kept speaking during ASR -> silently discard!
                    await self.set_state("LISTENING")
                    return
                self.last_asr_gen = capture_gen
                self.last_asr_text = text
                self.last_asr_lang = lang
                self.last_asr_ms = asr_ms
                if text and text != self.last_partial_text:
                    self.last_partial_text = text
                    await self.send_json({"type": "asr.partial", "text": text, "language": lang, "latency_ms": asr_ms})

            if not text:
                if self.silence_ms >= 800:
                    self._reset_capture()
                    await self.set_state("IDLE")
                else:
                    await self.set_state("LISTENING")
                return

            # PARALLEL LAUNCH: start Speculative LLM in parallel with Semantic TurnGate ONLY if pure chat (not filler or tool query)!
            spec: Optional[SpeculativeTurn] = None
            if (
                not self.pending_confirms
                and self.conversation_id
                and len(text) >= 2
                and not _looks_like_pure_filler(text)
                and not _LIVE_TOOL_HINT_RE.search(text)
            ):
                spec = self._start_speculative_llm(text, capture_gen)

            # Use latest real elapsed silence (includes ASR duration) + Smart Turn v3 acoustic prob!
            current_sil = max(silence_ms, self.silence_ms)
            jev_res = await self._jev_evaluate(
                "listening",
                user_partial=text,
                silence_ms=current_sil,
                audio_turn_prob=audio_prob,
            )

            # Re-check: did user resume talking while Jev ran?
            if capture_gen != self.capture_gen:
                self._cancel_speculative()
                await self.set_state("LISTENING")
                return

            resolved = jev_res.get("resolved") or {}
            jev_ms = float(jev_res.get("latency_ms") or 0.0)

            # Voice confirmation of pending high-risk external tool
            confirm_choice = resolved.get("confirm")
            if self.pending_confirms and confirm_choice in ("APPROVE", "REJECT"):
                if (
                    confirm_choice == "APPROVE"
                    and spk_res.get("mode") not in (None, "off")
                    and spk_res.get("reason") == "too_short"
                ):
                    # Security guard: NEVER let an unverified <450ms ("too_short") clip approve high-risk tools!
                    await self.send_json(
                        {
                            "type": "jev.decision",
                            "mode": "listening",
                            "resolved": {
                                "turn": "WAIT",
                                "confirm": "UNVERIFIED_SHORT",
                                "reason": "speaker_clip_too_short_for_confirm",
                            },
                            "timestamp": time.time(),
                        }
                    )
                    if max(silence_ms, self.silence_ms) >= 900:
                        self._reset_capture()
                        await self.set_state("IDLE")
                    else:
                        await self.set_state("PRELISTENING")
                    return
                self._cancel_speculative()
                self._reset_capture()
                await self.send_json({"type": "asr.final", "text": text, "language": lang, "latency_ms": asr_ms})
                cid = next(iter(self.pending_confirms.keys()))
                fut, _ = self.pending_confirms.pop(cid)
                if not fut.done():
                    fut.set_result(confirm_choice == "APPROVE")
                await self.send_json(
                    {"type": "tool.confirm_resolved", "confirm_id": cid, "approved": confirm_choice == "APPROVE", "via": "voice"}
                )
                await self.set_state("IDLE")
                return

            # Jev Rejection ("拒识"): ignore mouth fillers, backchannels, self-talk, ambient noise!
            if resolved.get("turn") == "IGNORE":
                self._cancel_speculative()
                self._reset_capture()
                await self.send_json(
                    {
                        "type": "asr.ignored",
                        "text": text,
                        "reason": resolved.get("ignore_reason", "jev_ignore"),
                    }
                )
                await self.set_state("IDLE")
                return

            if resolved.get("turn") == "WAIT":
                # Keep speculative LLM warm while patiently waiting! If user resumes speaking, handle_pcm_frame cancels it.
                await self.set_state("PRELISTENING")
                return

            # Turn committed -> promote speculative stream or dispatch specialized route!
            self._reset_capture()
            await self.send_json({"type": "asr.final", "text": text, "language": lang, "latency_ms": asr_ms})
            route = resolved.get("route") or "FAST_CHAT"

            if route == "CANCEL_TASK" and self.bg_tasks:
                self._cancel_speculative()
                released_eval = True
                self.pending_end_turn = False
                self.eval_in_flight = False
                await self.interrupt_playback(reason="user_cancel_task", cancel_bg=True)
                await self._speak_short_notice("好的，已经为你取消正在执行的后台任务。", cache_filler=True)
                return

            promoted_spec: Optional[SpeculativeTurn] = None
            if route == "FAST_CHAT" and spec is not None and not spec.cancel_ev.is_set() and spec.text == text:
                promoted_spec = spec
                self.spec_turn = None  # Hand ownership to live turn pipeline (tracked in _pending_promoted_spec)
                self._pending_promoted_spec = promoted_spec
            else:
                self._cancel_speculative()

            # Release eval_in_flight BEFORE dispatch_user_message so barge-in stays active during notices/TTS!
            released_eval = True
            self.pending_end_turn = False
            self.eval_in_flight = False

            await self.dispatch_user_message(
                user_text=text,
                route=route,
                speak_reply=self.voice_enabled,
                asr_ms=asr_ms,
                jev_ms=jev_ms,
                jev_meta=jev_res,
                promoted_spec=promoted_spec,
            )
        finally:
            if not released_eval:
                self._finish_eval_slot()

    async def dispatch_user_message(
        self,
        user_text: str,
        route: str = "FAST_CHAT",
        speak_reply: bool = True,
        attachments: Optional[list[dict[str, str]]] = None,
        asr_ms: float = 0.0,
        jev_ms: float = 0.0,
        jev_meta: Optional[dict[str, Any]] = None,
        promoted_spec: Optional[SpeculativeTurn] = None,
    ) -> None:
        if promoted_spec is not None:
            self._pending_promoted_spec = promoted_spec

        # Re-verify user active status per turn and refresh embodied config (3s TTL)
        async with AsyncSessionLocal() as db:
            fresh_user = await self._verify_user_active(db)
            if fresh_user is None:
                self._cancel_spec_obj(promoted_spec)
                self._pending_promoted_spec = None
                return

        await self._refresh_embodied_cfg()

        if not self.conversation_id:
            await self._load_persona_and_conversation(
                conversation_id=None,
                persona_id=self.persona_id,
                update_conv_persona=False,
                create_if_missing=True,
                initial_title=user_text[:28],
            )

        async with AsyncSessionLocal() as db:
            conv = (
                await db.execute(select(Conversation).where(Conversation.id == self.conversation_id))
            ).scalar_one_or_none()
            if conv and conv.title in ("新对话", "新全双工对话"):
                conv.title = user_text[:28]
            db.add(
                Message(
                    conversation_id=self.conversation_id,
                    user_id=self.user.id,
                    role="user",
                    content=user_text,
                    metadata_json=json.dumps(
                        {"route": route, "asr_ms": asr_ms, "jev_ms": jev_ms, "speculative_hit": promoted_spec is not None},
                        ensure_ascii=False,
                    ),
                )
            )
            await db.commit()

            # 0ms AIRE Fast Home Control fast-path (strictly gated by admin role & ha_call_service tool policy!)
            fast_home = None
            if getattr(fresh_user, "role", None) == "admin":
                persona_obj = (
                    (
                        await db.execute(
                            select(Persona).where(Persona.id == self.persona_id, Persona.user_id == fresh_user.id)
                        )
                    ).scalar_one_or_none()
                    if self.persona_id
                    else None
                )
                avail_tools = await get_available_tools_for_user(db, fresh_user, persona=persona_obj)
                ha_tool = avail_tools.get("ha_call_service")
                if ha_tool is not None and not ha_tool.require_confirm:
                    fast_home = await try_fast_home_control(db, user_text)

            if fast_home and fast_home.get("handled"):
                self._cancel_spec_obj(promoted_spec)
                self._pending_promoted_spec = None
                self._cancel_speculative()
                msg_id = uuid.uuid4().hex
                reply = fast_home["reply"]
                ev = fast_home["tool_event"]
                await self.send_json(
                    {
                        "type": "assistant.start",
                        "message_id": msg_id,
                        "turn_id": self.turn_id + 1,
                        "route": "FAST_HOME",
                    }
                )
                await self.send_json({"type": "tool.start", "message_id": msg_id, **ev})
                await self.send_json({"type": "tool.done", "message_id": msg_id, **ev})
                await self.send_json({"type": "assistant.delta", "message_id": msg_id, "delta": reply})
                await self.send_json(
                    {
                        "type": "assistant.done",
                        "message_id": msg_id,
                        "text": reply,
                        "model": "fast_home_control",
                        "route": "FAST_HOME",
                        "cancelled": False,
                    }
                )
                db.add(
                    Message(
                        id=msg_id,
                        conversation_id=self.conversation_id,
                        user_id=self.user.id,
                        role="assistant",
                        content=reply,
                        metadata_json=json.dumps(
                            {
                                "model": "fast_home_control",
                                "route": "FAST_HOME",
                                "ttft_ms": fast_home["latency_ms"],
                                "tool_events": [ev],
                            },
                            ensure_ascii=False,
                        ),
                    )
                )
                await db.commit()
                if speak_reply:
                    await self._speak_short_notice(reply)
                return

        if route == "AGENT_TOOL":
            self._cancel_spec_obj(promoted_spec)
            self._pending_promoted_spec = None
            self._cancel_speculative()
            if (self.active_turn_task and not self.active_turn_task.done()) or self._is_actively_speaking():
                await self.interrupt_playback(reason="new_tool_turn")

            jev_cfg = self.persona_cache.get("jev_config") or {}
            fillers = jev_cfg.get("fillers") or ["收到，我立刻帮你调用工具处理。"]
            filler_text = random.choice(fillers)
            task_id = f"task_{uuid.uuid4().hex[:8]}"
            cancel_ev = asyncio.Event()
            self.bg_cancel_events[task_id] = cancel_ev
            await self.send_json({"type": "task.update", "task_id": task_id, "status": "running", "query": user_text[:80]})

            if speak_reply:
                self._spawn_bg(self._speak_short_notice(filler_text, cache_filler=True))

            bg = asyncio.create_task(
                self._run_turn_pipeline(
                    user_text=user_text,
                    route=route,
                    speak_reply=speak_reply,
                    attachments=attachments,
                    cancel_ev=cancel_ev,
                    is_background=True,
                    bg_task_id=task_id,
                    asr_ms=asr_ms,
                    jev_ms=jev_ms,
                )
            )
            self.bg_tasks[task_id] = bg
            return

        # Detach promoted_spec before flushing previous turn so interrupt_playback("new_turn") keeps it alive
        if self._pending_promoted_spec is promoted_spec:
            self._pending_promoted_spec = None
        if promoted_spec is not None and promoted_spec.cancel_ev.is_set():
            self._cancel_spec_obj(promoted_spec)
            promoted_spec = None

        if (self.active_turn_task and not self.active_turn_task.done()) or self._is_actively_speaking():
            await self.interrupt_playback(reason="new_turn")

        self.turn_id += 1
        tid = self.turn_id
        cancel_ev = promoted_spec.cancel_ev if promoted_spec else asyncio.Event()
        self.active_cancel_event = cancel_ev
        self._active_promoted_spec = promoted_spec
        self.active_turn_task = asyncio.create_task(
            self._run_turn_pipeline(
                user_text=user_text,
                route=route,
                speak_reply=speak_reply,
                attachments=attachments,
                cancel_ev=cancel_ev,
                turn_id_override=tid,
                is_background=False,
                asr_ms=asr_ms,
                jev_ms=jev_ms,
                promoted_spec=promoted_spec,
            )
        )

    async def _run_turn_pipeline(
        self,
        user_text: str,
        route: str,
        speak_reply: bool,
        attachments: Optional[list[dict[str, str]]],
        cancel_ev: asyncio.Event,
        turn_id_override: Optional[int] = None,
        is_background: bool = False,
        bg_task_id: Optional[str] = None,
        asr_ms: float = 0.0,
        jev_ms: float = 0.0,
        promoted_spec: Optional[SpeculativeTurn] = None,
    ) -> None:
        t_pipe = time.perf_counter()
        msg_id = uuid.uuid4().hex
        splitter = StreamingClauseSplitter()
        tts_queue: asyncio.Queue[Optional[str]] = asyncio.Queue()
        tts_ttfa_ms: list[float] = []

        if not is_background:
            await self.set_state("THINKING")

        turn_ref = {"tid": turn_id_override if turn_id_override is not None else self.turn_id}

        async def _tts_worker() -> None:
            if not speak_reply:
                while await tts_queue.get() is not None:
                    pass
                return
            first = True
            try:
                while True:
                    clause = await tts_queue.get()
                    if clause is None or cancel_ev.is_set():
                        break
                    if first and is_background:
                        # Wait until user stops speaking AND any filler/foreground speech completes!
                        for _ in range(60):
                            if cancel_ev.is_set():
                                break
                            fg_busy = self.active_turn_task is not None and not self.active_turn_task.done()
                            if (not self.in_speech) and (not self._is_actively_speaking()) and (not fg_busy):
                                break
                            await asyncio.sleep(0.15)
                        if cancel_ev.is_set():
                            break
                        self.turn_id += 1
                        turn_ref["tid"] = self.turn_id
                        self.active_cancel_event = cancel_ev
                        if bg_task_id:
                            self._speaking_bg_task_ids.add(bg_task_id)
                    if first:
                        await self.set_state("SPEAKING")
                        first = False
                    else:
                        # Insert a natural 140ms conversational breathing pause between consecutive clauses
                        await self.send_audio_pcm(turn_ref["tid"], bytes(int(24000 * 0.14) * 2))
                    self.ai_spoken_text += clause
                    lat = await self._tts_speak_clause(clause, turn_ref["tid"], cancel_ev)
                    if not tts_ttfa_ms and lat > 0:
                        tts_ttfa_ms.append(lat)
            finally:
                if bg_task_id:
                    self._speaking_bg_task_ids.discard(bg_task_id)

        tts_worker_task = asyncio.create_task(_tts_worker())
        started_assistant = False

        async def on_text_delta(delta: str) -> None:
            nonlocal started_assistant
            if not started_assistant:
                started_assistant = True
                await self.send_json(
                    {
                        "type": "assistant.start",
                        "message_id": msg_id,
                        "turn_id": turn_ref["tid"],
                        "route": route,
                        "task_id": bg_task_id,
                        "speculative_hit": promoted_spec is not None,
                    }
                )
            await self.send_json({"type": "assistant.delta", "message_id": msg_id, "delta": delta})
            if speak_reply and not cancel_ev.is_set():
                for cl in splitter.push(delta):
                    await tts_queue.put(cl)

        async def on_tool_start(ev: dict[str, Any]) -> None:
            await self.send_json({"type": "tool.start", "message_id": msg_id, "task_id": bg_task_id, **ev})

        async def on_tool_done(ev: dict[str, Any]) -> None:
            await self.send_json({"type": "tool.done", "message_id": msg_id, "task_id": bg_task_id, **ev})

        async def request_confirmation(confirm_id: str, tool_name: str, args: dict[str, Any]) -> bool:
            loop = asyncio.get_running_loop()
            fut: asyncio.Future = loop.create_future()
            desc = f"调用外部工具 {tool_name}，参数: {json.dumps(args, ensure_ascii=False)[:180]}"
            self.pending_confirms[confirm_id] = (fut, desc)
            await self.send_json(
                {
                    "type": "tool.confirm_request",
                    "confirm_id": confirm_id,
                    "tool_name": tool_name,
                    "arguments": args,
                    "description": desc,
                }
            )
            if speak_reply:
                await self._speak_short_notice(f"准备调用工具 {tool_name}，请确认是否执行？你可以直接说确认或取消。")
                if not cancel_ev.is_set():
                    self.active_cancel_event = cancel_ev
            try:
                return bool(await asyncio.wait_for(fut, timeout=90.0))
            except Exception:
                return False
            finally:
                self.pending_confirms.pop(confirm_id, None)
                if not cancel_ev.is_set() and (speak_reply or turn_ref["tid"] != self.turn_id):
                    # CRITICAL-3 fix: resync turn_id & active_cancel_event after _speak_short_notice incremented self.turn_id!
                    self.turn_id += 1
                    turn_ref["tid"] = self.turn_id
                    self.active_cancel_event = cancel_ev

        try:
            async with AsyncSessionLocal() as db:
                if promoted_spec is not None:
                    # Seamlessly drain buffered speculative deltas strictly in FIFO order BEFORE live handoff!
                    buffered: list[str] = []
                    async with promoted_spec._drain_lock:
                        buffered = list(promoted_spec.deltas)
                        promoted_spec.deltas.clear()
                        for d in buffered:
                            if cancel_ev.is_set():
                                break
                            await on_text_delta(d)
                        promoted_spec.live_on_delta = on_text_delta
                        promoted_spec.live_on_tool_start = on_tool_start
                        promoted_spec.live_on_tool_done = on_tool_done
                        promoted_spec.live_request_confirm = request_confirmation
                    promoted_spec.promoted_ev.set()
                    await promoted_spec.done_ev.wait()
                    if promoted_spec.error and not cancel_ev.is_set():
                        raise RuntimeError(promoted_spec.error)
                    result = promoted_spec.result or AgentResult(
                        text="".join(buffered), model="speculative", route=route, cancelled=cancel_ev.is_set()
                    )
                    # Measure perceived TTFT from commit moment (can be ~0ms if tokens were already buffered!)
                    perceived_ttft = max(0.0, result.ttft_ms - (t_pipe - promoted_spec.started_at) * 1000)
                    result.ttft_ms = round(perceived_ttft, 1)
                else:
                    conv = (
                        await db.execute(select(Conversation).where(Conversation.id == self.conversation_id))
                    ).scalar_one()
                    persona = (
                        await db.execute(select(Persona).where(Persona.id == self.persona_id))
                    ).scalar_one_or_none()
                    fresh_user = (await db.execute(select(User).where(User.id == self.user.id))).scalar_one()

                    result = await run_agent_turn(
                        db=db,
                        user=fresh_user,
                        persona=persona,
                        conversation=conv,
                        user_text=user_text,
                        route=route,
                        callbacks=AgentCallbacks(
                            on_text_delta=on_text_delta,
                            on_tool_start=on_tool_start,
                            on_tool_done=on_tool_done,
                            request_confirmation=request_confirmation,
                        ),
                        cancel_event=cancel_ev,
                        is_voice_mode=speak_reply,
                        attachments=attachments,
                    )

                if not cancel_ev.is_set():
                    for cl in splitter.flush():
                        await tts_queue.put(cl)
                await tts_queue.put(None)
                await tts_worker_task

                if result.text:
                    db.add(
                        Message(
                            id=msg_id,
                            conversation_id=self.conversation_id,
                            user_id=self.user.id,
                            role="assistant",
                            content=result.text,
                            metadata_json=json.dumps(
                                {
                                    "model": result.model,
                                    "route": result.route,
                                    "ttft_ms": result.ttft_ms,
                                    "tts_ttfa_ms": tts_ttfa_ms[0] if tts_ttfa_ms else 0.0,
                                    "speculative_hit": promoted_spec is not None,
                                    "tool_events": result.tool_events,
                                    "kb_hits": [
                                        {"filename": h.get("filename"), "score": h.get("score")}
                                        for h in result.kb_hits
                                    ],
                                    "cancelled": result.cancelled,
                                },
                                ensure_ascii=False,
                            ),
                        )
                    )
                    await db.commit()

                await self.send_json(
                    {
                        "type": "assistant.done",
                        "message_id": msg_id,
                        "text": result.text,
                        "model": result.model,
                        "route": result.route,
                        "cancelled": result.cancelled,
                        "kb_hits": result.kb_hits,
                    }
                )
                await self.send_json(
                    {
                        "type": "latency.metrics",
                        "asr_ms": round(asr_ms, 1),
                        "jev_ms": round(jev_ms, 1),
                        "llm_ttft_ms": round(result.ttft_ms, 1),
                        "tts_ttfa_ms": round(tts_ttfa_ms[0], 1) if tts_ttfa_ms else 0.0,
                        "e2e_ms": round((time.perf_counter() - t_pipe) * 1000, 1),
                        "speculative_hit": promoted_spec is not None,
                    }
                )

                if result.text and not result.cancelled:
                    self._spawn_bg(
                        extract_memories_background(
                            user_id=self.user.id,
                            persona_id=self.persona_id,
                            conversation_id=self.conversation_id,
                            user_text=user_text,
                            assistant_text=result.text,
                        )
                    )
        except asyncio.CancelledError:
            cancel_ev.set()
            await tts_queue.put(None)
            tts_worker_task.cancel()
        except Exception as exc:
            await tts_queue.put(None)
            if not tts_worker_task.done():
                tts_worker_task.cancel()
            await self.send_json({"type": "error", "message": f"对话执行异常: {str(exc)[:180]}"})
        finally:
            self._cancel_spec_obj(promoted_spec)
            if self._active_promoted_spec is promoted_spec:
                self._active_promoted_spec = None
            if not tts_worker_task.done():
                try:
                    tts_queue.put_nowait(None)
                except Exception:
                    pass
                tts_worker_task.cancel()
            if bg_task_id:
                self.bg_tasks.pop(bg_task_id, None)
                self.bg_cancel_events.pop(bg_task_id, None)
                self._speaking_bg_task_ids.discard(bg_task_id)
                await self.send_json(
                    {
                        "type": "task.update",
                        "task_id": bg_task_id,
                        "status": "cancelled" if cancel_ev.is_set() else "done",
                    }
                )
            if turn_ref["tid"] == self.turn_id:
                if speak_reply and not cancel_ev.is_set() and (
                    self.browser_playing or time.monotonic() < self.playback_est_end - 0.05
                ):
                    # Keep SPEAKING state active until browser speaker ring buffer actually drains!
                    await self.set_state("SPEAKING")
                    self._schedule_playback_watcher(turn_ref["tid"])
                elif not self.in_speech:
                    await self.set_state("IDLE")

    async def _handle_text_send(
        self, content: str, speak: bool, attachments: list[dict[str, str]]
    ) -> None:
        if not self._config_loaded:
            await self._ensure_config_loaded()
        # Run TurnGate + Speculative LLM in parallel for plain chat typed text (skip speculative if tool-intent!)
        spec = (
            self._start_speculative_llm(content, -999)
            if (not attachments and self.conversation_id and not _LIVE_TOOL_HINT_RE.search(content))
            else None
        )
        jev_res = await self._jev_evaluate("listening", user_partial=content, silence_ms=2000)
        route = (jev_res.get("resolved") or {}).get("route") or "FAST_CHAT"
        jev_ms = float(jev_res.get("latency_ms") or 0.0)
        promoted = None
        if route == "FAST_CHAT" and spec is not None and not spec.cancel_ev.is_set():
            promoted = spec
            self.spec_turn = None
            self._pending_promoted_spec = promoted
        else:
            self._cancel_speculative()
        await self.dispatch_user_message(
            user_text=content,
            route=route,
            speak_reply=speak,
            attachments=attachments,
            jev_ms=jev_ms,
            jev_meta=jev_res,
            promoted_spec=promoted,
        )

    async def handle_json_message(self, data: dict[str, Any]) -> None:
        if self._closed:
            return
        mtype = data.get("type")
        if mtype == "session.init":
            self.voice_enabled = bool(data.get("voice_enabled", True))
            await self._load_persona_and_conversation(
                conversation_id=data.get("conversation_id") or None,
                persona_id=data.get("persona_id") or None,
                update_conv_persona=False,
                create_if_missing=False,
            )
        elif mtype == "session.switch_persona":
            new_pid = data.get("persona_id")
            if new_pid and new_pid != self.persona_id:
                await self.interrupt_playback(reason="switch_persona")
                await self._load_persona_and_conversation(
                    conversation_id=self.conversation_id,
                    persona_id=new_pid,
                    update_conv_persona=True,
                    create_if_missing=False,
                )
        elif mtype == "session.switch_conversation":
            new_cid = data.get("conversation_id") or None
            explicit_pid = data.get("persona_id") or None
            if new_cid and new_cid == self.conversation_id and (not explicit_pid or explicit_pid == self.persona_id):
                return
            await self.interrupt_playback(reason="switch_conversation")
            await self._load_persona_and_conversation(
                conversation_id=new_cid,
                persona_id=explicit_pid,
                update_conv_persona=bool(explicit_pid),
                create_if_missing=(new_cid is None),
            )
        elif mtype == "audio.playback_state":
            playing = bool(data.get("playing", False))
            tid = int(data.get("turn_id") or 0)
            if tid == 0 or tid >= self.turn_id:
                if playing:
                    self.browser_playing = True
                elif not self._has_active_speech_producer():
                    self.browser_playing = False
                    self.playback_est_end = 0.0
                    self.playback_ended_at = time.monotonic()
                    self._cancel_playback_watcher()
                    if self.state == "SPEAKING":
                        await self.set_state("LISTENING" if self.in_speech else "IDLE")
        elif mtype == "session.set_voice_enabled":
            self.voice_enabled = bool(data.get("enabled", True))
        elif mtype == "voice.barge_in":
            await self.interrupt_playback(reason="manual_barge_in", cancel_bg=bool(self.bg_tasks))
        elif mtype == "voice.end_turn":
            if self.speech_chunks:
                if self.eval_in_flight:
                    self.pending_end_turn = True
                else:
                    self.eval_in_flight = True
                    self._spawn_bg(
                        self._prelisten_and_evaluate(
                            list(self.speech_chunks), silence_ms=2500, capture_gen=self.capture_gen
                        )
                    )
        elif mtype == "tool.confirm_response":
            cid = str(data.get("confirm_id") or "")
            approved = bool(data.get("approved", False))
            item = self.pending_confirms.pop(cid, None)
            if item and not item[0].done():
                item[0].set_result(approved)
                await self.send_json(
                    {"type": "tool.confirm_resolved", "confirm_id": cid, "approved": approved, "via": "ui"}
                )
        elif mtype == "task.cancel":
            tid = data.get("task_id")
            if tid and tid in self.bg_cancel_events:
                self.bg_cancel_events[tid].set()
                t = self.bg_tasks.get(tid)
                if t and not t.done():
                    t.cancel()
            else:
                await self.interrupt_playback(reason="manual_cancel_tasks", cancel_bg=True)
        elif mtype == "text.send":
            content = (data.get("content") or "").strip()
            if not content:
                return
            self._reset_capture()
            self._cancel_speculative()
            speak = bool(data.get("speak_reply", self.voice_enabled))
            attachments = data.get("attachments") or []
            self._spawn_bg(self._handle_text_send(content, speak, attachments))

    async def run(self) -> None:
        await self.ws.accept()
        try:
            while not self._closed:
                msg = await self.ws.receive()
                if msg.get("type") == "websocket.disconnect":
                    break
                if msg.get("bytes") is not None:
                    await self.handle_pcm_frame(msg["bytes"])
                elif msg.get("text") is not None:
                    try:
                        data = json.loads(msg["text"])
                        await self.handle_json_message(data)
                    except json.JSONDecodeError:
                        pass
        except WebSocketDisconnect:
            pass
        finally:
            self._closed = True
            pending_tasks: list[asyncio.Task] = []
            if self.active_turn_task is not None and not self.active_turn_task.done():
                pending_tasks.append(self.active_turn_task)
            for t in list(self.bg_tasks.values()):
                if not t.done():
                    pending_tasks.append(t)
            await self.interrupt_playback(reason="disconnect", cancel_bg=True)
            for t in list(self._internal_tasks):
                if not t.done():
                    t.cancel()
                    pending_tasks.append(t)
            if pending_tasks:
                try:
                    await asyncio.wait_for(asyncio.gather(*pending_tasks, return_exceptions=True), timeout=2.0)
                except (asyncio.TimeoutError, Exception):
                    pass
            if self._used_dynamic_speaker:
                try:
                    url = self.endpoints.get("jev_url", "http://127.0.0.1:8103").rstrip("/") + "/v1/speaker/reset_dynamic"
                    await self.http.post(url, params={"session_id": self.session_uid}, timeout=1.5)
                except Exception:
                    pass
            await self.http.aclose()

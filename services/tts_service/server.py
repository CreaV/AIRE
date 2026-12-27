"""Ultra-low-latency Qwen3-TTS-12Hz-0.6B-Base service.

Default engine: FasterQwen3TTS GGML/qwentts.cpp CUDA backend (Q4_K_M / Q8_0 quantized
with Flash Attention) -> ~55-73ms TTFA, ~0.08-0.11 RTF (~10-12x real-time), ~2.3GB VRAM,
and ~1s cold startup. Supports seamless fallback to PyTorch CUDA Graphs via TTS_BACKEND=torch.
"""

from __future__ import annotations

import asyncio
import io
import os
import re
import subprocess
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

import numpy as np
import soundfile as sf
import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response, StreamingResponse
from faster_qwen3_tts import FasterQwen3TTS
from pydantic import BaseModel, Field

# Compatibility shim for transformers >= 5.20 (used only when TTS_BACKEND=torch)
try:
    from transformers.models.mimi.modeling_mimi import MimiModel

    for _prop_name in ("upsample", "decoder_transformer"):
        _prop = getattr(MimiModel, _prop_name, None)
        if isinstance(_prop, property) and _prop.fset is None:
            def _make_prop(p_get, name):
                def _fset(self, val):
                    dec = getattr(self, "decoder", None)
                    if dec is not None and hasattr(dec, name):
                        setattr(dec, name, val)
                return property(p_get, _fset)
            setattr(MimiModel, _prop_name, _make_prop(_prop.fget, _prop_name))
except Exception:
    pass

_MODELS_ROOT = Path(os.getenv("AIRE_MODELS_ROOT", "./models"))
_DATA_ROOT = Path(os.getenv("AIRE_DATA_ROOT", "./runtime"))
TTS_MODEL_PATH = os.getenv("TTS_MODEL_PATH", str(_MODELS_ROOT / "Qwen3-TTS-12Hz-0.6B-Base"))
TTS_GGUF_CACHE_DIR = os.getenv(
    "TTS_GGUF_CACHE_DIR", str(_MODELS_ROOT / "Qwen3-TTS-12Hz-0.6B-Base-GGUF")
)
TTS_BACKEND = os.getenv("TTS_BACKEND", "ggml").strip().lower()  # ggml | torch
TTS_GGUF_TALKER_QUANT = os.getenv("TTS_GGUF_TALKER_QUANT", "Q8_0").strip().upper()
TTS_GGUF_CODEC_QUANT = os.getenv("TTS_GGUF_CODEC_QUANT", "Q8_0").strip().upper()
TTS_DEVICE = os.getenv("TTS_DEVICE", "cuda:0")
TTS_VOICES_DIR = Path(
    os.getenv("TTS_VOICES_DIR", str(_DATA_ROOT / "voices"))
)
TTS_HOST = os.getenv("TTS_HOST", "127.0.0.1")
TTS_PORT = int(os.getenv("TTS_PORT", "8102"))
TTS_MAX_SEQ_LEN = int(os.getenv("TTS_MAX_SEQ_LEN", "512"))
TTS_STREAM_CHUNK_SIZE = int(os.getenv("TTS_STREAM_CHUNK_SIZE", "8"))

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
# CRITICAL: keep cudnn.benchmark=False for variable-length streaming Conv1D vocoder
torch.backends.cudnn.benchmark = False

_model: Any = None
_engine_desc: str = "loading"
_infer_lock = asyncio.Lock()
_voice_registry: dict[str, tuple[str, str, bool]] = {}  # voice_id -> (ref_audio_path, ref_text, xvec_only)
_default_sample_rate: int = 24000
_vram_cache_mb: float = 0.0
_vram_cache_ts: float = 0.0
_VRAM_CACHE_TTL_SEC: float = 5.0


def _validate_voice_id(voice_id: str) -> str:
    vid = (voice_id or "").strip()
    if not vid or ".." in vid or "/" in vid or "\\" in vid or "\x00" in vid:
        raise ValueError(f"Invalid voice_id: {voice_id!r}")
    return vid


class PrepareVoiceRequest(BaseModel):
    voice_id: str
    ref_audio_path: str
    ref_text: str = ""
    x_vector_only_mode: bool = False


class SpeechRequest(BaseModel):
    model: str = "Qwen3-TTS-12Hz-0.6B-Base"
    input: str = Field(min_length=1)
    voice: str = "preset_warm_female"
    response_format: str = "pcm"  # pcm | wav
    language: Optional[str] = "auto"
    ref_audio_path: Optional[str] = None
    ref_text: Optional[str] = None
    x_vector_only_mode: bool = False
    max_new_tokens: int = 512
    chunk_size: int = TTS_STREAM_CHUNK_SIZE


def _detect_language(text: str, requested: Optional[str]) -> str:
    if requested and requested.lower() not in ("auto", ""):
        low = requested.lower()
        if low in ("zh", "zh-cn", "chinese"):
            return "Chinese"
        if low in ("en", "en-us", "english"):
            return "English"
        return requested
    if re.search(r"[\u4e00-\u9fff]", text):
        return "Chinese"
    return "English"


def _resolve_voice(
    req_voice: str,
    ref_audio_path: Optional[str],
    ref_text: Optional[str],
    xvec_only: bool,
) -> tuple[str, str, bool]:
    req_voice = _validate_voice_id(req_voice)
    if ref_audio_path and os.path.exists(ref_audio_path):
        rtxt = (ref_text or "").strip()
        use_xvec = xvec_only or (not rtxt)
        _voice_registry[req_voice] = (ref_audio_path, rtxt, use_xvec)
        return ref_audio_path, rtxt, use_xvec

    if req_voice in _voice_registry:
        p, t, xv = _voice_registry[req_voice]
        if os.path.exists(p):
            return p, t, xv

    preset_dir = TTS_VOICES_DIR / "presets"
    wav_path = (preset_dir / f"{req_voice}.wav").resolve()
    if not wav_path.is_relative_to(preset_dir.resolve()):
        raise ValueError(f"Invalid voice_id path traversal: {req_voice!r}")
    if wav_path.exists():
        txt_path = wav_path.with_suffix(".txt")
        rtxt = txt_path.read_text(encoding="utf-8").strip() if txt_path.exists() else ""
        use_xvec = not bool(rtxt)
        _voice_registry[req_voice] = (str(wav_path), rtxt, use_xvec)
        return str(wav_path), rtxt, use_xvec

    if preset_dir.exists():
        for candidate in sorted(preset_dir.glob("*.wav")):
            c_txt = candidate.with_suffix(".txt")
            rtxt = c_txt.read_text(encoding="utf-8").strip() if c_txt.exists() else ""
            return str(candidate), rtxt, (not bool(rtxt))

    raise FileNotFoundError(f"Reference audio not found for voice '{req_voice}'")


def _estimate_max_tokens(text: str, requested: int) -> int:
    """Cap max_new_tokens proportionally to clause length so EOS never runs away into 10-40s silence."""
    cjk = len(re.findall(r"[\u4e00-\u9fff]", text))
    latin_words = len(re.findall(r"[A-Za-z0-9]+", text))
    eff_units = cjk + latin_words * 1.6
    # 12.5 Hz codec: normal ~3.5-4.0 chars/s -> ~3.5 tokens/char; 7.5x + 48 gives >2x generous headroom
    dynamic_cap = int(eff_units * 7.5) + 48
    return max(64, min(int(requested or 512), dynamic_cap))


def _float_to_pcm16(
    wav: np.ndarray,
    fade_in: bool = False,
    fade_out: bool = False,
    fade_edges: bool = False,
) -> bytes:
    arr = np.asarray(wav, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return b""
    # Uniform gentle headroom (no per-chunk gain pumping)
    arr = np.clip(arr * 0.94, -1.0, 1.0)
    do_in = fade_in or fade_edges
    do_out = fade_out or fade_edges
    if do_in or do_out:
        arr = arr.copy()
        if do_in:
            n = min(96, arr.size // 4)  # 4ms cosine fade-in
            if n > 1:
                arr[:n] *= 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, n, dtype=np.float32)))
        if do_out:
            n = min(120, arr.size // 4)  # 5ms cosine fade-out
            if n > 1:
                arr[-n:] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, n, dtype=np.float32)))
    return (arr * 32767.0).astype(np.int16).tobytes()


def _proc_vram_mb() -> float:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            text=True,
            timeout=2.0,
        )
        pid = str(os.getpid())
        for line in out.strip().splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) == 2 and parts[0] == pid:
                return float(parts[1])
    except Exception:
        pass
    if torch.cuda.is_available():
        return round(torch.cuda.memory_reserved() / 1024 / 1024, 1)
    return 0.0


def _prewarm_voice_sync(
    voice_id: str,
    ref_audio_path: str,
    ref_text: str,
    xvec_only: bool,
    full_warmup: bool = False,
) -> None:
    assert _model is not None
    _voice_registry[voice_id] = (ref_audio_path, ref_text, xvec_only or (not ref_text))
    gen = _model.generate_voice_clone_streaming(
        text="你好，语音引擎预热完成。" if full_warmup else "你好。",
        language="Chinese",
        ref_audio=ref_audio_path,
        ref_text=ref_text,
        xvec_only=xvec_only or (not ref_text),
        chunk_size=TTS_STREAM_CHUNK_SIZE,
        max_new_tokens=24 if full_warmup else 8,
    )
    for _ in gen:
        if not full_warmup:
            break


def _synthesize_full_sync(req: SpeechRequest) -> tuple[np.ndarray, int]:
    global _default_sample_rate
    assert _model is not None
    ref_path, ref_text, use_xvec = _resolve_voice(
        req.voice, req.ref_audio_path, req.ref_text, req.x_vector_only_mode
    )
    lang = _detect_language(req.input, req.language)
    wavs, sr = _model.generate_voice_clone(
        text=req.input,
        language=lang,
        ref_audio=ref_path,
        ref_text=ref_text,
        xvec_only=use_xvec,
        max_new_tokens=req.max_new_tokens,
    )
    _default_sample_rate = int(sr)
    return np.asarray(wavs[0], dtype=np.float32).reshape(-1), int(sr)


def _load_tts_model() -> tuple[Any, str]:
    if TTS_BACKEND in ("ggml", "qwentts"):
        try:
            from qwentts_cpp import resolve_gguf_paths

            ref_cache = TTS_VOICES_DIR / "ggml_cache"
            ref_cache.mkdir(parents=True, exist_ok=True)
            talker_path, _ = resolve_gguf_paths(
                "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
                quant=TTS_GGUF_TALKER_QUANT,
                cache_dir=TTS_GGUF_CACHE_DIR,
                local_files_only=True,
            )
            _, codec_path = resolve_gguf_paths(
                "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
                quant=TTS_GGUF_CODEC_QUANT,
                cache_dir=TTS_GGUF_CACHE_DIR,
                local_files_only=True,
            )
            m = FasterQwen3TTS.from_pretrained(
                "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
                backend="ggml",
                gguf_talker_path=talker_path,
                gguf_codec_path=codec_path,
                qwentts_use_fa=True,
                qwentts_ref_cache_dir=ref_cache,
            )
            desc = f"faster-qwen3-tts-ggml (CUDA FA, talker={TTS_GGUF_TALKER_QUANT}, codec={TTS_GGUF_CODEC_QUANT})"
            return m, desc
        except Exception as exc:
            print(f"[TTS-FAST] GGML backend unavailable ({exc}); falling back to PyTorch CUDA Graphs", flush=True)

    dtype = torch.bfloat16 if TTS_DEVICE.startswith("cuda") else torch.float32
    m = FasterQwen3TTS.from_pretrained(
        TTS_MODEL_PATH,
        device=TTS_DEVICE,
        dtype=dtype,
        attn_implementation="sdpa",
        max_seq_len=TTS_MAX_SEQ_LEN,
    )
    return m, f"faster-qwen3-tts-torch (CUDA Graphs, max_seq_len={TTS_MAX_SEQ_LEN})"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _model, _engine_desc
    print(f"[TTS-FAST] Loading backend={TTS_BACKEND} ...", flush=True)
    t0 = time.perf_counter()
    _model, _engine_desc = _load_tts_model()

    preset_dir = TTS_VOICES_DIR / "presets"
    if preset_dir.exists():
        for idx, wav_file in enumerate(sorted(preset_dir.glob("*.wav"))):
            vid = wav_file.stem
            txt_file = wav_file.with_suffix(".txt")
            rtxt = txt_file.read_text(encoding="utf-8").strip() if txt_file.exists() else ""
            try:
                _prewarm_voice_sync(vid, str(wav_file), rtxt, False, full_warmup=(idx == 0))
                print(f"[TTS-FAST] Pre-cached voice: {vid}", flush=True)
            except Exception as exc:
                print(f"[TTS-FAST] Warn pre-caching {vid}: {exc}", flush=True)
    else:
        _model.warmup()
    print(f"[TTS-FAST] Ready [{_engine_desc}] in {time.perf_counter() - t0:.2f}s", flush=True)
    yield


app = FastAPI(title="FasterQwen3-TTS-12Hz-0.6B-Base Service", lifespan=lifespan)


async def _get_vram_mb_cached() -> float:
    global _vram_cache_mb, _vram_cache_ts
    now = time.monotonic()
    if _vram_cache_ts > 0.0 and (now - _vram_cache_ts) < _VRAM_CACHE_TTL_SEC:
        return _vram_cache_mb
    val = await asyncio.to_thread(_proc_vram_mb)
    _vram_cache_mb = val
    _vram_cache_ts = time.monotonic()
    return val


@app.get("/health")
async def health():
    vram_mb = await _get_vram_mb_cached()
    return {
        "status": "ok" if _model is not None else "loading",
        "engine": _engine_desc,
        "model": os.path.basename(TTS_MODEL_PATH),
        "device": TTS_DEVICE,
        "sample_rate": _default_sample_rate,
        "cached_voices": list(_voice_registry.keys()),
        "vram_allocated_mb": vram_mb,
        "vram_reserved_mb": vram_mb,
    }


@app.post("/v1/voices/prepare")
async def prepare_voice(req: PrepareVoiceRequest):
    if _model is None:
        raise HTTPException(status_code=503, detail="TTS model not ready")
    try:
        vid = _validate_voice_id(req.voice_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not os.path.exists(req.ref_audio_path):
        raise HTTPException(status_code=404, detail="Reference audio file not found")
    t0 = time.perf_counter()
    async with _infer_lock:
        await asyncio.to_thread(
            _prewarm_voice_sync,
            vid,
            req.ref_audio_path,
            req.ref_text.strip(),
            req.x_vector_only_mode,
        )
    return {
        "status": "cached",
        "voice_id": vid,
        "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
    }


@app.delete("/v1/voices/{voice_id}")
async def evict_voice(voice_id: str):
    try:
        vid = _validate_voice_id(voice_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    existed = _voice_registry.pop(vid, None) is not None
    return {"status": "evicted", "removed": 1 if existed else 0}


@app.post("/v1/audio/speech")
async def audio_speech(req: SpeechRequest):
    if _model is None:
        raise HTTPException(status_code=503, detail="TTS model not ready")
    t0 = time.perf_counter()
    try:
        _validate_voice_id(req.voice)
        async with _infer_lock:
            wav, sr = await asyncio.to_thread(_synthesize_full_sync, req)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    latency_ms = round((time.perf_counter() - t0) * 1000, 1)

    if req.response_format == "wav":
        buf = io.BytesIO()
        sf.write(buf, wav, sr, format="WAV", subtype="PCM_16")
        return Response(
            content=buf.getvalue(),
            media_type="audio/wav",
            headers={"X-Sample-Rate": str(sr), "X-Latency-Ms": str(latency_ms)},
        )

    pcm_bytes = _float_to_pcm16(wav, fade_edges=True)
    return Response(
        content=pcm_bytes,
        media_type="application/octet-stream",
        headers={
            "X-Sample-Rate": str(sr),
            "X-Channels": "1",
            "X-Sample-Width": "2",
            "X-Latency-Ms": str(latency_ms),
        },
    )


@app.post("/v1/audio/speech_stream")
async def audio_speech_stream(req: SpeechRequest, http_request: Request):
    """True frame-streaming PCM endpoint (~55-73ms TTFA via GGML CUDA FA)."""
    if _model is None:
        raise HTTPException(status_code=503, detail="TTS model not ready")
    try:
        ref_path, ref_text, use_xvec = _resolve_voice(
            req.voice, req.ref_audio_path, req.ref_text, req.x_vector_only_mode
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    lang = _detect_language(req.input, req.language)
    chunk_size = max(4, min(int(req.chunk_size or TTS_STREAM_CHUNK_SIZE), 16))
    eff_max_tokens = _estimate_max_tokens(req.input, req.max_new_tokens)

    async def _gen():
        global _default_sample_rate
        loop = asyncio.get_running_loop()
        q: asyncio.Queue[Optional[bytes]] = asyncio.Queue(maxsize=24)
        stop_ev = threading.Event()

        def _put_chunk(item: Optional[bytes]) -> bool:
            """Put PCM chunk onto asyncio queue using short 0.25s timeouts so barge-in never freezes _infer_lock."""
            while not stop_ev.is_set():
                fut = asyncio.run_coroutine_threadsafe(
                    asyncio.wait_for(q.put(item), timeout=0.25),
                    loop,
                )
                try:
                    fut.result(timeout=0.5)
                    return True
                except (asyncio.TimeoutError, TimeoutError):
                    continue
                except Exception:
                    return False
            return False

        def _producer() -> None:
            try:
                assert _model is not None
                first_chunk = True
                seen_speech = False
                trailing_sil_samples = 0
                prev_chunk: Optional[np.ndarray] = None

                for audio_chunk, sr, _timing in _model.generate_voice_clone_streaming(
                    text=req.input,
                    language=lang,
                    ref_audio=ref_path,
                    ref_text=ref_text,
                    xvec_only=use_xvec,
                    chunk_size=chunk_size,
                    max_new_tokens=eff_max_tokens,
                ):
                    if stop_ev.is_set():
                        break
                    _default_sample_rate = int(sr)
                    arr = np.asarray(audio_chunk, dtype=np.float32).reshape(-1)
                    if arr.size == 0:
                        continue
                    rms = float(np.sqrt(np.mean(arr * arr)))
                    if rms >= 0.012:
                        seen_speech = True
                        trailing_sil_samples = 0
                    elif seen_speech and rms < 0.004:
                        trailing_sil_samples += arr.size
                        # Stop early if >0.45s of trailing dead air occurs after speech
                        if trailing_sil_samples > int(sr * 0.45):
                            break

                    # Emit previous buffered chunk immediately (1-chunk lookahead only on tail -> 0ms TTFA penalty!)
                    if first_chunk:
                        pcm = _float_to_pcm16(arr, fade_in=True, fade_out=False)
                        first_chunk = False
                        if pcm and not _put_chunk(pcm):
                            break
                    else:
                        if prev_chunk is not None:
                            pcm = _float_to_pcm16(prev_chunk, fade_in=False, fade_out=False)
                            if pcm and not _put_chunk(pcm):
                                break
                        prev_chunk = arr

                if prev_chunk is not None and not stop_ev.is_set():
                    pcm = _float_to_pcm16(prev_chunk, fade_in=False, fade_out=True)
                    if pcm:
                        _put_chunk(pcm)
            except Exception as exc:
                print(f"[TTS-FAST] stream error: {exc}", flush=True)
            finally:
                if not stop_ev.is_set():
                    _put_chunk(None)
                else:
                    def _drain_and_eof() -> None:
                        while not q.empty():
                            try:
                                q.get_nowait()
                            except asyncio.QueueEmpty:
                                break
                        try:
                            q.put_nowait(None)
                        except asyncio.QueueFull:
                            pass

                    try:
                        loop.call_soon_threadsafe(_drain_and_eof)
                    except Exception:
                        pass

        async with _infer_lock:
            if await http_request.is_disconnected():
                return
            prod_task = asyncio.create_task(asyncio.to_thread(_producer))
            try:
                while True:
                    chunk = await q.get()
                    if chunk is None:
                        break
                    if await http_request.is_disconnected():
                        stop_ev.set()
                        break
                    yield chunk
            finally:
                stop_ev.set()
                while not q.empty():
                    try:
                        q.get_nowait()
                    except asyncio.QueueEmpty:
                        break
                await prod_task

    return StreamingResponse(
        _gen(),
        media_type="application/octet-stream",
        headers={
            "X-Sample-Rate": str(_default_sample_rate),
            "X-Channels": "1",
            "X-Sample-Width": "2",
        },
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=TTS_HOST, port=TTS_PORT, log_level="info")

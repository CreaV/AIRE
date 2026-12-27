"""Local Qwen3-ASR-0.6B OpenAI-compatible & low-latency PCM HTTP service.

Accelerated with StaticCache + torch.compile(mode='reduce-overhead') CUDA Graph decoding
and optional torchao INT8 weight-only quantization (~65-75ms latency, ~1.2-1.6GB VRAM).
"""

from __future__ import annotations

import asyncio
import gc
import io
import os
import subprocess
import time
from contextlib import asynccontextmanager
from typing import Any, Optional

import numpy as np
import soundfile as sf
import torch
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import PlainTextResponse
from qwen_asr import Qwen3ASRModel
from qwen_asr.inference.utils import parse_asr_output
from scipy.signal import resample_poly
from transformers import StaticCache

_MODELS_ROOT = os.getenv("AIRE_MODELS_ROOT", "./models")
ASR_MODEL_PATH = os.getenv("ASR_MODEL_PATH", os.path.join(_MODELS_ROOT, "Qwen3-ASR-0.6B"))
ASR_DEVICE = os.getenv("ASR_DEVICE", "cuda:0")
ASR_HOST = os.getenv("ASR_HOST", "127.0.0.1")
ASR_PORT = int(os.getenv("ASR_PORT", "8101"))
ASR_QUANT = os.getenv("ASR_QUANT", "int8").strip().lower()  # int8 | none
ASR_FAST_DECODE = os.getenv("ASR_FAST_DECODE", "1").strip().lower() not in ("0", "false", "no")
ASR_MAX_NEW_TOKENS = int(os.getenv("ASR_MAX_NEW_TOKENS", "128"))
ASR_MAX_CACHE_LEN = int(os.getenv("ASR_MAX_CACHE_LEN", "512"))

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = False

EOS_TOKEN_IDS = {151645, 151643}

LANG_MAP = {
    "zh": "Chinese",
    "zh-cn": "Chinese",
    "chinese": "Chinese",
    "en": "English",
    "en-us": "English",
    "english": "English",
    "ja": "Japanese",
    "ko": "Korean",
    "auto": None,
    "": None,
}

_model: Optional[Qwen3ASRModel] = None
_static_cache: Optional[StaticCache] = None
_compiled_decode_step: Any = None
_cpos_buf: Optional[torch.Tensor] = None
_pids_buf: Optional[torch.Tensor] = None
_engine_desc: str = "loading"
_infer_lock = asyncio.Lock()

MAX_AUDIO_BODY_BYTES = 15 * 1024 * 1024  # 15 MB
_vram_cache: tuple[float, float] = (0.0, 0.0)
_vram_cache_ts: float = 0.0
_VRAM_CACHE_TTL_SEC: float = 5.0


def _proc_vram_sync() -> tuple[float, float]:
    if torch.cuda.is_available():
        alloc = round(torch.cuda.memory_allocated() / 1024 / 1024, 1)
        res = round(torch.cuda.memory_reserved() / 1024 / 1024, 1)
        return alloc, res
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
                val = float(parts[1])
                return val, val
    except Exception:
        pass
    return 0.0, 0.0


async def _get_vram_cached() -> tuple[float, float]:
    global _vram_cache, _vram_cache_ts
    now = time.monotonic()
    if _vram_cache_ts > 0.0 and (now - _vram_cache_ts) < _VRAM_CACHE_TTL_SEC:
        return _vram_cache
    val = await asyncio.to_thread(_proc_vram_sync)
    _vram_cache = val
    _vram_cache_ts = time.monotonic()
    return val


def _normalize_language(language: Optional[str]) -> Optional[str]:
    if not language:
        return None
    key = language.strip().lower()
    return LANG_MAP.get(key, language.strip())


def _resample_to_16k(audio: np.ndarray, sr: int) -> np.ndarray:
    sr = int(sr)
    if not (8000 <= sr <= 96000):
        raise ValueError(f"sample_rate must be between 8000 and 96000, got {sr}")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = audio.astype(np.float32, copy=False)
    if sr == 16000 or audio.size <= 1:
        return audio
    gcd = int(np.gcd(sr, 16000))
    up = 16000 // gcd
    down = sr // gcd
    if max(up, down) > 1000:
        # Guard prime/pathological sample rates (e.g. 44101) from exploding polyphase FIR memory
        n16 = max(1, int(round(audio.size * 16000 / sr)))
        return np.interp(
            np.linspace(0.0, 1.0, n16, endpoint=False),
            np.linspace(0.0, 1.0, audio.size, endpoint=False),
            audio,
        ).astype(np.float32)
    return resample_poly(audio, up, down).astype(np.float32)


def _decode_pcm_and_resample(raw: bytes, sample_rate: int, encoding: str) -> np.ndarray:
    if encoding == "int16":
        if len(raw) % 2 != 0:
            raw = raw[:-1]
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif encoding == "float32":
        if len(raw) % 4 != 0:
            raw = raw[: len(raw) - (len(raw) % 4)]
        arr = np.frombuffer(raw, dtype=np.float32).copy()
    else:
        raise ValueError(f"Unsupported encoding: {encoding}")
    return _resample_to_16k(arr, sample_rate)


def _decode_audio_bytes(raw: bytes) -> tuple[np.ndarray, int]:
    try:
        data, sr = sf.read(io.BytesIO(raw), dtype="float32")
        return _resample_to_16k(data, int(sr)), 16000
    except Exception:
        try:
            proc = subprocess.run(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                    "pipe:0",
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    "-f",
                    "f32le",
                    "pipe:1",
                ],
                input=raw,
                capture_output=True,
                check=False,
                timeout=20.0,
            )
        except subprocess.TimeoutExpired as exc:
            raise ValueError("Audio decode via ffmpeg timed out") from exc
        if proc.returncode != 0 or not proc.stdout:
            raise ValueError(
                f"Unable to decode audio payload: {proc.stderr.decode(errors='ignore')[:200]}"
            )
        arr = np.frombuffer(proc.stdout, dtype=np.float32).copy()
        return arr, 16000


def _transcribe_fast_sync(audio_16k: np.ndarray, norm_lang: Optional[str]) -> Optional[tuple[str, str]]:
    """Compiled StaticCache + CUDA Graph greedy decoder (~65-75ms)."""
    if _model is None or _static_cache is None or _compiled_decode_step is None:
        return None
    assert _cpos_buf is not None and _pids_buf is not None
    thinker = _model.model.thinker
    prompt = _model._build_text_prompt(context="", force_language=norm_lang)
    inputs = _model.processor(text=[prompt], audio=[audio_16k], return_tensors="pt", padding=True)
    seq_len = int(inputs["input_ids"].shape[1])
    if seq_len + ASR_MAX_NEW_TOKENS >= ASR_MAX_CACHE_LEN:
        return None  # Fallback to standard generate for unusually long >25s clips

    inputs = inputs.to(thinker.device).to(thinker.dtype)
    with torch.inference_mode():
        _static_cache.reset()
        cpos_pref = torch.arange(seq_len, device=thinker.device, dtype=torch.long)
        out = thinker(
            **inputs,
            past_key_values=_static_cache,
            cache_position=cpos_pref,
            use_cache=True,
        )
        next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        gen_ids = [int(next_tok.item())]
        cur = seq_len
        for _ in range(ASR_MAX_NEW_TOKENS - 1):
            if gen_ids[-1] in EOS_TOKEN_IDS or cur >= ASR_MAX_CACHE_LEN - 1:
                break
            _cpos_buf.fill_(cur)
            _pids_buf.fill_(cur)
            torch.compiler.cudagraph_mark_step_begin()
            next_tok = _compiled_decode_step(next_tok, _cpos_buf, _pids_buf).clone()
            gen_ids.append(int(next_tok.item()))
            cur += 1

    clean_ids = [tid for tid in gen_ids if tid not in EOS_TOKEN_IDS]
    raw_text = _model.processor.tokenizer.decode(clean_ids, skip_special_tokens=True)
    lang, text = parse_asr_output(raw_text, user_language=norm_lang)
    return text.strip(), lang.strip()


def _transcribe_sync(audio_16k: np.ndarray, language: Optional[str]) -> tuple[str, str]:
    assert _model is not None
    if len(audio_16k) < 160:  # < 10ms
        return "", ""
    # Energy gate: reject pure silence / ultra-low mic hiss in 0.1ms (prevents Qwen3-ASR '嗯。' hallucination!)
    rms = float(np.sqrt(np.mean(audio_16k * audio_16k)))
    if rms < 0.006:
        return "", ""
    # Cap single utterance to 25s to guarantee bounded VRAM usage
    if len(audio_16k) > 16000 * 25:
        audio_16k = audio_16k[-(16000 * 25) :]
    norm_lang = _normalize_language(language)

    if ASR_FAST_DECODE and _compiled_decode_step is not None:
        fast_out = _transcribe_fast_sync(audio_16k, norm_lang)
        if fast_out is not None:
            return fast_out

    with torch.inference_mode():
        results = _model.transcribe(
            audio=(audio_16k, 16000),
            language=norm_lang,
        )
    if torch.cuda.is_available() and torch.cuda.memory_reserved() > 2100 * 1024 * 1024:
        torch.cuda.empty_cache()
    if not results:
        return "", ""
    item = results[0]
    text = (getattr(item, "text", "") or "").strip()
    lang = (getattr(item, "language", "") or "").strip()
    return text, lang


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _model, _static_cache, _compiled_decode_step, _cpos_buf, _pids_buf, _engine_desc
    print(f"[ASR] Loading {ASR_MODEL_PATH} on {ASR_DEVICE} (quant={ASR_QUANT}, fast={ASR_FAST_DECODE}) ...", flush=True)
    t0 = time.perf_counter()
    dtype = torch.bfloat16 if ASR_DEVICE.startswith("cuda") else torch.float32
    _model = Qwen3ASRModel.from_pretrained(
        ASR_MODEL_PATH,
        dtype=dtype,
        device_map=ASR_DEVICE,
        attn_implementation="sdpa",
        max_new_tokens=ASR_MAX_NEW_TOKENS,
    )
    thinker = _model.model.thinker
    thinker.eval()

    quant_tag = "BF16"
    if ASR_QUANT == "int8" and ASR_DEVICE.startswith("cuda"):
        try:
            from torchao.quantization import Int8WeightOnlyConfig, quantize_

            quantize_(thinker.model.layers, Int8WeightOnlyConfig())
            quantize_(thinker.audio_tower.layers, Int8WeightOnlyConfig())
            quant_tag = "INT8-WO"
            gc.collect()
            torch.cuda.empty_cache()
            print("[ASR] Applied torchao INT8 weight-only quantization to thinker & audio_tower", flush=True)
        except Exception as exc:
            print(f"[ASR] Warn INT8 quantization skipped ({exc}); using BF16", flush=True)

    if ASR_FAST_DECODE and ASR_DEVICE.startswith("cuda"):
        _static_cache = StaticCache(
            config=thinker.config.text_config,
            max_batch_size=1,
            max_cache_len=ASR_MAX_CACHE_LEN,
            device=thinker.device,
            dtype=dtype,
        )
        _cpos_buf = torch.zeros((1,), device=thinker.device, dtype=torch.long)
        _pids_buf = torch.zeros((3, 1, 1), device=thinker.device, dtype=torch.long)

        def _decode_one(tok_id: torch.Tensor, cache_pos: torch.Tensor, pos_ids: torch.Tensor) -> torch.Tensor:
            o = thinker(
                input_ids=tok_id,
                position_ids=pos_ids,
                cache_position=cache_pos,
                past_key_values=_static_cache,
                use_cache=True,
            )
            return o.logits[:, -1, :].argmax(dim=-1, keepdim=True)

        _compiled_decode_step = torch.compile(_decode_one, mode="reduce-overhead", fullgraph=False)
        _engine_desc = f"qwen3-asr ({quant_tag} + StaticCache + CUDA Graph)"
        # Warmup 3 passes with non-silent waveform so energy gate doesn't skip torch.compile + CUDA Graph capture!
        t_axis = np.linspace(0.0, 1.0, 16000, dtype=np.float32)
        dummy = (0.04 * np.sin(2.0 * np.pi * 440.0 * t_axis)).astype(np.float32)
        for _ in range(3):
            _transcribe_sync(dummy, "auto")
        gc.collect()
        torch.cuda.empty_cache()
    else:
        _engine_desc = f"qwen3-asr ({quant_tag} eager)"
        t_axis = np.linspace(0.0, 0.5, 8000, dtype=np.float32)
        _transcribe_sync((0.04 * np.sin(2.0 * np.pi * 440.0 * t_axis)).astype(np.float32), "auto")

    print(f"[ASR] Ready [{_engine_desc}] in {time.perf_counter() - t0:.2f}s", flush=True)
    yield


app = FastAPI(title="Qwen3-ASR-0.6B Service", lifespan=lifespan)


@app.get("/health")
async def health():
    vram_alloc, vram_res = await _get_vram_cached()
    return {
        "status": "ok" if _model is not None else "loading",
        "engine": _engine_desc,
        "model": os.path.basename(ASR_MODEL_PATH),
        "device": ASR_DEVICE,
        "vram_allocated_mb": vram_alloc,
        "vram_reserved_mb": vram_res,
    }


@app.post("/v1/audio/transcriptions")
async def openai_transcriptions(
    file: UploadFile = File(...),
    model: str = Form(default="Qwen3-ASR-0.6B"),
    language: Optional[str] = Form(default=None),
    response_format: str = Form(default="json"),
):
    if _model is None:
        raise HTTPException(status_code=503, detail="ASR model not ready")
    raw = await file.read()
    if len(raw) > MAX_AUDIO_BODY_BYTES:
        raise HTTPException(status_code=413, detail="Audio payload exceeds 15MB limit")
    try:
        audio_16k, _ = await asyncio.to_thread(_decode_audio_bytes, raw)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    t0 = time.perf_counter()
    async with _infer_lock:
        text, detected_lang = await asyncio.to_thread(_transcribe_sync, audio_16k, language)
    latency_ms = round((time.perf_counter() - t0) * 1000, 1)
    if response_format == "text":
        return PlainTextResponse(content=text)
    return {
        "text": text,
        "language": detected_lang,
        "model": model,
        "latency_ms": latency_ms,
    }


@app.post("/v1/transcribe_pcm")
async def transcribe_pcm(
    request: Request,
    sample_rate: int = Query(default=16000),
    encoding: str = Query(default="int16"),
    language: Optional[str] = Query(default=None),
):
    if not (8000 <= sample_rate <= 96000):
        raise HTTPException(status_code=400, detail="sample_rate must be between 8000 and 96000")
    if encoding not in ("int16", "float32"):
        raise HTTPException(status_code=400, detail=f"Unsupported encoding: {encoding}")
    if _model is None:
        raise HTTPException(status_code=503, detail="ASR model not ready")
    raw = await request.body()
    if len(raw) > MAX_AUDIO_BODY_BYTES:
        raise HTTPException(status_code=413, detail="Audio payload exceeds 15MB limit")
    if not raw:
        return {"text": "", "language": "", "latency_ms": 0.0}
    try:
        audio_16k = await asyncio.to_thread(_decode_pcm_and_resample, raw, sample_rate, encoding)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    t0 = time.perf_counter()
    async with _infer_lock:
        text, detected_lang = await asyncio.to_thread(_transcribe_sync, audio_16k, language)
    latency_ms = round((time.perf_counter() - t0) * 1000, 1)
    return {
        "text": text,
        "language": detected_lang,
        "latency_ms": latency_ms,
        "duration_ms": round(len(audio_16k) / 16.0, 1),
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=ASR_HOST, port=ASR_PORT, log_level="info")

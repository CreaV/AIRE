"""AIRE TurnGate Service (CPU-Only, 0 MiB GPU VRAM):
  1) Smart Turn v3.2 (pipecat-ai 8MB INT8 ONNX) — audio-native prosody/intonation turn detection
  2) AIRE SpeakerVerifier (sherpa-onnx ERes2Net) — static owner voiceprint & dynamic primary-speaker lock
  3) Echo-Overlap Guard — stops speaker bleed from cutting off AI mid-sentence
  4) Qwen3.5-2B GBNF Semantic Judge (via :8104) — Chinese turn completion, rejection ("拒识"), barge-in & routing
"""

from __future__ import annotations

import asyncio
import difflib
import io
import json
import math
import os
import re
import time
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal, Optional

import httpx
import numpy as np
import onnxruntime as ort
import soundfile as sf
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field
from transformers import WhisperFeatureExtractor

TURN_HOST = os.getenv("TURN_HOST", "127.0.0.1")
TURN_PORT = int(os.getenv("TURN_PORT", "8103"))
DATA_ROOT = Path(os.getenv("AIRE_DATA_ROOT", os.getenv("DATA_ROOT", "./runtime")))
MODELS_ROOT = Path(os.getenv("AIRE_MODELS_ROOT", os.getenv("MODELS_ROOT", "./models")))
SMART_TURN_ONNX_PATH = os.getenv(
    "SMART_TURN_ONNX_PATH",
    str(MODELS_ROOT / "smart-turn-v3" / "smart-turn-v3.2-cpu.onnx"),
)
SPEAKER_ONNX_PATH = os.getenv(
    "SHERPA_ONNX_SPEAKER_MODEL",
    str(MODELS_ROOT / "sherpa-onnx" / "speaker_eres2net_zh.onnx"),
)
SPEAKER_PROFILES_DIR = Path(
    os.getenv("AIRE_SPEAKER_PROFILES_DIR", str(DATA_ROOT / "voices" / "speakers"))
)
LOCAL_LLM_URL = os.getenv("LOCAL_LLM_URL", "http://127.0.0.1:8104").rstrip("/")
LOCAL_LLM_MODEL = os.getenv("LOCAL_LLM_MODEL", "qwen3.5-2b-offline")
SMART_TURN_THREADS = int(os.getenv("SMART_TURN_THREADS", "4"))

_ort_session: Optional[ort.InferenceSession] = None
_feature_extractor: Optional[WhisperFeatureExtractor] = None
_speaker_extractor: Any = None
_speaker_profiles_cache: OrderedDict[str, list[float]] = OrderedDict()
_speaker_profiles_mtime: dict[str, float] = {}
_dynamic_session_profiles: OrderedDict[str, list[float]] = OrderedDict()
_dynamic_session_ts: dict[str, float] = {}
_http_client: Optional[httpx.AsyncClient] = None
_audio_lock = asyncio.Lock()
_speaker_lock = asyncio.Lock()

MAX_AUDIO_BODY_BYTES = 15 * 1024 * 1024  # 15 MB
SPEAKER_CACHE_MAX = 512
DYNAMIC_PROFILES_MAX = 1024
DYNAMIC_PROFILES_TTL_SEC = 7200.0  # 2 hours

_PUNCT_RE = re.compile(r"[\s。？！，、,.!?;；:：…~～\-—·\"'“”‘’()（）]+")

PURE_BACKCHANNELS = {
    "嗯", "嗯嗯", "嗯哼", "嗯啊", "哦", "哦哦", "喔", "喔喔", "啊", "啊啊", "呃", "额",
    "唉", "哎", "哎呀", "哎哟", "唔", "呵", "呵呵", "哈哈", "哈哈哈", "嘻嘻", "嘿", "嘿嘿",
    "好吧", "行吧", "系咯", "是咯", "是吧", "是哦", "对咯", "好", "好的", "好呀", "行", "行行",
    "嗯好的", "嗯嗯好的", "哦好的", "哦哦好的", "嗯嗯好", "好的好的", "嗯嗯行", "哦哦好",
    "对", "对对", "对呀", "是的", "没错", "明白", "了解", "知道了", "懂了", "可以", "算了",
    "uh", "um", "hm", "hmm", "oh", "ah", "ok", "okay", "yeah", "yep", "nope", "haha", "wow",
}

INTERRUPT_KEYWORDS = (
    "停一下", "停一停", "别说了", "先别说", "不要说了", "不要再说了", "别讲了",
    "等一下", "等一等", "暂停", "打住", "闭嘴", "换个话题", "说重点", "直接说",
    "取消", "别查了", "stop", "wait", "hold on", "pause", "quiet", "cancel",
)

TRAILING_HESITATION_SUFFIXES = (
    "那个", "就是", "然后", "但是", "不过", "因为", "所以", "如果", "比如", "譬如",
    "我想", "我要", "我觉得", "帮我", "请你", "请问", "关于", "还有", "或者", "以及",
    "这个", "那个啥", "就是说", "怎么说", "让我想想", "等一下", "稍等", "呃", "额",
    "的话", "的时候", "但是我", "而且", "并且", "虽然",
    "and", "but", "because", "so", "like", "um", "uh", "well",
)

# Live-info, Smart Home (HA/MQTT), and Robot commands ALWAYS route to AGENT_TOOL!
_LIVE_TOOL_RE = re.compile(
    r"(天气|气温|温度|几度|多少度|冷不冷|热不热|下雨|下雪|刮风|晴天|阴天|空气质量|雾霾|穿什么|"
    r"新闻|热点|热搜|最新消息|发生了什么|股价|股票|汇率|金价|比特币|比分|赛程|"
    r"几点|几号|星期几|周几|今天日期|"
    r"查一下|查下|查一查|搜一下|搜下|搜一搜|搜索|上网查|联网|去查|帮我查|帮我看下|核实一下|重新查|"
    r"乘以|除以|等于多少|算一下|计算一下|"
    r"开灯|关灯|打开.*灯|关闭.*灯|关掉.*灯|开空调|关空调|打开.*空调|关闭.*空调|窗帘|扫地|家居|设备状态|mqtt|"
    r"机器人|前进|后退|左转|右转|横移|巡检|建图|定位|急停|停下来|去找)",
    re.IGNORECASE,
)

LISTEN_SYS_PROMPT = """你是 AIRE 中文全双工语音话轮裁判，必须严格只输出一个英文标签：
- WAIT：用户话没说完（半句话、缺宾语、思考停顿）
- IGNORE：拒识（自言自语、跟旁边家人/同事说话、纯口头禅杂音，并非对AI说；若上文AI刚问了问题，用户答“好的/嗯/对”选CHAT）
- CHAT：已说完，对AI打招呼、日常闲聊、情感倾诉、通用问答、讲故事或回答AI提问
- DOCS：已说完，明确查询用户上传的个人知识库、文档、文件或笔记
- TOOL：已说完，需要查天气/温度/新闻/时间、做数学计算、控制智能家居(开灯/空调/MQTT)、控制机器人移动/巡检或要求“去查一查”
- CANCEL：已说完，要求取消正在进行的后台任务

示例：
用户: 我想让你帮我那个就是 -> WAIT
用户: 如果明天不下雨的话 -> WAIT
用户: 帮我查一下 -> WAIT
用户: 哎呀这杯水怎么这么烫啊 -> IGNORE
用户: 妈，晚饭做好了吗？ -> IGNORE
用户: 你在吗？ -> CHAT
用户: 好困。 -> CHAT
上文: AI: 需要我帮你查一下吗？ | 用户: 好的。 -> CHAT
用户: 查一下我上传的知识库文档 -> DOCS
用户: 我之前传的PDF文件里怎么写的？ -> DOCS
用户: 帮我算一下 12345 乘以 678 等于多少？ -> TOOL
用户: 重庆温度多少？ -> TOOL
用户: 你查下重庆天气 -> TOOL
用户: 你别乱说，你去查一查啊 -> TOOL
用户: 打开客厅的灯 -> TOOL
用户: 让机器人往前走一米 -> TOOL
用户: 上网搜一下今天的最新科技新闻 -> TOOL
用户: 算了取消刚才的任务 -> CANCEL"""

SPEAK_SYS_PROMPT = """你是 AIRE 中文全双工插话裁判。AI正在播报，麦克风收到了用户声音。严格只输出一个英文标签：
- YIELD：用户明确打断、提问、纠正、换话题或发出新指令（AI应立即闭嘴让出话轮）
- CONTINUE：纯附和词、笑声、敷衍回应或短暂杂音（AI应继续说完）

示例：
AI正在说: 明天晴天22度，适合出门散步。 | 用户插话: 嗯嗯好的 -> CONTINUE
AI正在说: 我在呢，今天有什么新鲜事？ | 用户插话: 哈哈哈 -> CONTINUE
AI正在说: 介绍量子计算原理。 | 用户插话: 等一下直接说结论 -> YIELD
AI正在说: 最近最火的是AI手机智能体。 | 用户插话: 不要再说了，讲讲娱乐新闻 -> YIELD"""

CONFIRM_SYS_PROMPT = """你是语音工具审批裁判。AI正在等待用户确认是否执行一个外部工具或机器人动作。严格只输出一个英文标签：
- APPROVE：用户同意、确认、允许执行（如“确认”“好的执行吧”“可以”）
- REJECT：用户拒绝、取消、不要执行（如“取消”“算了别做”“拒绝”）
- UNRELATED：用户说了无关的话"""

CANCEL_TASK_SYS_PROMPT = """判断用户插话是否明确要求取消正在运行的后台任务或机器人任务。严格只输出 YES 或 NO。
示例：
用户插话: 算了别查了停下来 -> YES
用户插话: 取消刚才那个任务 -> YES
用户插话: 等一下我问你个别的 -> NO"""


class VoiceEvaluateRequest(BaseModel):
    mode: Literal["speaking", "listening"]
    user_partial: str = ""
    ai_spoken: str = ""
    recent_history: str = ""
    silence_ms: int = 0
    audio_turn_prob: Optional[float] = None
    has_active_tasks: bool = False
    pending_confirm: bool = False
    pending_confirm_desc: str = ""
    has_kb: bool = False
    has_tools: bool = True
    persona_barge_in_sensitivity: float = Field(default=0.55, ge=0.0, le=1.0)
    persona_pause_patience: float = Field(default=0.45, ge=0.0, le=1.0)


def _needs_live_tool(raw_text: str) -> bool:
    return bool(_LIVE_TOOL_RE.search(raw_text or ""))


def _last_ai_asked_question(recent_history: str) -> bool:
    if not recent_history:
        return False
    lines = [ln.strip() for ln in recent_history.strip().splitlines() if ln.strip()]
    for ln in reversed(lines):
        if ln.startswith("AI:"):
            return ln.rstrip().endswith(("？", "?", "吗", "吗。", "呢", "呢。"))
        if ln.startswith("用户:"):
            break
    return False


def _has_trailing_hesitation(raw_text: str) -> bool:
    s = raw_text.strip()
    if s.endswith(("...", "……", "，", ",", "、")):
        return True
    cleaned = _PUNCT_RE.sub("", s).lower()
    if not cleaned:
        return False
    return any(cleaned.endswith(suf) for suf in TRAILING_HESITATION_SUFFIXES)


def _is_pure_backchannel(raw_text: str) -> bool:
    segs = [s.strip().lower() for s in _PUNCT_RE.split(raw_text) if s.strip()]
    if not segs:
        return True
    for seg in segs:
        if seg in PURE_BACKCHANNELS:
            continue
        if len(set(seg)) == 1 and seg[0] in ("嗯", "哦", "喔", "啊", "呃", "额", "哈", "呵", "唔", "哎", "唉"):
            continue
        return False
    return True


def _has_interrupt_command(raw_text: str) -> bool:
    cleaned = _PUNCT_RE.sub("", raw_text).lower()
    return any(kw in cleaned for kw in INTERRUPT_KEYWORDS)


def _is_speaker_echo(user_partial: str, ai_spoken: str) -> tuple[bool, float]:
    u = _PUNCT_RE.sub("", user_partial).lower()
    a = _PUNCT_RE.sub("", ai_spoken).lower()
    if not u or not a or _has_interrupt_command(user_partial):
        return False, 0.0
    if len(u) >= 2 and u in a:
        return True, 1.0
    sm = difflib.SequenceMatcher(None, u, a)
    match = sm.find_longest_match(0, len(u), 0, len(a))
    lcs_ratio = match.size / len(u)
    matched_chars = sum(block.size for block in sm.get_matching_blocks())
    overlap_ratio = matched_chars / len(u)
    score = round(max(lcs_ratio, overlap_ratio), 3)
    if (match.size >= 2 and lcs_ratio >= 0.50) or (len(u) >= 3 and overlap_ratio >= 0.62):
        return True, score
    return False, score


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    va = np.asarray(a, dtype=np.float32)
    vb = np.asarray(b, dtype=np.float32)
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(va, vb) / (na * nb))


def _validate_sample_rate(sample_rate: int) -> int:
    sr = int(sample_rate)
    if not (8000 <= sr <= 96000):
        raise HTTPException(status_code=400, detail="sample_rate must be between 8000 and 96000")
    return sr


def _validate_body_size(raw: bytes) -> None:
    if len(raw) > MAX_AUDIO_BODY_BYTES:
        raise HTTPException(status_code=413, detail="Audio payload exceeds 15MB limit")


def _decode_audio_to_16k(raw: bytes, sample_rate: int = 16000) -> np.ndarray:
    """Accept either WAV bytes or raw int16 mono PCM bytes and return 16kHz float32 [-1, 1]."""
    if not (8000 <= int(sample_rate) <= 96000):
        raise ValueError(f"sample_rate out of range [8000, 96000]: {sample_rate}")
    if len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WAVE":
        arr, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
        if arr.ndim > 1:
            arr = arr.mean(axis=1)
        sample_rate = int(sr)
        if not (8000 <= sample_rate <= 96000):
            raise ValueError(f"WAV sample_rate out of range [8000, 96000]: {sample_rate}")
    else:
        if len(raw) % 2 == 1:
            raw = raw[:-1]
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if sample_rate != 16000 and arr.size > 1:
        n16 = max(1, int(round(arr.size * 16000 / sample_rate)))
        arr = np.interp(
            np.linspace(0.0, 1.0, n16, endpoint=False),
            np.linspace(0.0, 1.0, arr.size, endpoint=False),
            arr,
        ).astype(np.float32)
    return np.asarray(arr, dtype=np.float32).reshape(-1)


def _extract_speaker_embedding_sync(audio_16k: np.ndarray) -> list[float]:
    if _speaker_extractor is None or audio_16k.size < 3200:
        return []
    stream = _speaker_extractor.create_stream()
    stream.accept_waveform(16000, audio_16k)
    stream.input_finished()
    if not _speaker_extractor.is_ready(stream):
        return []
    return [float(x) for x in _speaker_extractor.compute(stream)]


def _safe_user_key(user_id: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_\-]", "_", user_id or "default")[:64]


def _prune_dynamic_profiles(now: Optional[float] = None) -> None:
    ts = now if now is not None else time.monotonic()
    # Clean timestamps for externally cleared entries
    for k in list(_dynamic_session_ts.keys()):
        if k not in _dynamic_session_profiles:
            _dynamic_session_ts.pop(k, None)
    # Expire entries past TTL
    for k in list(_dynamic_session_profiles.keys()):
        last_seen = _dynamic_session_ts.get(k, ts)
        if (ts - last_seen) > DYNAMIC_PROFILES_TTL_SEC:
            _dynamic_session_profiles.pop(k, None)
            _dynamic_session_ts.pop(k, None)
    # Enforce LRU cap
    while len(_dynamic_session_profiles) > DYNAMIC_PROFILES_MAX:
        evicted_k, _ = _dynamic_session_profiles.popitem(last=False)
        _dynamic_session_ts.pop(evicted_k, None)


def _load_enrolled_profile(user_id: str) -> Optional[list[float]]:
    key = _safe_user_key(user_id)
    p = SPEAKER_PROFILES_DIR / f"{key}.json"
    if not p.exists():
        _speaker_profiles_cache.pop(key, None)
        _speaker_profiles_mtime.pop(key, None)
        return None
    try:
        mtime = p.stat().st_mtime
    except OSError:
        return None
    if key in _speaker_profiles_cache and _speaker_profiles_mtime.get(key) == mtime:
        _speaker_profiles_cache.move_to_end(key)
        return _speaker_profiles_cache[key]
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        emb = [float(x) for x in data.get("embedding", [])]
        if emb:
            _speaker_profiles_cache[key] = emb
            _speaker_profiles_cache.move_to_end(key)
            _speaker_profiles_mtime[key] = mtime
            while len(_speaker_profiles_cache) > SPEAKER_CACHE_MAX:
                old_k, _ = _speaker_profiles_cache.popitem(last=False)
                _speaker_profiles_mtime.pop(old_k, None)
            return emb
    except Exception:
        pass
    return None


def _predict_smart_turn_sync(audio_16k: np.ndarray) -> float:
    assert _ort_session is not None and _feature_extractor is not None
    max_len = 8 * 16000
    a = np.asarray(audio_16k, dtype=np.float32).reshape(-1)
    if a.size == 0:
        return 0.0
    if a.size > max_len:
        a = a[-max_len:]
    elif a.size < max_len:
        a = np.pad(a, (max_len - a.size, 0), mode="constant")
    feats = _feature_extractor(
        a,
        sampling_rate=16000,
        return_tensors="np",
        padding="max_length",
        max_length=max_len,
        truncation=True,
        do_normalize=True,
    )["input_features"].astype(np.float32)
    out = _ort_session.run(None, {_ort_session.get_inputs()[0].name: feats})[0]
    return round(max(0.0, min(1.0, float(out.flatten()[0]))), 4)


async def _qwen_classify(
    system_prompt: str,
    user_prompt: str,
    allowed_labels: list[str],
) -> tuple[str, dict[str, float]]:
    assert _http_client is not None
    grammar = "root ::= " + " | ".join(f'"{lbl}"' for lbl in allowed_labels)
    payload = {
        "model": LOCAL_LLM_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.0,
        "max_tokens": 4,
        "grammar": grammar,
        "logprobs": True,
        "top_logprobs": 6,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    r = await _http_client.post(f"{LOCAL_LLM_URL}/v1/chat/completions", json=payload, timeout=8.0)
    r.raise_for_status()
    data = r.json()
    choice = data["choices"][0]
    pred = (choice["message"].get("content") or "").strip()
    if pred not in allowed_labels:
        pred = allowed_labels[0]

    probs: dict[str, float] = {lbl: 0.0 for lbl in allowed_labels}
    lp_content = (choice.get("logprobs") or {}).get("content") or []
    if lp_content and lp_content[0].get("top_logprobs"):
        first_chosen = (lp_content[0].get("token") or "").strip().upper()
        next_top = (lp_content[1].get("top_logprobs") or []) if len(lp_content) >= 2 else []
        for item in lp_content[0]["top_logprobs"]:
            tok = (item.get("token") or "").strip().upper()
            if not tok:
                continue
            p = math.exp(float(item.get("logprob", -20.0)))
            if tok in probs:
                probs[tok] = max(probs[tok], p)
                continue
            matches = [lbl for lbl in allowed_labels if lbl.startswith(tok)]
            if len(matches) == 1:
                probs[matches[0]] = max(probs[matches[0]], p)
            elif len(matches) > 1:
                # Ambiguous prefix (e.g. "C" for both "CHAT" and "CANCEL"): disambiguate via 2nd token or pred
                disambiguated = False
                if tok == first_chosen and next_top:
                    for item2 in next_top:
                        tok2 = (item2.get("token") or "").strip().upper()
                        if not tok2:
                            continue
                        combined = tok + tok2
                        sub_matches = [lbl for lbl in matches if lbl.startswith(combined)]
                        if len(sub_matches) == 1:
                            p2 = math.exp(float(item2.get("logprob", -20.0)))
                            probs[sub_matches[0]] = max(probs[sub_matches[0]], p * p2)
                            disambiguated = True
                if not disambiguated and pred in matches:
                    probs[pred] = max(probs[pred], p)
    total = sum(probs.values())
    if total > 0:
        probs = {k: round(v / total, 4) for k, v in probs.items()}
    else:
        probs[pred] = 1.0
    return pred, probs


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _ort_session, _feature_extractor, _speaker_extractor, _http_client
    t0 = time.perf_counter()
    SPEAKER_PROFILES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load Smart Turn v3.2 CPU ONNX
    if os.path.exists(SMART_TURN_ONNX_PATH):
        print(f"[TURNGATE] Loading Smart Turn v3.2 CPU ONNX: {SMART_TURN_ONNX_PATH}", flush=True)
        so = ort.SessionOptions()
        so.intra_op_num_threads = SMART_TURN_THREADS
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        _ort_session = ort.InferenceSession(SMART_TURN_ONNX_PATH, so, providers=["CPUExecutionProvider"])
        _feature_extractor = WhisperFeatureExtractor(chunk_length=8)
        _predict_smart_turn_sync(np.zeros(16000, dtype=np.float32))
    else:
        print(f"[TURNGATE] Warn: Smart Turn ONNX not found at {SMART_TURN_ONNX_PATH}", flush=True)

    # 2. Load AIRE Speaker Verification ONNX (sherpa-onnx ERes2Net, CPU-only, 0 VRAM!)
    if os.path.exists(SPEAKER_ONNX_PATH):
        try:
            import sherpa_onnx

            cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                model=SPEAKER_ONNX_PATH,
                num_threads=2,
                provider="cpu",
            )
            _speaker_extractor = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)
            _extract_speaker_embedding_sync(np.zeros(16000, dtype=np.float32))
            print(f"[TURNGATE] Loaded SpeakerVerifier: {os.path.basename(SPEAKER_ONNX_PATH)}", flush=True)
        except Exception as exc:
            print(f"[TURNGATE] Warn: SpeakerVerifier unavailable ({exc})", flush=True)

    _http_client = httpx.AsyncClient(
        timeout=15.0,
        limits=httpx.Limits(max_keepalive_connections=8, max_connections=16, keepalive_expiry=300.0),
    )
    try:
        await _qwen_classify(LISTEN_SYS_PROMPT, "用户: 你好", ["WAIT", "IGNORE", "CHAT", "TOOL"])
        print("[TURNGATE] Warmed Qwen3.5-2B (:8104) semantic prefix cache", flush=True)
    except Exception as exc:
        print(f"[TURNGATE] Warn: :8104 not warm yet ({exc})", flush=True)

    print(f"[TURNGATE] Ready in {time.perf_counter() - t0:.2f}s (0 MiB GPU VRAM!)", flush=True)
    yield
    if _http_client is not None:
        await _http_client.aclose()


app = FastAPI(title="AIRE TurnGate: Smart Turn v3 + SpeakerVerifier + Qwen3.5-2B", lifespan=lifespan)


@app.get("/health")
async def health():
    llm_ok = False
    if _http_client is not None:
        try:
            r = await _http_client.get(f"{LOCAL_LLM_URL}/health", timeout=1.5)
            llm_ok = r.status_code == 200
        except Exception:
            llm_ok = False
    parts = []
    if _ort_session is not None:
        parts.append("Smart Turn v3.2")
    if _speaker_extractor is not None:
        parts.append("ERes2Net 声纹")
    parts.append("Qwen3.5-2B 语义")
    return {
        "status": "ok",
        "engine": " + ".join(parts) + " (CPU ONNX)",
        "model": "smart-turn-v3.2 + eres2net + qwen3.5-2b",
        "device": "cpu (0 VRAM)",
        "smart_turn_ready": _ort_session is not None,
        "speaker_verify_ready": _speaker_extractor is not None,
        "semantic_llm_online": llm_ok,
        "vram_allocated_mb": 0.0,
        "vram_reserved_mb": 0.0,
    }


@app.post("/v1/audio/turn_end")
async def audio_turn_end(request: Request, sample_rate: int = 16000):
    sr = _validate_sample_rate(sample_rate)
    if _ort_session is None:
        return {"complete": True, "probability": 0.5, "latency_ms": 0.0, "model": "unavailable"}
    raw = await request.body()
    _validate_body_size(raw)
    if len(raw) < 640:
        return {"complete": False, "probability": 0.0, "latency_ms": 0.0}
    t0 = time.perf_counter()
    try:
        audio = await asyncio.to_thread(_decode_audio_to_16k, raw, sr)
    except (sf.LibsndfileError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid audio payload: {exc}") from exc
    async with _audio_lock:
        prob = await asyncio.to_thread(_predict_smart_turn_sync, audio)
    return {
        "complete": prob >= 0.5,
        "probability": prob,
        "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        "model": "smart-turn-v3.2-cpu",
    }


@app.get("/v1/speaker/{user_id}")
async def speaker_status(user_id: str):
    prof = _load_enrolled_profile(user_id)
    return {
        "available": _speaker_extractor is not None,
        "enrolled": prof is not None,
        "dim": len(prof) if prof else 0,
        "model": os.path.basename(SPEAKER_ONNX_PATH) if _speaker_extractor is not None else "",
    }


@app.post("/v1/speaker/enroll")
async def speaker_enroll(request: Request, user_id: str = "default", sample_rate: int = 16000):
    sr = _validate_sample_rate(sample_rate)
    if _speaker_extractor is None:
        raise HTTPException(status_code=503, detail="Speaker verification ONNX model not loaded")
    raw = await request.body()
    _validate_body_size(raw)
    if len(raw) < 3200:
        raise HTTPException(status_code=400, detail="声纹样本过短，请录制至少 2-5 秒清晰人声")
    t0 = time.perf_counter()
    try:
        audio = await asyncio.to_thread(_decode_audio_to_16k, raw, sr)
    except (sf.LibsndfileError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"无法解析音频文件: {exc}") from exc
    async with _speaker_lock:
        emb = await asyncio.to_thread(_extract_speaker_embedding_sync, audio)
    if not emb:
        raise HTTPException(status_code=400, detail="未能提取有效声纹特征，请靠近麦克风重试")

    key = _safe_user_key(user_id)
    SPEAKER_PROFILES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = SPEAKER_PROFILES_DIR / f"{key}.json"
    out_path.write_text(
        json.dumps(
            {
                "user_id": user_id,
                "model": os.path.basename(SPEAKER_ONNX_PATH),
                "dim": len(emb),
                "embedding": emb,
                "updated_at": time.time(),
            }
        ),
        encoding="utf-8",
    )
    _speaker_profiles_cache[key] = emb
    _speaker_profiles_cache.move_to_end(key)
    try:
        _speaker_profiles_mtime[key] = out_path.stat().st_mtime
    except OSError:
        pass
    while len(_speaker_profiles_cache) > SPEAKER_CACHE_MAX:
        old_k, _ = _speaker_profiles_cache.popitem(last=False)
        _speaker_profiles_mtime.pop(old_k, None)
    return {
        "ok": True,
        "user_id": user_id,
        "dim": len(emb),
        "duration_s": round(audio.size / 16000.0, 2),
        "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
    }


@app.delete("/v1/speaker/{user_id}")
async def speaker_delete(user_id: str):
    key = _safe_user_key(user_id)
    _speaker_profiles_cache.pop(key, None)
    _speaker_profiles_mtime.pop(key, None)
    p = SPEAKER_PROFILES_DIR / f"{key}.json"
    removed = p.exists()
    p.unlink(missing_ok=True)
    return {"ok": True, "removed": removed}


@app.post("/v1/speaker/reset_dynamic")
async def speaker_reset_dynamic(session_id: str):
    _dynamic_session_profiles.pop(session_id, None)
    _dynamic_session_ts.pop(session_id, None)
    return {"ok": True, "session_id": session_id}


@app.post("/v1/speaker/verify")
async def speaker_verify(
    request: Request,
    user_id: str = "default",
    mode: str = "enrolled",
    session_id: str = "",
    threshold: float = 0.48,
    sample_rate: int = 16000,
):
    """Verify speaker identity against static enrolled voiceprint or dynamic primary-speaker lock."""
    sr = _validate_sample_rate(sample_rate)
    if mode == "off" or _speaker_extractor is None:
        return {"accepted": True, "similarity": 1.0, "mode": mode, "reason": "disabled", "latency_ms": 0.0}

    raw = await request.body()
    _validate_body_size(raw)
    try:
        audio = await asyncio.to_thread(_decode_audio_to_16k, raw, sr)
    except (sf.LibsndfileError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid audio payload: {exc}") from exc
    # Require >= 0.45s audio for stable ERes2Net speaker embedding; pass shorter utterances gracefully
    if audio.size < 7200:
        return {"accepted": True, "similarity": 1.0, "mode": mode, "reason": "too_short", "latency_ms": 0.0}

    t0 = time.perf_counter()
    async with _speaker_lock:
        emb = await asyncio.to_thread(_extract_speaker_embedding_sync, audio)
    ms = round((time.perf_counter() - t0) * 1000, 1)
    if not emb:
        return {"accepted": True, "similarity": 0.0, "mode": mode, "reason": "no_embedding", "latency_ms": ms}

    if mode == "enrolled":
        ref = _load_enrolled_profile(user_id)
        if ref is None:
            return {"accepted": True, "similarity": 1.0, "mode": mode, "reason": "not_enrolled", "latency_ms": ms}
        sim = round(_cosine_similarity(emb, ref), 4)
        return {
            "accepted": sim >= threshold,
            "similarity": sim,
            "threshold": threshold,
            "mode": mode,
            "reason": "matched" if sim >= threshold else "speaker_mismatch",
            "latency_ms": ms,
        }

    # Dynamic primary-speaker lock (ported from AIRE SpeakerVerifier) with LRU/TTL bounds
    now = time.monotonic()
    _prune_dynamic_profiles(now)
    skey = session_id or _safe_user_key(user_id)
    if skey not in _dynamic_session_profiles:
        _dynamic_session_profiles[skey] = emb
        _dynamic_session_profiles.move_to_end(skey)
        _dynamic_session_ts[skey] = now
        _prune_dynamic_profiles(now)
        return {
            "accepted": True,
            "similarity": 1.0,
            "threshold": threshold,
            "mode": "dynamic",
            "reason": "locked_primary_speaker",
            "latency_ms": ms,
        }
    _dynamic_session_profiles.move_to_end(skey)
    _dynamic_session_ts[skey] = now
    sim = round(_cosine_similarity(emb, _dynamic_session_profiles[skey]), 4)
    return {
        "accepted": sim >= threshold,
        "similarity": sim,
        "threshold": threshold,
        "mode": "dynamic",
        "reason": "matched_primary" if sim >= threshold else "speaker_mismatch",
        "latency_ms": ms,
    }


@app.post("/v1/voice/evaluate")
async def voice_evaluate(req: VoiceEvaluateRequest):
    t0 = time.perf_counter()
    stripped = (req.user_partial or "")[-400:].strip()
    cleaned = _PUNCT_RE.sub("", stripped)
    resolved: dict[str, Any] = {}
    raw_entries: list[dict[str, Any]] = []

    if req.audio_turn_prob is not None:
        ap = round(float(req.audio_turn_prob), 4)
        raw_entries.append(
            {
                "id": "smart_turn_audio",
                "choice": "COMPLETE" if ap >= 0.5 else "INCOMPLETE",
                "probabilities": {"COMPLETE": ap, "INCOMPLETE": round(1.0 - ap, 4)},
            }
        )

    # MODE 1: SPEAKING -> BARGE-IN + ECHO SELF-INTERRUPT GUARD
    if req.mode == "speaking":
        is_echo, echo_score = _is_speaker_echo(stripped, req.ai_spoken)
        if is_echo:
            resolved["action"] = "CONTINUE"
            resolved["reason"] = "speaker_echo_overlap"
            resolved["echo_overlap"] = echo_score
            raw_entries.append(
                {
                    "id": "echo_guard",
                    "choice": "CONTINUE",
                    "probabilities": {"ECHO": echo_score, "USER": round(1.0 - echo_score, 4)},
                }
            )
            return {
                "mode": req.mode,
                "resolved": resolved,
                "raw": raw_entries,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                "model": "echo-guard",
            }

        if _is_pure_backchannel(stripped):
            resolved["action"] = "CONTINUE"
            resolved["reason"] = "pure_backchannel"
            raw_entries.append(
                {"id": "barge_in", "choice": "CONTINUE", "probabilities": {"CONTINUE": 0.99, "YIELD": 0.01}}
            )
            return {
                "mode": req.mode,
                "resolved": resolved,
                "raw": raw_entries,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                "model": "fast-rule",
            }

        if _has_interrupt_command(stripped):
            resolved["action"] = "YIELD"
            resolved["reason"] = "explicit_interrupt_command"
            raw_entries.append(
                {"id": "barge_in", "choice": "YIELD", "probabilities": {"YIELD": 0.99, "CONTINUE": 0.01}}
            )
            if req.has_active_tasks:
                try:
                    c_pred, c_probs = await _qwen_classify(
                        CANCEL_TASK_SYS_PROMPT, f"用户插话: {stripped}", ["YES", "NO"]
                    )
                    resolved["cancel_task"] = c_pred == "YES"
                    raw_entries.append({"id": "cancel_task", "choice": c_pred, "probabilities": c_probs})
                except Exception:
                    resolved["cancel_task"] = any(k in cleaned for k in ("取消", "别查", "停下来"))
            return {
                "mode": req.mode,
                "resolved": resolved,
                "raw": raw_entries,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                "model": "fast-command",
            }

        if len(cleaned) <= 2:
            resolved["action"] = "CONTINUE"
            resolved["reason"] = "short_noise_during_playback"
            raw_entries.append(
                {"id": "barge_in", "choice": "CONTINUE", "probabilities": {"CONTINUE": 0.95, "YIELD": 0.05}}
            )
            return {
                "mode": req.mode,
                "resolved": resolved,
                "raw": raw_entries,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                "model": "short-noise-guard",
            }

        try:
            u_prompt = f"AI正在说: {req.ai_spoken[-160:]} | 用户插话: {stripped}"
            pred, probs = await _qwen_classify(SPEAK_SYS_PROMPT, u_prompt, ["YIELD", "CONTINUE"])
            p_yield = probs.get("YIELD", 0.0)
            thresh = round(0.74 - 0.42 * req.persona_barge_in_sensitivity, 3)
            action = "YIELD" if p_yield >= thresh else "CONTINUE"
            resolved["action"] = action
            resolved["yield_prob"] = p_yield
            resolved["yield_threshold"] = thresh
            raw_entries.append({"id": "barge_in", "choice": action, "probabilities": probs})

            if action == "YIELD" and req.has_active_tasks:
                c_pred, c_probs = await _qwen_classify(
                    CANCEL_TASK_SYS_PROMPT, f"用户插话: {stripped}", ["YES", "NO"]
                )
                resolved["cancel_task"] = c_pred == "YES"
                raw_entries.append({"id": "cancel_task", "choice": c_pred, "probabilities": c_probs})
        except Exception:
            resolved["action"] = "YIELD" if len(cleaned) >= 4 else "CONTINUE"
            resolved["reason"] = "fallback_length"

        return {
            "mode": req.mode,
            "resolved": resolved,
            "raw": raw_entries,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            "model": f"smart-turn-v3 + {LOCAL_LLM_MODEL}",
        }

    # MODE 2: LISTENING -> TURN COMPLETION + REJECTION ("拒识") + INTENT ROUTE
    ai_asked = _last_ai_asked_question(req.recent_history)
    pure_filler = _is_pure_backchannel(stripped)
    hesitating = _has_trailing_hesitation(stripped)
    patience = req.persona_pause_patience
    max_wait_ms = int(1250 + 850 * patience + (550 if hesitating else 0))

    if req.pending_confirm:
        if req.silence_ms < 380:
            resolved["turn"] = "WAIT"
            resolved["engage"] = "PENDING_CONFIRM"
            resolved["route"] = "FAST_CHAT"
            raw_entries.append({"id": "confirm", "choice": "WAIT", "probabilities": {"WAIT": 1.0}})
            return {
                "mode": req.mode,
                "resolved": resolved,
                "raw": raw_entries,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                "model": "confirm-silence-guard",
            }
        try:
            u_prompt = f"待确认操作: {req.pending_confirm_desc[:120]} | 用户说: {stripped}"
            c_pred, c_probs = await _qwen_classify(
                CONFIRM_SYS_PROMPT, u_prompt, ["APPROVE", "REJECT", "UNRELATED"]
            )
            resolved["confirm"] = c_pred
            resolved["confirm_probs"] = c_probs
            resolved["turn"] = "RESPOND"
            resolved["route"] = "FAST_CHAT"
            raw_entries.append({"id": "confirm", "choice": c_pred, "probabilities": c_probs})
            return {
                "mode": req.mode,
                "resolved": resolved,
                "raw": raw_entries,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                "model": LOCAL_LLM_MODEL,
            }
        except Exception:
            pass

    if not ai_asked and (pure_filler or len(cleaned) <= 1):
        if req.silence_ms >= 440:
            resolved["turn"] = "IGNORE"
            resolved["engage"] = "IGNORE"
            resolved["ignore_reason"] = "mouth_filler_backchannel" if pure_filler else "single_char_noise"
            resolved["route"] = "IGNORE"
            raw_entries.append(
                {"id": "engage", "choice": "IGNORE", "probabilities": {"IGNORE": 0.99, "REPLY": 0.01}}
            )
        else:
            resolved["turn"] = "WAIT"
            resolved["engage"] = "PENDING_FILLER"
            resolved["route"] = "FAST_CHAT"
        return {
            "mode": req.mode,
            "resolved": resolved,
            "raw": raw_entries,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            "model": "fast-filler-gate",
        }

    if hesitating and req.silence_ms < max_wait_ms:
        resolved["turn"] = "WAIT"
        resolved["engage"] = "REPLY"
        resolved["hesitating"] = True
        resolved["route"] = "FAST_CHAT"
        raw_entries.append({"id": "turn", "choice": "WAIT", "probabilities": {"WAIT": 0.95, "RESPOND": 0.05}})
        return {
            "mode": req.mode,
            "resolved": resolved,
            "raw": raw_entries,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            "model": "hesitation-guard",
        }

    allowed = ["WAIT", "IGNORE", "CHAT"]
    if req.has_kb:
        allowed.append("DOCS")
    if req.has_tools:
        allowed.append("TOOL")
    if req.has_active_tasks:
        allowed.append("CANCEL")

    hist_prefix = f"上文: {req.recent_history[-160:]} | " if req.recent_history else ""
    u_prompt = f"{hist_prefix}用户: {stripped}"

    try:
        pred, probs = await _qwen_classify(LISTEN_SYS_PROMPT, u_prompt, allowed)
    except Exception:
        pred = "CHAT"
        probs = {"CHAT": 1.0}

    label_display = {
        "WAIT": "WAIT",
        "IGNORE": "IGNORE",
        "CHAT": "FAST_CHAT",
        "DOCS": "KB_QUERY",
        "TOOL": "AGENT_TOOL",
        "CANCEL": "CANCEL_TASK",
    }
    raw_entries.append(
        {
            "id": "qwen3.5_semantic",
            "choice": label_display.get(pred, pred),
            "probabilities": {label_display.get(k, k): v for k, v in probs.items()},
        }
    )

    p_wait = probs.get("WAIT", 0.0)
    p_ignore = probs.get("IGNORE", 0.0)
    audio_p = req.audio_turn_prob

    allow_ignore = pred == "IGNORE" and (
        (not ai_asked and (not stripped.endswith(("？", "?")) or p_ignore >= 0.72))
        or (ai_asked and (not pure_filler) and len(cleaned) > 4 and p_ignore >= 0.75)
    )
    if allow_ignore:
        if req.silence_ms >= 460 or p_ignore >= 0.80:
            resolved["turn"] = "IGNORE"
            resolved["engage"] = "IGNORE"
            resolved["ignore_prob"] = p_ignore
            resolved["ignore_reason"] = "qwen_non_directed_or_self_talk"
            resolved["route"] = "IGNORE"
        else:
            resolved["turn"] = "WAIT"
            resolved["engage"] = "PENDING_IGNORE"
            resolved["ignore_prob"] = p_ignore
            resolved["route"] = "FAST_CHAT"
        return {
            "mode": req.mode,
            "resolved": resolved,
            "raw": raw_entries,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            "model": f"smart-turn-v3 + {LOCAL_LLM_MODEL}",
        }

    if pred == "WAIT" and req.silence_ms < max_wait_ms:
        resolved["turn"] = "WAIT"
        resolved["engage"] = "REPLY"
        resolved["wait_prob"] = p_wait
        resolved["route"] = "FAST_CHAT"
        return {
            "mode": req.mode,
            "resolved": resolved,
            "raw": raw_entries,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            "model": f"smart-turn-v3 + {LOCAL_LLM_MODEL}",
        }

    explicit_q = stripped.endswith(("？", "?")) and len(cleaned) >= 3
    if audio_p is not None and audio_p < 0.35 and not explicit_q:
        min_commit_sil = int(500 + 260 * patience)
    elif (audio_p is not None and audio_p >= 0.55) or explicit_q:
        min_commit_sil = int(340 + 140 * patience)
    else:
        min_commit_sil = int(420 + 200 * patience)

    route_map = {
        "CHAT": "FAST_CHAT",
        "DOCS": "KB_QUERY",
        "TOOL": "AGENT_TOOL",
        "CANCEL": "CANCEL_TASK",
    }
    chosen_route = route_map.get(pred, "FAST_CHAT")
    if req.has_tools and chosen_route == "FAST_CHAT" and _needs_live_tool(stripped):
        chosen_route = "AGENT_TOOL"
        resolved["route_boosted"] = "live_tool_keyword"

    should_respond = (req.silence_ms >= min_commit_sil) or (req.silence_ms >= max_wait_ms)
    resolved["turn"] = "RESPOND" if should_respond else "WAIT"
    resolved["engage"] = "REPLY"
    resolved["route"] = chosen_route
    resolved["audio_turn_prob"] = audio_p
    resolved["min_commit_silence_ms"] = min_commit_sil
    resolved["forced_by_timeout"] = (req.silence_ms >= max_wait_ms) and (pred == "WAIT")

    return {
        "mode": req.mode,
        "resolved": resolved,
        "raw": raw_entries,
        "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        "model": f"smart-turn-v3 + {LOCAL_LLM_MODEL}",
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=TURN_HOST, port=TURN_PORT, log_level="info")

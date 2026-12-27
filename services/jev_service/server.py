"""Local System-1 Jev Decision Service (TensorRT 11.5 INT4-FP16 single-forward-pass).

Performs packed multi-task real-time voice decisions in a single ~18-26ms GPU pass:
  - Speaking mode: Barge-In (YIELD vs CONTINUE) + active task cancel
  - Listening mode:
      1) Turn completion (RESPOND vs WAIT) with hesitation / incomplete-clause protection
      2) Engagement / Rejection ("拒识": REPLY vs IGNORE for mouth fillers, backchannels, noise, self-talk)
      3) Intent routing (FAST_CHAT | KB_QUERY | AGENT_TOOL | CANCEL_TASK)
      4) Voice confirmation (APPROVE | REJECT | UNRELATED)
"""

from __future__ import annotations

import asyncio
import os
import re
import subprocess
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoModel

_MODELS_ROOT = Path(os.getenv("AIRE_MODELS_ROOT", "./models"))
JEV_MODEL_PATH = os.getenv("JEV_MODEL_PATH", str(_MODELS_ROOT / "social-jev-1.7B-preview"))
JEV_BACKEND = os.getenv("JEV_BACKEND", "trt").strip().lower()  # trt | torch
JEV_TRT_ENGINE_PATH = os.getenv(
    "JEV_TRT_ENGINE_PATH",
    str(Path(JEV_MODEL_PATH) / "jev_backbone_int4g32_fp16.engine"),
)
JEV_DEVICE = os.getenv("JEV_DEVICE", "cuda:0")
JEV_HOST = os.getenv("JEV_HOST", "127.0.0.1")
JEV_PORT = int(os.getenv("JEV_PORT", "8103"))

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = False

_model: Any = None
_engine_desc: str = "loading"
_infer_lock = asyncio.Lock()
_vram_cache_mb: float = 0.0
_vram_cache_ts: float = 0.0
_VRAM_CACHE_TTL_SEC: float = 5.0

# Punctuation cleaner for filler/backchannel & incomplete-clause checks
_PUNCT_RE = re.compile(r"[\s。？！，、,.!?;；:：…~～\-—·\"'“”‘’()（）]+")

# Pure spoken fillers / backchannels that should be IGNORED (拒识) unless AI just asked a question
PURE_BACKCHANNELS = {
    "嗯", "嗯嗯", "嗯哼", "嗯啊", "哦", "哦哦", "喔", "喔喔", "啊", "啊啊", "呃", "额",
    "唉", "哎", "哎呀", "哎哟", "唔", "呵", "呵呵", "哈哈", "哈哈哈", "嘻嘻", "嘿", "嘿嘿",
    "好吧", "行吧", "系咯", "是咯", "是吧", "是哦", "对咯", "好", "好的", "好呀", "行", "行行",
    "对", "对对", "对呀", "是的", "没错", "明白", "了解", "知道了", "懂了", "可以", "算了",
    "uh", "um", "hm", "hmm", "oh", "ah", "ok", "okay", "yeah", "yep", "nope", "haha", "wow",
}

# Phrases indicating the speaker paused mid-thought and is NOT done yet (anti-抢话!)
TRAILING_HESITATION_SUFFIXES = (
    "那个", "就是", "然后", "但是", "不过", "因为", "所以", "如果", "比如", "譬如",
    "我想", "我要", "我觉得", "帮我", "请你", "请问", "关于", "还有", "或者", "以及",
    "这个", "那个啥", "就是说", "怎么说", "让我想想", "等一下", "稍等", "呃", "额",
    "and", "but", "because", "so", "like", "um", "uh", "well",
)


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


async def _get_vram_mb_cached() -> float:
    global _vram_cache_mb, _vram_cache_ts
    now = time.monotonic()
    if _vram_cache_ts > 0.0 and (now - _vram_cache_ts) < _VRAM_CACHE_TTL_SEC:
        return _vram_cache_mb
    val = await asyncio.to_thread(_proc_vram_mb)
    _vram_cache_mb = val
    _vram_cache_ts = time.monotonic()
    return val


class ExampleIn(BaseModel):
    state: str
    choice: str


class QueryIn(BaseModel):
    id: str = "q0"
    text: str
    options: list[str] = Field(min_length=2)
    examples: list[ExampleIn] = Field(default_factory=list)


class DecideRequest(BaseModel):
    state: str
    queries: list[QueryIn] = Field(min_length=1)


class VoiceEvaluateRequest(BaseModel):
    mode: Literal["speaking", "listening"]
    user_partial: str = ""
    ai_spoken: str = ""
    recent_history: str = ""
    silence_ms: int = 0
    has_active_tasks: bool = False
    pending_confirm: bool = False
    pending_confirm_desc: str = ""
    has_kb: bool = False
    has_tools: bool = True
    persona_barge_in_sensitivity: float = Field(default=0.55, ge=0.0, le=1.0)
    persona_pause_patience: float = Field(default=0.45, ge=0.0, le=1.0)


def _run_queries_sync(state: str, queries: list[QueryIn]) -> list[dict[str, Any]]:
    assert _model is not None
    jev_queries = []
    for q in queries:
        exs = [_model.Example(state=e.state, choice=e.choice) for e in q.examples]
        jev_queries.append(_model.Query(text=q.text, options=q.options, examples=exs))
    req = _model.Request(state=state, queries=jev_queries)
    res_list = _model.query([req])[0]
    out: list[dict[str, Any]] = []
    for q, r in zip(queries, res_list):
        probs = {k: round(float(v), 4) for k, v in r.probabilities.items()}
        out.append({"id": q.id, "choice": r.choice, "probabilities": probs})
    return out


OPT_YIELD = "Yes"
OPT_CONTINUE = "No"

OPT_RESPOND = "Yes"
OPT_WAIT = "No"

OPT_REPLY = "Yes"
OPT_IGNORE = "No"

OPT_FAST_CHAT = "Casual Chat"
OPT_KB_QUERY = "Knowledge Base Search"
OPT_AGENT_TOOL = "Web Search or Tool"
OPT_CANCEL_TASK = "Cancel Background Task"

OPT_APPROVE = "Approve"
OPT_REJECT = "Reject"
OPT_UNRELATED = "Unrelated"

OPT_CANCEL_YES = "Yes"
OPT_CANCEL_NO = "No"

PER_QUERY_CODE_MAP = {
    "barge_in": {"Yes": "YIELD", "No": "CONTINUE"},
    "turn": {"Yes": "RESPOND", "No": "WAIT"},
    "engage": {OPT_REPLY: "REPLY", OPT_IGNORE: "IGNORE"},
    "cancel_task": {"Yes": "CANCEL_TASK", "No": "KEEP_RUNNING"},
    "route": {
        OPT_FAST_CHAT: "FAST_CHAT",
        OPT_KB_QUERY: "KB_QUERY",
        OPT_AGENT_TOOL: "AGENT_TOOL",
        OPT_CANCEL_TASK: "CANCEL_TASK",
    },
    "confirm": {
        OPT_APPROVE: "APPROVE",
        OPT_REJECT: "REJECT",
        OPT_UNRELATED: "UNRELATED",
    },
}

BARGE_IN_EXAMPLES = [
    ExampleIn(state="AI说: 明天晴天22度。\n用户插话: 嗯嗯好的", choice=OPT_CONTINUE),
    ExampleIn(state="AI说: 介绍量子计算原理。\n用户插话: 等一下直接说结论", choice=OPT_YIELD),
]

TURN_EXAMPLES = [
    ExampleIn(state="用户: 帮我查一下今天上海天气\n静音: 500ms", choice=OPT_RESPOND),
    ExampleIn(state="用户: 你好能听到我说话吗？\n静音: 500ms", choice=OPT_RESPOND),
    ExampleIn(state="用户: 我想让你帮我那个就是...\n静音: 500ms", choice=OPT_WAIT),
]

# Strictly balanced 2 Yes + 2 No examples in SocialJev's strongest binary Yes/No format
ENGAGE_EXAMPLES = [
    ExampleIn(state="用户: 嗯，哦哦，系咯。\n静音: 500ms", choice=OPT_IGNORE),
    ExampleIn(state="用户: 哎呀这杯水好烫，自言自语。\n静音: 500ms", choice=OPT_IGNORE),
    ExampleIn(state="用户: 帮我查一下今天天气或讲个笑话吧。\n静音: 500ms", choice=OPT_REPLY),
    ExampleIn(state="上文: AI: 需要我帮你查一下吗？\n用户: 好的。\n静音: 500ms", choice=OPT_REPLY),
]

ROUTE_EXAMPLES = [
    ExampleIn(state="用户: 你好能听到我说话吗？随便聊聊", choice=OPT_FAST_CHAT),
    ExampleIn(state="用户: 查一下我上传的知识库文档", choice=OPT_KB_QUERY),
    ExampleIn(state="用户: 上网搜一下今天最新科技新闻", choice=OPT_AGENT_TOOL),
    ExampleIn(state="用户: 算了取消刚才那个后台任务", choice=OPT_CANCEL_TASK),
]

CONFIRM_EXAMPLES = [
    ExampleIn(state="待确认: 调用外部接口\n用户: 确认执行", choice=OPT_APPROVE),
    ExampleIn(state="待确认: 调用外部接口\n用户: 取消别做", choice=OPT_REJECT),
]


def _remap_decision(raw_d: dict[str, Any]) -> dict[str, Any]:
    cmap = PER_QUERY_CODE_MAP.get(raw_d["id"], {})
    return {
        "id": raw_d["id"],
        "choice": cmap.get(raw_d["choice"], raw_d["choice"]),
        "probabilities": {
            cmap.get(k, k): v for k, v in raw_d["probabilities"].items()
        },
    }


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


# Explicit user interrupt commands during AI playback -> snappy YIELD
INTERRUPT_KEYWORDS = (
    "停一下", "停一停", "别说了", "先别说", "等一下", "等一等", "暂停", "打住",
    "闭嘴", "换个话题", "说重点", "直接说", "不要说了", "算了", "取消",
    "stop", "wait", "hold on", "pause", "quiet", "cancel",
)


def _is_pure_backchannel(raw_text: str) -> bool:
    # Split on clause punctuation: if every non-empty piece is a filler (e.g. "哈哈，好吧。"), treat as pure filler!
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


def _build_voice_queries(req: VoiceEvaluateRequest) -> tuple[str, list[QueryIn]]:
    queries: list[QueryIn] = []
    partial = (req.user_partial or "")[-400:]
    if req.mode == "speaking":
        state = f"AI说: {req.ai_spoken[-160:]}\n用户插话: {partial}"
        queries.append(
            QueryIn(
                id="barge_in",
                text="Should AI stop speaking (Yes=real interrupt/command, No=brief backchannel like 嗯/好的/哈哈)?",
                options=[OPT_YIELD, OPT_CONTINUE],
                examples=BARGE_IN_EXAMPLES,
            )
        )
        if req.has_active_tasks:
            queries.append(
                QueryIn(
                    id="cancel_task",
                    text="Does user ask to cancel the running background task?",
                    options=[OPT_CANCEL_YES, OPT_CANCEL_NO],
                    examples=[
                        ExampleIn(state="用户插话: 算了别查了停下来", choice=OPT_CANCEL_YES),
                        ExampleIn(state="用户插话: 等一下问你个别的", choice=OPT_CANCEL_NO),
                    ],
                )
            )
        return state, queries

    hist = f"上文: {req.recent_history[-200:]}\n" if req.recent_history else ""
    state = f"{hist}用户: {partial}\n静音: {req.silence_ms}ms"
    if req.pending_confirm:
        state += f"\n待确认: {req.pending_confirm_desc[:120]}"

    queries.append(
        QueryIn(
            id="turn",
            text="Has user finished a complete sentence ready for AI reply (No if paused mid-thought)?",
            options=[OPT_RESPOND, OPT_WAIT],
            examples=TURN_EXAMPLES,
        )
    )

    # Dedicated Rejection ("拒识") query packed into the exact same single TensorRT forward pass!
    if not req.pending_confirm:
        queries.append(
            QueryIn(
                id="engage",
                text="Is user intentionally talking to AI expecting a reply (No if filler like 嗯/哦/哈哈 or self-talk)?",
                options=[OPT_REPLY, OPT_IGNORE],
                examples=ENGAGE_EXAMPLES,
            )
        )

    route_options = [OPT_FAST_CHAT]
    if req.has_kb:
        route_options.append(OPT_KB_QUERY)
    if req.has_tools:
        route_options.append(OPT_AGENT_TOOL)
    if req.has_active_tasks:
        route_options.append(OPT_CANCEL_TASK)

    if len(route_options) >= 2:
        filtered_examples = [e for e in ROUTE_EXAMPLES if e.choice in route_options]
        queries.append(
            QueryIn(
                id="route",
                text="Route request to best handler:",
                options=route_options,
                examples=filtered_examples,
            )
        )

    if req.pending_confirm:
        queries.append(
            QueryIn(
                id="confirm",
                text="Classify tool approval response:",
                options=[OPT_APPROVE, OPT_REJECT, OPT_UNRELATED],
                examples=CONFIRM_EXAMPLES,
            )
        )

    return state, queries


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _model, _engine_desc
    print(f"[JEV] Loading {JEV_MODEL_PATH} on {JEV_DEVICE} (backend={JEV_BACKEND}) ...", flush=True)
    t0 = time.perf_counter()
    if JEV_BACKEND in ("trt", "tensorrt") and JEV_DEVICE.startswith("cuda") and os.path.exists(JEV_TRT_ENGINE_PATH):
        try:
            import sys
            _svc_dir = str(Path(__file__).resolve().parent)
            if _svc_dir not in sys.path:
                sys.path.insert(0, _svc_dir)
            from trt_engine import JevTrtModel

            _model = JevTrtModel(JEV_MODEL_PATH, JEV_TRT_ENGINE_PATH, device=JEV_DEVICE)
            _engine_desc = f"TensorRT-11.5 ({os.path.basename(JEV_TRT_ENGINE_PATH)})"
        except Exception as exc:
            print(f"[JEV] Warn TensorRT load failed ({exc}); falling back to PyTorch BF16", flush=True)
            _model = None

    if _model is None:
        dtype = torch.bfloat16 if JEV_DEVICE.startswith("cuda") else torch.float32
        _model = AutoModel.from_pretrained(
            JEV_MODEL_PATH,
            trust_remote_code=True,
            dtype=dtype,
        ).to(JEV_DEVICE)
        _model.eval()
        _engine_desc = "PyTorch BF16"

    _run_queries_sync(
        "用户: 你好呀\n静音: 500ms",
        [QueryIn(id="warmup", text="Has user finished speaking?", options=[OPT_RESPOND, OPT_WAIT])],
    )
    print(f"[JEV] Ready [{_engine_desc}] in {time.perf_counter() - t0:.2f}s", flush=True)
    yield


app = FastAPI(title="Local Jev System-1 Decision Service", lifespan=lifespan)


@app.get("/health")
async def health():
    vram_mb = await _get_vram_mb_cached()
    return {
        "status": "ok" if _model is not None else "loading",
        "engine": _engine_desc,
        "model": os.path.basename(JEV_MODEL_PATH),
        "device": JEV_DEVICE,
        "vram_allocated_mb": vram_mb,
        "vram_reserved_mb": vram_mb,
    }


@app.post("/v1/decide")
async def decide(req: DecideRequest):
    if _model is None:
        raise HTTPException(status_code=503, detail="Jev model not ready")
    t0 = time.perf_counter()
    async with _infer_lock:
        decisions = await asyncio.to_thread(_run_queries_sync, req.state, req.queries)
    return {
        "decisions": decisions,
        "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
        "model": os.path.basename(JEV_MODEL_PATH),
    }


@app.post("/v1/voice/evaluate")
async def voice_evaluate(req: VoiceEvaluateRequest):
    if _model is None:
        raise HTTPException(status_code=503, detail="Jev model not ready")
    state, queries = _build_voice_queries(req)
    t0 = time.perf_counter()
    async with _infer_lock:
        raw_decisions = await asyncio.to_thread(_run_queries_sync, state, queries)
    latency_ms = round((time.perf_counter() - t0) * 1000, 1)

    remapped = [_remap_decision(d) for d in raw_decisions]
    by_id = {d["id"]: d for d in remapped}
    resolved: dict[str, Any] = {}
    partial = (req.user_partial or "")[-400:]

    if req.mode == "speaking":
        barge = by_id["barge_in"]
        p_yield = barge["probabilities"].get("YIELD", 0.0)
        # Pure backchannels during AI speech should almost never interrupt playback;
        # explicit interrupt commands ("停一下/等一下/换个话题") yield snappily!
        if _is_pure_backchannel(partial):
            threshold = 0.88
        elif _has_interrupt_command(partial):
            threshold = round(0.46 - 0.16 * req.persona_barge_in_sensitivity, 3)  # ~0.37 default
        else:
            threshold = round(0.76 - 0.45 * req.persona_barge_in_sensitivity, 3)
        resolved["action"] = "YIELD" if p_yield >= threshold else "CONTINUE"
        resolved["yield_threshold"] = threshold
        resolved["yield_prob"] = p_yield
        if "cancel_task" in by_id:
            p_cancel = by_id["cancel_task"]["probabilities"].get("CANCEL_TASK", 0.0)
            resolved["cancel_task"] = p_cancel >= 0.60
    else:
        turn = by_id["turn"]
        p_resp = turn["probabilities"].get("RESPOND", 0.0)
        engage_d = by_id.get("engage")
        p_ignore = engage_d["probabilities"].get("IGNORE", 0.0) if engage_d else 0.0

        stripped = partial.strip()
        cleaned = _PUNCT_RE.sub("", stripped)
        ai_asked = _last_ai_asked_question(req.recent_history)
        pure_filler = _is_pure_backchannel(stripped)
        hesitating = _has_trailing_hesitation(stripped)

        # 1) Rejection ("拒识") gate: ignore pure mouth fillers / backchannels / non-directed self-talk!
        should_ignore = False
        ignore_reason = ""
        if not req.pending_confirm:
            if pure_filler and not ai_asked:
                # Wait briefly (<420ms) in case user says "嗯...帮我查一下", then ignore if silence persists
                if req.silence_ms >= 420:
                    should_ignore = True
                    ignore_reason = "mouth_filler_backchannel"
                else:
                    resolved["turn"] = "WAIT"
                    resolved["engage"] = "PENDING_FILLER"
                    resolved["ignore_prob"] = p_ignore
                    resolved["respond_prob"] = p_resp
                    resolved["route"] = "FAST_CHAT"
                    return {
                        "mode": req.mode,
                        "resolved": resolved,
                        "raw": remapped,
                        "latency_ms": latency_ms,
                        "model": os.path.basename(JEV_MODEL_PATH),
                    }
            elif len(cleaned) <= 1 and not ai_asked:
                if req.silence_ms >= 420:
                    should_ignore = True
                    ignore_reason = "single_char_noise"
            elif (
                not hesitating
                and not ai_asked
                and not stripped.endswith(("？", "?"))
                and req.silence_ms >= 450
                and p_ignore >= 0.68
            ):
                should_ignore = True
                ignore_reason = "jev_non_directed_or_self_talk"

        if should_ignore:
            resolved["turn"] = "IGNORE"
            resolved["engage"] = "IGNORE"
            resolved["ignore_prob"] = p_ignore
            resolved["ignore_reason"] = ignore_reason
            resolved["respond_prob"] = p_resp
            resolved["route"] = "IGNORE"
            return {
                "mode": req.mode,
                "resolved": resolved,
                "raw": remapped,
                "latency_ms": latency_ms,
                "model": os.path.basename(JEV_MODEL_PATH),
            }

        # 2) Polite anti-cutoff ("防抢话") turn endpointing!
        # Never commit during trailing hesitation ("那个/就是/然后/我想...") unless long max_wait_ms elapses!
        patience = req.persona_pause_patience
        threshold = round(0.32 + 0.16 * patience, 3)  # default ~0.392 (matches balanced Jev Yes/No distribution)
        min_commit_sil = int(420 + 240 * patience)    # default ~528ms polite pause (overlapped with Speculative LLM!)
        max_wait_ms = int(1250 + 900 * patience + (600 if hesitating else 0))

        explicit_question = stripped.endswith(("？", "?")) and len(cleaned) >= 3 and not hesitating
        fast_question_pass = explicit_question and req.silence_ms >= 350 and p_resp >= threshold
        normal_pass = (not hesitating) and (req.silence_ms >= min_commit_sil) and (p_resp >= threshold)
        timeout_pass = req.silence_ms >= max_wait_ms

        should_respond = fast_question_pass or normal_pass or timeout_pass
        resolved["turn"] = "RESPOND" if should_respond else "WAIT"
        resolved["engage"] = "REPLY"
        resolved["ignore_prob"] = p_ignore
        resolved["turn_threshold"] = threshold
        resolved["min_commit_silence_ms"] = min_commit_sil
        resolved["hesitating"] = hesitating
        resolved["respond_prob"] = p_resp
        resolved["forced_by_timeout"] = (not normal_pass) and (not fast_question_pass) and timeout_pass

        if "route" in by_id:
            resolved["route"] = by_id["route"]["choice"]
            resolved["route_probs"] = by_id["route"]["probabilities"]
        else:
            resolved["route"] = "FAST_CHAT"
            resolved["route_probs"] = {"FAST_CHAT": 1.0}

        if "confirm" in by_id:
            resolved["confirm"] = by_id["confirm"]["choice"]
            resolved["confirm_probs"] = by_id["confirm"]["probabilities"]

    return {
        "mode": req.mode,
        "resolved": resolved,
        "raw": remapped,
        "latency_ms": latency_ms,
        "model": os.path.basename(JEV_MODEL_PATH),
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=JEV_HOST, port=JEV_PORT, log_level="info")

"""Smoke test & latency/VRAM benchmark for AIRE local ASR + TTS + TurnGate services."""

from __future__ import annotations

import json
import subprocess
import time

import httpx


def main() -> None:
    client = httpx.Client(timeout=60.0)

    print("=== 1. Health Checks ===")
    for name, url in [
        ("ASR", "http://127.0.0.1:8101/health"),
        ("TTS", "http://127.0.0.1:8102/health"),
        ("JEV", "http://127.0.0.1:8103/health"),
    ]:
        r = client.get(url)
        print(f"{name}: {r.status_code} {r.json()}")

    print("\n=== 2. TTS -> ASR Roundtrip Benchmark ===")
    t0 = time.perf_counter()
    tts_r = client.post(
        "http://127.0.0.1:8102/v1/audio/speech",
        json={
            "input": "你好，今天北京的天气怎么样，请帮我查一下。",
            "voice": "preset_warm_female",
            "response_format": "wav",
            "language": "Chinese",
        },
    )
    tts_ms = (time.perf_counter() - t0) * 1000
    assert tts_r.status_code == 200, tts_r.text
    print(f"TTS status={tts_r.status_code} bytes={len(tts_r.content)} client_ms={tts_ms:.1f} server_ms={tts_r.headers.get('X-Latency-Ms')}")

    t1 = time.perf_counter()
    asr_r = client.post(
        "http://127.0.0.1:8101/v1/audio/transcriptions",
        files={"file": ("roundtrip.wav", tts_r.content, "audio/wav")},
    )
    asr_ms = (time.perf_counter() - t1) * 1000
    assert asr_r.status_code == 200, asr_r.text
    print(f"ASR status={asr_r.status_code} client_ms={asr_ms:.1f} result={asr_r.json()}")

    print("\n=== 3. Jev System-1 Full-Duplex Decision Tests ===")
    cases = [
        (
            "Backchannel (expect CONTINUE)",
            {
                "mode": "speaking",
                "ai_spoken": "首先我们需要安装依赖，然后再启动三个本地模型服务。",
                "user_partial": "嗯嗯好的",
                "persona_barge_in_sensitivity": 0.55,
            },
        ),
        (
            "Real Barge-in (expect YIELD)",
            {
                "mode": "speaking",
                "ai_spoken": "我来详细给你介绍一下量子纠缠的历史背景和数学公式。",
                "user_partial": "等一下停停，先别讲这个，直接告诉我结果",
                "persona_barge_in_sensitivity": 0.55,
            },
        ),
        (
            "Mid-thought pause (expect WAIT)",
            {
                "mode": "listening",
                "user_partial": "我想让你帮我那个就是...",
                "silence_ms": 420,
                "has_kb": True,
                "has_tools": True,
                "persona_pause_patience": 0.55,
            },
        ),
        (
            "Complete KB query (expect RESPOND + KB_QUERY)",
            {
                "mode": "listening",
                "user_partial": "帮我查一下我上传的知识库文档里架构方案是怎么写的",
                "silence_ms": 500,
                "has_kb": True,
                "has_tools": True,
            },
        ),
        (
            "Complete Tool query (expect RESPOND + AGENT_TOOL)",
            {
                "mode": "listening",
                "user_partial": "帮我上网搜索一下今天最新的 AI 新闻",
                "silence_ms": 500,
                "has_kb": True,
                "has_tools": True,
            },
        ),
    ]
    for label, payload in cases:
        r = client.post("http://127.0.0.1:8103/v1/voice/evaluate", json=payload)
        assert r.status_code == 200, r.text
        d = r.json()
        print(f"[{label}] latency={d['latency_ms']}ms resolved={json.dumps(d['resolved'], ensure_ascii=False)}")

    print("\n=== 4. GPU VRAM Snapshot ===")
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.used,memory.free,memory.total", "--format=csv,noheader"],
        text=True,
    )
    print(out.strip())


if __name__ == "__main__":
    main()

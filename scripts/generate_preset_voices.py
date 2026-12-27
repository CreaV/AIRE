"""Generate crisp 5-second starter reference voice clips for Qwen3-TTS-0.6B-Base presets."""

from __future__ import annotations

import asyncio
import os
import subprocess
from pathlib import Path

import edge_tts

OUT_DIR = Path(os.getenv("AIRE_DATA_ROOT", "./runtime")) / "voices" / "presets"

PRESETS = [
    (
        "preset_warm_female",
        "zh-CN-XiaoxiaoNeural",
        "你好呀，我是你的全双工语音伙伴，不管聊天还是查资料，随时都可以直接开口打断我。",
    ),
    (
        "preset_calm_male",
        "zh-CN-YunxiNeural",
        "你好，我是你的技术搭档。把复杂问题交给我，我会边分析边用最清晰的方式汇报进展。",
    ),
    (
        "preset_lively_girl",
        "zh-CN-XiaoyiNeural",
        "嗨！今天有什么新鲜事想聊吗？灵感来了随时插话，我反应超快，绝不会冷场哦！",
    ),
    (
        "preset_bilingual_coach",
        "en-US-AriaNeural",
        "Hi there! Feel free to jump in at any moment, and we can practice clear natural speaking together.",
    ),
]


async def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for voice_id, edge_voice, text in PRESETS:
        wav_path = OUT_DIR / f"{voice_id}.wav"
        txt_path = OUT_DIR / f"{voice_id}.txt"
        mp3_path = OUT_DIR / f"{voice_id}.tmp.mp3"
        if wav_path.exists() and txt_path.exists():
            print(f"[SKIP] {voice_id} already exists")
            continue
        print(f"[GEN] {voice_id} ({edge_voice})...")
        comm = edge_tts.Communicate(text, edge_voice)
        await comm.save(str(mp3_path))
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(mp3_path),
                "-ac",
                "1",
                "-ar",
                "24000",
                "-c:a",
                "pcm_s16le",
                str(wav_path),
            ],
            check=True,
        )
        mp3_path.unlink(missing_ok=True)
        txt_path.write_text(text, encoding="utf-8")
        print(f"[OK] {wav_path}")


if __name__ == "__main__":
    asyncio.run(main())

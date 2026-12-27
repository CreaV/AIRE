#!/usr/bin/env python3
"""VLA stage-1 CLI — text task in, VLM-driven motion primitives out.

Each step: grab a camera frame over rosbridge -> Gemini / Vertex AI picks one
tool (move / rotate / done) -> bounded MotionPrimitive executes on the robot.

Usage:
    python scripts/robot_vla_cli.py "找到门并停在它面前"
    python scripts/robot_vla_cli.py ws://<robot-ip>:9090 "找到门并停在它面前"
    python scripts/robot_vla_cli.py --url ws://<robot-ip>:9090 "..." --max-steps 15 \
        --model gemini-2.5-flash --save-frames /tmp/vla_run

--save-frames dumps step_NN.jpg per step — the single most useful debugging
artifact when the model does something silly.
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_BACKEND_DIR = _REPO_ROOT / "backend"
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if _BACKEND_DIR.is_dir() and str(_BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKEND_DIR))

from air_engine.cloud.robot.rosbridge_client import RosbridgeClient
from air_engine.cloud.robot.tools import RobotToolRouter
from air_engine.cloud.robot.vlm_agent import DEFAULT_MODEL, RobotVlmAgent
from air_engine.common.env import load_env_file


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run VLA stage-1 visual navigation on MentorPi.")
    parser.add_argument(
        "--url",
        default=None,
        help="rosbridge websocket URL (defaults to AIR_ROBOT_ROSBRIDGE_URL)",
    )
    parser.add_argument("task", help="自然语言任务")
    parser.add_argument("--model", default=None)
    parser.add_argument("--base-url", default=None, help="Optional Gemini / GCP Vertex AI base URL")
    parser.add_argument("--max-steps", type=int, default=20)
    parser.add_argument("--image-topic", default="/viewer/color_compressed")
    parser.add_argument("--save-frames", metavar="DIR", default=None)
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    raw = list(sys.argv[1:] if argv is None else argv)
    # Support legacy positional URL form: robot_vla_cli.py ws://<host>:9090 "task" ...
    if raw and (raw[0].startswith("ws://") or raw[0].startswith("wss://")):
        raw = ["--url", raw[0], *raw[1:]]
    return build_parser().parse_args(raw)


async def main(argv: list[str] | None = None) -> int:
    load_env_file(_REPO_ROOT / ".env")
    args = parse_args(argv)
    url = (args.url or os.getenv("AIR_ROBOT_ROSBRIDGE_URL") or "").strip()
    if not url:
        print(
            "Error: missing rosbridge URL. Pass --url ws://<robot-ip>:9090 "
            "or set AIR_ROBOT_ROSBRIDGE_URL in .env.",
            file=sys.stderr,
        )
        return 2

    model = (args.model or os.getenv("ROBOT_VLA_MODEL") or DEFAULT_MODEL).strip()
    base_url = (args.base_url or os.getenv("CLOUD_LLM_BASE_URL") or "").strip() or None
    cloud_key = (os.getenv("CLOUD_LLM_API_KEY") or "").strip()
    if base_url and cloud_key:
        api_key = cloud_key
    else:
        api_key = (
            os.getenv("GEMINI_API_KEY")
            or os.getenv("GOOGLE_API_KEY")
            or cloud_key
            or None
        )

    save_dir = None
    if args.save_frames:
        save_dir = Path(args.save_frames)
        save_dir.mkdir(parents=True, exist_ok=True)

    def on_step(record, frame_jpeg):
        print(f"  {record.as_history_line()}", flush=True)
        if save_dir is not None and frame_jpeg:
            (save_dir / f"step_{record.index:02d}.jpg").write_bytes(frame_jpeg)

    client = RosbridgeClient(url)
    router = RobotToolRouter(client)
    agent = RobotVlmAgent(
        router,
        client,
        model=model,
        api_key=api_key,
        base_url=base_url,
        image_topic=args.image_topic,
        max_steps=args.max_steps,
    )

    print(f"任务: {args.task}  (model={model}, max_steps={args.max_steps})")
    try:
        outcome = await agent.run(args.task, on_step=on_step)
    finally:
        # Belt and braces: never leave the robot moving when the CLI exits.
        try:
            await router.handle_tool_call("robot.stop", {})
        except Exception:  # noqa: BLE001
            pass
        await client.close()

    status = "✅ 完成" if outcome["success"] else "❌ 未完成"
    print(f"{status} ({outcome['steps']} 步): {outcome['summary']}")
    return 0 if outcome["success"] else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))

#!/usr/bin/env python3
"""Manual test CLI for the robot skill — drive the MentorPi over rosbridge.

Runs the same RobotToolRouter the agent uses, so this verifies the whole
server-side path against the real robot (no LLM involved).

Usage:
    python scripts/robot_cli.py status
    python scripts/robot_cli.py ws://<robot-ip>:9090 status
    python scripts/robot_cli.py move forward 0.5
    python scripts/robot_cli.py rotate 90
    python scripts/robot_cli.py stop
    python scripts/robot_cli.py list_maps loc_3d
    python scripts/robot_cli.py set_mode loc_3d
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from air_engine.cloud.robot.rosbridge_client import RosbridgeClient
from air_engine.cloud.robot.tools import RobotToolRouter
from air_engine.common.env import load_env_file


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Drive the MentorPi robot over rosbridge.")
    parser.add_argument(
        "--url",
        default=None,
        help="rosbridge websocket URL (defaults to AIR_ROBOT_ROSBRIDGE_URL)",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status", help="Query current robot mode and connectivity.")
    sub.add_parser("stop", help="Emergency stop all robot motion.")

    p_move = sub.add_parser("move", help="Bounded closed-loop translation.")
    p_move.add_argument("direction", choices=["forward", "backward", "left", "right"])
    p_move.add_argument("distance", type=float)
    p_move.add_argument("--speed", type=float, default=0.2)

    p_rot = sub.add_parser("rotate", help="Bounded closed-loop in-place rotation.")
    p_rot.add_argument("angle_deg", type=float)
    p_rot.add_argument("--speed", type=float, default=0.6)

    p_maps = sub.add_parser("list_maps", help="List saved 2D/3D maps.")
    p_maps.add_argument("mode", nargs="?", default="loc_2d")

    p_mode = sub.add_parser("set_mode", help="Switch robot mode.")
    p_mode.add_argument("mode", choices=["idle", "slam_2d", "slam_3d", "loc_2d", "loc_3d"])
    p_mode.add_argument("map_or_db", nargs="?", default="")
    p_mode.add_argument("--load-all-nodes", action="store_true")
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    raw = list(sys.argv[1:] if argv is None else argv)
    # Support legacy positional URL form: robot_cli.py ws://<host>:9090 <command> ...
    if raw and (raw[0].startswith("ws://") or raw[0].startswith("wss://")):
        raw = ["--url", raw[0], *raw[1:]]
    return build_parser().parse_args(raw)


def _command_to_tool(args: argparse.Namespace) -> tuple[str, dict]:
    if args.command == "status":
        return "robot.status", {}
    if args.command == "stop":
        return "robot.stop", {}
    if args.command == "move":
        return "robot.move", {
            "direction": args.direction,
            "distance": args.distance,
            "speed": args.speed,
        }
    if args.command == "rotate":
        return "robot.rotate", {"angle_deg": args.angle_deg, "speed": args.speed}
    if args.command == "list_maps":
        return "robot.list_maps", {"mode": args.mode}
    if args.command == "set_mode":
        tool_args: dict = {"mode": args.mode, "load_all_nodes": bool(args.load_all_nodes)}
        if args.map_or_db:
            key = "map_file" if args.mode == "loc_2d" else "database_path"
            tool_args[key] = args.map_or_db
        return "robot.set_mode", tool_args
    raise ValueError(f"Unsupported command: {args.command}")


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

    name, tool_args = _command_to_tool(args)
    client = RosbridgeClient(url)
    router = RobotToolRouter(client)
    try:
        result = await router.handle_tool_call(name, tool_args)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if not result.get("error") else 1
    finally:
        await client.close()


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))

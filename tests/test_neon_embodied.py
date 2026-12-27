"""Comprehensive unit & integration tests for Embodied IoT, Robot/VLM, air_engine Edge & Scripts."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import socket
import struct
import subprocess
import sys
import threading
import warnings
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
import websockets

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from air_engine.cloud.home_assistant.client import HomeAssistantClient
from air_engine.cloud.home_assistant.tools import HomeAssistantToolRouter
from air_engine.cloud.robot.rosbridge_client import RosbridgeClient, RosbridgeError
from air_engine.cloud.robot.tools import RobotToolRouter
from air_engine.cloud.robot.vlm_agent import Decision, RobotVlmAgent
from air_engine.common.intents import IntentRoute
from air_engine.common.protocol import ServerEventType
from air_engine.common.routing import IntentDomain, IntentRequest, RouteTarget
from air_engine.edge.asr.sherpa_onnx_asr import SherpaOnnxAsr
from air_engine.edge.audio.jitter_buffer import JitterBuffer
from air_engine.edge.audio.silero_vad import SileroVadDetector
from air_engine.edge.client.gateway_client import GatewayClient
from air_engine.edge.home_assistant.local_client import LocalHomeAssistantClient
from air_engine.edge.mqtt.local_client import LocalMqttClient
from air_engine.edge.nlu.intent_classifier import FastIntentClassifier
from air_engine.edge.router.local_router import LocalIntentRouter
from air_engine.edge.runtime.home_device import HomeDeviceRuntime
from air_engine.edge.speaker.verifier import SpeakerVerifier, load_profile, save_profile
from air_engine.edge.wake.detector import PorcupineWakeWordDetector

FAKE_JPEG = b"\xff\xd8\xff\xe0FAKEJPEG\xff\xd9"


# ===========================================================================
# 1. RobotVlmAgent & robot_vlm_task GCP Vertex AI Support + Cancellation
# ===========================================================================


@pytest.mark.asyncio
async def test_robot_vlm_agent_vertex_ai_rest_aq_key():
    """RobotVlmAgent._plan routes Vertex AI endpoints via app.agent.gemini_native REST with inlineData."""
    captured: dict = {}

    class _FakeResp:
        status_code = 200
        text = "{}"

        def json(self):
            return {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"thought": True, "text": "thinking..."},
                                {
                                    "functionCall": {
                                        "name": "move",
                                        "args": {"direction": "forward", "distance": 0.6},
                                    }
                                },
                            ]
                        }
                    }
                ]
            }

    class _FakeHttpClient:
        async def post(self, url, headers=None, json=None, timeout=None):
            captured["url"] = url
            captured["headers"] = headers
            captured["body"] = json
            captured["timeout"] = timeout
            return _FakeResp()

    agent = RobotVlmAgent(
        router=MagicMock(),
        client=MagicMock(),
        model="gemini-2.5-flash",
        api_key="AQ.test_dummy",
        base_url="https://aiplatform.googleapis.com/v1/projects/my-proj/locations/global/publishers/google",
    )

    with patch("app.agent.gemini_native.get_shared_ipv4_httpx_client", return_value=_FakeHttpClient()):
        decision = await agent._plan("去客厅找水杯", [], FAKE_JPEG)

    assert decision == Decision(name="move", args={"direction": "forward", "distance": 0.6})
    assert captured["url"] == (
        "https://aiplatform.googleapis.com/v1/projects/my-proj/locations/global/"
        "publishers/google/models/gemini-2.5-flash:generateContent"
    )
    assert captured["headers"]["x-goog-api-key"] == "AQ.test_dummy"
    body = captured["body"]
    assert body["toolConfig"] == {"functionCallingConfig": {"mode": "ANY"}}
    assert len(body["tools"][0]["functionDeclarations"]) == 3
    parts = body["contents"][0]["parts"]
    assert parts[1]["inlineData"]["mimeType"] == "image/jpeg"
    assert base64.b64decode(parts[1]["inlineData"]["data"]) == FAKE_JPEG
    assert "systemInstruction" in body


@pytest.mark.asyncio
async def test_robot_vlm_agent_vertex_ai_rest_bearer_token():
    """RobotVlmAgent._plan supports ya29. OAuth2 Bearer tokens and X-Goog-User-Project."""
    captured: dict = {}

    class _FakeResp:
        status_code = 200
        text = "{}"

        def json(self):
            return {
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"functionCall": {"name": "done", "args": {"success": True, "summary": "找到了"}}}
                            ]
                        }
                    }
                ]
            }

    class _FakeHttpClient:
        async def post(self, url, headers=None, json=None, timeout=None):
            captured["headers"] = headers
            return _FakeResp()

    agent = RobotVlmAgent(
        router=MagicMock(),
        client=MagicMock(),
        model="gemini-2.5-flash",
        api_key="ya29.test_dummy",
        base_url="https://aiplatform.googleapis.com/v1/projects/proj-123/locations/global/publishers/google",
    )

    with patch("app.agent.gemini_native.get_shared_ipv4_httpx_client", return_value=_FakeHttpClient()):
        decision = await agent._plan("找门口", [], FAKE_JPEG)

    assert decision.name == "done"
    assert captured["headers"]["Authorization"] == "Bearer ya29.test_dummy"
    assert captured["headers"]["X-Goog-User-Project"] == "proj-123"


def test_robot_vlm_agent_standalone_vertexai_client_init():
    """Standalone air_engine (without gemini_native) initializes google-genai with vertexai=True."""
    created_kwargs: dict = {}

    class _FakeGenai:
        def Client(self, **kwargs):
            created_kwargs.update(kwargs)
            return MagicMock()

    agent = RobotVlmAgent(
        router=MagicMock(),
        client=MagicMock(),
        model="gemini-2.5-flash",
        api_key="AQ.express-key",
        base_url="https://aiplatform.googleapis.com/v1/publishers/google",
    )
    agent._build_standalone_genai_client(_FakeGenai())
    assert created_kwargs["vertexai"] is True
    assert created_kwargs["api_key"] == "AQ.express-key"


@pytest.mark.asyncio
async def test_robot_vlm_task_passes_base_url_and_cancel_event():
    """robot_vlm_task passes base_url and ctx.cancel_event to RobotVlmAgent."""
    from app.embodied.tools import build_embodied_tool_specs

    specs = {s["name"]: s for s in build_embodied_tool_specs()}
    handler = specs["robot_vlm_task"]["handler"]
    cancel_ev = asyncio.Event()
    ctx = SimpleNamespace(db=None, user=None, cancel_event=cancel_ev)
    captured_init: dict = {}

    class _FakeAgent:
        def __init__(self, **kwargs):
            captured_init.update(kwargs)

        async def run(self, task: str):
            return {"success": True, "steps": 2, "summary": f"完成:{task}"}

    with (
        patch(
            "app.embodied.tools.resolve_embodied_config",
            new=AsyncMock(return_value={"robot_rosbridge_url": "ws://127.0.0.1:9099", "robot_vla_model": "gemini-2.5-flash"}),
        ),
        patch(
            "app.embodied.tools.resolve_user_llm_config",
            new=AsyncMock(
                return_value={
                    "base_url": "https://aiplatform.googleapis.com/v1/projects/p/locations/global/publishers/google",
                    "api_key": "AQ.vertex-secret",
                }
            ),
        ),
        patch("air_engine.cloud.robot.vlm_agent.RobotVlmAgent", _FakeAgent),
    ):
        raw = await handler(ctx, task="寻找杯子", max_steps=6)

    parsed = json.loads(raw)
    assert parsed["ok"] is True
    assert captured_init["base_url"] == "https://aiplatform.googleapis.com/v1/projects/p/locations/global/publishers/google"
    assert captured_init["api_key"] == "AQ.vertex-secret"
    assert captured_init["cancel_event"] is cancel_ev


@pytest.mark.asyncio
async def test_robot_vlm_agent_cancel_event_and_cancelled_error_trigger_stop():
    """RobotVlmAgent calls robot.stop when cancel_event is set or task is cancelled."""
    stop_calls: list[tuple[str, dict]] = []

    class _FakeRouter:
        async def handle_tool_call(self, name: str, args: dict):
            stop_calls.append((name, args))
            if name == "robot.move":
                await asyncio.sleep(10.0)
            return {"success": True}

    class _FakeClient:
        async def subscribe_once(self, topic, msg_type, timeout=3.0):
            return {"data": base64.b64encode(FAKE_JPEG).decode()}

    # 1. Pre-set cancel_event stops before motion
    ev = asyncio.Event()
    ev.set()
    agent1 = RobotVlmAgent(router=_FakeRouter(), client=_FakeClient(), cancel_event=ev)
    out = await agent1.run("测试取消")
    assert out["success"] is False
    assert "取消" in out["summary"]
    assert ("robot.stop", {}) in stop_calls

    # 2. Task cancellation mid-move triggers shielded robot.stop and re-raises CancelledError
    stop_calls.clear()
    agent2 = RobotVlmAgent(router=_FakeRouter(), client=_FakeClient())
    agent2._plan = AsyncMock(return_value=Decision("move", {"direction": "forward", "distance": 1.0}))
    task = asyncio.create_task(agent2.run("测试中断"))
    await asyncio.sleep(0.05)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert ("robot.stop", {}) in stop_calls


# ===========================================================================
# 2. LocalMqttClient (paho-mqtt >= 2.0, qos=1 PUBACK, timeout, ClientID)
# ===========================================================================


class _MiniMqttBroker:
    """Minimal MQTT 3.1.1 TCP broker supporting CONNECT/CONNACK and QoS 0/1 PUBLISH/PUBACK."""

    def __init__(self, send_puback: bool = True) -> None:
        self.send_puback = send_puback
        self.client_ids: list[str] = []
        self.published: list[tuple[str, bytes, int]] = []
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind(("127.0.0.1", 0))
        self.port = self._sock.getsockname()[1]
        self._sock.listen(5)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _read_exact(self, conn: socket.socket, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = conn.recv(n - len(buf))
            if not chunk:
                return b""
            buf.extend(chunk)
        return bytes(buf)

    def _read_varint(self, conn: socket.socket) -> int | None:
        multiplier = 1
        value = 0
        while True:
            b = self._read_exact(conn, 1)
            if not b:
                return None
            digit = b[0]
            value += (digit & 127) * multiplier
            multiplier *= 128
            if (digit & 128) == 0:
                return value

    def _handle_conn(self, conn: socket.socket) -> None:
        conn.settimeout(2.0)
        try:
            while not self._stop.is_set():
                first = self._read_exact(conn, 1)
                if not first:
                    break
                pkt_type = (first[0] >> 4) & 0x0F
                flags = first[0] & 0x0F
                rem_len = self._read_varint(conn)
                if rem_len is None:
                    break
                body = self._read_exact(conn, rem_len)
                if len(body) < rem_len:
                    break

                if pkt_type == 1:  # CONNECT
                    # Protocol name (2+len) + level(1) + flags(1) + keepalive(2)
                    plen = struct.unpack("!H", body[0:2])[0]
                    offset = 2 + plen + 4
                    cid_len = struct.unpack("!H", body[offset : offset + 2])[0]
                    cid = body[offset + 2 : offset + 2 + cid_len].decode("utf-8", errors="replace")
                    self.client_ids.append(cid)
                    conn.sendall(b"\x20\x02\x00\x00")  # CONNACK accepted
                elif pkt_type == 3:  # PUBLISH
                    qos = (flags >> 1) & 0x03
                    tlen = struct.unpack("!H", body[0:2])[0]
                    topic = body[2 : 2 + tlen].decode("utf-8", errors="replace")
                    idx = 2 + tlen
                    pkt_id = None
                    if qos > 0:
                        pkt_id = struct.unpack("!H", body[idx : idx + 2])[0]
                        idx += 2
                    payload = body[idx:]
                    self.published.append((topic, payload, qos))
                    if qos == 1 and pkt_id is not None and self.send_puback:
                        conn.sendall(struct.pack("!BBH", 0x40, 2, pkt_id))
                elif pkt_type == 14:  # DISCONNECT
                    break
        except (OSError, TimeoutError):
            pass
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def _serve(self) -> None:
        self._sock.settimeout(0.2)
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(target=self._handle_conn, args=(conn,), daemon=True).start()

    def close(self) -> None:
        self._stop.set()
        try:
            self._sock.close()
        except OSError:
            pass
        self._thread.join(timeout=1.0)


@pytest.mark.asyncio
async def test_local_mqtt_qos1_no_deadlock_unique_client_id_no_deprecation():
    """LocalMqttClient uses CallbackAPIVersion.VERSION2, unique client_id, and completes qos=1 via loop_start."""
    broker = _MiniMqttBroker(send_puback=True)
    try:
        client = LocalMqttClient(host="127.0.0.1", port=broker.port, client_id="air-edge", publish_timeout=3.0)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res1 = await client.publish("home/living/lamp", "ON", qos=1)
            res2 = await client.publish("home/living/lamp", "OFF", qos=1)
        dep_warnings = [w for w in caught if issubclass(w.category, DeprecationWarning)]
        assert dep_warnings == [], f"Unexpected DeprecationWarnings: {dep_warnings}"
        assert res1["published"] is True
        assert res2["published"] is True
        assert len(broker.client_ids) == 2
        assert broker.client_ids[0].startswith("air-edge-")
        assert broker.client_ids[1].startswith("air-edge-")
        assert broker.client_ids[0] != broker.client_ids[1]
        assert broker.published == [
            ("home/living/lamp", b"ON", 1),
            ("home/living/lamp", b"OFF", 1),
        ]
    finally:
        broker.close()


@pytest.mark.asyncio
async def test_local_mqtt_qos1_timeout_raises_instead_of_deadlock():
    """If broker withholds PUBACK, LocalMqttClient raises TimeoutError cleanly instead of hanging."""
    broker = _MiniMqttBroker(send_puback=False)
    try:
        client = LocalMqttClient(host="127.0.0.1", port=broker.port, publish_timeout=0.4)
        with pytest.raises(TimeoutError):
            await client.publish("home/test", "ping", qos=1)
    finally:
        broker.close()


def test_local_mqtt_from_env_handles_empty_port(monkeypatch):
    monkeypatch.setenv("MQTT_HOST", "127.0.0.1")
    monkeypatch.setenv("MQTT_PORT", "")
    client = LocalMqttClient.from_env()
    assert client.port == 1883


@pytest.mark.asyncio
async def test_mqtt_publish_tool_catches_connection_error():
    from app.embodied.tools import build_embodied_tool_specs

    specs = {s["name"]: s for s in build_embodied_tool_specs()}
    handler = specs["mqtt_publish"]["handler"]
    ctx = SimpleNamespace(db=None)

    with (
        patch(
            "app.embodied.tools.resolve_embodied_config",
            new=AsyncMock(return_value={"mqtt_host": "127.0.0.1", "mqtt_port": 1883}),
        ),
        patch(
            "air_engine.edge.mqtt.local_client.LocalMqttClient.publish",
            new=AsyncMock(side_effect=ConnectionRefusedError("broker down")),
        ),
    ):
        raw = await handler(ctx, topic="test/topic", payload="hi", qos=1)

    parsed = json.loads(raw)
    assert parsed["ok"] is False
    assert "broker down" in parsed["error"]


# ===========================================================================
# 3. RosbridgeClient Stale-Socket Reconnect & Runaway Safety
# ===========================================================================


@pytest.mark.asyncio
async def test_rosbridge_stale_socket_reconnect_preserves_caller_future():
    """After a stale socket drops mid-send, call_service and subscribe_once reconnect and succeed."""
    connections = 0
    received_ops: list[dict] = []

    async def handler(ws):
        nonlocal connections
        connections += 1
        conn_num = connections
        if conn_num == 1:
            # Accept first connection, then drop it immediately after client reads/before next send
            await asyncio.sleep(0.02)
            await ws.close(code=1011, reason="robot rebooted")
            return
        async for raw in ws:
            msg = json.loads(raw)
            received_ops.append(msg)
            op = msg.get("op")
            if op == "call_service":
                await ws.send(
                    json.dumps(
                        {
                            "op": "service_response",
                            "id": msg["id"],
                            "service": msg["service"],
                            "values": {"success": True, "message": "ok"},
                            "result": True,
                        }
                    )
                )
            elif op == "subscribe":
                await ws.send(
                    json.dumps(
                        {
                            "op": "publish",
                            "topic": msg["topic"],
                            "msg": {"data": "idle"},
                        }
                    )
                )

    server = await websockets.serve(handler, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    client = RosbridgeClient(f"ws://127.0.0.1:{port}")
    try:
        await client.connect()
        # Simulate stale socket where _ws.send raises ConnectionClosed during call_service
        original_ws = client._ws
        assert original_ws is not None
        await asyncio.sleep(0.08)  # server closed conn #1

        # Re-point _ws to a closed/stale mock socket so _send hits ConnectionClosed inside send()
        class _StaleWs:
            close_code = None

            async def send(self, _data):
                raise websockets.ConnectionClosed(None, None)

            async def close(self):
                self.close_code = 1006

        client._ws = _StaleWs()
        res = await client.call_service("/motion/stop", "std_srvs/srv/Trigger", {})
        assert res == {"success": True, "message": "ok"}

        sub = await client.subscribe_once("/mode/status", "std_msgs/msg/String", timeout=2.0)
        assert sub == {"data": "idle"}
        assert connections >= 2
    finally:
        await client.close()
        server.close()
        await server.wait_closed()


@pytest.mark.asyncio
async def test_rosbridge_concurrent_subscribe_once_and_offline_finally():
    """Concurrent subscribe_once on the same topic both resolve; teardown fails pending subs."""
    async def handler(ws):
        sub_count = 0
        async for raw in ws:
            msg = json.loads(raw)
            if msg.get("op") == "subscribe":
                sub_count += 1
                if sub_count == 2:
                    await ws.send(
                        json.dumps({"op": "publish", "topic": msg["topic"], "msg": {"data": "loc_2d"}})
                    )

    server = await websockets.serve(handler, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    client = RosbridgeClient(f"ws://127.0.0.1:{port}")
    try:
        r1, r2 = await asyncio.gather(
            client.subscribe_once("/mode/status", "std_msgs/msg/String", timeout=2.0),
            client.subscribe_once("/mode/status", "std_msgs/msg/String", timeout=2.0),
        )
        assert r1 == {"data": "loc_2d"}
        assert r2 == {"data": "loc_2d"}
    finally:
        await client.close()
        server.close()
        await server.wait_closed()


@pytest.mark.asyncio
async def test_rosbridge_send_action_goal_cancels_on_cancelled_error():
    """Cancelling send_action_goal sends cancel_action_goal via shield before re-raising."""
    received: list[dict] = []

    async def handler(ws):
        async for raw in ws:
            msg = json.loads(raw)
            received.append(msg)
            # Never finish the action so caller cancels mid-flight

    server = await websockets.serve(handler, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    client = RosbridgeClient(f"ws://127.0.0.1:{port}")
    try:
        task = asyncio.create_task(
            client.send_action_goal(
                "/motion/primitive",
                "mentorpi_msgs/action/MotionPrimitive",
                {"type": "forward", "distance": 1.5},
                timeout=30.0,
            )
        )
        await asyncio.sleep(0.08)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.sleep(0.05)
        cancel_ops = [m for m in received if m.get("op") == "cancel_action_goal"]
        assert len(cancel_ops) == 1
        assert cancel_ops[0]["action"] == "/motion/primitive"
    finally:
        await client.close()
        server.close()
        await server.wait_closed()


@pytest.mark.asyncio
async def test_robot_move_and_rotate_emergency_stop_on_cancel_and_client_eviction():
    """robot_move & robot_rotate send robot.stop on CancelledError; URL changes close stale clients."""
    from app.embodied import tools as embodied_tools

    specs = {s["name"]: s for s in embodied_tools.build_embodied_tool_specs()}
    calls: list[str] = []

    class _SlowRouter:
        async def handle_tool_call(self, name: str, args: dict):
            calls.append(name)
            if name in ("robot.move", "robot.rotate"):
                await asyncio.sleep(10.0)
            return {"success": True}

    ctx = SimpleNamespace(db=None)
    with (
        patch("app.embodied.tools.resolve_embodied_config", new=AsyncMock(return_value={"robot_rosbridge_url": "ws://r1:9090"})),
        patch("app.embodied.tools._get_robot_router", return_value=(_SlowRouter(), MagicMock(), "ws://r1:9090")),
    ):
        t_move = asyncio.create_task(specs["robot_move"]["handler"](ctx, direction="forward", distance=1.0))
        await asyncio.sleep(0.03)
        t_move.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t_move

        t_rot = asyncio.create_task(specs["robot_rotate"]["handler"](ctx, angle_deg=90.0))
        await asyncio.sleep(0.03)
        t_rot.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t_rot

    assert calls.count("robot.stop") == 2

    # Verify stale client eviction closes replaced RosbridgeClient
    await embodied_tools.close_robot_clients()
    fake_old = MagicMock(spec=RosbridgeClient)
    fake_old.close = AsyncMock()
    embodied_tools._ROBOT_CLIENTS["ws://old-robot:9090"] = fake_old
    embodied_tools._get_robot_router({"robot_rosbridge_url": "ws://new-robot:9090"})
    await asyncio.sleep(0.05)
    assert "ws://old-robot:9090" not in embodied_tools._ROBOT_CLIENTS
    assert "ws://new-robot:9090" in embodied_tools._ROBOT_CLIENTS
    fake_old.close.assert_awaited_once()
    await embodied_tools.close_robot_clients()


# ===========================================================================
# 4. Protocol, JitterBuffer, HomeDeviceRuntime, GatewayClient, pc_voice_loop
# ===========================================================================


@pytest.mark.asyncio
async def test_jitter_buffer_drops_oldest_instead_of_deadlocking():
    jb = JitterBuffer(max_chunks=3)
    for i in range(10):
        await asyncio.wait_for(jb.push(f"c{i}".encode()), timeout=0.5)
    items = [await jb.pop(), await jb.pop(), await jb.pop()]
    assert items == [b"c7", b"c8", b"c9"]


@pytest.mark.asyncio
async def test_home_device_runtime_remote_audio_state_transitions():
    assert ServerEventType.RESPONSE_DONE == "response.done"
    rt = HomeDeviceRuntime(gateway_url="ws://127.0.0.1:1", home_assistant=object())

    # RESPONSE_CREATED must NOT set _is_playing_remote_audio = True
    await rt.handle_server_event({"type": ServerEventType.RESPONSE_CREATED, "response_id": "r1"})
    assert rt._is_playing_remote_audio is False

    # RESPONSE_AUDIO_DELTA sets _is_playing_remote_audio = True and buffers PCM
    await rt.handle_server_event(
        {
            "type": ServerEventType.RESPONSE_AUDIO_DELTA,
            "audio": base64.b64encode(b"\x01\x00" * 100).decode("ascii"),
        }
    )
    assert rt._is_playing_remote_audio is True
    assert not rt.jitter_buffer._queue.empty()

    # RESPONSE_DONE clears _is_playing_remote_audio and drains jitter_buffer
    await rt.handle_server_event({"type": ServerEventType.RESPONSE_DONE, "response_id": "r1"})
    assert rt._is_playing_remote_audio is False
    assert rt.jitter_buffer._queue.empty()

    # ERROR also clears _is_playing_remote_audio and drains jitter_buffer
    await rt.handle_server_event(
        {
            "type": ServerEventType.RESPONSE_AUDIO_DELTA,
            "audio": base64.b64encode(b"\x02\x00" * 100).decode("ascii"),
        }
    )
    assert rt._is_playing_remote_audio is True
    await rt.handle_server_event({"type": ServerEventType.ERROR, "error": "boom"})
    assert rt._is_playing_remote_audio is False
    assert rt.jitter_buffer._queue.empty()


@pytest.mark.asyncio
async def test_gateway_client_sends_edge_token_and_session_context():
    seen_headers: dict[str, str] = {}
    seen_messages: list[dict] = []

    async def handler(ws):
        req = getattr(ws, "request", None)
        if req is not None and getattr(req, "headers", None) is not None:
            for k, v in req.headers.items():
                seen_headers[k.lower()] = v
        raw = await ws.recv()
        seen_messages.append(json.loads(raw))
        await asyncio.sleep(0.05)

    server = await websockets.serve(handler, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    client = GatewayClient(
        f"ws://127.0.0.1:{port}",
        edge_token="secret-edge-token-42",
        session_context={"return_audio": True, "sample_rate": 16000},
    )
    try:
        await client.connect()
        await asyncio.sleep(0.05)
        assert seen_headers.get("x-aire-edge-token") == "secret-edge-token-42"
        assert seen_messages[0] == {
            "type": "session.update",
            "context": {"return_audio": True, "sample_rate": 16000},
        }
    finally:
        await client.close()
        server.close()
        await server.wait_closed()


@pytest.mark.asyncio
async def test_pc_voice_loop_no_double_audio_resampling_abort_and_response_done():
    from scripts.pc_voice_loop import (
        AlwaysWakeWordDetector,
        DebugVadDetector,
        DevHomeDeviceRuntime,
        PrintingAsr,
    )

    assert AlwaysWakeWordDetector().detect(b"\x00\x00", 16000) is True
    assert DebugVadDetector is not None and PrintingAsr is not None

    class _FakeAudioOutput:
        def __init__(self, sample_rate: int = 48000):
            self.sample_rate = sample_rate
            self.written: list[bytes] = []
            self.aborted = False
            self.buffered_seconds = 0.0

        async def write(self, pcm: bytes) -> None:
            self.written.append(pcm)

        async def abort(self) -> None:
            self.aborted = True

    class _RecordingTts:
        def __init__(self):
            self.spoken: list[str] = []

        async def speak(self, text: str) -> None:
            self.spoken.append(text)

    out = _FakeAudioOutput(sample_rate=48000)
    tts = _RecordingTts()
    rt = DevHomeDeviceRuntime(
        gateway_url="ws://127.0.0.1:1",
        home_assistant=object(),
        tts=tts,
        audio_output=out,
        speak_cloud_text=True,  # Even if explicitly True, cloud PCM active must suppress double audio!
        max_utterances=1,
        post_utterance_wait_seconds=5.0,
        cloud_reply_timeout_seconds=10.0,
    )
    rt.gateway.send_interrupt = AsyncMock()
    assert rt.gateway.session_context["return_audio"] is True

    # Start waiting window, send text + audio (24kHz -> 48kHz resampled) + response.done
    wait_task = asyncio.create_task(rt._finish_after_cloud_reply_window())
    await rt.handle_server_event({"type": ServerEventType.RESPONSE_CREATED, "response_id": "r1"})
    await rt.handle_server_event({"type": ServerEventType.RESPONSE_TEXT_DELTA, "text": "你好世界。"})
    pcm_24k = b"\x10\x00" * 240  # 480 bytes @ 24kHz -> 960 bytes @ 48kHz
    await rt.handle_server_event(
        {
            "type": ServerEventType.RESPONSE_AUDIO_DELTA,
            "audio": base64.b64encode(pcm_24k).decode("ascii"),
            "sample_rate": 24000,
        }
    )

    # 1. Resampled to 48kHz and jitter_buffer skipped!
    assert len(out.written) == 1
    assert len(out.written[0]) == len(pcm_24k) * 2
    assert rt.jitter_buffer._queue.empty()
    # 2. Local TTS was suppressed to avoid simultaneous double audio!
    assert tts.spoken == []
    assert rt._is_playing_remote_audio is True

    # 3. Barge-in aborts audio_output immediately
    await rt.interrupt_remote_audio()
    assert out.aborted is True
    assert rt._is_playing_remote_audio is False

    # 4. RESPONSE_DONE finishes the wait loop promptly (way faster than 5s post_utterance_wait)
    await rt.handle_server_event({"type": ServerEventType.RESPONSE_DONE, "response_id": "r1"})
    await asyncio.wait_for(wait_task, timeout=1.0)
    assert rt.done.is_set()


# ===========================================================================
# 5. FastIntentClassifier, HomeAssistantClient, FastHome & LocalIntentRouter
# ===========================================================================


@pytest.mark.parametrize(
    "utterance",
    [
        "客厅灯打开了吗？",
        "主卧空调关掉没有？",
        "书房灯是不是开着",
        "厨房灯是否关闭",
        "客厅灯什么状态",
        "卧室灯开了?",
        "客厅灯开着还是关着",
    ],
)
def test_intent_classifier_routes_status_questions_to_cloud(utterance):
    intent = FastIntentClassifier().classify(utterance)
    assert intent.route == IntentRoute.CLOUD, f"Expected CLOUD for question: {utterance}"


@pytest.mark.asyncio
async def test_home_assistant_client_httpx_async_and_router_area_map():
    seen_requests: list[tuple[str, str, str, dict | None]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode()) if request.content else None
        seen_requests.append((request.method, request.url.path, request.headers.get("authorization", ""), body))
        if request.url.path == "/api/states":
            return httpx.Response(
                200,
                json=[{"entity_id": "light.living_main", "state": "off", "attributes": {"friendly_name": "客厅主灯"}}],
            )
        return httpx.Response(200, json={"ok": True})

    mock_http = httpx.AsyncClient(transport=httpx.MockTransport(_handler), base_url="http://ha.test")
    ha = HomeAssistantClient("http://ha.test", "tok-123", http_client=mock_http)
    router = HomeAssistantToolRouter(ha, area_entity_map={"客厅:light": "light.living_main"})

    res = await router.handle_tool_call(
        "home_assistant.call_service",
        {"domain": "light", "service": "turn_on", "service_data": {"area": "客厅", "domain": "light"}},
    )
    assert res == {"ok": True}
    assert seen_requests[0] == (
        "POST",
        "/api/services/light/turn_on",
        "Bearer tok-123",
        {"entity_id": "light.living_main"},
    )
    await ha.aclose()


@pytest.mark.asyncio
async def test_fast_home_control_offline_ha_ambiguous_and_non_dict_map():
    from app.embodied.fast_home import try_fast_home_control

    # 1. Offline / 401 HA during search_entities returns None gracefully (never crashes WS)
    with (
        patch(
            "app.embodied.fast_home.resolve_embodied_config",
            new=AsyncMock(
                return_value={
                    "home_assistant_url": "http://ha.offline:8123",
                    "home_assistant_token": "bad-token",
                    "ha_area_entity_map": "[\"not-a-dict\"]",
                }
            ),
        ),
        patch(
            "air_engine.cloud.home_assistant.tools.HomeAssistantToolRouter.handle_tool_call",
            new=AsyncMock(side_effect=httpx.ConnectError("connection refused")),
        ),
    ):
        assert await try_fast_home_control(db=None, text="打开客厅灯") is None

    # 2. Ambiguous multi-entity room (limit=5 tied scores) returns None
    tied_search = {
        "entities": [
            {"entity_id": "light.living_main", "name": "客厅主灯", "score": 16},
            {"entity_id": "light.living_strip", "name": "客厅灯带", "score": 16},
        ],
        "entity_ids": ["light.living_main", "light.living_strip"],
    }
    mock_router = AsyncMock(return_value=tied_search)
    with (
        patch(
            "app.embodied.fast_home.resolve_embodied_config",
            new=AsyncMock(
                return_value={
                    "home_assistant_url": "http://ha.local:8123",
                    "home_assistant_token": "tok",
                    "ha_area_entity_map": "{}",
                }
            ),
        ),
        patch(
            "air_engine.cloud.home_assistant.tools.HomeAssistantToolRouter.handle_tool_call",
            new=mock_router,
        ),
    ):
        assert await try_fast_home_control(db=None, text="打开客厅灯") is None
        mock_router.assert_awaited_once_with(
            "home_assistant.search_entities",
            {"query": "客厅", "domain": "light", "limit": 5},
        )

    # 3. Clear single winner executes
    clear_search = {
        "entities": [
            {"entity_id": "light.living_main", "name": "客厅灯", "score": 18},
            {"entity_id": "light.living_strip", "name": "氛围", "score": 10},
        ],
        "entity_ids": ["light.living_main", "light.living_strip"],
    }
    mock_seq = AsyncMock(side_effect=[clear_search, {"ok": True}])
    with (
        patch(
            "app.embodied.fast_home.resolve_embodied_config",
            new=AsyncMock(
                return_value={
                    "home_assistant_url": "http://ha.local:8123",
                    "home_assistant_token": "tok",
                    "ha_area_entity_map": "{}",
                }
            ),
        ),
        patch(
            "air_engine.cloud.home_assistant.tools.HomeAssistantToolRouter.handle_tool_call",
            new=mock_seq,
        ),
    ):
        res = await try_fast_home_control(db=None, text="打开客厅灯")
        assert res is not None and res["handled"] is True


@pytest.mark.asyncio
async def test_local_intent_router_and_local_ha_client():
    req = IntentRequest(
        target=RouteTarget.LOCAL,
        domain=IntentDomain.HOME_ASSISTANT,
        action="call_service",
        text="打开客厅灯",
        confidence=0.92,
        arguments={
            "domain": "light",
            "service": "turn_on",
            "service_data": {"area": "客厅", "domain": "light"},
        },
    )

    # 1. Disabled HA client -> handled=False (must NOT claim "已执行")
    disabled_ha = LocalHomeAssistantClient(base_url=None, token=None)
    router = LocalIntentRouter(disabled_ha, mqtt=LocalMqttClient(host=None))
    res = await router.route(req)
    assert res.handled is False

    # 2. Disabled MQTT -> handled=False
    mqtt_req = IntentRequest(
        target=RouteTarget.LOCAL,
        domain=IntentDomain.MQTT,
        action="publish",
        text="发mqtt",
        confidence=0.9,
        arguments={"topic": "home/a", "payload": "1"},
    )
    res_mqtt = await router.route(mqtt_req)
    assert res_mqtt.handled is False

    # 3. Enabled LocalHomeAssistantClient strips invalid "domain" key from service_data
    captured_call: dict = {}

    async def _fake_call_service(domain, service, service_data):
        captured_call["domain"] = domain
        captured_call["service"] = service
        captured_call["service_data"] = dict(service_data)
        return {"ok": True}

    enabled_ha = LocalHomeAssistantClient(base_url="http://ha.local:8123", token="tok")
    enabled_ha.call_service = _fake_call_service
    res_ok = await LocalIntentRouter(enabled_ha, mqtt=LocalMqttClient(host=None)).route(req)
    assert res_ok.handled is True
    assert "domain" not in captured_call["service_data"]
    assert captured_call["service_data"] == {"area_id": "客厅"}

    # 4. Missing target (no area, no entity_id) returns error -> router returns handled=False
    no_target_req = IntentRequest(
        target=RouteTarget.LOCAL,
        domain=IntentDomain.HOME_ASSISTANT,
        action="call_service",
        text="开灯",
        confidence=0.92,
        arguments={"domain": "light", "service": "turn_on", "service_data": {}},
    )
    res_missing = await LocalIntentRouter(enabled_ha, mqtt=LocalMqttClient(host=None)).route(no_target_req)
    assert res_missing.handled is False


@pytest.mark.asyncio
async def test_ha_tools_catch_transport_errors_and_return_error_json():
    from app.embodied.tools import build_embodied_tool_specs

    specs = {s["name"]: s for s in build_embodied_tool_specs()}
    ctx = SimpleNamespace(db=None)
    cfg = {
        "home_assistant_url": "http://ha.offline:8123",
        "home_assistant_token": "tok",
    }
    with (
        patch("app.embodied.tools.resolve_embodied_config", new=AsyncMock(return_value=cfg)),
        patch(
            "air_engine.cloud.home_assistant.tools.HomeAssistantToolRouter.handle_tool_call",
            new=AsyncMock(side_effect=httpx.ConnectError("ha unreachable")),
        ),
    ):
        for tool_name, kwargs in (
            ("ha_search_entities", {"query": "客厅灯"}),
            ("ha_get_state", {"entity_id": "light.living_room"}),
            ("ha_call_service", {"domain": "light", "service": "turn_on", "entity_id": "light.living_room"}),
        ):
            parsed = json.loads(await specs[tool_name]["handler"](ctx, **kwargs))
            assert parsed["ok"] is False
            assert "ha unreachable" in parsed["error"]


@pytest.mark.asyncio
async def test_rosbridge_subscribe_once_teardown_does_not_reconnect_in_finally():
    """When connection drops mid-subscribe_once, future fails promptly and finally does not reconnect."""
    connect_calls = 0

    async def handler(ws):
        nonlocal connect_calls
        connect_calls += 1
        await ws.recv()  # wait for subscribe
        await ws.close(code=1011, reason="drop")

    server = await websockets.serve(handler, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    client = RosbridgeClient(f"ws://127.0.0.1:{port}")
    try:
        with pytest.raises(RosbridgeError):
            await client.subscribe_once("/viewer/color_compressed", "sensor_msgs/msg/CompressedImage", timeout=5.0)
        assert connect_calls == 1
        assert client._sub_futures == {}
    finally:
        await client.close()
        server.close()
        await server.wait_closed()


# ===========================================================================
# 6. Edge Detectors, Odd-Byte Guards, CLI Scripts & Shell Scripts
# ===========================================================================


def test_porcupine_buffers_20ms_frames_to_frame_length():
    """PorcupineWakeWordDetector buffers 20ms (320-sample) frames into 512-sample chunks."""
    processed_lengths: list[int] = []

    class _FakePorcupine:
        sample_rate = 16000
        frame_length = 512

        def process(self, samples):
            processed_lengths.append(len(samples))
            return 0 if len(processed_lengths) == 2 else -1

        def delete(self):
            pass

    det = PorcupineWakeWordDetector.__new__(PorcupineWakeWordDetector)
    det._porcupine = _FakePorcupine()
    det._pcm_buffer = bytearray()

    frame_20ms = b"\x01\x00" * 320  # 640 bytes = 320 samples
    assert det.detect(frame_20ms, 16000) is False  # 320 < 512 buffered
    assert processed_lengths == []
    assert det.detect(frame_20ms, 16000) is False  # 640 -> processes 512, leaves 128
    assert processed_lengths == [512]
    assert det.detect(frame_20ms, 16000) is False  # 448 < 512 buffered
    assert det.detect(frame_20ms, 16000) is True   # 768 -> processes 2nd 512 -> match!
    assert processed_lengths == [512, 512]


def test_silero_vad_drains_segments_and_guards_odd_bytes():
    class _DrainingVad:
        def __init__(self):
            self.segments = 2
            self.popped = 0
            self.last_len = 0

        def accept_waveform(self, samples):
            self.last_len = len(samples)

        def is_speech_detected(self):
            return True

        def empty(self):
            return self.segments <= 0

        def pop(self):
            self.segments -= 1
            self.popped += 1

    det = SileroVadDetector(model="m", sample_rate=16000)
    fake = _DrainingVad()
    det._vad = fake

    # Odd-length PCM (641 bytes -> 640 bytes = 320 samples) does not raise ValueError
    assert det.is_speech(b"\x01\x00" * 320 + b"\xff", 16000) is True
    assert fake.last_len == 320
    assert fake.popped == 2 and fake.empty()

    with pytest.raises(ValueError):
        det.is_speech(b"\x01\x00" * 320, 8000)


def test_speaker_verifier_and_asr_odd_bytes_and_mkdir(tmp_path):
    # save_profile auto-creates missing parent directories
    nested = tmp_path / "deep" / "nested" / "owner.json"
    save_profile(str(nested), [0.5, 0.5])
    assert load_profile(str(nested)) == [0.5, 0.5]

    # Odd-byte PCM guard in SpeakerVerifier.embed
    class _FakeStream:
        def __init__(self):
            self.samples_len = 0

        def accept_waveform(self, sr, samples):
            self.samples_len = len(samples)

        def input_finished(self):
            pass

    class _FakeExtractor:
        def create_stream(self):
            self.stream = _FakeStream()
            return self.stream

        def is_ready(self, stream):
            return True

        def compute(self, stream):
            return [1.0, 0.0]

    v = SpeakerVerifier(model="m")
    v._extractor = _FakeExtractor()
    assert v.embed([b"\x01\x00\x02\x00\xff"], 16000) == [1.0, 0.0]
    assert v._extractor.stream.samples_len == 2

    # Odd-byte PCM guard in SherpaOnnxAsr._transcribe
    class _FakeRec:
        def create_stream(self):
            return SimpleNamespace(
                accept_waveform=lambda sr, s: None,
                result=SimpleNamespace(text="你好"),
            )

        def decode_stream(self, s):
            pass

    asr = SherpaOnnxAsr(model="m", tokens="t")
    asr._recognizer = _FakeRec()
    assert asr._transcribe(b"\x01\x00\x02\x00\xff") == "你好"
    assert asr._transcribe(b"\xff") == ""


def test_robot_cli_and_vla_cli_argument_parsing():
    from scripts import robot_cli, robot_vla_cli

    # README form (no positional URL)
    a1 = robot_cli.parse_args(["status"])
    assert a1.url is None and a1.command == "status"

    # Legacy positional URL form
    a2 = robot_cli.parse_args(["ws://192.168.1.9:9090", "move", "forward", "0.5"])
    assert a2.url == "ws://192.168.1.9:9090"
    assert a2.command == "move" and a2.direction == "forward" and a2.distance == 0.5

    # Missing args raises SystemExit(2) cleanly (never IndexError)
    with pytest.raises(SystemExit) as exc_info:
        robot_cli.parse_args(["move", "forward"])
    assert exc_info.value.code == 2

    # VLA CLI README form (no positional URL) + legacy URL form
    v1 = robot_vla_cli.parse_args(["去客厅找水杯"])
    assert v1.url is None and v1.task == "去客厅找水杯"
    v2 = robot_vla_cli.parse_args(["ws://192.168.1.9:9090", "找门", "--max-steps", "10"])
    assert v2.url == "ws://192.168.1.9:9090" and v2.task == "找门" and v2.max_steps == 10


def test_shell_scripts_syntax_and_safe_dotenv_json_parsing(tmp_path):
    for script in ("scripts/start_all.sh", "scripts/stop_all.sh", "scripts/run_tests.sh", "connect.sh"):
        res = subprocess.run(["bash", "-n", str(REPO_ROOT / script)], capture_output=True, text=True)
        assert res.returncode == 0, f"bash -n failed for {script}: {res.stderr}"

    # Verify start_all.sh's load_dotenv handles unquoted JSON without failing under set -euo pipefail
    env_file = tmp_path / ".env"
    env_file.write_text(
        '# comment\n'
        'AIR_HA_AREA_ENTITY_MAP={"客厅:light":"light.living_room"}\n'
        'CLOUD_LLM_API_KEY={"type":"service_account","project_id":"demo"}\n'
        'QUOTED_VAL="hello world"\n',
        encoding="utf-8",
    )
    start_sh = (REPO_ROOT / "scripts" / "start_all.sh").read_text(encoding="utf-8")
    func_def = start_sh.split("load_dotenv() {", 1)[1].split("\n}\n", 1)[0]
    probe = f"""
set -euo pipefail
load_dotenv() {{
{func_def}
}}
load_dotenv "{env_file}"
printf '%s\\n%s\\n%s\\n' "$AIR_HA_AREA_ENTITY_MAP" "$CLOUD_LLM_API_KEY" "$QUOTED_VAL"
"""
    res = subprocess.run(["bash", "-c", probe], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    lines = res.stdout.splitlines()
    assert lines[0] == '{"客厅:light":"light.living_room"}'
    assert lines[1] == '{"type":"service_account","project_id":"demo"}'
    assert lines[2] == "hello world"

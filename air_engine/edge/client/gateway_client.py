from __future__ import annotations

import asyncio
import base64
import inspect
import json
import os
from collections.abc import Awaitable, Callable
from typing import Any

import websockets

from air_engine.common.logging import get_logger

logger = get_logger(__name__)
ServerEventHandler = Callable[[dict[str, Any]], Awaitable[None]]


class GatewayClient:
    def __init__(
        self,
        url: str,
        edge_token: str | None = None,
        session_context: dict[str, Any] | None = None,
        reconnect_initial_delay: float = 0.5,
        reconnect_max_delay: float = 15.0,
    ) -> None:
        self.url = url
        raw_token = edge_token if edge_token is not None else os.getenv("EDGE_API_TOKEN")
        self.edge_token: str | None = (raw_token or "").strip() or None
        self.session_context: dict[str, Any] = dict(session_context or {})
        self.reconnect_initial_delay = reconnect_initial_delay
        self.reconnect_max_delay = reconnect_max_delay
        self._websocket: Any | None = None
        self._receive_task: asyncio.Task | None = None
        self._closed = False

    @property
    def is_connected(self) -> bool:
        return self._websocket is not None and getattr(self._websocket, "close_code", None) is None

    def _connect_kwargs(self) -> dict[str, Any]:
        if not self.edge_token:
            return {}
        headers = {"x-aire-edge-token": self.edge_token}
        try:
            params = inspect.signature(websockets.connect).parameters
        except (TypeError, ValueError):
            params = {}
        if "additional_headers" in params:
            return {"additional_headers": headers}
        return {"extra_headers": headers}

    async def connect(self, context: dict[str, Any] | None = None) -> None:
        if self.is_connected:
            return

        self._closed = False
        self._websocket = await websockets.connect(self.url, **self._connect_kwargs())
        merged_context = dict(self.session_context)
        if context:
            merged_context.update(context)
        await self.send_session_update(merged_context)

    async def run(self, on_event: ServerEventHandler | None = None) -> None:
        await self.connect()
        if on_event is not None:
            await self.receive_forever(on_event)

    async def close(self) -> None:
        self._closed = True
        if self._receive_task and not self._receive_task.done():
            self._receive_task.cancel()
        if self.is_connected and self._websocket is not None:
            await self._websocket.close()
        self._websocket = None

    async def start_receiving(self, on_event: ServerEventHandler) -> None:
        await self.connect()
        if self._receive_task and not self._receive_task.done():
            return
        self._receive_task = asyncio.create_task(self.receive_forever(on_event))

    async def receive_forever(self, on_event: ServerEventHandler) -> None:
        delay = self.reconnect_initial_delay
        while not self._closed:
            try:
                await self.connect()
                assert self._websocket is not None
                delay = self.reconnect_initial_delay
                async for raw_message in self._websocket:
                    try:
                        message = json.loads(raw_message)
                    except json.JSONDecodeError:
                        continue
                    await on_event(message)
                # Server closed cleanly; reconnect only if not explicitly closed.
                self._websocket = None
            except asyncio.CancelledError:
                raise
            except (websockets.ConnectionClosed, OSError) as exc:
                self._websocket = None
                if self._closed:
                    break
                logger.warning("gateway.disconnected url=%s err=%s retry_in=%.1fs", self.url, exc, delay)
            if self._closed:
                break
            await asyncio.sleep(delay)
            delay = min(delay * 2.0, self.reconnect_max_delay)

    async def send_session_update(self, context: dict[str, Any]) -> None:
        await self._send({"type": "session.update", "context": context})

    async def send_text_for_cloud_fallback(self, text: str) -> None:
        update_ctx = dict(self.session_context)
        update_ctx["input_mode"] = "edge_asr_text"
        await self.send_session_update(update_ctx)
        await self._send(
            {
                "type": "input_text_buffer.commit",
                "text": text,
            }
        )

    async def send_audio_for_cloud_fallback(
        self,
        audio_chunks: list[bytes],
        sample_rate: int = 16000,
    ) -> None:
        update_ctx = dict(self.session_context)
        update_ctx["input_mode"] = "edge_audio_fallback"
        update_ctx["sample_rate"] = sample_rate
        await self.send_session_update(update_ctx)
        for chunk in audio_chunks:
            await self._send(
                {
                    "type": "input_audio_buffer.append",
                    "audio": base64.b64encode(chunk).decode("utf-8"),
                }
            )
        await self._send({"type": "input_audio_buffer.commit"})

    async def send_interrupt(self) -> None:
        await self._send({"type": "client.interrupt"})

    async def _send(self, message: dict[str, Any]) -> None:
        await self.connect()
        assert self._websocket is not None
        try:
            await self._websocket.send(json.dumps(message))
        except (websockets.ConnectionClosed, OSError):
            self._websocket = None
            await self.connect()
            assert self._websocket is not None
            await self._websocket.send(json.dumps(message))

"""MCP client bridge supporting stdio (admin-only), SSE, and Streamable HTTP servers."""

from __future__ import annotations

import asyncio
import json
import os
from contextlib import AsyncExitStack
from typing import Any

import httpx
from mcp import ClientSession, StdioServerParameters
from mcp.client.sse import sse_client
from mcp.client.stdio import stdio_client
try:
    from mcp.client.streamable_http import streamable_http_client as _streamable_http_client
    _STREAMABLE_NEW_API = True
except ImportError:
    from mcp.client.streamable_http import streamablehttp_client as _streamable_http_client  # type: ignore[attr-defined]
    _STREAMABLE_NEW_API = False

from app.db.models import MCPServerConfig


async def _connect_and_run(server: MCPServerConfig, action_fn):
    transport = (server.transport or "sse").lower()
    async with AsyncExitStack() as stack:
        if transport == "stdio":
            args = json.loads(server.args_json or "[]")
            env_extra = json.loads(server.env_json or "{}")
            env = dict(os.environ)
            env.update({str(k): str(v) for k, v in env_extra.items()})
            params = StdioServerParameters(command=server.command, args=args, env=env)
            read, write = await stack.enter_async_context(stdio_client(params))
        elif transport == "streamable_http":
            headers = json.loads(server.headers_json or "{}")
            if _STREAMABLE_NEW_API:
                http_client = await stack.enter_async_context(httpx.AsyncClient(headers=headers or None))
                res = await stack.enter_async_context(
                    _streamable_http_client(server.url, http_client=http_client)
                )
            else:
                res = await stack.enter_async_context(
                    _streamable_http_client(server.url, headers=headers or None)
                )
            read, write = res[0], res[1]
        else:
            headers = json.loads(server.headers_json or "{}")
            read, write = await stack.enter_async_context(
                sse_client(server.url, headers=headers or None)
            )
        session = await stack.enter_async_context(ClientSession(read, write))
        await session.initialize()
        return await action_fn(session)


async def list_mcp_tools(server: MCPServerConfig, timeout: float = 15.0) -> list[dict[str, Any]]:
    async def _list(session: ClientSession):
        resp = await session.list_tools()
        tools = []
        for t in resp.tools:
            tools.append(
                {
                    "raw_name": t.name,
                    "description": t.description or "",
                    "parameters": t.inputSchema or {"type": "object", "properties": {}},
                }
            )
        return tools

    return await asyncio.wait_for(_connect_and_run(server, _list), timeout=timeout)


async def call_mcp_tool(
    server: MCPServerConfig,
    raw_tool_name: str,
    arguments: dict[str, Any],
    timeout: float = 45.0,
) -> str:
    async def _call(session: ClientSession):
        res = await session.call_tool(raw_tool_name, arguments=arguments)
        parts: list[str] = []
        for c in getattr(res, "content", []) or []:
            txt = getattr(c, "text", None)
            if txt is not None:
                parts.append(str(txt))
            else:
                parts.append(json.dumps(c.model_dump() if hasattr(c, "model_dump") else str(c), ensure_ascii=False))
        return "\n".join(parts) if parts else json.dumps({"ok": True}, ensure_ascii=False)

    return await asyncio.wait_for(_connect_and_run(server, _call), timeout=timeout)

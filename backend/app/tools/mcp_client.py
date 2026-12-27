"""MCP client bridge supporting stdio (admin-only), SSE, and Streamable HTTP servers."""

from __future__ import annotations

import asyncio
import json
import os
from contextlib import AsyncExitStack
from typing import Any, Optional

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
from app.security_ssrf import validate_outbound_url_async


async def _connect_and_run(
    server: MCPServerConfig,
    action_fn,
    *,
    allow_private: Optional[bool] = None,
):
    transport = (server.transport or "sse").lower()
    allow_priv = bool(server.is_global) if allow_private is None else allow_private
    async with AsyncExitStack() as stack:
        if transport == "stdio":
            args = json.loads(server.args_json or "[]")
            env_extra = json.loads(server.env_json or "{}")
            env = dict(os.environ)
            env.update({str(k): str(v) for k, v in env_extra.items()})
            params = StdioServerParameters(command=server.command, args=args, env=env)
            read, write = await stack.enter_async_context(stdio_client(params))
        elif transport == "streamable_http":
            safe_url = await validate_outbound_url_async(server.url, allow_private=allow_priv)
            headers = json.loads(server.headers_json or "{}")
            if _STREAMABLE_NEW_API:
                http_client = await stack.enter_async_context(
                    httpx.AsyncClient(headers=headers or None, follow_redirects=False)
                )
                res = await stack.enter_async_context(
                    _streamable_http_client(safe_url, http_client=http_client)
                )
            else:
                res = await stack.enter_async_context(
                    _streamable_http_client(safe_url, headers=headers or None)
                )
            read, write = res[0], res[1]
        else:
            safe_url = await validate_outbound_url_async(server.url, allow_private=allow_priv)
            headers = json.loads(server.headers_json or "{}")
            read, write = await stack.enter_async_context(
                sse_client(safe_url, headers=headers or None)
            )
        session = await stack.enter_async_context(ClientSession(read, write))
        await session.initialize()
        return await action_fn(session)


async def list_mcp_tools(
    server: MCPServerConfig,
    timeout: float = 15.0,
    allow_private: Optional[bool] = None,
) -> list[dict[str, Any]]:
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

    return await asyncio.wait_for(_connect_and_run(server, _list, allow_private=allow_private), timeout=timeout)


async def call_mcp_tool(
    server: MCPServerConfig,
    raw_tool_name: str,
    arguments: dict[str, Any],
    timeout: float = 45.0,
    allow_private: Optional[bool] = None,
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

    return await asyncio.wait_for(_connect_and_run(server, _call, allow_private=allow_private), timeout=timeout)

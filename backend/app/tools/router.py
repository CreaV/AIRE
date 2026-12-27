"""Tools, Plugins hot-reload, MCP Servers, Declarative HTTP tools, and Skill Pipelines API."""

from __future__ import annotations

import json
from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.security import get_admin_user, get_current_user
from app.db.database import get_db
from app.db.models import CustomHTTPTool, MCPServerConfig, SkillPipeline, ToolPolicy, User
from app.security_ssrf import SSRFBlockedError, validate_outbound_url_async, validate_template_url_async
from app.tools.registry import (
    _BUILTIN_TOOLS,
    _PLUGIN_TOOLS,
    evict_mcp_server_cache,
    get_available_tools_for_user,
    refresh_mcp_server_cache,
    reload_python_plugins,
)

router = APIRouter(prefix="/api/tools", tags=["tools-and-pipelines"])


class ToolPolicyUpdate(BaseModel):
    enabled: bool = True
    require_confirm: bool = False


class MCPServerCreate(BaseModel):
    name: str = Field(min_length=1, max_length=64)
    transport: str = "sse"  # stdio (admin only) | sse | streamable_http
    is_global: bool = False
    command: str = ""
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    url: str = ""
    headers: dict[str, str] = Field(default_factory=dict)
    require_confirm: bool = False


class CustomHTTPToolCreate(BaseModel):
    name: str = Field(min_length=2, max_length=64, pattern=r"^[a-zA-Z][a-zA-Z0-9_]*$")
    description: str = ""
    is_global: bool = False
    method: str = "POST"
    url: str = Field(min_length=8, max_length=512)
    headers: dict[str, str] = Field(default_factory=dict)
    parameters_schema: dict[str, Any] = Field(
        default_factory=lambda: {"type": "object", "properties": {}}
    )
    body_template: dict[str, Any] = Field(default_factory=dict)
    require_confirm: bool = False


class PipelineCreate(BaseModel):
    name: str = Field(min_length=1, max_length=64)
    description: str = ""
    trigger_hint: str = ""
    steps: list[dict[str, Any]] = Field(default_factory=list)
    enabled: bool = True


@router.get("")
async def list_all_tools(
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    tools = await get_available_tools_for_user(db, user, persona=None, include_disabled=True)
    return {
        "tools": [
            {
                "name": rt.name,
                "description": rt.description,
                "source": rt.source,
                "require_confirm": rt.require_confirm,
                "enabled": rt.metadata.get("enabled", True),
                "is_global": rt.is_global,
                "parameters": rt.parameters,
                "metadata": rt.metadata,
            }
            for rt in tools.values()
        ]
    }


@router.put("/policy/{tool_name}")
async def update_tool_policy(
    tool_name: str,
    req: ToolPolicyUpdate,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    effective_confirm = req.require_confirm
    if user.role != "admin" and not effective_confirm:
        # Prevent non-admin from downgrading require_confirm=True on global tools
        current_tools = await get_available_tools_for_user(db, user, persona=None, include_disabled=True)
        rt = current_tools.get(tool_name)
        if rt is not None and rt.is_global and rt.require_confirm:
            effective_confirm = True

    row = (
        await db.execute(
            select(ToolPolicy).where(ToolPolicy.user_id == user.id, ToolPolicy.tool_name == tool_name)
        )
    ).scalar_one_or_none()
    if row:
        row.enabled = req.enabled
        row.require_confirm = effective_confirm
    else:
        db.add(
            ToolPolicy(
                user_id=user.id,
                tool_name=tool_name,
                enabled=req.enabled,
                require_confirm=effective_confirm,
            )
        )
    await db.commit()
    return {"ok": True}


@router.post("/plugins/reload")
async def reload_plugins(_admin: User = Depends(get_admin_user)):
    results = reload_python_plugins()
    return {"loaded": results}


# ---------- MCP Servers ---------- #


@router.get("/mcp")
async def list_mcp_servers(
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    is_admin = user.role == "admin"
    rows = (
        await db.execute(
            select(MCPServerConfig)
            .where(or_(MCPServerConfig.is_global.is_(True), MCPServerConfig.owner_user_id == user.id))
            .order_by(MCPServerConfig.created_at.desc())
        )
    ).scalars().all()
    return {
        "servers": [
            {
                "id": s.id,
                "name": s.name,
                "transport": s.transport,
                "is_global": s.is_global,
                "can_delete": is_admin or (s.owner_user_id == user.id),
                "command": s.command if is_admin else "",
                "url": s.url if (is_admin or not s.is_global) else "",
                "enabled": s.enabled,
                "require_confirm": s.require_confirm,
                "last_status": s.last_status,
                "last_error": s.last_error if (is_admin or not s.is_global) else "",
            }
            for s in rows
        ]
    }


@router.post("/mcp")
async def create_mcp_server(
    req: MCPServerCreate,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    transport = req.transport.lower()
    if transport not in ("stdio", "sse", "streamable_http"):
        raise HTTPException(status_code=400, detail="不支持的 MCP 传输协议")
    if transport == "stdio" and user.role != "admin":
        raise HTTPException(status_code=403, detail="仅管理员可配置本地 stdio MCP Server，普通用户请使用远程 SSE / Streamable HTTP")
    if req.is_global and user.role != "admin":
        raise HTTPException(status_code=403, detail="仅管理员可创建全局 MCP Server")
    if transport in ("sse", "streamable_http"):
        if not req.url.startswith(("http://", "https://")):
            raise HTTPException(status_code=400, detail="远程 MCP Server 需要提供有效的 http(s) URL")
        try:
            await validate_outbound_url_async(req.url.strip(), allow_private=(user.role == "admin"))
        except SSRFBlockedError as exc:
            raise HTTPException(status_code=400, detail=f"URL 安全校验未通过: {exc}") from exc

    srv = MCPServerConfig(
        owner_user_id=None if req.is_global else user.id,
        is_global=req.is_global,
        name=req.name.strip(),
        transport=transport,
        command=req.command.strip() if transport == "stdio" else "",
        args_json=json.dumps(req.args, ensure_ascii=False),
        env_json=json.dumps(req.env, ensure_ascii=False),
        url=req.url.strip(),
        headers_json=json.dumps(req.headers, ensure_ascii=False),
        require_confirm=req.require_confirm,
    )
    db.add(srv)
    await db.commit()
    await db.refresh(srv)
    discovered = await refresh_mcp_server_cache(db, srv, allow_private=(user.role == "admin"))
    return {"server": {"id": srv.id, "name": srv.name, "last_status": srv.last_status, "discovered_tools": len(discovered)}}


@router.post("/mcp/{server_id}/sync")
async def sync_mcp_server(
    server_id: str,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    srv = (
        await db.execute(select(MCPServerConfig).where(MCPServerConfig.id == server_id))
    ).scalar_one_or_none()
    if not srv:
        raise HTTPException(status_code=404, detail="MCP Server 不存在")
    if srv.owner_user_id != user.id and user.role != "admin":
        raise HTTPException(status_code=403, detail="无权同步此 MCP Server")
    tools = await refresh_mcp_server_cache(db, srv, allow_private=(user.role == "admin"))
    return {"status": srv.last_status, "error": srv.last_error, "tools": tools}


@router.delete("/mcp/{server_id}")
async def delete_mcp_server(
    server_id: str,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    srv = (await db.execute(select(MCPServerConfig).where(MCPServerConfig.id == server_id))).scalar_one_or_none()
    if not srv:
        raise HTTPException(status_code=404, detail="MCP Server 不存在")
    if srv.owner_user_id != user.id and user.role != "admin":
        raise HTTPException(status_code=403, detail="无权删除此 MCP Server")
    await db.delete(srv)
    await db.commit()
    evict_mcp_server_cache(server_id)
    return {"ok": True}


# ---------- Declarative HTTP Tools ---------- #


@router.get("/http")
async def list_http_tools(user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db)):
    is_admin = user.role == "admin"
    rows = (
        await db.execute(
            select(CustomHTTPTool)
            .where(or_(CustomHTTPTool.is_global.is_(True), CustomHTTPTool.owner_user_id == user.id))
            .order_by(CustomHTTPTool.created_at.desc())
        )
    ).scalars().all()
    return {
        "http_tools": [
            {
                "id": r.id,
                "name": r.name,
                "description": r.description,
                "method": r.method,
                "url": r.url if (is_admin or not r.is_global) else "",
                "is_global": r.is_global,
                "can_delete": is_admin or (r.owner_user_id == user.id),
                "require_confirm": r.require_confirm,
                "parameters_schema": json.loads(r.parameters_schema_json or "{}"),
                "body_template": json.loads(r.body_template_json or "{}") if (is_admin or not r.is_global) else {},
            }
            for r in rows
        ]
    }


@router.post("/http")
async def create_http_tool(
    req: CustomHTTPToolCreate,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    if req.is_global and user.role != "admin":
        raise HTTPException(status_code=403, detail="仅管理员可创建全局 HTTP 工具")
    clean_name = req.name.strip()
    if clean_name in _BUILTIN_TOOLS or clean_name in _PLUGIN_TOOLS:
        raise HTTPException(status_code=400, detail=f"工具名称 '{clean_name}' 与系统内置或插件工具冲突，请更换名称")
    method = req.method.upper()
    if method not in ("GET", "POST", "PUT", "PATCH", "DELETE"):
        raise HTTPException(status_code=400, detail="不支持的 HTTP 方法")
    try:
        await validate_template_url_async(req.url.strip(), allow_private=(user.role == "admin"))
    except SSRFBlockedError as exc:
        raise HTTPException(status_code=400, detail=f"URL 安全校验未通过: {exc}") from exc

    row = CustomHTTPTool(
        owner_user_id=None if req.is_global else user.id,
        is_global=req.is_global,
        name=clean_name,
        description=req.description.strip(),
        method=method,
        url=req.url.strip(),
        headers_json=json.dumps(req.headers, ensure_ascii=False),
        parameters_schema_json=json.dumps(req.parameters_schema, ensure_ascii=False),
        body_template_json=json.dumps(req.body_template, ensure_ascii=False),
        require_confirm=req.require_confirm,
    )
    db.add(row)
    await db.commit()
    await db.refresh(row)
    return {"http_tool": {"id": row.id, "name": row.name}}


@router.delete("/http/{tool_id}")
async def delete_http_tool(
    tool_id: str,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    row = (await db.execute(select(CustomHTTPTool).where(CustomHTTPTool.id == tool_id))).scalar_one_or_none()
    if not row:
        raise HTTPException(status_code=404, detail="工具不存在")
    if row.owner_user_id != user.id and user.role != "admin":
        raise HTTPException(status_code=403, detail="无权删除")
    await db.delete(row)
    await db.commit()
    return {"ok": True}


# ---------- Reusable Skill Pipelines ---------- #


@router.get("/pipelines")
async def list_pipelines(user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db)):
    rows = (
        await db.execute(
            select(SkillPipeline).where(SkillPipeline.user_id == user.id).order_by(SkillPipeline.updated_at.desc())
        )
    ).scalars().all()
    return {
        "pipelines": [
            {
                "id": p.id,
                "name": p.name,
                "description": p.description,
                "trigger_hint": p.trigger_hint,
                "steps": json.loads(p.steps_json or "[]"),
                "enabled": p.enabled,
            }
            for p in rows
        ]
    }


@router.post("/pipelines")
async def create_pipeline(
    req: PipelineCreate,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    p = SkillPipeline(
        user_id=user.id,
        name=req.name.strip(),
        description=req.description.strip(),
        trigger_hint=req.trigger_hint.strip(),
        steps_json=json.dumps(req.steps, ensure_ascii=False),
        enabled=req.enabled,
    )
    db.add(p)
    await db.commit()
    await db.refresh(p)
    return {"pipeline": {"id": p.id, "name": p.name}}


@router.put("/pipelines/{pipeline_id}")
async def update_pipeline(
    pipeline_id: str,
    req: PipelineCreate,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    p = (
        await db.execute(
            select(SkillPipeline).where(SkillPipeline.id == pipeline_id, SkillPipeline.user_id == user.id)
        )
    ).scalar_one_or_none()
    if not p:
        raise HTTPException(status_code=404, detail="流水线不存在")
    p.name = req.name.strip()
    p.description = req.description.strip()
    p.trigger_hint = req.trigger_hint.strip()
    p.steps_json = json.dumps(req.steps, ensure_ascii=False)
    p.enabled = req.enabled
    await db.commit()
    return {"ok": True}


@router.delete("/pipelines/{pipeline_id}")
async def delete_pipeline(
    pipeline_id: str,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    p = (
        await db.execute(
            select(SkillPipeline).where(SkillPipeline.id == pipeline_id, SkillPipeline.user_id == user.id)
        )
    ).scalar_one_or_none()
    if not p:
        raise HTTPException(status_code=404, detail="流水线不存在")
    await db.delete(p)
    await db.commit()
    return {"ok": True}

"""Reusable Skill Pipeline executor (DAG dependency layers, parallel step execution, whitelist-enforced)."""

from __future__ import annotations

import asyncio
import dataclasses
import json
import re
import uuid
from typing import Any

from sqlalchemy import select

from app.db.database import AsyncSessionLocal
from app.db.models import SkillPipeline
from app.tools.registry import ToolContext, get_available_tools_for_user, invoke_registered_tool

_MAX_PIPELINE_DEPTH = 3


def _render_templates(obj: Any, values: dict[str, str]) -> Any:
    if isinstance(obj, str):
        def _rep(match: re.Match) -> str:
            key = match.group(1).strip()
            return values.get(key, "")
        return re.sub(r"\{\{([^}]+)\}\}", _rep, obj)
    if isinstance(obj, dict):
        return {k: _render_templates(v, values) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_render_templates(x, values) for x in obj]
    return obj


async def execute_skill_pipeline(
    ctx: ToolContext,
    pipeline_id: str,
    inputs: dict[str, Any],
) -> str:
    if pipeline_id in ctx.active_pipeline_ids:
        return json.dumps({"error": "禁止流水线循环递归调用"}, ensure_ascii=False)
    if len(ctx.active_pipeline_ids) >= _MAX_PIPELINE_DEPTH:
        return json.dumps({"error": f"流水线嵌套深度超过限制（最多 {_MAX_PIPELINE_DEPTH} 层）"}, ensure_ascii=False)

    pl = (
        await ctx.db.execute(
            select(SkillPipeline).where(
                SkillPipeline.id == pipeline_id,
                SkillPipeline.user_id == ctx.user.id,
            )
        )
    ).scalar_one_or_none()
    if not pl:
        return json.dumps({"error": "流水线不存在或无权访问"}, ensure_ascii=False)

    steps = json.loads(pl.steps_json or "[]")
    if not steps:
        return json.dumps({"pipeline": pl.name, "results": {}}, ensure_ascii=False)

    catalog = await get_available_tools_for_user(ctx.db, ctx.user, ctx.persona)
    tpl_vars: dict[str, str] = {k: str(v) for k, v in inputs.items()}
    results: dict[str, Any] = {}
    next_active_ids = ctx.active_pipeline_ids | {pipeline_id}

    # Assign unique deterministic step IDs upfront so parallel steps missing "id" never collide
    indexed_steps: list[tuple[str, dict[str, Any]]] = []
    used_sids: set[str] = set()
    for idx, step_obj in enumerate(steps):
        if not isinstance(step_obj, dict):
            continue
        base_sid = str(step_obj.get("id") or f"step_{idx}").strip() or f"step_{idx}"
        sid = base_sid
        suffix = 1
        while sid in used_sids:
            sid = f"{base_sid}_{suffix}"
            suffix += 1
        used_sids.add(sid)
        indexed_steps.append((sid, step_obj))

    remaining = list(indexed_steps)
    completed_ids: set[str] = set()

    # Execute dependency waves (steps with satisfied depends_on run in parallel)
    max_waves = len(remaining) + 1
    for _ in range(max_waves):
        if not remaining:
            break
        if ctx.cancel_event and ctx.cancel_event.is_set():
            break
        ready = [
            item for item in remaining
            if all(dep in completed_ids for dep in (item[1].get("depends_on") or []))
        ]
        if not ready:
            # Break circular/missing dependency gracefully by executing next step
            ready = [remaining[0]]

        async def _run_step(item: tuple[str, dict[str, Any]], *, dedicated_db: bool) -> tuple[str, Any]:
            sid, step = item
            tname = str(step.get("tool_name") or "")
            rt = catalog.get(tname)
            if not rt:
                return sid, {"error": f"工具 '{tname}' 未启用或不在当前白名单中"}
            if rt.source == "pipeline":
                target_pid = str(rt.metadata.get("pipeline_id") or "")
                if target_pid in next_active_ids:
                    return sid, {"error": "禁止流水线循环递归调用"}
                if len(next_active_ids) >= _MAX_PIPELINE_DEPTH:
                    return sid, {"error": f"流水线嵌套深度超过限制（最多 {_MAX_PIPELINE_DEPTH} 层）"}

            args_raw = step.get("args_template") or step.get("args") or {}
            args = _render_templates(args_raw, tpl_vars)
            safe_args = args if isinstance(args, dict) else {}

            if rt.require_confirm:
                if ctx.confirm_callback is None:
                    return sid, {"error": f"工具 '{tname}' 需要用户人工确认，禁止在流水线中绕过确认直接执行"}
                approved = await ctx.confirm_callback(
                    f"pipe_{sid}_{uuid.uuid4().hex[:6]}",
                    tname,
                    safe_args,
                )
                if not approved:
                    return sid, {"status": "rejected_by_user", "error": f"用户取消了流水线步骤 '{tname}'"}

            try:
                if dedicated_db:
                    async with AsyncSessionLocal() as step_db:
                        step_ctx = dataclasses.replace(ctx, db=step_db, active_pipeline_ids=next_active_ids)
                        out = await invoke_registered_tool(rt, step_ctx, safe_args)
                else:
                    step_ctx = dataclasses.replace(ctx, active_pipeline_ids=next_active_ids)
                    out = await invoke_registered_tool(rt, step_ctx, safe_args)
                return sid, out
            except Exception as exc:
                return sid, {"error": str(exc)}

        wave_needs_confirm = any(
            (catalog.get(str(s.get("tool_name") or "")) and catalog[str(s.get("tool_name") or "")].require_confirm)
            for _, s in ready
        )
        if wave_needs_confirm or len(ready) <= 1:
            wave_results = []
            for item in ready:
                if ctx.cancel_event and ctx.cancel_event.is_set():
                    break
                wave_results.append(await _run_step(item, dedicated_db=False))
        else:
            wave_results = await asyncio.gather(*(_run_step(item, dedicated_db=True) for item in ready))

        ready_sids = {sid for sid, _ in ready}
        remaining = [item for item in remaining if item[0] not in ready_sids]
        for sid, out in wave_results:
            completed_ids.add(sid)
            results[sid] = out
            tpl_vars[f"steps.{sid}"] = out if isinstance(out, str) else json.dumps(out, ensure_ascii=False)

    return json.dumps({"pipeline": pl.name, "steps_output": results}, ensure_ascii=False)

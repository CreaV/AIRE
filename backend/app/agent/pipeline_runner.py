"""Reusable Skill Pipeline executor (DAG dependency layers, parallel step execution, whitelist-enforced)."""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any

from sqlalchemy import select

from app.db.models import SkillPipeline
from app.tools.registry import ToolContext, get_available_tools_for_user, invoke_registered_tool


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
    remaining = list(steps)
    completed_ids: set[str] = set()

    # Execute dependency waves (steps with satisfied depends_on run in parallel)
    max_waves = len(steps) + 1
    for _ in range(max_waves):
        if not remaining:
            break
        ready = [
            s for s in remaining
            if all(dep in completed_ids for dep in (s.get("depends_on") or []))
        ]
        if not ready:
            # Break circular/missing dependency gracefully by executing next step
            ready = [remaining[0]]

        async def _run_step(step: dict[str, Any]) -> tuple[str, Any]:
            sid = str(step.get("id") or f"step_{len(completed_ids)}")
            tname = str(step.get("tool_name") or "")
            rt = catalog.get(tname)
            if not rt:
                return sid, {"error": f"工具 '{tname}' 未启用或不在当前白名单中"}
            if rt.source == "pipeline" and rt.metadata.get("pipeline_id") == pipeline_id:
                return sid, {"error": "禁止流水线自递归调用"}
            args_raw = step.get("args_template") or step.get("args") or {}
            args = _render_templates(args_raw, tpl_vars)
            try:
                out = await invoke_registered_tool(rt, ctx, args if isinstance(args, dict) else {})
                return sid, out
            except Exception as exc:
                return sid, {"error": str(exc)}

        wave_results = await asyncio.gather(*(_run_step(s) for s in ready))
        ready_ids = {id(s) for s in ready}
        remaining = [s for s in remaining if id(s) not in ready_ids]
        for sid, out in wave_results:
            completed_ids.add(sid)
            results[sid] = out
            tpl_vars[f"steps.{sid}"] = out if isinstance(out, str) else json.dumps(out, ensure_ascii=False)

    return json.dumps({"pipeline": pl.name, "steps_output": results}, ensure_ascii=False)

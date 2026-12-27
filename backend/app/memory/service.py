"""Three-tier Memory Engine (Working + Episodic + Conflict-Resolving Semantic/Profile Memory)."""

from __future__ import annotations

import json
import math
from typing import Any, Optional

import numpy as np
from openai import AsyncOpenAI
from sqlalchemy import func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.database import AsyncSessionLocal
from app.db.models import Conversation, MemoryItem, Message, Persona, User
from app.kb.embeddings import embed_texts
from app.settings_service import resolve_user_llm_config


def serialize_memory(m: MemoryItem) -> dict[str, Any]:
    return {
        "id": m.id,
        "persona_id": m.persona_id,
        "scope": "global" if m.persona_id is None else "persona",
        "tier": m.tier,
        "category": m.category,
        "content": m.content,
        "importance": m.importance,
        "pinned": m.pinned,
        "source_conversation_id": m.source_conversation_id,
        "created_at": m.created_at.isoformat() if m.created_at else None,
        "updated_at": m.updated_at.isoformat() if m.updated_at else None,
    }


async def recall_memories_for_turn(
    db: AsyncSession,
    user_id: str,
    persona: Optional[Persona],
    query: str,
    llm_cfg: dict[str, Any],
    limit: int = 8,
) -> list[dict[str, Any]]:
    """Recall relevant memories honoring hybrid global/persona scoping."""
    share_global = persona.share_user_profile_memory if persona else True
    conds = []
    if share_global:
        conds.append(MemoryItem.persona_id.is_(None))
    if persona:
        conds.append(MemoryItem.persona_id == persona.id)
    if not conds:
        return []

    rows = (
        await db.execute(
            select(MemoryItem)
            .where(MemoryItem.user_id == user_id, or_(*conds))
            .order_by(MemoryItem.pinned.desc(), MemoryItem.updated_at.desc())
            .limit(80)
        )
    ).scalars().all()
    if not rows:
        return []

    pinned = [m for m in rows if m.pinned]
    unpinned = [m for m in rows if not m.pinned]
    selected: list[MemoryItem] = list(pinned[:limit])

    remaining_slots = limit - len(selected)
    if remaining_slots > 0 and unpinned:
        if query.strip() and len(unpinned) > remaining_slots:
            try:
                vecs = await embed_texts([query] + [m.content for m in unpinned], llm_cfg)
                q_vec = np.asarray(vecs[0], dtype=np.float32)
                m_vecs = np.asarray(vecs[1:], dtype=np.float32)
                sims = m_vecs @ q_vec
                scored = [
                    (float(sims[i]) * 0.75 + float(unpinned[i].importance) * 0.25, unpinned[i])
                    for i in range(len(unpinned))
                ]
                scored.sort(key=lambda x: x[0], reverse=True)
                selected.extend(m for _, m in scored[:remaining_slots])
            except Exception:
                selected.extend(unpinned[:remaining_slots])
        else:
            selected.extend(unpinned[:remaining_slots])

    return [serialize_memory(m) for m in selected]


def format_memories_for_prompt(memories: list[dict[str, Any]]) -> str:
    if not memories:
        return ""
    lines = ["【关于用户的长期记忆（供自然参考，不要生硬背诵）】"]
    for m in memories:
        tag = "全局画像" if m["scope"] == "global" else "角色专属经历"
        lines.append(f"- [{tag}/{m['category']}] {m['content']}")
    return "\n".join(lines)


EXTRACTION_PROMPT = """你是长期记忆管理引擎。给定用户与AI的最近一轮对话，以及已存在的记忆列表，请提取值得长期记住的新信息，并对与已有记忆冲突/更新的条目输出更新指令。

规则：
1. 只提取有长期价值的内容：用户身份/称呼/职业/所在地/喜好习惯/长期项目/重要日程/与当前角色的专属约定。
2. 忽略一次性闲聊、通用常识提问、无长期价值的寒暄。
3. scope 区分：
   - "global": 用户的个人基础画像、长期偏好、事实（跨角色通用）
   - "persona": 仅与当前角色相关的相处约定、昵称、互动经历
4. 若新事实与某条已有记忆矛盾或更完整，输出 action="update" 并给出对应 existing_id。
5. 严格返回 JSON 对象（不要包含 Markdown 代码块外多余文字）：
{
  "ops": [
    {"action": "add", "scope": "global|persona", "tier": "semantic|episodic", "category": "profile|preference|fact|relationship|event", "content": "...", "importance": 0.7},
    {"action": "update", "existing_id": "...", "content": "...", "importance": 0.8}
  ],
  "working_summary_update": ""
}
如果没有需要记录的新记忆，返回 {"ops": [], "working_summary_update": ""}。"""


async def extract_memories_background(
    user_id: str,
    persona_id: Optional[str],
    conversation_id: str,
    user_text: str,
    assistant_text: str,
) -> None:
    """Async background memory extraction & conflict resolution (never blocks voice latency)."""
    if len(user_text.strip()) < 4:
        return
    async with AsyncSessionLocal() as db:
        user = (await db.execute(select(User).where(User.id == user_id))).scalar_one_or_none()
        if not user:
            return
        llm_cfg = await resolve_user_llm_config(db, user)
        llm_mode = llm_cfg.get("llm_mode") or "auto"
        local_base_url = llm_cfg.get("local_llm_base_url") or "http://127.0.0.1:8104/v1"
        local_model = llm_cfg.get("local_llm_model") or "qwen3.5-2b-offline"

        use_local = llm_mode == "local" or (
            llm_mode == "auto" and (not llm_cfg.get("api_key") or not llm_cfg.get("base_url"))
        )
        if use_local:
            api_key = "local-offline"
            base_url = local_base_url
            model_name = local_model
        else:
            api_key = llm_cfg.get("api_key") or ""
            base_url = llm_cfg.get("base_url") or ""
            model_name = llm_cfg.get("fast_model") or llm_cfg.get("strong_model") or ""
        if not api_key or not base_url or not model_name:
            return

        # Gather existing memories for conflict detection
        conds = [MemoryItem.persona_id.is_(None)]
        if persona_id:
            conds.append(MemoryItem.persona_id == persona_id)
        existing = (
            await db.execute(
                select(MemoryItem)
                .where(MemoryItem.user_id == user_id, or_(*conds))
                .order_by(MemoryItem.updated_at.desc())
                .limit(40)
            )
        ).scalars().all()
        existing_str = "\n".join(
            f"- id={m.id} | scope={'global' if m.persona_id is None else 'persona'} | [{m.category}] {m.content}"
            for m in existing
        )

        # Check conversation length accurately (avoid limit(30) summary storm!)
        conv = (
            await db.execute(select(Conversation).where(Conversation.id == conversation_id))
        ).scalar_one_or_none()
        msg_count = int(
            (
                await db.execute(
                    select(func.count()).select_from(Message).where(Message.conversation_id == conversation_id)
                )
            ).scalar_one()
        )
        need_summary = conv is not None and msg_count >= 12 and (msg_count % 6 == 0)

        payload_text = (
            f"已有记忆:\n{existing_str or '(无)'}\n\n"
            f"最新一轮对话:\n用户: {user_text}\nAI: {assistant_text}\n"
        )
        if need_summary and conv:
            payload_text += f"\n当前会话滚动摘要: {conv.working_summary or '(无)'}\n请在 working_summary_update 中用 2-3 句话更新会话要点。"

        try:
            from app.agent.gemini_native import (
                generate_gemini_json,
                is_google_gemini_endpoint,
                make_ipv4_httpx_client,
            )

            if is_google_gemini_endpoint(base_url):
                try:
                    raw_content = await generate_gemini_json(
                        api_key, model_name, EXTRACTION_PROMPT, payload_text, base_url=base_url
                    )
                except Exception:
                    if llm_mode != "auto":
                        raise
                    async with make_ipv4_httpx_client(timeout=30.0) as hc:
                        client = AsyncOpenAI(
                            api_key="local-offline", base_url=local_base_url, http_client=hc, timeout=25.0
                        )
                        resp = await client.chat.completions.create(
                            model=local_model,
                            temperature=0.1,
                            max_tokens=512,
                            messages=[
                                {"role": "system", "content": EXTRACTION_PROMPT},
                                {"role": "user", "content": payload_text},
                            ],
                            response_format={"type": "json_object"},
                            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                        )
                        raw_content = (resp.choices[0].message.content or "{}").strip()
            else:
                extra = {"chat_template_kwargs": {"enable_thinking": False}} if use_local else None
                async with make_ipv4_httpx_client(timeout=30.0) as hc:
                    client = AsyncOpenAI(api_key=api_key, base_url=base_url, http_client=hc, timeout=25.0)
                    kwargs_mem: dict[str, Any] = {
                        "model": model_name,
                        "temperature": 0.1,
                        "max_tokens": 512,
                        "messages": [
                            {"role": "system", "content": EXTRACTION_PROMPT},
                            {"role": "user", "content": payload_text},
                        ],
                        "response_format": {"type": "json_object"},
                    }
                    if extra:
                        kwargs_mem["extra_body"] = extra
                    resp = await client.chat.completions.create(**kwargs_mem)
                    raw_content = (resp.choices[0].message.content or "{}").strip()
            # Strip accidental markdown fence
            if raw_content.startswith("```"):
                raw_content = raw_content.strip("`").lstrip("json").strip()
            data = json.loads(raw_content)
        except Exception:
            return

        if not isinstance(data, dict):
            return

        def _safe_importance(val: Any, default: float = 0.65) -> float:
            try:
                num = float(default if val is None else val)
                if not math.isfinite(num):
                    return default
                return max(0.0, min(1.0, num))
            except (TypeError, ValueError):
                return default

        raw_ops = data.get("ops")
        ops = raw_ops if isinstance(raw_ops, list) else []
        existing_map = {m.id: m for m in existing}
        for op in ops[:5]:
            if not isinstance(op, dict):
                continue
            action = op.get("action")
            content = str(op.get("content") or "").strip()
            if not content:
                continue
            if action == "update" and op.get("existing_id") in existing_map:
                target = existing_map[op["existing_id"]]
                target.content = content
                if "importance" in op:
                    target.importance = _safe_importance(op.get("importance"), default=float(target.importance))
            elif action == "add":
                # Deduplicate near-identical exact text
                if any(m.content.strip() == content for m in existing):
                    continue
                scope = op.get("scope", "global")
                target_pid = None if (scope == "global" or not persona_id) else persona_id
                db.add(
                    MemoryItem(
                        user_id=user_id,
                        persona_id=target_pid,
                        tier=str(op.get("tier") or "semantic")[:16],
                        category=str(op.get("category") or "fact")[:32],
                        content=content[:1000],
                        importance=_safe_importance(op.get("importance"), default=0.65),
                        source_conversation_id=conversation_id,
                    )
                )

        summary_update = str(data.get("working_summary_update") or "").strip()
        if summary_update and conv:
            conv.working_summary = summary_update[:1000]

        await db.commit()

"""Conversations & message history CRUD endpoints."""

from __future__ import annotations

import json
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.security import get_current_user
from app.db.database import get_db
from app.db.models import Conversation, Message, Persona, User

router = APIRouter(prefix="/api/conversations", tags=["conversations"])


class ConversationCreate(BaseModel):
    persona_id: Optional[str] = None
    title: str = "新对话"


@router.get("")
async def list_conversations(
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    rows = (
        await db.execute(
            select(Conversation)
            .where(Conversation.user_id == user.id)
            .order_by(Conversation.updated_at.desc())
            .limit(60)
        )
    ).scalars().all()
    return {
        "conversations": [
            {
                "id": c.id,
                "persona_id": c.persona_id,
                "title": c.title,
                "working_summary": c.working_summary,
                "updated_at": c.updated_at.isoformat() if c.updated_at else None,
            }
            for c in rows
        ]
    }


@router.post("")
async def create_conversation(
    req: ConversationCreate,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    persona_id = req.persona_id or None
    if persona_id is not None:
        owned = (
            await db.execute(
                select(Persona.id).where(Persona.id == persona_id, Persona.user_id == user.id)
            )
        ).scalar_one_or_none()
        if not owned:
            raise HTTPException(status_code=404, detail="人设不存在")
    c = Conversation(user_id=user.id, persona_id=persona_id, title=req.title or "新对话")
    db.add(c)
    await db.commit()
    await db.refresh(c)
    return {
        "conversation": {
            "id": c.id,
            "persona_id": c.persona_id,
            "title": c.title,
            "working_summary": c.working_summary,
        }
    }


@router.get("/{conversation_id}/messages")
async def list_messages(
    conversation_id: str,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    conv = (
        await db.execute(
            select(Conversation).where(Conversation.id == conversation_id, Conversation.user_id == user.id)
        )
    ).scalar_one_or_none()
    if not conv:
        raise HTTPException(status_code=404, detail="对话不存在")
    rows = (
        await db.execute(
            select(Message)
            .where(Message.conversation_id == conversation_id)
            .order_by(Message.created_at.asc())
            .limit(200)
        )
    ).scalars().all()
    out = []
    for m in rows:
        meta = {}
        try:
            meta = json.loads(m.metadata_json or "{}")
        except Exception:
            pass
        out.append(
            {
                "id": m.id,
                "role": m.role,
                "content": m.content,
                "metadata": meta,
                "created_at": m.created_at.isoformat() if m.created_at else None,
            }
        )
    return {"conversation": {"id": conv.id, "title": conv.title, "persona_id": conv.persona_id}, "messages": out}


@router.delete("/{conversation_id}")
async def delete_conversation(
    conversation_id: str,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    conv = (
        await db.execute(
            select(Conversation).where(Conversation.id == conversation_id, Conversation.user_id == user.id)
        )
    ).scalar_one_or_none()
    if not conv:
        raise HTTPException(status_code=404, detail="对话不存在")
    await db.delete(conv)
    await db.commit()
    return {"ok": True}

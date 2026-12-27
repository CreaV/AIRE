"""Memory CRUD, pinning, filtering, and manual creation endpoints."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.security import get_current_user
from app.db.database import get_db
from app.db.models import MemoryItem, Persona, User
from app.memory.service import serialize_memory

router = APIRouter(prefix="/api/memories", tags=["memory"])


class MemoryCreate(BaseModel):
    content: str = Field(min_length=1, max_length=1000)
    persona_id: Optional[str] = None
    tier: str = "semantic"
    category: str = "fact"
    importance: float = Field(default=0.75, ge=0.0, le=1.0)
    pinned: bool = False


class MemoryUpdate(BaseModel):
    content: Optional[str] = Field(default=None, min_length=1, max_length=1000)
    persona_id: Optional[str] = "__KEEP__"
    category: Optional[str] = None
    importance: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    pinned: Optional[bool] = None


@router.get("")
async def list_memories(
    scope: Optional[str] = None,  # global | persona | all
    persona_id: Optional[str] = None,
    q: Optional[str] = None,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    stmt = select(MemoryItem).where(MemoryItem.user_id == user.id)
    if scope == "global":
        stmt = stmt.where(MemoryItem.persona_id.is_(None))
    elif scope == "persona":
        if persona_id:
            stmt = stmt.where(MemoryItem.persona_id == persona_id)
        else:
            stmt = stmt.where(MemoryItem.persona_id.is_not(None))
    elif persona_id:
        stmt = stmt.where(MemoryItem.persona_id == persona_id)

    stmt = stmt.order_by(MemoryItem.pinned.desc(), MemoryItem.updated_at.desc()).limit(200)
    rows = (await db.execute(stmt)).scalars().all()
    if q and q.strip():
        needle = q.strip().lower()
        rows = [m for m in rows if needle in m.content.lower() or needle in m.category.lower()]
    return {"memories": [serialize_memory(m) for m in rows]}


@router.post("")
async def create_memory(
    req: MemoryCreate,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    clean_content = req.content.strip()
    if not clean_content:
        raise HTTPException(status_code=400, detail="记忆内容不能为空")
    persona_id = req.persona_id or None
    if persona_id is not None:
        owned = (
            await db.execute(
                select(Persona.id).where(Persona.id == persona_id, Persona.user_id == user.id)
            )
        ).scalar_one_or_none()
        if not owned:
            raise HTTPException(status_code=404, detail="人设不存在")
    item = MemoryItem(
        user_id=user.id,
        persona_id=persona_id,
        tier=req.tier,
        category=req.category,
        content=clean_content,
        importance=req.importance,
        pinned=req.pinned,
    )
    db.add(item)
    await db.commit()
    await db.refresh(item)
    return {"memory": serialize_memory(item)}


@router.patch("/{memory_id}")
async def update_memory(
    memory_id: str,
    req: MemoryUpdate,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    m = (
        await db.execute(select(MemoryItem).where(MemoryItem.id == memory_id, MemoryItem.user_id == user.id))
    ).scalar_one_or_none()
    if not m:
        raise HTTPException(status_code=404, detail="记忆条目不存在")
    if req.content is not None:
        clean_content = req.content.strip()
        if not clean_content:
            raise HTTPException(status_code=400, detail="记忆内容不能为空")
        m.content = clean_content
    if req.persona_id != "__KEEP__":
        target_pid = req.persona_id or None
        if target_pid is not None:
            owned = (
                await db.execute(
                    select(Persona.id).where(Persona.id == target_pid, Persona.user_id == user.id)
                )
            ).scalar_one_or_none()
            if not owned:
                raise HTTPException(status_code=404, detail="人设不存在")
        m.persona_id = target_pid
    if req.category is not None:
        m.category = req.category
    if req.importance is not None:
        m.importance = req.importance
    if req.pinned is not None:
        m.pinned = req.pinned
    await db.commit()
    await db.refresh(m)
    return {"memory": serialize_memory(m)}


@router.delete("/{memory_id}")
async def delete_memory(
    memory_id: str,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    m = (
        await db.execute(select(MemoryItem).where(MemoryItem.id == memory_id, MemoryItem.user_id == user.id))
    ).scalar_one_or_none()
    if not m:
        raise HTTPException(status_code=404, detail="记忆条目不存在")
    await db.delete(m)
    await db.commit()
    return {"ok": True}

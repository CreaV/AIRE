"""Knowledge Base CRUD, file/URL async ingestion, chunk preview, and recall test endpoints."""

from __future__ import annotations

import asyncio
import uuid
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, Query, UploadFile
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.security import get_current_user
from app.config import settings
from app.db.database import AsyncSessionLocal, get_db
from app.db.models import KBChunk, KBDocument, KnowledgeBase, User
from app.kb.engine import delete_document_index, delete_kb_index, hybrid_search_kb, index_document_chunks, refresh_kb_stats
from app.kb.parser import chunk_text, extract_text_from_file, extract_text_from_url
from app.security_ssrf import SSRFBlockedError, validate_outbound_url_async
from app.settings_service import resolve_user_llm_config

router = APIRouter(prefix="/api/kbs", tags=["knowledge-base"])
_MAX_KB_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB


class KBCreate(BaseModel):
    name: str = Field(min_length=1, max_length=96)
    description: str = ""


class URLIngestRequest(BaseModel):
    url: str = Field(min_length=8, max_length=1024)


class SearchTestRequest(BaseModel):
    query: str = Field(min_length=1)
    kb_ids: list[str] = Field(default_factory=list)
    top_k: int = Field(default=5, ge=1, le=20)


async def _ingest_file_bg(user_id: str, kb_id: str, doc_id: str, file_path: Path, filename: str) -> None:
    async with AsyncSessionLocal() as db:
        user = (await db.execute(select(User).where(User.id == user_id))).scalar_one_or_none()
        doc = (await db.execute(select(KBDocument).where(KBDocument.id == doc_id))).scalar_one_or_none()
        if not doc or not user:
            return
        try:
            text_val = await asyncio.to_thread(extract_text_from_file, file_path, filename)
            chunks = chunk_text(text_val)
            llm_cfg = await resolve_user_llm_config(db, user)
            await index_document_chunks(db, user_id, kb_id, doc, chunks, llm_cfg)
            doc_fresh = (await db.execute(select(KBDocument).where(KBDocument.id == doc_id))).scalar_one_or_none()
            if not doc_fresh:
                return
            doc_fresh.char_count = len(text_val)
            doc_fresh.chunk_count = len(chunks)
            doc_fresh.status = "ready"
            await db.commit()
            await refresh_kb_stats(db, kb_id)
        except Exception as exc:
            await db.rollback()
            doc_err = (await db.execute(select(KBDocument).where(KBDocument.id == doc_id))).scalar_one_or_none()
            if doc_err:
                doc_err.status = "error"
                doc_err.error_msg = str(exc)[:500]
                await db.commit()


async def _ingest_url_bg(user_id: str, kb_id: str, doc_id: str, url: str) -> None:
    async with AsyncSessionLocal() as db:
        user = (await db.execute(select(User).where(User.id == user_id))).scalar_one_or_none()
        doc = (await db.execute(select(KBDocument).where(KBDocument.id == doc_id))).scalar_one_or_none()
        if not doc or not user:
            return
        try:
            title, text_val = await extract_text_from_url(url)
            chunks = chunk_text(text_val)
            llm_cfg = await resolve_user_llm_config(db, user)
            doc.filename = title or url
            await index_document_chunks(db, user_id, kb_id, doc, chunks, llm_cfg)
            doc_fresh = (await db.execute(select(KBDocument).where(KBDocument.id == doc_id))).scalar_one_or_none()
            if not doc_fresh:
                return
            doc_fresh.filename = title or url
            doc_fresh.char_count = len(text_val)
            doc_fresh.chunk_count = len(chunks)
            doc_fresh.status = "ready"
            await db.commit()
            await refresh_kb_stats(db, kb_id)
        except Exception as exc:
            await db.rollback()
            doc_err = (await db.execute(select(KBDocument).where(KBDocument.id == doc_id))).scalar_one_or_none()
            if doc_err:
                doc_err.status = "error"
                doc_err.error_msg = str(exc)[:500]
                await db.commit()


@router.get("")
async def list_kbs(user: User = Depends(get_current_user), db: AsyncSession = Depends(get_db)):
    rows = (
        await db.execute(
            select(KnowledgeBase).where(KnowledgeBase.user_id == user.id).order_by(KnowledgeBase.created_at.desc())
        )
    ).scalars().all()
    return {
        "kbs": [
            {
                "id": k.id,
                "name": k.name,
                "description": k.description,
                "doc_count": k.doc_count,
                "chunk_count": k.chunk_count,
                "created_at": k.created_at.isoformat() if k.created_at else None,
            }
            for k in rows
        ]
    }


@router.post("")
async def create_kb(
    req: KBCreate,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    kb = KnowledgeBase(user_id=user.id, name=req.name.strip(), description=req.description.strip())
    db.add(kb)
    await db.commit()
    await db.refresh(kb)
    return {
        "kb": {
            "id": kb.id,
            "name": kb.name,
            "description": kb.description,
            "doc_count": 0,
            "chunk_count": 0,
        }
    }


@router.delete("/{kb_id}")
async def delete_kb(
    kb_id: str,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    kb = (
        await db.execute(select(KnowledgeBase).where(KnowledgeBase.id == kb_id, KnowledgeBase.user_id == user.id))
    ).scalar_one_or_none()
    if not kb:
        raise HTTPException(status_code=404, detail="知识库不存在")
    docs = (await db.execute(select(KBDocument).where(KBDocument.kb_id == kb_id))).scalars().all()
    for d in docs:
        if d.file_path:
            Path(d.file_path).unlink(missing_ok=True)
    await delete_kb_index(db, user.id, kb_id)
    await db.delete(kb)
    await db.commit()
    return {"ok": True}


@router.get("/{kb_id}/documents")
async def list_documents(
    kb_id: str,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    kb = (
        await db.execute(select(KnowledgeBase).where(KnowledgeBase.id == kb_id, KnowledgeBase.user_id == user.id))
    ).scalar_one_or_none()
    if not kb:
        raise HTTPException(status_code=404, detail="知识库不存在")
    docs = (
        await db.execute(
            select(KBDocument).where(KBDocument.kb_id == kb_id, KBDocument.user_id == user.id).order_by(KBDocument.created_at.desc())
        )
    ).scalars().all()
    return {
        "documents": [
            {
                "id": d.id,
                "filename": d.filename,
                "source_type": d.source_type,
                "source_uri": d.source_uri,
                "status": d.status,
                "error_msg": d.error_msg,
                "chunk_count": d.chunk_count,
                "char_count": d.char_count,
                "created_at": d.created_at.isoformat() if d.created_at else None,
            }
            for d in docs
        ]
    }


@router.post("/{kb_id}/upload")
async def upload_document(
    kb_id: str,
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    kb = (
        await db.execute(select(KnowledgeBase).where(KnowledgeBase.id == kb_id, KnowledgeBase.user_id == user.id))
    ).scalar_one_or_none()
    if not kb:
        raise HTTPException(status_code=404, detail="知识库不存在")

    filename = file.filename or "untitled.txt"
    save_dir = settings.uploads_dir / user.id / kb_id
    save_dir.mkdir(parents=True, exist_ok=True)
    save_path = save_dir / f"{uuid.uuid4().hex}_{Path(filename).name}"

    total = 0
    try:
        with open(save_path, "wb") as out_f:
            while True:
                chunk = await file.read(64 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > _MAX_KB_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"文档超过大小限制 ({_MAX_KB_UPLOAD_BYTES // (1024 * 1024)} MB)",
                    )
                out_f.write(chunk)
        if total == 0:
            raise HTTPException(status_code=400, detail="上传文件为空")
    except Exception:
        save_path.unlink(missing_ok=True)
        raise

    doc = KBDocument(
        kb_id=kb_id,
        user_id=user.id,
        filename=filename,
        source_type="file",
        file_path=str(save_path),
        status="processing",
    )
    db.add(doc)
    await db.commit()
    await db.refresh(doc)

    background_tasks.add_task(_ingest_file_bg, user.id, kb_id, doc.id, save_path, filename)
    return {"document": {"id": doc.id, "filename": doc.filename, "status": doc.status}}


@router.post("/{kb_id}/import-url")
async def import_url(
    kb_id: str,
    req: URLIngestRequest,
    background_tasks: BackgroundTasks,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    kb = (
        await db.execute(select(KnowledgeBase).where(KnowledgeBase.id == kb_id, KnowledgeBase.user_id == user.id))
    ).scalar_one_or_none()
    if not kb:
        raise HTTPException(status_code=404, detail="知识库不存在")
    try:
        safe_url = await validate_outbound_url_async(req.url.strip(), allow_private=False)
    except SSRFBlockedError as exc:
        raise HTTPException(status_code=400, detail=f"URL 安全校验未通过: {exc}") from exc

    doc = KBDocument(
        kb_id=kb_id,
        user_id=user.id,
        filename=safe_url,
        source_type="url",
        source_uri=safe_url,
        status="processing",
    )
    db.add(doc)
    await db.commit()
    await db.refresh(doc)
    background_tasks.add_task(_ingest_url_bg, user.id, kb_id, doc.id, safe_url)
    return {"document": {"id": doc.id, "filename": doc.filename, "status": doc.status}}


@router.delete("/{kb_id}/documents/{doc_id}")
async def delete_document(
    kb_id: str,
    doc_id: str,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    doc = (
        await db.execute(
            select(KBDocument).where(KBDocument.id == doc_id, KBDocument.kb_id == kb_id, KBDocument.user_id == user.id)
        )
    ).scalar_one_or_none()
    if not doc:
        raise HTTPException(status_code=404, detail="文档不存在")
    if doc.file_path:
        Path(doc.file_path).unlink(missing_ok=True)
    await delete_document_index(db, user.id, kb_id, doc_id)
    await db.delete(doc)
    await db.commit()
    return {"ok": True}


@router.get("/{kb_id}/documents/{doc_id}/chunks")
async def list_doc_chunks(
    kb_id: str,
    doc_id: str,
    limit: int = Query(default=50, ge=1, le=200),
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    rows = (
        await db.execute(
            select(KBChunk)
            .where(KBChunk.kb_id == kb_id, KBChunk.doc_id == doc_id, KBChunk.user_id == user.id)
            .order_by(KBChunk.chunk_index.asc())
            .limit(limit)
        )
    ).scalars().all()
    return {
        "chunks": [
            {"id": c.id, "chunk_index": c.chunk_index, "content": c.content}
            for c in rows
        ]
    }


@router.post("/search")
async def test_kb_search(
    req: SearchTestRequest,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    llm_cfg = await resolve_user_llm_config(db, user)
    hits = await hybrid_search_kb(db, user.id, req.query, llm_cfg, kb_ids=req.kb_ids, top_k=req.top_k)
    return {"hits": hits}

"""Hybrid RAG engine: LanceDB vector search + SQLite FTS5 BM25 + RRF fusion."""

from __future__ import annotations

import asyncio
import json
import re
import threading
import uuid
from typing import Any

import jieba
import lancedb
from sqlalchemy import delete, func, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.db.models import KBChunk, KBDocument, KnowledgeBase
from app.kb.embeddings import embed_texts

_lance_lock = threading.Lock()
_lance_db: Any = None
_SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")


def _safe_id(val: str) -> str:
    cleaned = (val or "").strip()
    if not _SAFE_ID_RE.match(cleaned):
        raise ValueError(f"Invalid identifier: {cleaned[:32]}")
    return cleaned


def _get_lance_db():
    global _lance_db
    if _lance_db is None:
        with _lance_lock:
            if _lance_db is None:
                settings.lancedb_dir.mkdir(parents=True, exist_ok=True)
                _lance_db = lancedb.connect(str(settings.lancedb_dir))
    return _lance_db


def _table_name_for_dim(dim: int) -> str:
    return f"kb_vectors_{dim}"


def _tokenize_for_fts(content: str) -> str:
    tokens = [t.strip() for t in jieba.cut_for_search(content) if t.strip()]
    return " ".join(tokens)


def _escape_fts_query(query: str) -> str:
    tokens = [re.sub(r"[^\w\u4e00-\u9fff]+", "", t) for t in jieba.cut_for_search(query)]
    tokens = [t for t in tokens if len(t) >= 1][:16]
    if not tokens:
        return ""
    return " OR ".join(f'"{t}"' for t in tokens)


def _lance_upsert_sync(dim: int, records: list[dict[str, Any]]) -> None:
    if not records:
        return
    db = _get_lance_db()
    tbl_name = _table_name_for_dim(dim)
    with _lance_lock:
        if tbl_name in db.table_names():
            tbl = db.open_table(tbl_name)
            tbl.add(records)
        else:
            db.create_table(tbl_name, data=records)


def _lance_delete_sync(where_clause: str) -> None:
    db = _get_lance_db()
    with _lance_lock:
        for name in db.table_names():
            if name.startswith("kb_vectors_"):
                try:
                    tbl = db.open_table(name)
                    tbl.delete(where_clause)
                except Exception:
                    pass


def _lance_search_sync(
    dim: int,
    query_vec: list[float],
    user_id: str,
    kb_ids: list[str],
    top_k: int,
) -> list[dict[str, Any]]:
    try:
        safe_user = _safe_id(user_id)
        valid_kbs = [_safe_id(k) for k in kb_ids] if kb_ids else []
    except ValueError:
        return []
    db = _get_lance_db()
    tbl_name = _table_name_for_dim(dim)
    with _lance_lock:
        if tbl_name not in db.table_names():
            return []
        tbl = db.open_table(tbl_name)
        where = f"user_id = '{safe_user}'"
        if valid_kbs:
            safe_kbs = ", ".join(f"'{k}'" for k in valid_kbs)
            where += f" AND kb_id IN ({safe_kbs})"
        try:
            rows = tbl.search(query_vec).where(where, prefilter=True).limit(top_k).to_list()
            return rows
        except Exception:
            return []


async def index_document_chunks(
    db: AsyncSession,
    user_id: str,
    kb_id: str,
    doc: KBDocument,
    chunks: list[str],
    llm_cfg: dict[str, Any],
) -> int:
    if not chunks:
        return 0
    safe_did = _safe_id(doc.id)
    vectors = await embed_texts(chunks, llm_cfg)
    dim = len(vectors[0])
    lance_records: list[dict[str, Any]] = []

    # Verify document still exists after potentially slow embedding step
    still_exists = (
        await db.execute(select(KBDocument.id).where(KBDocument.id == doc.id))
    ).scalar_one_or_none()
    if not still_exists:
        return 0

    for idx, (chunk_text_val, vec) in enumerate(zip(chunks, vectors)):
        cid = uuid.uuid4().hex
        db.add(
            KBChunk(
                id=cid,
                kb_id=kb_id,
                doc_id=doc.id,
                user_id=user_id,
                chunk_index=idx,
                content=chunk_text_val,
                metadata_json=json.dumps({"filename": doc.filename, "chunk_index": idx}, ensure_ascii=False),
            )
        )
        fts_tokens = _tokenize_for_fts(chunk_text_val)
        await db.execute(
            text(
                "INSERT INTO kb_chunks_fts (chunk_id, user_id, kb_id, doc_id, tokens) "
                "VALUES (:cid, :uid, :kid, :did, :tok)"
            ),
            {"cid": cid, "uid": user_id, "kid": kb_id, "did": doc.id, "tok": fts_tokens},
        )
        lance_records.append(
            {
                "chunk_id": cid,
                "user_id": user_id,
                "kb_id": kb_id,
                "doc_id": doc.id,
                "filename": doc.filename,
                "content": chunk_text_val,
                "vector": vec,
            }
        )

    # Commit SQLite rows BEFORE writing to LanceDB so FK integrity is guaranteed
    await db.commit()

    # Re-check existence before LanceDB upsert; if LanceDB fails, roll back SQLite rows
    try:
        still_exists = (
            await db.execute(select(KBDocument.id).where(KBDocument.id == doc.id))
        ).scalar_one_or_none()
        if not still_exists:
            await db.execute(text("DELETE FROM kb_chunks_fts WHERE doc_id = :did"), {"did": doc.id})
            await db.execute(delete(KBChunk).where(KBChunk.doc_id == doc.id, KBChunk.user_id == user_id))
            await db.commit()
            return 0
        await asyncio.to_thread(_lance_upsert_sync, dim, lance_records)
    except Exception:
        await db.rollback()
        await db.execute(text("DELETE FROM kb_chunks_fts WHERE doc_id = :did"), {"did": doc.id})
        await db.execute(delete(KBChunk).where(KBChunk.doc_id == doc.id, KBChunk.user_id == user_id))
        await db.commit()
        raise

    # Post-upsert check: if document was deleted concurrently during LanceDB write, purge ghost vectors
    post_exists = (
        await db.execute(select(KBDocument.id).where(KBDocument.id == doc.id))
    ).scalar_one_or_none()
    if not post_exists:
        await asyncio.to_thread(_lance_delete_sync, f"doc_id = '{safe_did}'")
        await db.execute(text("DELETE FROM kb_chunks_fts WHERE doc_id = :did"), {"did": doc.id})
        await db.execute(delete(KBChunk).where(KBChunk.doc_id == doc.id, KBChunk.user_id == user_id))
        await db.commit()
        return 0

    await refresh_kb_stats(db, kb_id)
    return len(chunks)


async def delete_document_index(db: AsyncSession, user_id: str, kb_id: str, doc_id: str) -> None:
    safe_did = _safe_id(doc_id)
    await db.execute(text("DELETE FROM kb_chunks_fts WHERE doc_id = :did"), {"did": doc_id})
    await db.execute(delete(KBChunk).where(KBChunk.doc_id == doc_id, KBChunk.user_id == user_id))
    await db.commit()
    await asyncio.to_thread(_lance_delete_sync, f"doc_id = '{safe_did}'")
    await refresh_kb_stats(db, kb_id)


async def delete_kb_index(db: AsyncSession, user_id: str, kb_id: str) -> None:
    safe_kid = _safe_id(kb_id)
    await db.execute(text("DELETE FROM kb_chunks_fts WHERE kb_id = :kid"), {"kid": kb_id})
    await db.commit()
    await asyncio.to_thread(_lance_delete_sync, f"kb_id = '{safe_kid}'")


async def refresh_kb_stats(db: AsyncSession, kb_id: str) -> None:
    doc_cnt = (
        await db.execute(
            select(func.count()).select_from(KBDocument).where(KBDocument.kb_id == kb_id, KBDocument.status == "ready")
        )
    ).scalar_one()
    chk_cnt = (
        await db.execute(select(func.count()).select_from(KBChunk).where(KBChunk.kb_id == kb_id))
    ).scalar_one()
    kb = (await db.execute(select(KnowledgeBase).where(KnowledgeBase.id == kb_id))).scalar_one_or_none()
    if kb:
        kb.doc_count = doc_cnt
        kb.chunk_count = chk_cnt
        await db.commit()


async def hybrid_search_kb(
    db: AsyncSession,
    user_id: str,
    query: str,
    llm_cfg: dict[str, Any],
    kb_ids: list[str] | None = None,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    query = query.strip()
    if not query:
        return []
    kb_ids = kb_ids or []
    candidate_k = max(top_k * 3, 12)

    # 1) Vector search in LanceDB
    q_vecs = await embed_texts([query], llm_cfg)
    vec_hits: list[dict[str, Any]] = []
    if q_vecs:
        dim = len(q_vecs[0])
        vec_hits = await asyncio.to_thread(
            _lance_search_sync, dim, q_vecs[0], user_id, kb_ids, candidate_k
        )

    # 2) BM25 keyword search in SQLite FTS5
    fts_hits: list[str] = []
    fts_expr = _escape_fts_query(query)
    if fts_expr:
        sql = "SELECT chunk_id FROM kb_chunks_fts WHERE user_id = :uid AND tokens MATCH :q"
        params: dict[str, Any] = {"uid": user_id, "q": fts_expr, "lim": candidate_k}
        if kb_ids:
            placeholders = ", ".join(f":kb{i}" for i in range(len(kb_ids)))
            sql += f" AND kb_id IN ({placeholders})"
            for i, kid in enumerate(kb_ids):
                params[f"kb{i}"] = kid
        sql += " ORDER BY bm25(kb_chunks_fts) LIMIT :lim"
        try:
            rows = (await db.execute(text(sql), params)).fetchall()
            fts_hits = [r[0] for r in rows]
        except Exception:
            fts_hits = []

    # 3) Reciprocal Rank Fusion (RRF)
    rrf_k = 60.0
    scores: dict[str, float] = {}
    meta_by_id: dict[str, dict[str, Any]] = {}

    for rank, row in enumerate(vec_hits):
        cid = row["chunk_id"]
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (rrf_k + rank + 1)
        meta_by_id[cid] = {
            "chunk_id": cid,
            "kb_id": row["kb_id"],
            "doc_id": row["doc_id"],
            "filename": row.get("filename", ""),
            "content": row["content"],
            "source": "hybrid",
        }

    for rank, cid in enumerate(fts_hits):
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (rrf_k + rank + 1)

    ranked_ids = sorted(scores.keys(), key=lambda c: scores[c], reverse=True)[:top_k]
    missing_ids = [cid for cid in ranked_ids if cid not in meta_by_id]
    if missing_ids:
        db_chunks = (
            await db.execute(select(KBChunk).where(KBChunk.id.in_(missing_ids), KBChunk.user_id == user_id))
        ).scalars().all()
        for ch in db_chunks:
            m = {}
            try:
                m = json.loads(ch.metadata_json or "{}")
            except Exception:
                pass
            meta_by_id[ch.id] = {
                "chunk_id": ch.id,
                "kb_id": ch.kb_id,
                "doc_id": ch.doc_id,
                "filename": m.get("filename", ""),
                "content": ch.content,
                "source": "bm25",
            }

    results = []
    for cid in ranked_ids:
        if cid in meta_by_id:
            item = dict(meta_by_id[cid])
            item["score"] = round(scores[cid], 5)
            results.append(item)
    return results

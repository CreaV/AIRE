"""Zero-VRAM CPU local embedder (bge-small-zh-v1.5) & Cloud OpenAI-Compatible embedder."""

from __future__ import annotations

import asyncio
import threading
from typing import Any

import httpx
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from app.config import settings

_cpu_lock = threading.Lock()
_cpu_tokenizer: Any = None
_cpu_model: Any = None


def _ensure_local_embedder() -> tuple[Any, Any]:
    global _cpu_tokenizer, _cpu_model
    if _cpu_model is not None:
        return _cpu_tokenizer, _cpu_model
    with _cpu_lock:
        if _cpu_model is None:
            path = settings.local_embedding_model_path
            _cpu_tokenizer = AutoTokenizer.from_pretrained(path)
            _cpu_model = AutoModel.from_pretrained(path).to("cpu").eval()
    return _cpu_tokenizer, _cpu_model


def _embed_local_cpu_sync(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    tok, model = _ensure_local_embedder()
    all_vecs: list[list[float]] = []
    batch_size = 32
    with torch.inference_mode():
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            enc = tok(batch, padding=True, truncation=True, max_length=512, return_tensors="pt")
            out = model(**enc)
            # BGE uses CLS token pooling + L2 normalization
            vecs = out.last_hidden_state[:, 0]
            vecs = torch.nn.functional.normalize(vecs, p=2, dim=1)
            all_vecs.extend(vecs.cpu().numpy().astype(np.float32).tolist())
    return all_vecs


async def embed_texts(texts: list[str], llm_cfg: dict[str, Any]) -> list[list[float]]:
    if not texts:
        return []
    mode = (llm_cfg.get("embedding_mode") or "local_cpu").lower()
    if mode == "cloud":
        emb_base = (llm_cfg.get("embedding_base_url") or "").strip().rstrip("/")
        llm_base = (llm_cfg.get("base_url") or "").strip().rstrip("/")
        if emb_base and emb_base != llm_base:
            # Never fall back to global/chat LLM api_key when embedding_base_url points to a different host
            base_url = emb_base
            api_key = (llm_cfg.get("embedding_api_key") or "").strip()
        else:
            base_url = emb_base or llm_base
            api_key = (llm_cfg.get("embedding_api_key") or llm_cfg.get("api_key") or "").strip()
        model_name = llm_cfg.get("embedding_model") or "text-embedding-3-small"
        if base_url and api_key:
            async with httpx.AsyncClient(timeout=45.0) as client:
                r = await client.post(
                    f"{base_url}/embeddings",
                    headers={"Authorization": f"Bearer {api_key}"},
                    json={"model": model_name, "input": texts},
                )
                r.raise_for_status()
                data = r.json()["data"]
                data.sort(key=lambda item: item["index"])
                return [item["embedding"] for item in data]
    return await asyncio.to_thread(_embed_local_cpu_sync, texts)

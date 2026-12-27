"""System settings helper and per-user LLM / Embedding / Search resolution."""

from __future__ import annotations

import json
import os
from typing import Any, Optional

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.db.models import SystemSetting, User

DEFAULT_GLOBAL_LLM = {
    "llm_mode": settings.llm_mode,  # cloud | auto | local
    "base_url": settings.cloud_llm_base_url,
    "api_key": settings.cloud_llm_api_key,
    "fast_model": settings.cloud_llm_fast_model,
    "strong_model": settings.cloud_llm_strong_model,
    "local_llm_model": settings.local_llm_model,
    "embedding_mode": settings.embedding_mode,
    "embedding_base_url": settings.cloud_embedding_base_url,
    "embedding_api_key": settings.cloud_embedding_api_key,
    "embedding_model": settings.cloud_embedding_model,
    "search_provider": "ddgs",  # ddgs | tavily | brave
    "search_api_key": "",
}

DEFAULT_MODEL_ENDPOINTS = {
    "asr_url": settings.asr_url,
    "tts_url": settings.tts_url,
    "jev_url": settings.jev_url,
    "local_llm_url": settings.local_llm_url,
}

DEFAULT_EMBODIED_CONFIG = {
    "home_assistant_url": os.getenv("HOME_ASSISTANT_URL", ""),
    "home_assistant_token": os.getenv("HOME_ASSISTANT_TOKEN", ""),
    "ha_area_entity_map": os.getenv("AIR_HA_AREA_ENTITY_MAP", "{}"),
    "mqtt_host": os.getenv("MQTT_HOST", ""),
    "mqtt_port": int(os.getenv("MQTT_PORT", "1883") or 1883),
    "mqtt_username": os.getenv("MQTT_USERNAME", ""),
    "mqtt_password": os.getenv("MQTT_PASSWORD", ""),
    "robot_rosbridge_url": os.getenv("AIR_ROBOT_ROSBRIDGE_URL", ""),
    "robot_vla_model": os.getenv("ROBOT_VLA_MODEL", "gemini-2.5-flash"),
    "speaker_verify_mode": "off",  # off | enrolled | dynamic
    "speaker_threshold": float(os.getenv("SHERPA_ONNX_SPEAKER_THRESHOLD", "0.48") or 0.48),
}


async def get_system_setting(db: AsyncSession, key: str, default: Any) -> Any:
    res = await db.execute(select(SystemSetting).where(SystemSetting.key == key))
    row = res.scalar_one_or_none()
    if not row:
        return default
    try:
        val = json.loads(row.value_json)
        if isinstance(default, dict) and isinstance(val, dict):
            merged = dict(default)
            merged.update(val)
            return merged
        return val
    except Exception:
        return default


async def set_system_setting(db: AsyncSession, key: str, value: Any) -> None:
    res = await db.execute(select(SystemSetting).where(SystemSetting.key == key))
    row = res.scalar_one_or_none()
    payload = json.dumps(value, ensure_ascii=False)
    if row:
        row.value_json = payload
    else:
        db.add(SystemSetting(key=key, value_json=payload))
    await db.commit()


async def resolve_user_llm_config(db: AsyncSession, user: Optional[User]) -> dict[str, Any]:
    global_cfg = await get_system_setting(db, "global_llm", DEFAULT_GLOBAL_LLM)
    endpoints = await resolve_model_endpoints(db)
    merged = dict(global_cfg)
    user_cfg_raw = getattr(user, "llm_config_json", None) if user is not None else None
    if user_cfg_raw:
        try:
            u_cfg = json.loads(user_cfg_raw)
            if isinstance(u_cfg, dict):
                global_base = (global_cfg.get("base_url") or "").strip().rstrip("/")
                global_emb_base = (global_cfg.get("embedding_base_url") or "").strip().rstrip("/")
                global_search_provider = (global_cfg.get("search_provider") or "").strip().lower()

                for k, v in u_cfg.items():
                    if v not in (None, ""):
                        merged[k] = v

                # Never inherit global admin API keys onto a user-overridden custom endpoint
                user_base = (u_cfg.get("base_url") or "").strip().rstrip("/")
                user_emb_base = (u_cfg.get("embedding_base_url") or "").strip().rstrip("/")

                if user_base and user_base != global_base:
                    merged["api_key"] = (u_cfg.get("api_key") or "").strip()
                    if not global_emb_base and not user_emb_base:
                        merged["embedding_api_key"] = (u_cfg.get("embedding_api_key") or "").strip()

                if user_emb_base and user_emb_base != global_emb_base:
                    merged["embedding_api_key"] = (u_cfg.get("embedding_api_key") or "").strip()

                user_search_provider = (u_cfg.get("search_provider") or "").strip().lower()
                if user_search_provider and user_search_provider != global_search_provider:
                    merged["search_api_key"] = (u_cfg.get("search_api_key") or "").strip()

                # Defense-in-depth: never let non-admin user-supplied credentials resolve to host ADC or local files
                if getattr(user, "role", "user") != "admin":
                    for k in ("api_key", "embedding_api_key"):
                        u_val = (u_cfg.get(k) or "").strip()
                        if u_val and (
                            u_val.upper() == "ADC"
                            or (not u_val.startswith("{") and (u_val.lower().endswith(".json") or "/" in u_val or "\\" in u_val))
                        ):
                            merged[k] = ""
        except Exception:
            pass
    local_root = (endpoints.get("local_llm_url") or settings.local_llm_url).rstrip("/")
    merged["local_llm_base_url"] = local_root if local_root.endswith("/v1") else f"{local_root}/v1"
    merged["local_llm_model"] = (merged.get("local_llm_model") or settings.local_llm_model).strip()
    if merged.get("llm_mode") not in ("cloud", "auto", "local"):
        merged["llm_mode"] = settings.llm_mode
    return merged


async def resolve_model_endpoints(db: AsyncSession) -> dict[str, str]:
    return await get_system_setting(db, "model_endpoints", DEFAULT_MODEL_ENDPOINTS)


async def resolve_embodied_config(db: AsyncSession) -> dict[str, Any]:
    return await get_system_setting(db, "embodied_config", DEFAULT_EMBODIED_CONFIG)


def mask_secret(secret: str) -> str:
    if not secret:
        return ""
    if len(secret) <= 8:
        return "*" * len(secret)
    return secret[:4] + "*" * (len(secret) - 8) + secret[-4:]

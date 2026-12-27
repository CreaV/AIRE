"""0ms Deterministic Fast Home Control fast-path (ported from AIRE FastIntentClassifier + HomeAssistant)."""

from __future__ import annotations

import json
import os
import time
from typing import Any, Optional

from sqlalchemy.ext.asyncio import AsyncSession

from air_engine.cloud.home_assistant.client import HomeAssistantClient
from air_engine.cloud.home_assistant.tools import HomeAssistantToolRouter
from air_engine.common.intents import IntentRoute
from air_engine.edge.nlu.intent_classifier import FastIntentClassifier
from app.settings_service import resolve_embodied_config

_CLASSIFIER = FastIntentClassifier()


def build_ha_client(cfg: dict[str, Any]) -> HomeAssistantClient:
    url = (cfg.get("home_assistant_url") or os.getenv("HOME_ASSISTANT_URL") or "").strip() or None
    token = (cfg.get("home_assistant_token") or os.getenv("HOME_ASSISTANT_TOKEN") or "").strip() or None
    return HomeAssistantClient(base_url=url, token=token, timeout_seconds=5.0)


async def try_fast_home_control(db: AsyncSession, text: str) -> Optional[dict[str, Any]]:
    """Execute explicit smart-home commands (e.g. '打开客厅灯') directly via HA without LLM round-trip.

    Returns None if not a high-confidence local home command or if HA is unconfigured / ambiguous,
    letting the full AIRE Agent Loop handle it smoothly.
    """
    intent = _CLASSIFIER.classify(text)
    if intent.route != IntentRoute.LOCAL or intent.confidence < 0.85:
        return None
    if intent.name != "home_assistant.call_service":
        return None

    cfg = await resolve_embodied_config(db)
    ha = build_ha_client(cfg)
    if not ha.enabled:
        return None

    t0 = time.perf_counter()
    router = HomeAssistantToolRouter(ha)
    slots = dict(intent.slots or {})
    service_data = dict(slots.get("service_data") or {})
    area = str(service_data.get("area") or "").strip()
    domain = str(slots.get("domain") or "").strip()
    service = str(slots.get("service") or "").strip()

    # Resolve target entity via configured area_entity_map or dynamic HA entity search
    area_map = cfg.get("ha_area_entity_map") or {}
    if isinstance(area_map, str):
        try:
            area_map = json.loads(area_map)
        except Exception:
            area_map = {}

    entity_id = area_map.get(f"{area}:{domain}") or area_map.get(area) if area else None
    if not entity_id and area and domain:
        search_res = await router.handle_tool_call(
            "home_assistant.search_entities", {"query": area, "domain": domain, "limit": 1}
        )
        eids = search_res.get("entity_ids") or []
        if eids:
            entity_id = eids[0]

    if not entity_id:
        # Let full Agent Loop disambiguate or search entities conversationally
        return None

    call_args = {
        "domain": domain,
        "service": service,
        "service_data": {"entity_id": entity_id},
    }
    try:
        res = await router.handle_tool_call("home_assistant.call_service", call_args)
    except Exception as exc:
        return None

    if isinstance(res, dict) and (res.get("error") or res.get("enabled") is False):
        return None

    action_zh = "打开" if service == "turn_on" else ("关闭" if service == "turn_off" else "控制")
    device_zh = "灯" if domain == "light" else ("空调" if domain == "climate" else "设备")
    reply = f"好的，已经帮你{action_zh}{area}{device_zh}了。"
    lat_ms = round((time.perf_counter() - t0) * 1000, 1)
    return {
        "handled": True,
        "reply": reply,
        "latency_ms": lat_ms,
        "tool_event": {
            "id": f"fast_ha_{int(time.time()*1000)%100000}",
            "name": "ha_call_service",
            "status": "ok",
            "arguments": call_args,
            "result": json.dumps(res, ensure_ascii=False)[:600],
            "latency_ms": lat_ms,
        },
    }

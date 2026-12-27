"""0ms Deterministic Fast Home Control fast-path (ported from AIRE FastIntentClassifier + HomeAssistant)."""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, Optional

from sqlalchemy.ext.asyncio import AsyncSession

from air_engine.cloud.home_assistant.client import HomeAssistantClient
from air_engine.cloud.home_assistant.tools import HomeAssistantToolRouter
from air_engine.common.intents import IntentRoute
from air_engine.edge.nlu.intent_classifier import FastIntentClassifier
from app.settings_service import resolve_embodied_config

logger = logging.getLogger(__name__)
_CLASSIFIER = FastIntentClassifier()


def build_ha_client(cfg: dict[str, Any]) -> HomeAssistantClient:
    url = (cfg.get("home_assistant_url") or os.getenv("HOME_ASSISTANT_URL") or "").strip() or None
    token = (cfg.get("home_assistant_token") or os.getenv("HOME_ASSISTANT_TOKEN") or "").strip() or None
    return HomeAssistantClient(base_url=url, token=token, timeout_seconds=5.0)


def _select_unambiguous_entity(search_res: Any) -> Optional[str]:
    if not isinstance(search_res, dict):
        return None
    if search_res.get("error") or search_res.get("enabled") is False:
        return None
    entities = search_res.get("entities")
    if isinstance(entities, list) and entities:
        first = entities[0]
        if not isinstance(first, dict) or not first.get("entity_id"):
            return None
        if len(entities) == 1:
            return str(first["entity_id"])
        top_score = int(first.get("score") or 0)
        second = entities[1]
        second_score = int(second.get("score") or 0) if isinstance(second, dict) else 0
        if top_score >= second_score + 5:
            return str(first["entity_id"])
        return None
    eids = search_res.get("entity_ids")
    if isinstance(eids, list) and len(eids) == 1 and eids[0]:
        return str(eids[0])
    return None


async def try_fast_home_control(db: AsyncSession, text: str) -> Optional[dict[str, Any]]:
    """Execute explicit smart-home commands (e.g. '打开客厅灯') directly via HA without LLM round-trip.

    Returns None if not a high-confidence local home command or if HA is unconfigured / ambiguous /
    unreachable, letting the full AIRE Agent Loop handle it smoothly.
    """
    intent = _CLASSIFIER.classify(text)
    if intent.route != IntentRoute.LOCAL or intent.confidence < 0.85:
        return None
    if intent.name != "home_assistant.call_service":
        return None

    try:
        cfg = await resolve_embodied_config(db)
        ha = build_ha_client(cfg)
        if not ha.enabled:
            return None

        t0 = time.perf_counter()
        slots = dict(intent.slots or {})
        service_data = dict(slots.get("service_data") or {})
        area = str(service_data.get("area") or "").strip()
        domain = str(slots.get("domain") or "").strip()
        service = str(slots.get("service") or "").strip()

        # Resolve target entity via configured area_entity_map or dynamic HA entity search
        raw_area_map = cfg.get("ha_area_entity_map")
        area_map: dict[str, Any] = {}
        if isinstance(raw_area_map, str) and raw_area_map.strip():
            try:
                parsed = json.loads(raw_area_map)
                if isinstance(parsed, dict):
                    area_map = parsed
            except Exception:
                area_map = {}
        elif isinstance(raw_area_map, dict):
            area_map = raw_area_map

        router = HomeAssistantToolRouter(ha, area_entity_map=area_map or None)

        entity_id = area_map.get(f"{area}:{domain}") or area_map.get(area) if area else None
        if not entity_id and area and domain:
            search_res = await router.handle_tool_call(
                "home_assistant.search_entities",
                {"query": area, "domain": domain, "limit": 5},
            )
            entity_id = _select_unambiguous_entity(search_res)

        if not entity_id:
            # Let full Agent Loop disambiguate or search entities conversationally
            return None

        call_args = {
            "domain": domain,
            "service": service,
            "service_data": {"entity_id": str(entity_id)},
        }
        res = await router.handle_tool_call("home_assistant.call_service", call_args)
    except Exception as exc:
        logger.warning("fast_home.ha_error err=%s", exc)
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

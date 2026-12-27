from __future__ import annotations

from typing import Any

from air_engine.cloud.home_assistant.client import HomeAssistantClient
from air_engine.cloud.home_assistant.tools import _entity_id_for_area_domain


class LocalHomeAssistantClient(HomeAssistantClient):
    async def execute_intent(self, slots: dict[str, Any]) -> dict[str, Any]:
        if not self.enabled:
            return {"enabled": False, "reason": "Home Assistant credentials are not configured."}

        service_data = dict(slots.get("service_data") or {})
        area = service_data.pop("area", None)
        domain = str(slots.get("domain") or service_data.get("domain") or "").strip()
        service_data.pop("domain", None)

        if area and "entity_id" not in service_data:
            mapped_entity = _entity_id_for_area_domain(str(area), domain) if domain else None
            if mapped_entity:
                service_data["entity_id"] = mapped_entity
            else:
                service_data["area_id"] = area

        if not any(key in service_data for key in ("entity_id", "area_id", "device_id")):
            return {
                "error": "missing_target",
                "message": "Home Assistant local intent requires entity_id, area_id, or device_id.",
            }

        return await self.call_service(
            domain=domain,
            service=str(slots["service"]),
            service_data=service_data,
        )


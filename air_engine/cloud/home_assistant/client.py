from __future__ import annotations

import asyncio
import os
import weakref
from typing import Any

import httpx

# Per-event-loop keep-alive pool keyed by (base_url, timeout_seconds) so
# production FastAPI reuses warm TCP/TLS connections across turns while
# function-scoped pytest event loops stay cleanly isolated.
_LOOP_POOLS: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, dict[tuple[str, float], httpx.AsyncClient]]" = (
    weakref.WeakKeyDictionary()
)


def _get_pooled_http_client(base_url: str, timeout_seconds: float) -> httpx.AsyncClient:
    loop = asyncio.get_running_loop()
    pool = _LOOP_POOLS.setdefault(loop, {})
    key = (base_url, float(timeout_seconds))
    client = pool.get(key)
    if client is None or client.is_closed:
        client = httpx.AsyncClient(
            base_url=base_url,
            timeout=timeout_seconds,
            limits=httpx.Limits(max_keepalive_connections=8, max_connections=16, keepalive_expiry=60.0),
        )
        pool[key] = client
    return client


async def close_pooled_ha_clients() -> None:
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return
    pool = _LOOP_POOLS.pop(loop, {})
    for client in pool.values():
        if not client.is_closed:
            await client.aclose()


class HomeAssistantClient:
    def __init__(
        self,
        base_url: str | None,
        token: str | None,
        timeout_seconds: float = 5.0,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/") if base_url else None
        self.token = token
        # An unreachable or slow Home Assistant must fail fast: the request runs
        # inside a serially-processed turn, so a long timeout stalls the whole
        # conversation queue and later utterances batch up behind it.
        self.timeout_seconds = timeout_seconds
        self._http_client = http_client

    @classmethod
    def from_env(cls) -> "HomeAssistantClient":
        return cls(
            base_url=os.getenv("HOME_ASSISTANT_URL"),
            token=os.getenv("HOME_ASSISTANT_TOKEN"),
            timeout_seconds=float(os.getenv("HOME_ASSISTANT_TIMEOUT_SECONDS") or "5"),
        )

    @property
    def enabled(self) -> bool:
        return bool(self.base_url and self.token)

    async def aclose(self) -> None:
        if self._http_client is not None and not self._http_client.is_closed:
            await self._http_client.aclose()

    async def get_states(self) -> list[dict[str, Any]]:
        return await self._request_json("GET", "/api/states")

    async def get_state(self, entity_id: str) -> dict[str, Any]:
        return await self._request_json("GET", f"/api/states/{entity_id}")

    async def call_service(
        self,
        domain: str,
        service: str,
        service_data: dict[str, Any],
    ) -> dict[str, Any]:
        path = f"/api/services/{domain}/{service}"
        return await self._request_json("POST", path, service_data)

    async def _request_json(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
    ) -> Any:
        if not self.enabled:
            return {"enabled": False, "reason": "Home Assistant credentials are not configured."}

        assert self.base_url is not None
        client = self._http_client or _get_pooled_http_client(self.base_url, self.timeout_seconds)
        headers = {
            "Authorization": f"Bearer {self.token}",
            "Content-Type": "application/json",
        }
        url = path if client.base_url and str(client.base_url) else f"{self.base_url}{path}"
        response = await client.request(
            method,
            url,
            headers=headers,
            json=body,
            timeout=self.timeout_seconds,
        )
        response.raise_for_status()
        if not response.content:
            return {}
        return response.json()

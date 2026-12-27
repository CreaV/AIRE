from __future__ import annotations

import asyncio
import os
import uuid
from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class LocalMqttClient:
    host: str | None = None
    port: int = 1883
    username: str | None = None
    password: str | None = None
    client_id: str = "air-edge"
    publish_timeout: float = 5.0

    @classmethod
    def from_env(cls) -> "LocalMqttClient":
        port = int(os.getenv("MQTT_PORT") or "1883")
        return cls(
            host=os.getenv("MQTT_HOST"),
            port=port,
            username=os.getenv("MQTT_USERNAME"),
            password=os.getenv("MQTT_PASSWORD"),
            client_id=os.getenv("MQTT_CLIENT_ID") or "air-edge",
        )

    @property
    def enabled(self) -> bool:
        return bool(self.host)

    async def publish(
        self,
        topic: str,
        payload: str | bytes,
        qos: int = 0,
        retain: bool = False,
    ) -> dict[str, Any]:
        if not self.enabled:
            return {"enabled": False, "reason": "MQTT_HOST is not configured."}

        return await asyncio.to_thread(
            self._publish_sync,
            topic,
            payload,
            qos,
            retain,
        )

    def _publish_sync(
        self,
        topic: str,
        payload: str | bytes,
        qos: int,
        retain: bool,
    ) -> dict[str, Any]:
        try:
            import paho.mqtt.client as mqtt
        except ImportError as exc:
            raise RuntimeError("LocalMqttClient requires `paho-mqtt`.") from exc

        unique_client_id = f"{self.client_id}-{uuid.uuid4().hex[:6]}" if self.client_id else ""
        if hasattr(mqtt, "CallbackAPIVersion"):
            client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=unique_client_id)
        else:
            client = mqtt.Client(client_id=unique_client_id)

        if self.username:
            client.username_pw_set(self.username, self.password)

        client.connect(self.host, self.port, keepalive=10)
        loop_started = False
        try:
            client.loop_start()
            loop_started = True
            result = client.publish(topic, payload=payload, qos=qos, retain=retain)
            if result.rc != mqtt.MQTT_ERR_SUCCESS:
                raise RuntimeError(f"MQTT publish failed with rc={result.rc}")
            result.wait_for_publish(timeout=self.publish_timeout)
            if not result.is_published():
                raise TimeoutError(
                    f"MQTT publish timed out after {self.publish_timeout}s (topic={topic}, qos={qos})"
                )
            return {
                "enabled": True,
                "topic": topic,
                "published": True,
                "rc": result.rc,
            }
        finally:
            try:
                client.disconnect()
            except Exception:
                pass
            if loop_started:
                try:
                    client.loop_stop()
                except Exception:
                    pass

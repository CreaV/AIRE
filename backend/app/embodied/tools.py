"""AIRE Embodied Tools: Home Assistant, MQTT, MentorPi Robot (ROSBridge), and Autonomous VLM Navigation."""

from __future__ import annotations

import asyncio
import json
import os
from typing import Any, Optional

from air_engine.cloud.home_assistant.client import HomeAssistantClient
from air_engine.cloud.home_assistant.tools import HomeAssistantToolRouter
from air_engine.cloud.robot.rosbridge_client import RosbridgeClient
from air_engine.cloud.robot.tools import RobotToolRouter
from air_engine.edge.mqtt.local_client import LocalMqttClient
from app.settings_service import resolve_embodied_config, resolve_user_llm_config

_ROBOT_CLIENTS: dict[str, RosbridgeClient] = {}
_CLOSING_TASKS: set[asyncio.Task] = set()


def _schedule_close_client(cli: RosbridgeClient) -> None:
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return
    task = loop.create_task(cli.close())
    _CLOSING_TASKS.add(task)
    task.add_done_callback(_CLOSING_TASKS.discard)


async def close_robot_clients() -> None:
    clients = list(_ROBOT_CLIENTS.values())
    _ROBOT_CLIENTS.clear()
    for cli in clients:
        try:
            await cli.close()
        except Exception:
            pass


def _get_robot_router(cfg: dict[str, Any]) -> tuple[Optional[RobotToolRouter], Optional[RosbridgeClient], str]:
    url = (cfg.get("robot_rosbridge_url") or os.getenv("AIR_ROBOT_ROSBRIDGE_URL") or "").strip()
    if not url:
        return None, None, ""
    # Close and evict stale RosbridgeClient instances if the configured URL changed.
    stale_urls = [existing for existing in list(_ROBOT_CLIENTS.keys()) if existing != url]
    for old_url in stale_urls:
        old_cli = _ROBOT_CLIENTS.pop(old_url, None)
        if old_cli is not None:
            _schedule_close_client(old_cli)
    cli = _ROBOT_CLIENTS.get(url)
    if cli is None:
        cli = RosbridgeClient(url)
        _ROBOT_CLIENTS[url] = cli
    return RobotToolRouter(cli), cli, url


def _parse_area_entity_map(raw: Any) -> dict[str, str]:
    if isinstance(raw, str):
        raw = raw.strip()
        if not raw:
            return {}
        try:
            raw = json.loads(raw)
        except Exception:
            return {}
    if not isinstance(raw, dict):
        return {}
    return {str(k): str(v) for k, v in raw.items()}


def _get_ha_router(cfg: dict[str, Any]) -> tuple[Optional[HomeAssistantToolRouter], str]:
    url = (cfg.get("home_assistant_url") or os.getenv("HOME_ASSISTANT_URL") or "").strip()
    token = (cfg.get("home_assistant_token") or os.getenv("HOME_ASSISTANT_TOKEN") or "").strip()
    if not url or not token:
        return None, ""
    area_map = _parse_area_entity_map(cfg.get("ha_area_entity_map"))
    return HomeAssistantToolRouter(
        HomeAssistantClient(url, token, timeout_seconds=5.0),
        area_entity_map=area_map or None,
    ), url


async def _shielded_robot_stop(router: RobotToolRouter) -> None:
    try:
        await asyncio.wait_for(
            asyncio.shield(router.handle_tool_call("robot.stop", {})),
            timeout=3.0,
        )
    except Exception:
        pass


def build_embodied_tool_specs() -> list[dict[str, Any]]:
    """Return tool specification dicts to be registered in AIRE's tool registry."""

    async def ha_search_entities(ctx: Any, query: str, domain: str = "", limit: int = 5) -> str:
        cfg = await resolve_embodied_config(ctx.db)
        router, _ = _get_ha_router(cfg)
        if not router:
            return json.dumps({"ok": False, "error": "Home Assistant 尚未配置（请在系统设置中填写 URL 和 Token）"}, ensure_ascii=False)
        try:
            res = await router.handle_tool_call(
                "home_assistant.search_entities",
                {"query": query, "domain": domain or None, "limit": int(limit or 5)},
            )
            return json.dumps(res, ensure_ascii=False)
        except Exception as exc:
            return json.dumps({"ok": False, "error": f"Home Assistant 搜索失败: {str(exc)[:160]}"}, ensure_ascii=False)

    async def ha_get_state(ctx: Any, entity_id: str) -> str:
        cfg = await resolve_embodied_config(ctx.db)
        router, _ = _get_ha_router(cfg)
        if not router:
            return json.dumps({"ok": False, "error": "Home Assistant 尚未配置"}, ensure_ascii=False)
        try:
            res = await router.handle_tool_call("home_assistant.get_state", {"entity_id": entity_id})
            return json.dumps(res, ensure_ascii=False)
        except Exception as exc:
            return json.dumps({"ok": False, "error": f"Home Assistant 状态查询失败: {str(exc)[:160]}"}, ensure_ascii=False)

    async def ha_call_service(ctx: Any, domain: str, service: str, entity_id: str = "", area_id: str = "", extra_json: str = "") -> str:
        cfg = await resolve_embodied_config(ctx.db)
        router, _ = _get_ha_router(cfg)
        if not router:
            return json.dumps({"ok": False, "error": "Home Assistant 尚未配置"}, ensure_ascii=False)
        sdata: dict[str, Any] = {}
        if extra_json:
            try:
                parsed = json.loads(extra_json)
                if isinstance(parsed, dict):
                    sdata.update(parsed)
            except Exception:
                pass
        if entity_id:
            sdata["entity_id"] = entity_id
        if area_id:
            sdata["area_id"] = area_id
        try:
            res = await router.handle_tool_call(
                "home_assistant.call_service",
                {"domain": domain, "service": service, "service_data": sdata},
            )
            return json.dumps(res, ensure_ascii=False)
        except Exception as exc:
            return json.dumps({"ok": False, "error": f"Home Assistant 控制失败: {str(exc)[:160]}"}, ensure_ascii=False)

    async def mqtt_publish(ctx: Any, topic: str, payload: str = "", qos: int = 0, retain: bool = False) -> str:
        cfg = await resolve_embodied_config(ctx.db)
        host = (cfg.get("mqtt_host") or os.getenv("MQTT_HOST") or "").strip()
        if not host:
            return json.dumps({"ok": False, "error": "MQTT Broker 尚未配置（请在系统设置中填写 MQTT Host）"}, ensure_ascii=False)
        try:
            client = LocalMqttClient(
                host=host,
                port=int(cfg.get("mqtt_port") or os.getenv("MQTT_PORT") or 1883),
                username=(cfg.get("mqtt_username") or os.getenv("MQTT_USERNAME") or None),
                password=(cfg.get("mqtt_password") or os.getenv("MQTT_PASSWORD") or None),
            )
            res = await client.publish(topic=topic, payload=payload, qos=int(qos or 0), retain=bool(retain))
            return json.dumps(res, ensure_ascii=False)
        except Exception as exc:
            return json.dumps({"ok": False, "error": f"MQTT 发布失败: {str(exc)[:160]}"}, ensure_ascii=False)

    async def robot_status(ctx: Any) -> str:
        cfg = await resolve_embodied_config(ctx.db)
        router, _, _ = _get_robot_router(cfg)
        if not router:
            return json.dumps({"ok": False, "error": "机器人 ROSBridge URL 尚未配置"}, ensure_ascii=False)
        try:
            res = await router.handle_tool_call("robot.status", {})
            return json.dumps(res, ensure_ascii=False)
        except Exception as exc:
            return json.dumps({"ok": False, "error": f"机器人连接失败: {str(exc)[:160]}"}, ensure_ascii=False)

    async def robot_list_maps(ctx: Any, mode: str = "loc_2d") -> str:
        cfg = await resolve_embodied_config(ctx.db)
        router, _, _ = _get_robot_router(cfg)
        if not router:
            return json.dumps({"ok": False, "error": "机器人 ROSBridge URL 尚未配置"}, ensure_ascii=False)
        try:
            res = await router.handle_tool_call("robot.list_maps", {"mode": mode})
            return json.dumps(res, ensure_ascii=False)
        except Exception as exc:
            return json.dumps({"ok": False, "error": str(exc)[:160]}, ensure_ascii=False)

    async def robot_set_mode(ctx: Any, mode: str, map_file: str = "", database_path: str = "", load_all_nodes: bool = False) -> str:
        cfg = await resolve_embodied_config(ctx.db)
        router, _, _ = _get_robot_router(cfg)
        if not router:
            return json.dumps({"ok": False, "error": "机器人 ROSBridge URL 尚未配置"}, ensure_ascii=False)
        try:
            res = await router.handle_tool_call(
                "robot.set_mode",
                {"mode": mode, "map_file": map_file, "database_path": database_path, "load_all_nodes": load_all_nodes},
            )
            return json.dumps(res, ensure_ascii=False)
        except Exception as exc:
            return json.dumps({"ok": False, "error": str(exc)[:160]}, ensure_ascii=False)

    async def robot_move(ctx: Any, direction: str, distance: float, speed: float = 0.2) -> str:
        cfg = await resolve_embodied_config(ctx.db)
        router, _, _ = _get_robot_router(cfg)
        if not router:
            return json.dumps({"ok": False, "error": "机器人 ROSBridge URL 尚未配置"}, ensure_ascii=False)
        try:
            res = await router.handle_tool_call(
                "robot.move", {"direction": direction, "distance": float(distance), "speed": float(speed or 0.2)}
            )
            return json.dumps(res, ensure_ascii=False)
        except asyncio.CancelledError:
            await _shielded_robot_stop(router)
            raise
        except Exception as exc:
            return json.dumps({"ok": False, "error": str(exc)[:160]}, ensure_ascii=False)

    async def robot_rotate(ctx: Any, angle_deg: float, speed: float = 0.6) -> str:
        cfg = await resolve_embodied_config(ctx.db)
        router, _, _ = _get_robot_router(cfg)
        if not router:
            return json.dumps({"ok": False, "error": "机器人 ROSBridge URL 尚未配置"}, ensure_ascii=False)
        try:
            res = await router.handle_tool_call(
                "robot.rotate", {"angle_deg": float(angle_deg), "speed": float(speed or 0.6)}
            )
            return json.dumps(res, ensure_ascii=False)
        except asyncio.CancelledError:
            await _shielded_robot_stop(router)
            raise
        except Exception as exc:
            return json.dumps({"ok": False, "error": str(exc)[:160]}, ensure_ascii=False)

    async def robot_stop(ctx: Any) -> str:
        cfg = await resolve_embodied_config(ctx.db)
        router, _, _ = _get_robot_router(cfg)
        if not router:
            return json.dumps({"ok": False, "error": "机器人 ROSBridge URL 尚未配置"}, ensure_ascii=False)
        try:
            res = await router.handle_tool_call("robot.stop", {})
            return json.dumps(res, ensure_ascii=False)
        except Exception as exc:
            return json.dumps({"ok": False, "error": str(exc)[:160]}, ensure_ascii=False)

    async def robot_vlm_task(ctx: Any, task: str, max_steps: int = 12) -> str:
        """Run AIRE's autonomous visual-language navigation loop (RobotVlmAgent) on MentorPi."""
        cfg = await resolve_embodied_config(ctx.db)
        router, cli, _ = _get_robot_router(cfg)
        if not router or not cli:
            return json.dumps({"ok": False, "error": "机器人 ROSBridge URL 尚未配置"}, ensure_ascii=False)
        try:
            from air_engine.cloud.robot.vlm_agent import RobotVlmAgent

            vlm_model = (cfg.get("robot_vla_model") or os.getenv("ROBOT_VLA_MODEL") or "gemini-2.5-flash").strip()
            llm_cfg = await resolve_user_llm_config(ctx.db, getattr(ctx, "user", None))
            vlm_base_url = (llm_cfg.get("base_url") or "").strip() or None
            llm_api_key = (llm_cfg.get("api_key") or "").strip()
            if vlm_base_url and llm_api_key:
                vlm_key: Optional[str] = llm_api_key
            else:
                vlm_key = (
                    os.getenv("GEMINI_API_KEY")
                    or os.getenv("GOOGLE_API_KEY")
                    or llm_api_key
                    or None
                )
            agent = RobotVlmAgent(
                router=router,
                client=cli,
                model=vlm_model,
                api_key=vlm_key,
                base_url=vlm_base_url,
                cancel_event=getattr(ctx, "cancel_event", None),
                max_steps=max(1, min(int(max_steps or 12), 25)),
            )
            result = await agent.run(task=task)
            return json.dumps(
                {
                    "ok": bool(result.get("success")),
                    "summary": str(result.get("summary", "")),
                    "steps": int(result.get("steps", 0)),
                },
                ensure_ascii=False,
            )
        except asyncio.CancelledError:
            await _shielded_robot_stop(router)
            raise
        except Exception as exc:
            return json.dumps({"ok": False, "error": f"机器人视觉任务异常: {str(exc)[:180]}"}, ensure_ascii=False)

    return [
        {
            "name": "ha_search_entities",
            "description": "[智能家居] 按中文名或区域搜索 Home Assistant 设备实体 ID（控制设备前不确定 entity_id 时先调用）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "设备或区域关键词，如 客厅灯、主卧空调"},
                    "domain": {"type": "string", "description": "可选域过滤: light / climate / switch / cover / fan"},
                    "limit": {"type": "integer", "default": 5},
                },
                "required": ["query"],
            },
            "handler": ha_search_entities,
            "source": "embodied",
            "require_confirm": False,
        },
        {
            "name": "ha_get_state",
            "description": "[智能家居] 查询指定 Home Assistant 实体的当前状态（开关、亮度、室内温度等）。",
            "parameters": {
                "type": "object",
                "properties": {"entity_id": {"type": "string", "description": "实体 ID，如 light.living_room"}},
                "required": ["entity_id"],
            },
            "handler": ha_get_state,
            "source": "embodied",
            "require_confirm": False,
        },
        {
            "name": "ha_call_service",
            "description": "[智能家居] 控制 Home Assistant 设备（开关灯、调节空调温度、开关窗帘等）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "domain": {"type": "string", "description": "服务域: light / climate / switch / cover / fan"},
                    "service": {"type": "string", "description": "动作: turn_on / turn_off / toggle / set_temperature"},
                    "entity_id": {"type": "string", "description": "目标实体 ID"},
                    "area_id": {"type": "string", "description": "可选目标区域 ID"},
                    "extra_json": {"type": "string", "description": "可选附加 JSON 参数，如 {\"temperature\": 24}"},
                },
                "required": ["domain", "service"],
            },
            "handler": ha_call_service,
            "source": "embodied",
            "require_confirm": False,
        },
        {
            "name": "mqtt_publish",
            "description": "[物联网] 向本地 MQTT Broker 发布消息控制局域网 DIY 设备或自动化。",
            "parameters": {
                "type": "object",
                "properties": {
                    "topic": {"type": "string", "description": "MQTT Topic"},
                    "payload": {"type": "string", "description": "消息载荷"},
                    "qos": {"type": "integer", "default": 0},
                    "retain": {"type": "boolean", "default": False},
                },
                "required": ["topic"],
            },
            "handler": mqtt_publish,
            "source": "embodied",
            "require_confirm": False,
        },
        {
            "name": "robot_status",
            "description": "[机器人] 查询 MentorPi 机器人当前运行模式（idle / slam_2d / slam_3d / loc_2d / loc_3d）与在线状态。",
            "parameters": {"type": "object", "properties": {}},
            "handler": robot_status,
            "source": "embodied",
            "require_confirm": False,
        },
        {
            "name": "robot_list_maps",
            "description": "[机器人] 列出机器人已保存的 2D/3D 地图文件列表。",
            "parameters": {
                "type": "object",
                "properties": {"mode": {"type": "string", "enum": ["loc_2d", "loc_3d", "slam_3d"], "default": "loc_2d"}},
            },
            "handler": robot_list_maps,
            "source": "embodied",
            "require_confirm": False,
        },
        {
            "name": "robot_set_mode",
            "description": "[机器人] 切换 MentorPi 机器人运行模式（建图/定位/空闲）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "mode": {"type": "string", "enum": ["idle", "slam_2d", "slam_3d", "loc_2d", "loc_3d"]},
                    "map_file": {"type": "string", "description": "loc_2d 地图文件名"},
                    "database_path": {"type": "string", "description": "slam_3d/loc_3d 数据库路径"},
                    "load_all_nodes": {"type": "boolean", "default": False},
                },
                "required": ["mode"],
            },
            "handler": robot_set_mode,
            "source": "embodied",
            "require_confirm": True,
        },
        {
            "name": "robot_move",
            "description": "[机器人] 控制机器人有界闭环平移（前后左右，单次限幅 0-2 米，自动停车）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "direction": {"type": "string", "enum": ["forward", "backward", "left", "right"]},
                    "distance": {"type": "number", "description": "移动距离（米，范围 0-2.0）"},
                    "speed": {"type": "number", "description": "最大线速度（m/s，上限 0.3）", "default": 0.2},
                },
                "required": ["direction", "distance"],
            },
            "handler": robot_move,
            "source": "embodied",
            "require_confirm": False,
        },
        {
            "name": "robot_rotate",
            "description": "[机器人] 控制机器人陀螺仪闭环原地旋转（正数左转，负数右转，±360 度内）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "angle_deg": {"type": "number", "description": "旋转角度（度，正=左转，负=右转）"},
                    "speed": {"type": "number", "description": "最大角速度（rad/s，上限 1.0）", "default": 0.6},
                },
                "required": ["angle_deg"],
            },
            "handler": robot_rotate,
            "source": "embodied",
            "require_confirm": False,
        },
        {
            "name": "robot_stop",
            "description": "[机器人] 紧急停止机器人一切运动并归零速度（无需确认，立即生效）。",
            "parameters": {"type": "object", "properties": {}},
            "handler": robot_stop,
            "source": "embodied",
            "require_confirm": False,
        },
        {
            "name": "robot_vlm_task",
            "description": "[机器人 VLA] 启动自主视觉语言巡检/寻物任务（边看相机画面边避障移动，过程中可随时语音喊停取消）。",
            "parameters": {
                "type": "object",
                "properties": {
                    "task": {"type": "string", "description": "自然语言视觉导航/寻物任务，如：去客厅找一下蓝色水杯"},
                    "max_steps": {"type": "integer", "description": "最大步数（默认 12）", "default": 12},
                },
                "required": ["task"],
            },
            "handler": robot_vlm_task,
            "source": "embodied",
            "require_confirm": True,
        },
    ]

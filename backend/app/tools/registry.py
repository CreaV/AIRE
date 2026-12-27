"""Whitelist Tool Registry, @tool decorator, Python plugin hot-reloader, and built-in tools."""

from __future__ import annotations

import asyncio
import importlib.util
import inspect
import json
import re
import socket
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional, get_type_hints

import httpx
from bs4 import BeautifulSoup
from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.gemini_native import make_ipv4_httpx_client
from app.config import settings
from app.db.models import CustomHTTPTool, MCPServerConfig, Persona, SkillPipeline, ToolPolicy, User
from app.kb.engine import hybrid_search_kb
from app.memory.service import recall_memories_for_turn
from app.security_ssrf import SSRFBlockedError, fetch_url_safe
from app.tools.mcp_client import call_mcp_tool, list_mcp_tools


@dataclass
class ToolContext:
    db: AsyncSession
    user: User
    persona: Optional[Persona]
    llm_cfg: dict[str, Any]
    conversation_id: str = ""
    cancel_event: Optional[asyncio.Event] = None
    active_pipeline_ids: frozenset[str] = frozenset()
    confirm_callback: Optional[Callable[[str, str, dict[str, Any]], Awaitable[bool]]] = None


@dataclass
class RegisteredTool:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., Any]
    source: str  # builtin | plugin | mcp | http | pipeline
    require_confirm: bool = False
    is_global: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


_BUILTIN_TOOLS: dict[str, RegisteredTool] = {}
_PLUGIN_TOOLS: dict[str, RegisteredTool] = {}
_MCP_TOOL_CACHE: dict[str, list[dict[str, Any]]] = {}  # server_id -> raw tool schemas
_DDG_DNS_LOCK = threading.Lock()


def evict_mcp_server_cache(server_id: str) -> None:
    _MCP_TOOL_CACHE.pop(server_id, None)


def _py_type_to_json(tp: Any) -> dict[str, Any]:
    if tp in (int,):
        return {"type": "integer"}
    if tp in (float,):
        return {"type": "number"}
    if tp in (bool,):
        return {"type": "boolean"}
    if tp in (list, tuple):
        return {"type": "array", "items": {"type": "string"}}
    if tp in (dict,):
        return {"type": "object"}
    origin = getattr(tp, "__origin__", None)
    if origin is list:
        args = getattr(tp, "__args__", (str,))
        return {"type": "array", "items": _py_type_to_json(args[0] if args else str)}
    if origin is dict:
        return {"type": "object"}
    return {"type": "string"}


def _build_schema_from_fn(fn: Callable[..., Any]) -> dict[str, Any]:
    sig = inspect.signature(fn)
    try:
        hints = get_type_hints(fn)
    except Exception:
        hints = {}
    props: dict[str, Any] = {}
    required: list[str] = []
    for pname, param in sig.parameters.items():
        if pname in ("ctx", "context"):
            continue
        tp = hints.get(pname, str)
        prop = _py_type_to_json(tp)
        props[pname] = prop
        if param.default is inspect.Parameter.empty:
            required.append(pname)
    return {"type": "object", "properties": props, "required": required}


def tool(
    name: Optional[str] = None,
    description: Optional[str] = None,
    require_confirm: bool = False,
    parameters: Optional[dict[str, Any]] = None,
):
    """Decorator for registering hot-reloadable Python plugin tools."""

    def _decorator(fn: Callable[..., Any]):
        tname = name or fn.__name__
        desc = (description or inspect.getdoc(fn) or f"Plugin tool {tname}").strip()
        schema = parameters or _build_schema_from_fn(fn)
        setattr(
            fn,
            "__fdv_tool_meta__",
            {
                "name": tname,
                "description": desc,
                "parameters": schema,
                "require_confirm": require_confirm,
            },
        )
        return fn

    return _decorator


def reload_python_plugins() -> list[dict[str, Any]]:
    """Hot-reload all *.py plugin files from backend/plugins/ without restarting server."""
    _PLUGIN_TOOLS.clear()
    loaded: list[dict[str, Any]] = []
    pdir = settings.plugins_dir
    if not pdir.exists():
        return loaded

    for py_file in sorted(pdir.glob("*.py")):
        if py_file.name.startswith("_"):
            continue
        mod_name = f"fdv_plugin_{py_file.stem}"
        try:
            spec = importlib.util.spec_from_file_location(mod_name, py_file)
            if not spec or not spec.loader:
                continue
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            for attr_name in dir(mod):
                obj = getattr(mod, attr_name)
                meta = getattr(obj, "__fdv_tool_meta__", None)
                if meta and callable(obj):
                    rt = RegisteredTool(
                        name=meta["name"],
                        description=meta["description"],
                        parameters=meta["parameters"],
                        handler=obj,
                        source="plugin",
                        require_confirm=bool(meta.get("require_confirm", False)),
                        is_global=True,
                        metadata={"file": py_file.name},
                    )
                    _PLUGIN_TOOLS[rt.name] = rt
                    loaded.append({"name": rt.name, "file": py_file.name, "status": "ok"})
        except Exception as exc:
            loaded.append({"name": py_file.stem, "file": py_file.name, "status": f"error: {exc}"})
    return loaded


# ---------------- Built-in Safe Whitelisted Tools ---------------- #

_GEO_CACHE: dict[str, dict[str, Any]] = {}

_WMO_WEATHER_ZH: dict[int, str] = {
    0: "晴",
    1: "大部晴朗",
    2: "多云",
    3: "阴",
    45: "雾",
    48: "冻雾",
    51: "毛毛雨",
    53: "中度毛毛雨",
    55: "浓毛毛雨",
    56: "冻毛毛雨",
    57: "强冻毛毛雨",
    61: "小雨",
    63: "中雨",
    65: "大雨",
    66: "小冻雨",
    67: "大冻雨",
    71: "小雪",
    73: "中雪",
    75: "大雪",
    77: "雪粒",
    80: "小阵雨",
    81: "中阵雨",
    82: "大阵雨",
    85: "小阵雪",
    86: "大阵雪",
    95: "雷阵雨",
    96: "雷阵雨伴小冰雹",
    99: "雷阵雨伴大冰雹",
}


async def _builtin_get_weather(ctx: ToolContext, city: str, days: int = 3) -> str:
    """Query live real-time weather & multi-day forecast for any city via Open-Meteo (IPv4, zero-key)."""
    city_clean = re.sub(r"(市|省|县|区|天气|气温|温度|今天|明天|现在)$", "", (city or "").strip()).strip()
    if not city_clean:
        city_clean = (city or "").strip()
    if not city_clean:
        return json.dumps({"ok": False, "error": "请提供具体城市名称，例如：重庆、上海、北京"}, ensure_ascii=False)
    days = max(1, min(int(days or 3), 7))

    async with make_ipv4_httpx_client(timeout=10.0) as client:
        # 1. Primary: Open-Meteo Geocoding + Live Forecast
        try:
            loc = _GEO_CACHE.get(city_clean.lower())
            if not loc:
                gr = await client.get(
                    "https://geocoding-api.open-meteo.com/v1/search",
                    params={"name": city_clean, "count": 3, "language": "zh", "format": "json"},
                )
                gr.raise_for_status()
                results = gr.json().get("results") or []
                if not results:
                    # Retry with original city string if stripping suffix failed
                    gr = await client.get(
                        "https://geocoding-api.open-meteo.com/v1/search",
                        params={"name": city.strip(), "count": 3, "language": "zh", "format": "json"},
                    )
                    gr.raise_for_status()
                    results = gr.json().get("results") or []
                if results:
                    loc = results[0]
                    _GEO_CACHE[city_clean.lower()] = loc

            if loc:
                wr = await client.get(
                    "https://api.open-meteo.com/v1/forecast",
                    params={
                        "latitude": loc["latitude"],
                        "longitude": loc["longitude"],
                        "current": "temperature_2m,relative_humidity_2m,apparent_temperature,weather_code,wind_speed_10m",
                        "daily": "temperature_2m_max,temperature_2m_min,weather_code,precipitation_probability_max",
                        "timezone": "auto",
                        "forecast_days": days,
                    },
                )
                wr.raise_for_status()
                wd = wr.json()
                cur = wd.get("current") or {}
                daily = wd.get("daily") or {}
                forecast = []
                dates = daily.get("time") or []
                for i in range(min(days, len(dates))):
                    code_i = int((daily.get("weather_code") or [0])[i] or 0)
                    forecast.append(
                        {
                            "date": dates[i],
                            "weather": _WMO_WEATHER_ZH.get(code_i, f"代码{code_i}"),
                            "min_c": (daily.get("temperature_2m_min") or [None])[i],
                            "max_c": (daily.get("temperature_2m_max") or [None])[i],
                            "rain_prob_pct": (daily.get("precipitation_probability_max") or [None])[i],
                        }
                    )
                cur_code = int(cur.get("weather_code") or 0)
                return json.dumps(
                    {
                        "ok": True,
                        "source": "Open-Meteo 实时气象",
                        "city": loc.get("name", city_clean),
                        "region": loc.get("admin1", ""),
                        "country": loc.get("country", ""),
                        "observed_time": cur.get("time", ""),
                        "current_temp_c": cur.get("temperature_2m"),
                        "feels_like_c": cur.get("apparent_temperature"),
                        "weather": _WMO_WEATHER_ZH.get(cur_code, f"代码{cur_code}"),
                        "humidity_pct": cur.get("relative_humidity_2m"),
                        "wind_kmh": cur.get("wind_speed_10m"),
                        "forecast": forecast,
                    },
                    ensure_ascii=False,
                )
        except Exception:
            pass

        # 2. Fallback: wttr.in JSON over IPv4
        try:
            r2 = await client.get(f"https://wttr.in/{city_clean}", params={"format": "j1", "lang": "zh"})
            r2.raise_for_status()
            d2 = r2.json()
            cc = (d2.get("current_condition") or [{}])[0]
            desc = ((cc.get("lang_zh") or cc.get("weatherDesc") or [{}])[0]).get("value", "")
            return json.dumps(
                {
                    "ok": True,
                    "source": "wttr.in 实时气象",
                    "city": city_clean,
                    "current_temp_c": cc.get("temp_C"),
                    "feels_like_c": cc.get("FeelsLikeC"),
                    "weather": desc,
                    "humidity_pct": cc.get("humidity"),
                    "wind_kmh": cc.get("windspeedKmph"),
                },
                ensure_ascii=False,
            )
        except Exception as exc:
            return json.dumps(
                {
                    "ok": False,
                    "error": f"实时天气查询失败（网络不可用或超时: {str(exc)[:100]}）。请如实告知用户暂时无法查到实时天气，严禁猜测编造！",
                },
                ensure_ascii=False,
            )


async def _builtin_web_search(ctx: ToolContext, query: str, max_results: int = 5) -> str:
    """Search the live web over forced IPv4 (Tavily/Brave if configured, else Yahoo/Google DDGS + Bing fallback)."""
    provider = (ctx.llm_cfg.get("search_provider") or "ddgs").lower()
    api_key = ctx.llm_cfg.get("search_api_key") or ""
    max_results = max(1, min(int(max_results), 10))

    if provider == "tavily" and api_key:
        async with make_ipv4_httpx_client(timeout=15.0) as client:
            r = await client.post(
                "https://api.tavily.com/search",
                json={"api_key": api_key, "query": query, "max_results": max_results},
            )
            r.raise_for_status()
            data = r.json().get("results", [])
            return json.dumps(
                [{"title": x.get("title"), "url": x.get("url"), "snippet": x.get("content", "")[:400]} for x in data],
                ensure_ascii=False,
            )

    if provider == "brave" and api_key:
        async with make_ipv4_httpx_client(timeout=15.0) as client:
            r = await client.get(
                "https://api.search.brave.com/res/v1/web/search",
                headers={"X-Subscription-Token": api_key},
                params={"q": query, "count": max_results},
            )
            r.raise_for_status()
            items = r.json().get("web", {}).get("results", [])
            return json.dumps(
                [{"title": x.get("title"), "url": x.get("url"), "snippet": x.get("description", "")[:400]} for x in items],
                ensure_ascii=False,
            )

    # Zero-key reliable IPv4 cascade: yahoo -> google -> duckduckgo (skip broken mojeek/bing timeouts!)
    def _ddg_sync() -> list[dict[str, Any]]:
        from ddgs import DDGS

        with _DDG_DNS_LOCK:
            orig_gai = socket.getaddrinfo
            try:
                socket.getaddrinfo = lambda h, p, f=0, t=0, pr=0, fl=0: orig_gai(h, p, socket.AF_INET, t, pr, fl)
                for backend in ("yahoo", "google", "duckduckgo"):
                    try:
                        with DDGS(timeout=5) as ddgs:
                            rows = list(ddgs.text(query, max_results=max_results, backend=backend))
                        if rows:
                            return [
                                {
                                    "title": r.get("title", ""),
                                    "url": r.get("href", ""),
                                    "snippet": (r.get("body", "") or "")[:400],
                                    "engine": backend,
                                }
                                for r in rows
                            ]
                    except Exception:
                        continue
            finally:
                socket.getaddrinfo = orig_gai
        return []

    try:
        cleaned = await asyncio.to_thread(_ddg_sync)
        if cleaned:
            return json.dumps({"ok": True, "results": cleaned}, ensure_ascii=False)
    except Exception:
        pass

    # Last-resort fast IPv4 cn.bing.com HTML fallback
    try:
        async with make_ipv4_httpx_client(timeout=6.0) as client:
            r = await client.get(
                "https://cn.bing.com/search",
                params={"q": query},
                headers={
                    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/131.0 Safari/537.36",
                    "Accept-Language": "zh-CN,zh;q=0.9",
                },
                follow_redirects=True,
            )
            if r.status_code == 200:
                soup = BeautifulSoup(r.text, "lxml")
                items = []
                for li in soup.select("li.b_algo")[:max_results]:
                    a = li.select_one("h2 a")
                    p = li.select_one(".b_caption p") or li.select_one("p")
                    if a:
                        items.append(
                            {
                                "title": a.get_text(" ", strip=True),
                                "url": a.get("href", ""),
                                "snippet": p.get_text(" ", strip=True)[:300] if p else "",
                                "engine": "cn.bing",
                            }
                        )
                if items:
                    return json.dumps({"ok": True, "results": items}, ensure_ascii=False)
    except Exception:
        pass

    return json.dumps(
        {
            "ok": False,
            "error": "联网搜索暂时不可用或超时，未获取到任何实时结果。请如实告知用户暂时无法搜索，严禁自行编造答案！",
        },
        ensure_ascii=False,
    )


async def _builtin_fetch_webpage(ctx: ToolContext, url: str, max_chars: int = 3000) -> str:
    """Fetch and extract readable plain text from a public HTTP/HTTPS webpage."""
    if not url.startswith(("http://", "https://")):
        return json.dumps({"error": "仅支持 http:// 或 https:// 链接"}, ensure_ascii=False)
    try:
        async with make_ipv4_httpx_client(timeout=18.0) as client:
            r = await fetch_url_safe(
                client,
                "GET",
                url,
                allow_private=False,
                headers={"User-Agent": "AIRE-Agent/2.0"},
            )
            r.raise_for_status()
            soup = BeautifulSoup(r.text, "lxml")
            for tag in soup(["script", "style", "nav", "footer", "header", "noscript"]):
                tag.decompose()
            title = (soup.title.string or "").strip() if soup.title and soup.title.string else url
            text_val = "\n".join(ln.strip() for ln in soup.get_text("\n").splitlines() if ln.strip())
        return json.dumps({"title": title, "url": url, "content": text_val[: int(max_chars)]}, ensure_ascii=False)
    except SSRFBlockedError as exc:
        return json.dumps({"error": f"安全策略阻止访问该链接: {exc}"}, ensure_ascii=False)


async def _builtin_search_kb(ctx: ToolContext, query: str, top_k: int = 5) -> str:
    """Search the user's personal knowledge bases using hybrid vector + BM25 retrieval."""
    kb_ids: list[str] = []
    if ctx.persona and ctx.persona.bound_kb_ids_json:
        try:
            kb_ids = json.loads(ctx.persona.bound_kb_ids_json)
        except Exception:
            kb_ids = []
    hits = await hybrid_search_kb(ctx.db, ctx.user.id, query, ctx.llm_cfg, kb_ids=kb_ids, top_k=min(int(top_k), 10))
    if not hits:
        return json.dumps({"hits": [], "message": "未在知识库中检索到相关片段"}, ensure_ascii=False)
    return json.dumps({"hits": hits}, ensure_ascii=False)


async def _builtin_search_memory(ctx: ToolContext, query: str, limit: int = 6) -> str:
    """Recall long-term facts, preferences, and past experiences for the current user."""
    mems = await recall_memories_for_turn(
        ctx.db, ctx.user.id, ctx.persona, query, ctx.llm_cfg, limit=min(int(limit), 12)
    )
    return json.dumps({"memories": mems}, ensure_ascii=False)


async def _builtin_current_time(ctx: ToolContext) -> str:
    """Return current server local time and UTC ISO timestamp."""
    now_local = datetime.now().astimezone()
    return json.dumps(
        {
            "local_time": now_local.strftime("%Y-%m-%d %H:%M:%S %Z"),
            "weekday": now_local.strftime("%A"),
            "utc_iso": datetime.now(timezone.utc).isoformat(),
        },
        ensure_ascii=False,
    )


def init_builtin_tools() -> None:
    _BUILTIN_TOOLS.clear()
    specs = [
        RegisteredTool(
            name="get_weather",
            description="查询指定城市的实时天气、当前气温、体感温度、湿度、风速及未来几天天气预报（查天气/气温时必须优先调用此工具）。",
            parameters={
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "城市名，如 重庆、上海、北京、Tokyo"},
                    "days": {"type": "integer", "description": "预报天数(1-7)", "default": 3},
                },
                "required": ["city"],
            },
            handler=_builtin_get_weather,
            source="builtin",
        ),
        RegisteredTool(
            name="web_search",
            description="联网搜索实时新闻、资料、技术文档、股价汇率或事实信息。",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "搜索关键词"},
                    "max_results": {"type": "integer", "description": "返回条数(1-10)", "default": 5},
                },
                "required": ["query"],
            },
            handler=_builtin_web_search,
            source="builtin",
        ),
        RegisteredTool(
            name="fetch_webpage",
            description="抓取指定网页链接的正文内容以深入阅读。",
            parameters={
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "完整 http/https 链接"},
                    "max_chars": {"type": "integer", "default": 3000},
                },
                "required": ["url"],
            },
            handler=_builtin_fetch_webpage,
            source="builtin",
        ),
        RegisteredTool(
            name="search_knowledge_base",
            description="检索用户上传的个人知识库文档与网页资料（支持语义与关键词混合召回）。",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "检索问题或关键词"},
                    "top_k": {"type": "integer", "default": 5},
                },
                "required": ["query"],
            },
            handler=_builtin_search_kb,
            source="builtin",
        ),
        RegisteredTool(
            name="search_memory",
            description="主动检索关于当前用户的长期画像、历史经历与偏好记忆。",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "要回忆的主题"},
                    "limit": {"type": "integer", "default": 6},
                },
                "required": ["query"],
            },
            handler=_builtin_search_memory,
            source="builtin",
        ),
        RegisteredTool(
            name="get_current_time",
            description="获取当前精确日期、时间与星期。",
            parameters={"type": "object", "properties": {}},
            handler=_builtin_current_time,
            source="builtin",
        ),
    ]
    for s in specs:
        _BUILTIN_TOOLS[s.name] = s

    # Register AIRE Embodied Tools (Home Assistant, MQTT, MentorPi Robot ROSBridge + VLM Agent)
    try:
        from app.embodied.tools import build_embodied_tool_specs

        for es in build_embodied_tool_specs():
            rt = RegisteredTool(
                name=es["name"],
                description=es["description"],
                parameters=es["parameters"],
                handler=es["handler"],
                source=es.get("source", "embodied"),
                require_confirm=bool(es.get("require_confirm", False)),
            )
            _BUILTIN_TOOLS[rt.name] = rt
    except Exception as exc:
        print(f"[AIRE] Warn loading embodied tools: {exc}", flush=True)


def _make_http_tool_handler(row: CustomHTTPTool):
    async def _call(ctx: ToolContext, **kwargs: Any) -> str:
        url = row.url
        headers = json.loads(row.headers_json or "{}")
        template = json.loads(row.body_template_json or "{}")

        # Substitute {{arg}} placeholders in URL and body template
        def _render(val: Any) -> Any:
            if isinstance(val, str):
                def _rep(m):
                    k = m.group(1).strip()
                    return str(kwargs.get(k, ""))
                return re.sub(r"\{\{([^}]+)\}\}", _rep, val)
            if isinstance(val, dict):
                return {k: _render(v) for k, v in val.items()}
            if isinstance(val, list):
                return [_render(x) for x in val]
            return val

        final_url = _render(url)
        method = (row.method or "POST").upper()
        allow_private = bool(row.is_global) or (getattr(ctx.user, "role", "user") == "admin")
        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                if method in ("GET", "DELETE"):
                    r = await fetch_url_safe(
                        client,
                        method,
                        final_url,
                        allow_private=allow_private,
                        headers=headers,
                        params=kwargs,
                    )
                else:
                    body = _render(template) if template else kwargs
                    r = await fetch_url_safe(
                        client,
                        method,
                        final_url,
                        allow_private=allow_private,
                        headers=headers,
                        json=body,
                    )
                return r.text[:4000]
        except SSRFBlockedError as exc:
            return json.dumps({"error": f"安全策略阻止访问该地址: {exc}"}, ensure_ascii=False)

    return _call


def _make_mcp_tool_handler(server: MCPServerConfig, raw_name: str):
    async def _call(ctx: ToolContext, **kwargs: Any) -> str:
        allow_private = bool(server.is_global) or (getattr(ctx.user, "role", "user") == "admin")
        return await call_mcp_tool(server, raw_name, kwargs, allow_private=allow_private)

    return _call


async def refresh_mcp_server_cache(
    db: AsyncSession,
    server: MCPServerConfig,
    allow_private: Optional[bool] = None,
) -> list[dict[str, Any]]:
    try:
        if allow_private is None:
            allow_private = bool(server.is_global)
            if not allow_private and server.owner_user_id:
                owner_role = (
                    await db.execute(select(User.role).where(User.id == server.owner_user_id))
                ).scalar_one_or_none()
                allow_private = owner_role == "admin"
        tools = await list_mcp_tools(server, allow_private=allow_private)
        _MCP_TOOL_CACHE[server.id] = tools
        server.last_status = f"connected ({len(tools)} tools)"
        server.last_error = ""
        await db.commit()
        return tools
    except Exception as exc:
        server.last_status = "error"
        server.last_error = str(exc)[:400]
        await db.commit()
        return []


async def get_available_tools_for_user(
    db: AsyncSession,
    user: User,
    persona: Optional[Persona] = None,
    include_disabled: bool = False,
) -> dict[str, RegisteredTool]:
    """Assemble the strict whitelisted tool catalog for this user (and optional persona filter)."""
    catalog: dict[str, RegisteredTool] = {}
    is_admin = getattr(user, "role", "user") == "admin"

    # 1. Built-ins + Admin hot-loaded Python plugins (embodied hardware tools restricted to admins)
    for name, rt in _BUILTIN_TOOLS.items():
        if rt.source == "embodied" and not is_admin:
            continue
        catalog[name] = RegisteredTool(
            name=rt.name,
            description=rt.description,
            parameters=rt.parameters,
            handler=rt.handler,
            source=rt.source,
            require_confirm=rt.require_confirm,
            is_global=rt.is_global,
            metadata=dict(rt.metadata),
        )
    for name, rt in _PLUGIN_TOOLS.items():
        catalog[name] = RegisteredTool(
            name=rt.name,
            description=rt.description,
            parameters=rt.parameters,
            handler=rt.handler,
            source=rt.source,
            require_confirm=rt.require_confirm,
            is_global=rt.is_global,
            metadata=dict(rt.metadata),
        )

    # 2. Declarative HTTP tools (global + user-owned); never allow shadowing built-in/plugin tools
    http_rows = (
        await db.execute(
            select(CustomHTTPTool).where(
                CustomHTTPTool.enabled.is_(True),
                or_(CustomHTTPTool.is_global.is_(True), CustomHTTPTool.owner_user_id == user.id),
            )
        )
    ).scalars().all()
    for row in http_rows:
        if row.name in _BUILTIN_TOOLS or row.name in _PLUGIN_TOOLS:
            continue
        try:
            schema = json.loads(row.parameters_schema_json or '{"type":"object","properties":{}}')
        except Exception:
            schema = {"type": "object", "properties": {}}
        meta_url = row.url if (is_admin or not row.is_global) else ""
        catalog[row.name] = RegisteredTool(
            name=row.name,
            description=row.description or f"HTTP API tool {row.name}",
            parameters=schema,
            handler=_make_http_tool_handler(row),
            source="http",
            require_confirm=row.require_confirm,
            is_global=row.is_global,
            metadata={"id": row.id, "method": row.method, "url": meta_url},
        )

    # 3. MCP tools (global + user-owned)
    mcp_rows = (
        await db.execute(
            select(MCPServerConfig).where(
                MCPServerConfig.enabled.is_(True),
                or_(MCPServerConfig.is_global.is_(True), MCPServerConfig.owner_user_id == user.id),
            )
        )
    ).scalars().all()
    for srv in mcp_rows:
        cached = _MCP_TOOL_CACHE.get(srv.id, [])
        safe_prefix = re.sub(r"[^a-zA-Z0-9_]+", "_", srv.name).strip("_").lower() or "mcp"
        for t in cached:
            full_name = f"mcp_{safe_prefix}__{t['raw_name']}"
            catalog[full_name] = RegisteredTool(
                name=full_name,
                description=f"[MCP:{srv.name}] {t['description']}",
                parameters=t["parameters"],
                handler=_make_mcp_tool_handler(srv, t["raw_name"]),
                source="mcp",
                require_confirm=srv.require_confirm,
                is_global=srv.is_global,
                metadata={"server_id": srv.id, "server_name": srv.name, "raw_name": t["raw_name"]},
            )

    # 4. User's reusable Skill Pipelines exposed as callable tools!
    pipelines = (
        await db.execute(
            select(SkillPipeline).where(
                SkillPipeline.user_id == user.id, SkillPipeline.enabled.is_(True)
            )
        )
    ).scalars().all()
    for pl in pipelines:
        safe_pl = re.sub(r"[^a-zA-Z0-9_]+", "_", pl.name).strip("_").lower() or pl.id[:8]
        tname = f"pipeline_{safe_pl}"
        catalog[tname] = RegisteredTool(
            name=tname,
            description=f"[可复用流水线] {pl.description or pl.name} (触发提示: {pl.trigger_hint})",
            parameters={
                "type": "object",
                "properties": {
                    "input": {"type": "string", "description": "传给流水线的核心输入参数或主题"},
                },
                "required": ["input"],
            },
            handler=_make_pipeline_stub(pl.id),
            source="pipeline",
            require_confirm=False,
            is_global=False,
            metadata={"pipeline_id": pl.id, "pipeline_name": pl.name},
        )

    # Apply per-user ToolPolicy overrides
    policies = {
        p.tool_name: p
        for p in (await db.execute(select(ToolPolicy).where(ToolPolicy.user_id == user.id))).scalars().all()
    }
    filtered: dict[str, RegisteredTool] = {}
    allowed_set: Optional[set[str]] = None
    if persona and persona.allowed_tools_json:
        try:
            alist = json.loads(persona.allowed_tools_json)
            if isinstance(alist, list) and "*" not in alist:
                allowed_set = set(alist)
        except Exception:
            pass

    for name, rt in catalog.items():
        pol = policies.get(name)
        enabled = pol.enabled if pol is not None else True
        if pol is not None:
            # Non-admins cannot downgrade require_confirm=True -> False on global tools
            if rt.is_global and not is_admin:
                rt.require_confirm = rt.require_confirm or pol.require_confirm
            else:
                rt.require_confirm = pol.require_confirm
        rt.metadata["enabled"] = enabled
        if not include_disabled and not enabled:
            continue
        if allowed_set is not None and name not in allowed_set:
            continue
        filtered[name] = rt

    return filtered


def _make_pipeline_stub(pipeline_id: str):
    async def _run(ctx: ToolContext, input: str = "") -> str:
        from app.agent.pipeline_runner import execute_skill_pipeline

        return await execute_skill_pipeline(ctx, pipeline_id, {"input": input})

    return _run


async def invoke_registered_tool(rt: RegisteredTool, ctx: ToolContext, arguments: dict[str, Any]) -> str:
    sig = inspect.signature(rt.handler)
    call_kwargs = dict(arguments)
    if "ctx" in sig.parameters:
        call_kwargs["ctx"] = ctx
    elif "context" in sig.parameters:
        call_kwargs["context"] = ctx
    res = rt.handler(**call_kwargs)
    if inspect.isawaitable(res):
        res = await res
    if isinstance(res, str):
        return res
    return json.dumps(res, ensure_ascii=False, default=str)

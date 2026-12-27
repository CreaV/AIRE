"""AIRE FastAPI main application entrypoint: REST APIs, /ws/voice (Web), /ws/edge (AIRE Hardware), and SPA."""

from __future__ import annotations

import secrets
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import select

# Ensure repo root is on sys.path so `air_engine` package is always importable
_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from app.agent.gemini_native import close_shared_ipv4_client
from app.agent.loop import close_local_llm_http_client
from app.auth.router import router as auth_router
from app.auth.security import get_ws_user
from app.config import settings
from app.conversations_router import router as conv_router
from app.db.database import AsyncSessionLocal, init_db
from app.db.models import MCPServerConfig, User
from app.kb.router import router as kb_router
from app.memory.router import router as memory_router
from app.persona.router import router as persona_router
from app.tools.registry import init_builtin_tools, refresh_mcp_server_cache, reload_python_plugins
from app.tools.router import router as tools_router
from app.voice.edge_gateway import EdgeDeviceGatewaySession
from app.voice.session import AireVoiceSession


@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings.ensure_dirs()
    await init_db()
    init_builtin_tools()
    loaded = reload_python_plugins()
    print(f"[AIRE] Loaded {len(loaded)} python plugin tool(s): {loaded}", flush=True)
    try:
        async with AsyncSessionLocal() as db:
            mcps = (
                await db.execute(select(MCPServerConfig).where(MCPServerConfig.enabled.is_(True)))
            ).scalars().all()
            for srv in mcps:
                await refresh_mcp_server_cache(db, srv)
    except Exception as exc:
        print(f"[AIRE] MCP warmup warning: {exc}", flush=True)
    try:
        yield
    finally:
        await close_shared_ipv4_client()
        await close_local_llm_http_client()


app = FastAPI(title="AIRE · Full-Duplex Embodied Voice AI Platform", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth_router)
app.include_router(conv_router)
app.include_router(persona_router)
app.include_router(kb_router)
app.include_router(memory_router)
app.include_router(tools_router)


@app.get("/api/health")
async def health():
    return {"status": "ok", "app": settings.app_name}


@app.websocket("/ws/voice")
async def ws_voice(websocket: WebSocket):
    async with AsyncSessionLocal() as db:
        user = await get_ws_user(websocket, db)
    if not user:
        await websocket.close(code=4401, reason="Unauthorized")
        return
    session = AireVoiceSession(websocket, user)
    await session.run()


@app.websocket("/ws/edge")
async def ws_edge(websocket: WebSocket):
    """AIRE Hardware Edge WebSocket endpoint (compatible with air_engine.common.protocol & pc_voice_loop)."""
    async with AsyncSessionLocal() as db:
        user = await get_ws_user(websocket, db)
        if not user:
            edge_tok = (
                websocket.query_params.get("edge_token")
                or websocket.headers.get("x-aire-edge-token")
                or ""
            ).strip()
            if settings.edge_api_token:
                if not edge_tok or not secrets.compare_digest(edge_tok, settings.edge_api_token):
                    await websocket.close(code=4401, reason="Invalid edge token")
                    return
            else:
                client_host = websocket.client.host if websocket.client else ""
                is_loopback = client_host in ("127.0.0.1", "::1", "localhost", "testclient")
                if not is_loopback and not settings.allow_unauthenticated_lan_edge:
                    await websocket.close(code=4401, reason="Edge authentication required")
                    return
            user = (
                await db.execute(select(User).where(User.is_active.is_(True)).order_by(User.created_at.asc()).limit(1))
            ).scalar_one_or_none()
    if not user:
        await websocket.close(code=4404, reason="No active AIRE user; register via Web UI first")
        return
    session = EdgeDeviceGatewaySession(websocket, user)
    await session.run()


_dist: Path = settings.frontend_dist_dir
if (_dist / "assets").exists():
    app.mount("/assets", StaticFiles(directory=str(_dist / "assets")), name="assets")


@app.get("/{full_path:path}")
async def serve_spa(full_path: str):
    if full_path in ("api", "ws") or full_path.startswith(("api/", "ws/")):
        raise HTTPException(status_code=404, detail="Not Found")
    dist_resolved = _dist.resolve()
    candidate = (_dist / full_path).resolve()
    if full_path and candidate.is_relative_to(dist_resolved) and candidate.is_file():
        media_type = "application/javascript" if candidate.suffix == ".js" else None
        return FileResponse(str(candidate), media_type=media_type)
    index_html = _dist / "index.html"
    if index_html.exists():
        return FileResponse(str(index_html))
    return {"status": "backend_running", "message": "Frontend not built yet."}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=settings.host, port=settings.port, log_level="info")

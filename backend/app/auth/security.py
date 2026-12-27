"""JWT authentication, password hashing, and FastAPI dependencies."""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
from typing import Optional
from urllib.parse import urlparse

import bcrypt
import jwt
from fastapi import Cookie, Depends, Header, HTTPException, WebSocket, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.db.database import get_db
from app.db.models import User

COOKIE_NAME = "fdv_token"


def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


async def hash_password_async(password: str) -> str:
    return await asyncio.to_thread(hash_password, password)


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))
    except Exception:
        return False


async def verify_password_async(password: str, password_hash: str) -> bool:
    return await asyncio.to_thread(verify_password, password, password_hash)


def create_access_token(user: User) -> str:
    now = datetime.now(timezone.utc)
    payload = {
        "sub": user.id,
        "username": user.username,
        "role": user.role,
        "iat": int(now.timestamp()),
        "exp": int((now + timedelta(hours=settings.jwt_expire_hours)).timestamp()),
    }
    return jwt.encode(payload, settings.get_jwt_secret(), algorithm="HS256")


def decode_access_token(token: str) -> Optional[dict]:
    try:
        return jwt.decode(token, settings.get_jwt_secret(), algorithms=["HS256"])
    except Exception:
        return None


async def _resolve_user_from_token(token: Optional[str], db: AsyncSession) -> Optional[User]:
    if not token:
        return None
    payload = decode_access_token(token)
    if not payload or "sub" not in payload:
        return None
    res = await db.execute(select(User).where(User.id == payload["sub"], User.is_active.is_(True)))
    return res.scalar_one_or_none()


async def get_current_user(
    db: AsyncSession = Depends(get_db),
    authorization: Optional[str] = Header(default=None),
    fdv_token: Optional[str] = Cookie(default=None, alias=COOKIE_NAME),
) -> User:
    token = fdv_token
    if authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()
    user = await _resolve_user_from_token(token, db)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="未登录或登录已过期",
        )
    return user


async def get_admin_user(user: User = Depends(get_current_user)) -> User:
    if user.role != "admin":
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="需要管理员权限")
    return user


def _is_ws_origin_allowed(websocket: WebSocket) -> bool:
    """Validate browser Origin header on cookie-authenticated WebSockets to block CSWSH."""
    origin = (websocket.headers.get("origin") or "").strip()
    if not origin:
        return True
    if origin in settings.cors_origins:
        return True
    host_hdr = (websocket.headers.get("host") or "").strip().lower()
    if host_hdr:
        parsed = urlparse(origin)
        if parsed.scheme in ("http", "https") and (parsed.netloc or "").lower() == host_hdr:
            return True
    return False


async def get_ws_user(websocket: WebSocket, db: AsyncSession) -> Optional[User]:
    explicit_token = websocket.query_params.get("token")
    auth_hdr = websocket.headers.get("authorization") or ""
    if not explicit_token and auth_hdr.lower().startswith("bearer "):
        explicit_token = auth_hdr[7:].strip()
    if explicit_token:
        return await _resolve_user_from_token(explicit_token, db)

    cookie_token = websocket.cookies.get(COOKIE_NAME)
    if not cookie_token:
        return None
    if not _is_ws_origin_allowed(websocket):
        return None
    return await _resolve_user_from_token(cookie_token, db)

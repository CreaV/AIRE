"""Authentication, user management, invite codes, and system settings endpoints."""

from __future__ import annotations

import asyncio
import json
import os
import secrets
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import httpx
from fastapi import APIRouter, Depends, File, HTTPException, Request, Response, UploadFile, status
from pydantic import BaseModel, Field
from sqlalchemy import func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.security import (
    COOKIE_NAME,
    create_access_token,
    get_admin_user,
    get_current_user,
    hash_password_async,
    verify_password_async,
)
from app.db.database import get_db
from app.db.models import InviteCode, User
from app.persona.service import seed_default_personas
from app.security_ssrf import SSRFBlockedError, validate_outbound_url_async
from app.settings_service import (
    DEFAULT_EMBODIED_CONFIG,
    DEFAULT_GLOBAL_LLM,
    DEFAULT_MODEL_ENDPOINTS,
    get_system_setting,
    mask_secret,
    resolve_embodied_config,
    resolve_model_endpoints,
    resolve_user_llm_config,
    set_system_setting,
)

router = APIRouter(prefix="/api", tags=["auth-and-settings"])
_REGISTER_LOCK = asyncio.Lock()
_MAX_AUDIO_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB
_FFMPEG_TIMEOUT_SEC = 20.0


class RegisterRequest(BaseModel):
    username: str = Field(min_length=2, max_length=48, pattern=r"^[a-zA-Z0-9_\-\u4e00-\u9fff]+$")
    password: str = Field(min_length=6, max_length=128)
    display_name: str = ""
    invite_code: str = ""


class LoginRequest(BaseModel):
    username: str
    password: str


class UserLLMConfigUpdate(BaseModel):
    llm_mode: str = ""  # "" | cloud | auto | local
    base_url: str = ""
    api_key: str = ""
    fast_model: str = ""
    strong_model: str = ""
    embedding_mode: str = ""
    embedding_base_url: str = ""
    embedding_api_key: str = ""
    embedding_model: str = ""
    search_provider: str = ""
    search_api_key: str = ""


class LLMModeUpdate(BaseModel):
    llm_mode: str = Field(pattern=r"^(cloud|auto|local)$")


class AdminSystemSettingsUpdate(BaseModel):
    registration_mode: Optional[str] = None  # open | invite | admin_only
    global_llm: Optional[dict[str, Any]] = None
    model_endpoints: Optional[dict[str, str]] = None
    embodied_config: Optional[dict[str, Any]] = None


class SpeakerModeUpdate(BaseModel):
    speaker_verify_mode: str = Field(pattern=r"^(off|enrolled|dynamic)$")
    speaker_threshold: Optional[float] = Field(default=None, ge=0.2, le=0.9)


class AdminCreateUserRequest(BaseModel):
    username: str = Field(min_length=2, max_length=48, pattern=r"^[a-zA-Z0-9_\-\u4e00-\u9fff]+$")
    password: str = Field(min_length=6, max_length=128)
    display_name: str = ""
    role: str = "user"


def _serialize_user(user: User) -> dict[str, Any]:
    raw_cfg = {}
    try:
        raw_cfg = json.loads(user.llm_config_json or "{}")
    except Exception:
        pass
    safe_cfg = dict(raw_cfg)
    for k in ("api_key", "embedding_api_key", "search_api_key"):
        if safe_cfg.get(k):
            safe_cfg[f"{k}_masked"] = mask_secret(safe_cfg[k])
            safe_cfg[f"has_{k}"] = True
            safe_cfg[k] = ""
    return {
        "id": user.id,
        "username": user.username,
        "display_name": user.display_name or user.username,
        "role": user.role,
        "is_active": user.is_active,
        "llm_config": safe_cfg,
        "created_at": user.created_at.isoformat() if user.created_at else None,
    }


def _set_auth_cookie(response: Response, token: str, request: Optional[Request] = None) -> None:
    is_https = False
    if request is not None:
        is_https = (
            request.url.scheme == "https"
            or (request.headers.get("x-forwarded-proto") or "").split(",")[0].strip().lower() == "https"
        )
    response.set_cookie(
        key=COOKIE_NAME,
        value=token,
        httponly=True,
        secure=is_https,
        samesite="lax",
        max_age=60 * 60 * 24 * 14,
        path="/",
    )


def _is_forbidden_non_admin_credential(val: str) -> bool:
    cred = (val or "").strip()
    if not cred or cred == "__CLEAR__":
        return False
    if cred.upper() == "ADC":
        return True
    if cred.startswith("{"):
        return False
    low = cred.lower()
    if low.endswith(".json") or "/" in cred or "\\" in cred:
        return True
    try:
        if os.path.exists(cred):
            return True
    except OSError:
        pass
    return False


async def _read_upload_to_tempfile(file: UploadFile, max_bytes: int) -> tuple[Path, int]:
    """Stream UploadFile to a temporary file with strict size cap to prevent OOM."""
    suffix = Path(file.filename or "audio.bin").suffix[:12] or ".bin"
    fd, tmp_name = tempfile.mkstemp(prefix="aire_up_", suffix=suffix)
    tmp_path = Path(tmp_name)
    total = 0
    try:
        with os.fdopen(fd, "wb") as out_f:
            while True:
                chunk = await file.read(64 * 1024)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"上传文件超过大小限制 ({max_bytes // (1024 * 1024)} MB)",
                    )
                out_f.write(chunk)
        return tmp_path, total
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


@router.get("/auth/bootstrap")
async def auth_bootstrap(db: AsyncSession = Depends(get_db)):
    count = (await db.execute(select(func.count()).select_from(User))).scalar_one()
    reg_mode = await get_system_setting(db, "registration_mode", "open")
    return {
        "has_users": count > 0,
        "registration_mode": "open" if count == 0 else reg_mode,
    }


@router.post("/auth/register")
async def register(
    req: RegisterRequest,
    request: Request,
    response: Response,
    db: AsyncSession = Depends(get_db),
):
    async with _REGISTER_LOCK:
        user_count = (await db.execute(select(func.count()).select_from(User))).scalar_one()
        is_first = user_count == 0
        reg_mode = await get_system_setting(db, "registration_mode", "open")

        invite_code_clean = req.invite_code.strip()
        need_invite = False
        if not is_first:
            if reg_mode == "admin_only":
                raise HTTPException(status_code=403, detail="当前仅允许管理员创建账号")
            if reg_mode == "invite":
                if not invite_code_clean:
                    raise HTTPException(status_code=400, detail="当前需要邀请码才能注册")
                res = await db.execute(
                    select(InviteCode.code).where(
                        InviteCode.code == invite_code_clean,
                        InviteCode.used_by.is_(None),
                    )
                )
                if not res.scalar_one_or_none():
                    raise HTTPException(status_code=400, detail="邀请码无效或已被使用")
                need_invite = True

        existing = (
            await db.execute(select(User).where(User.username == req.username.strip()))
        ).scalar_one_or_none()
        if existing:
            raise HTTPException(status_code=409, detail="用户名已存在")

        pw_hash = await hash_password_async(req.password)
        user = User(
            username=req.username.strip(),
            display_name=(req.display_name or req.username).strip(),
            password_hash=pw_hash,
            role="admin" if is_first else "user",
        )
        db.add(user)
        await db.flush()

        if need_invite:
            claim = await db.execute(
                update(InviteCode)
                .where(InviteCode.code == invite_code_clean, InviteCode.used_by.is_(None))
                .values(used_by=user.id, used_at=datetime.now(timezone.utc))
            )
            if claim.rowcount != 1:
                await db.rollback()
                raise HTTPException(status_code=400, detail="邀请码无效或已被使用")

        await seed_default_personas(db, user.id)
        await db.commit()
        await db.refresh(user)

    token = create_access_token(user)
    _set_auth_cookie(response, token, request)
    return {"user": _serialize_user(user), "token": token}


@router.post("/auth/login")
async def login(
    req: LoginRequest,
    request: Request,
    response: Response,
    db: AsyncSession = Depends(get_db),
):
    res = await db.execute(select(User).where(User.username == req.username.strip()))
    user = res.scalar_one_or_none()
    if not user or not await verify_password_async(req.password, user.password_hash):
        raise HTTPException(status_code=401, detail="用户名或密码错误")
    if not user.is_active:
        raise HTTPException(status_code=403, detail="账号已被停用")
    token = create_access_token(user)
    _set_auth_cookie(response, token, request)
    return {"user": _serialize_user(user), "token": token}


@router.post("/auth/logout")
async def logout(response: Response):
    response.delete_cookie(COOKIE_NAME, path="/")
    return {"ok": True}


@router.get("/auth/me")
async def me(user: User = Depends(get_current_user)):
    return {"user": _serialize_user(user)}


@router.put("/settings/user-llm")
async def update_user_llm(
    req: UserLLMConfigUpdate,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    is_admin = user.role == "admin"
    if req.llm_mode and req.llm_mode not in ("cloud", "auto", "local", "__CLEAR__"):
        raise HTTPException(status_code=400, detail="无效的 llm_mode 取值")

    if not is_admin:
        for cred_field in (req.api_key, req.embedding_api_key):
            if _is_forbidden_non_admin_credential(cred_field):
                raise HTTPException(
                    status_code=400,
                    detail="普通用户不允许使用 ADC 或服务器本地凭证文件路径作为 API Key",
                )

    for url_val in (req.base_url, req.embedding_base_url):
        if url_val and url_val != "__CLEAR__":
            try:
                await validate_outbound_url_async(url_val.strip(), allow_private=is_admin)
            except SSRFBlockedError as exc:
                raise HTTPException(status_code=400, detail=f"URL 安全校验未通过: {exc}") from exc

    existing = {}
    try:
        existing = json.loads(user.llm_config_json or "{}")
    except Exception:
        pass
    updates = req.model_dump()
    for k, v in updates.items():
        if k in ("api_key", "embedding_api_key", "search_api_key") and v == "":
            # Keep previous secret unless explicitly cleared with "__CLEAR__"
            continue
        if v == "__CLEAR__":
            existing.pop(k, None)
        else:
            existing[k] = v
    user.llm_config_json = json.dumps(existing, ensure_ascii=False)
    await db.commit()
    await db.refresh(user)
    return {"user": _serialize_user(user)}


@router.get("/admin/settings")
async def get_admin_settings(
    _admin: User = Depends(get_admin_user),
    db: AsyncSession = Depends(get_db),
):
    reg_mode = await get_system_setting(db, "registration_mode", "open")
    g_llm = await get_system_setting(db, "global_llm", DEFAULT_GLOBAL_LLM)
    endpoints = await get_system_setting(db, "model_endpoints", DEFAULT_MODEL_ENDPOINTS)
    embodied = await get_system_setting(db, "embodied_config", DEFAULT_EMBODIED_CONFIG)
    safe_llm = dict(g_llm)
    for k in ("api_key", "embedding_api_key", "search_api_key"):
        if safe_llm.get(k):
            safe_llm[f"{k}_masked"] = mask_secret(safe_llm[k])
            safe_llm[f"has_{k}"] = True
            safe_llm[k] = ""
    safe_emb = dict(embodied)
    for k in ("home_assistant_token", "mqtt_password"):
        if safe_emb.get(k):
            safe_emb[f"{k}_masked"] = mask_secret(str(safe_emb[k]))
            safe_emb[f"has_{k}"] = True
            safe_emb[k] = ""
    return {
        "registration_mode": reg_mode,
        "global_llm": safe_llm,
        "model_endpoints": endpoints,
        "embodied_config": safe_emb,
    }


@router.put("/admin/settings")
async def update_admin_settings(
    req: AdminSystemSettingsUpdate,
    _admin: User = Depends(get_admin_user),
    db: AsyncSession = Depends(get_db),
):
    if req.registration_mode is not None:
        if req.registration_mode not in ("open", "invite", "admin_only"):
            raise HTTPException(status_code=400, detail="无效的 registration_mode，仅支持 open / invite / admin_only")
        await set_system_setting(db, "registration_mode", req.registration_mode)
    if req.global_llm is not None:
        existing = await get_system_setting(db, "global_llm", DEFAULT_GLOBAL_LLM)
        for stale_k in list(existing.keys()):
            if stale_k.endswith("_masked") or stale_k.startswith("has_"):
                existing.pop(stale_k, None)
        for k, v in req.global_llm.items():
            if k.endswith("_masked") or k.startswith("has_"):
                continue
            if k in ("api_key", "embedding_api_key", "search_api_key") and v == "":
                continue
            if v == "__CLEAR__":
                existing[k] = ""
            else:
                existing[k] = v
        await set_system_setting(db, "global_llm", existing)
    if req.model_endpoints is not None:
        existing_ep = await get_system_setting(db, "model_endpoints", DEFAULT_MODEL_ENDPOINTS)
        existing_ep.update(req.model_endpoints)
        await set_system_setting(db, "model_endpoints", existing_ep)
    if req.embodied_config is not None:
        existing_emb = await get_system_setting(db, "embodied_config", DEFAULT_EMBODIED_CONFIG)
        for stale_k in list(existing_emb.keys()):
            if stale_k.endswith("_masked") or stale_k.startswith("has_"):
                existing_emb.pop(stale_k, None)
        for k, v in req.embodied_config.items():
            if k.endswith("_masked") or k.startswith("has_"):
                continue
            if k in ("home_assistant_token", "mqtt_password") and v == "":
                continue
            if v == "__CLEAR__":
                existing_emb[k] = ""
            else:
                existing_emb[k] = v
        await set_system_setting(db, "embodied_config", existing_emb)
    return {"ok": True}


@router.get("/speaker/status")
async def get_speaker_status(
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    endpoints = await resolve_model_endpoints(db)
    emb = await resolve_embodied_config(db)
    url = endpoints.get("jev_url", "http://127.0.0.1:8103").rstrip("/") + f"/v1/speaker/{user.id}"
    data = {"available": False, "enrolled": False, "dim": 0, "model": ""}
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            r = await client.get(url)
            if r.status_code == 200:
                data = r.json()
    except Exception:
        pass
    data["mode"] = emb.get("speaker_verify_mode", "off")
    data["threshold"] = float(emb.get("speaker_threshold", 0.48))
    return data


@router.post("/speaker/enroll")
async def enroll_speaker_voiceprint(
    file: UploadFile = File(...),
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    tmp_in, size_bytes = await _read_upload_to_tempfile(file, _MAX_AUDIO_UPLOAD_BYTES)
    try:
        if size_bytes < 1000:
            raise HTTPException(status_code=400, detail="音频过短，请录制或上传 3-8 秒清晰人声")
        proc = await asyncio.create_subprocess_exec(
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(tmp_in),
            "-t",
            "10",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "wav",
            "-c:a",
            "pcm_s16le",
            "pipe:1",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout_bytes, stderr_bytes = await asyncio.wait_for(proc.communicate(), timeout=_FFMPEG_TIMEOUT_SEC)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.communicate()
            raise HTTPException(status_code=400, detail="音频转码超时，请上传较短的清晰人声")
        if proc.returncode != 0 or len(stdout_bytes) < 1000:
            raise HTTPException(status_code=400, detail=f"音频转码失败: {stderr_bytes.decode(errors='ignore')[:180]}")
    finally:
        tmp_in.unlink(missing_ok=True)

    endpoints = await resolve_model_endpoints(db)
    url = endpoints.get("jev_url", "http://127.0.0.1:8103").rstrip("/") + "/v1/speaker/enroll"
    async with httpx.AsyncClient(timeout=15.0) as client:
        r = await client.post(
            url,
            params={"user_id": user.id, "sample_rate": 16000},
            content=stdout_bytes,
            headers={"Content-Type": "application/octet-stream"},
        )
        if r.status_code != 200:
            raise HTTPException(status_code=r.status_code, detail=r.text[:240])
        return r.json()


@router.delete("/speaker/enroll")
async def delete_speaker_voiceprint(
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    endpoints = await resolve_model_endpoints(db)
    url = endpoints.get("jev_url", "http://127.0.0.1:8103").rstrip("/") + f"/v1/speaker/{user.id}"
    async with httpx.AsyncClient(timeout=5.0) as client:
        r = await client.delete(url)
        return r.json() if r.status_code == 200 else {"ok": False}


@router.put("/speaker/mode")
async def update_speaker_mode(
    req: SpeakerModeUpdate,
    _admin: User = Depends(get_admin_user),
    db: AsyncSession = Depends(get_db),
):
    emb = await get_system_setting(db, "embodied_config", DEFAULT_EMBODIED_CONFIG)
    emb["speaker_verify_mode"] = req.speaker_verify_mode
    if req.speaker_threshold is not None:
        emb["speaker_threshold"] = round(float(req.speaker_threshold), 2)
    await set_system_setting(db, "embodied_config", emb)
    return {"ok": True, "mode": emb["speaker_verify_mode"], "threshold": emb["speaker_threshold"]}


@router.get("/admin/users")
async def list_users(
    _admin: User = Depends(get_admin_user),
    db: AsyncSession = Depends(get_db),
):
    users = (await db.execute(select(User).order_by(User.created_at.asc()))).scalars().all()
    invites = (
        await db.execute(select(InviteCode).order_by(InviteCode.created_at.desc()).limit(50))
    ).scalars().all()
    return {
        "users": [_serialize_user(u) for u in users],
        "invites": [
            {
                "code": ic.code,
                "used": ic.used_by is not None,
                "created_at": ic.created_at.isoformat() if ic.created_at else None,
            }
            for ic in invites
        ],
    }


@router.post("/admin/users")
async def admin_create_user(
    req: AdminCreateUserRequest,
    _admin: User = Depends(get_admin_user),
    db: AsyncSession = Depends(get_db),
):
    existing = (
        await db.execute(select(User).where(User.username == req.username.strip()))
    ).scalar_one_or_none()
    if existing:
        raise HTTPException(status_code=409, detail="用户名已存在")
    pw_hash = await hash_password_async(req.password)
    user = User(
        username=req.username.strip(),
        display_name=(req.display_name or req.username).strip(),
        password_hash=pw_hash,
        role="admin" if req.role == "admin" else "user",
    )
    db.add(user)
    await db.flush()
    await seed_default_personas(db, user.id)
    await db.commit()
    await db.refresh(user)
    return {"user": _serialize_user(user)}


@router.post("/admin/invites")
async def create_invite(
    admin: User = Depends(get_admin_user),
    db: AsyncSession = Depends(get_db),
):
    code = secrets.token_urlsafe(8).upper()
    row = InviteCode(code=code, created_by=admin.id)
    db.add(row)
    await db.commit()
    return {"code": code}


@router.patch("/admin/users/{user_id}/toggle")
async def toggle_user(
    user_id: str,
    admin: User = Depends(get_admin_user),
    db: AsyncSession = Depends(get_db),
):
    if user_id == admin.id:
        raise HTTPException(status_code=400, detail="不能停用自己的管理员账号")
    target = (await db.execute(select(User).where(User.id == user_id))).scalar_one_or_none()
    if not target:
        raise HTTPException(status_code=404, detail="用户不存在")
    target.is_active = not target.is_active
    await db.commit()
    return {"user": _serialize_user(target)}


@router.get("/settings/llm-mode")
async def get_llm_mode(
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    cfg = await resolve_user_llm_config(db, user)
    return {
        "llm_mode": cfg.get("llm_mode", "auto"),
        "local_llm_model": cfg.get("local_llm_model", "qwen3.5-2b-offline"),
        "fast_model": cfg.get("fast_model", ""),
    }


@router.put("/settings/llm-mode")
async def set_llm_mode(
    req: LLMModeUpdate,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """One-click toggle between Cloud, Auto (Cloud + Offline fallback), and Offline (Qwen3.5-2B) without touching API keys."""
    if user.role == "admin":
        existing = await get_system_setting(db, "global_llm", DEFAULT_GLOBAL_LLM)
        existing["llm_mode"] = req.llm_mode
        await set_system_setting(db, "global_llm", existing)
    # Also keep per-user override in sync (clear stale personal mode override for admin so global rules)
    u_cfg = {}
    try:
        u_cfg = json.loads(user.llm_config_json or "{}")
    except Exception:
        pass
    if user.role == "admin":
        u_cfg.pop("llm_mode", None)
    else:
        u_cfg["llm_mode"] = req.llm_mode
    user.llm_config_json = json.dumps(u_cfg, ensure_ascii=False)
    await db.commit()
    return {"ok": True, "llm_mode": req.llm_mode}


@router.post("/admin/test-llm")
async def test_admin_llm(
    target: str = "cloud",
    _admin: User = Depends(get_admin_user),
    db: AsyncSession = Depends(get_db),
):
    """Test saved Cloud LLM (GCP Vertex AI / OpenAI) or local offline Qwen3.5-2B (:8104)."""
    import time
    from openai import AsyncOpenAI
    from app.agent.gemini_native import (
        is_google_gemini_endpoint,
        make_ipv4_httpx_client,
        test_google_gemini_connection,
    )

    cfg = await get_system_setting(db, "global_llm", DEFAULT_GLOBAL_LLM)
    if target == "local":
        endpoints = await resolve_model_endpoints(db)
        local_root = (endpoints.get("local_llm_url") or "http://127.0.0.1:8104").rstrip("/")
        base_url = local_root if local_root.endswith("/v1") else f"{local_root}/v1"
        model = (cfg.get("local_llm_model") or "qwen3.5-2b-offline").strip()
        try:
            t0 = time.perf_counter()
            async with make_ipv4_httpx_client(timeout=30.0) as hc:
                client = AsyncOpenAI(api_key="local-offline", base_url=base_url, http_client=hc, timeout=30.0)
                resp = await client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": "只回复两个字：联通"}],
                    max_tokens=32,
                    temperature=0.1,
                    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
                )
            reply = (resp.choices[0].message.content or "").strip()
            ms = round((time.perf_counter() - t0) * 1000, 1)
            return {"ok": True, "provider": "local_offline_llama", "model": model, "ttft_ms": ms, "total_ms": ms, "reply": reply[:80]}
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"离线模型未就绪或连接失败: {str(exc)[:260]}") from exc

    base_url = (cfg.get("base_url") or "").strip()
    api_key = (cfg.get("api_key") or "").strip()
    model = (cfg.get("fast_model") or cfg.get("strong_model") or "").strip()
    if not base_url or not api_key or not model:
        raise HTTPException(status_code=400, detail="请先填写并保存 Base URL、API Key 和模型名称")

    try:
        if is_google_gemini_endpoint(base_url):
            return await test_google_gemini_connection(base_url, api_key, model)
        t0 = time.perf_counter()
        async with make_ipv4_httpx_client(timeout=30.0) as hc:
            client = AsyncOpenAI(api_key=api_key, base_url=base_url, http_client=hc, timeout=30.0)
            resp = await client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": "只回复两个字：联通"}],
                max_tokens=32,
            )
        reply = (resp.choices[0].message.content or "").strip()
        ms = round((time.perf_counter() - t0) * 1000, 1)
        return {"ok": True, "provider": "openai_compatible", "model": model, "ttft_ms": ms, "total_ms": ms, "reply": reply[:80]}
    except Exception as exc:
        raise HTTPException(status_code=502, detail=str(exc)[:320]) from exc


async def _read_pid_vram_mb(pid_file_name: str) -> float:
    from app.config import settings

    pid_path = settings.data_root / "pids" / pid_file_name
    if not pid_path.exists():
        return 0.0
    try:
        pid = (await asyncio.to_thread(pid_path.read_text, encoding="utf-8")).strip()
        proc = await asyncio.create_subprocess_exec(
            "nvidia-smi",
            "--query-compute-apps=pid,used_memory",
            "--format=csv,noheader,nounits",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        try:
            stdout_bytes, _ = await asyncio.wait_for(proc.communicate(), timeout=2.0)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.communicate()
            return 0.0
        if proc.returncode != 0:
            return 0.0
        out = stdout_bytes.decode("utf-8", errors="ignore")
        for line in out.strip().splitlines():
            parts = [x.strip() for x in line.split(",")]
            if len(parts) == 2 and parts[0] == pid:
                return float(parts[1])
    except Exception:
        pass
    return 0.0


@router.get("/system/models-health")
async def models_health(
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    endpoints = await resolve_model_endpoints(db)
    results: dict[str, Any] = {}
    async with httpx.AsyncClient(timeout=3.0) as client:
        for name, key in (("asr", "asr_url"), ("tts", "tts_url"), ("jev", "jev_url")):
            url = endpoints[key].rstrip("/") + "/health"
            try:
                r = await client.get(url)
                if r.status_code == 200:
                    payload = r.json()
                    if name == "tts" and isinstance(payload, dict) and user.role != "admin":
                        payload = {k: v for k, v in payload.items() if k != "cached_voices"}
                    results[name] = payload
                else:
                    results[name] = {"status": f"http_{r.status_code}"}
            except Exception as exc:
                results[name] = {"status": "offline", "error": str(exc)[:120]}

        # Local offline Qwen3.5-2B llama-server (:8104)
        llm_root = (endpoints.get("local_llm_url") or "http://127.0.0.1:8104").rstrip("/")
        try:
            r = await client.get(f"{llm_root}/health")
            if r.status_code == 200:
                model_id = "Qwen3.5-2B-UD-Q5_K_XL"
                try:
                    mr = await client.get(f"{llm_root}/v1/models")
                    if mr.status_code == 200:
                        mdata = mr.json().get("data") or []
                        if mdata:
                            model_id = mdata[0].get("id") or model_id
                except Exception:
                    pass
                vram = await _read_pid_vram_mb("llm.pid")
                results["local_llm"] = {
                    "status": "ok",
                    "model": model_id,
                    "engine": "llama.cpp CUDA FA (UD-Q5_K_XL, 8K ctx)",
                    "vram_allocated_mb": vram,
                    "vram_reserved_mb": vram,
                }
            else:
                results["local_llm"] = {"status": f"http_{r.status_code}"}
        except Exception as exc:
            results["local_llm"] = {"status": "offline", "error": str(exc)[:120]}
    return {"services": results}

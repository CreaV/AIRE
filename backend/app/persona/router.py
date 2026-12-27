"""Persona CRUD, starter presets listing, and 3-15s voice-clone audio upload/recording API."""

from __future__ import annotations

import json
import subprocess
import uuid
from pathlib import Path
from typing import Any, Optional

import httpx
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.auth.security import get_current_user
from app.config import settings
from app.db.database import get_db
from app.db.models import Persona, User
from app.persona.service import serialize_persona
from app.settings_service import resolve_model_endpoints

router = APIRouter(prefix="/api/personas", tags=["personas"])


class PersonaPayload(BaseModel):
    name: str = Field(min_length=1, max_length=64)
    avatar: str = "✨"
    color: str = "#6366f1"
    description: str = ""
    is_default: bool = False
    system_prompt: str = ""
    traits: dict[str, Any] = Field(default_factory=dict)
    voice_id: str = "preset_warm_female"
    voice_ref_text: str = ""
    voice_language: str = "auto"
    jev_config: dict[str, Any] = Field(default_factory=dict)
    bound_kb_ids: list[str] = Field(default_factory=list)
    allowed_tools: list[str] = Field(default_factory=lambda: ["*"])
    share_user_profile_memory: bool = True


@router.get("/preset-voices")
async def list_preset_voices(_user: User = Depends(get_current_user)):
    preset_dir = settings.voices_dir / "presets"
    items = []
    if preset_dir.exists():
        for wav in sorted(preset_dir.glob("*.wav")):
            txt = wav.with_suffix(".txt")
            items.append(
                {
                    "voice_id": wav.stem,
                    "ref_text": txt.read_text(encoding="utf-8").strip() if txt.exists() else "",
                }
            )
    return {"voices": items}


@router.get("")
async def list_personas(
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    rows = (
        await db.execute(
            select(Persona).where(Persona.user_id == user.id).order_by(Persona.is_default.desc(), Persona.created_at.asc())
        )
    ).scalars().all()
    return {"personas": [serialize_persona(p) for p in rows]}


@router.post("")
async def create_persona(
    req: PersonaPayload,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    if req.is_default:
        prev = (await db.execute(select(Persona).where(Persona.user_id == user.id))).scalars().all()
        for row in prev:
            row.is_default = False
    p = Persona(
        user_id=user.id,
        name=req.name,
        avatar=req.avatar,
        color=req.color,
        description=req.description,
        is_default=req.is_default,
        system_prompt=req.system_prompt,
        traits_json=json.dumps(req.traits, ensure_ascii=False),
        voice_id=req.voice_id,
        voice_ref_text=req.voice_ref_text,
        voice_language=req.voice_language,
        jev_config_json=json.dumps(req.jev_config, ensure_ascii=False),
        bound_kb_ids_json=json.dumps(req.bound_kb_ids),
        allowed_tools_json=json.dumps(req.allowed_tools),
        share_user_profile_memory=req.share_user_profile_memory,
    )
    db.add(p)
    await db.commit()
    await db.refresh(p)
    return {"persona": serialize_persona(p)}


@router.put("/{persona_id}")
async def update_persona(
    persona_id: str,
    req: PersonaPayload,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    p = (
        await db.execute(select(Persona).where(Persona.id == persona_id, Persona.user_id == user.id))
    ).scalar_one_or_none()
    if not p:
        raise HTTPException(status_code=404, detail="人设不存在")
    if req.is_default:
        prev = (await db.execute(select(Persona).where(Persona.user_id == user.id))).scalars().all()
        for row in prev:
            row.is_default = row.id == persona_id

    p.name = req.name
    p.avatar = req.avatar
    p.color = req.color
    p.description = req.description
    p.is_default = req.is_default
    p.system_prompt = req.system_prompt
    p.traits_json = json.dumps(req.traits, ensure_ascii=False)
    # If switching back to a preset voice, clear custom audio path
    if req.voice_id.startswith("preset_"):
        p.voice_id = req.voice_id
        p.voice_ref_audio_path = ""
    elif req.voice_id:
        p.voice_id = req.voice_id
    p.voice_ref_text = req.voice_ref_text
    p.voice_language = req.voice_language
    p.jev_config_json = json.dumps(req.jev_config, ensure_ascii=False)
    p.bound_kb_ids_json = json.dumps(req.bound_kb_ids)
    p.allowed_tools_json = json.dumps(req.allowed_tools)
    p.share_user_profile_memory = req.share_user_profile_memory
    await db.commit()
    await db.refresh(p)
    return {"persona": serialize_persona(p)}


@router.delete("/{persona_id}")
async def delete_persona(
    persona_id: str,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    p = (
        await db.execute(select(Persona).where(Persona.id == persona_id, Persona.user_id == user.id))
    ).scalar_one_or_none()
    if not p:
        raise HTTPException(status_code=404, detail="人设不存在")
    if p.voice_ref_audio_path:
        try:
            Path(p.voice_ref_audio_path).unlink(missing_ok=True)
        except OSError:
            pass
    await db.delete(p)
    await db.commit()
    return {"ok": True}


@router.post("/{persona_id}/voice-clone")
async def upload_voice_clone_sample(
    persona_id: str,
    file: UploadFile = File(...),
    ref_text: str = Form(default=""),
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    """Upload or browser-record 3-15s reference audio, auto-transcribe if ref_text empty, and pre-cache TTS prompt."""
    p = (
        await db.execute(select(Persona).where(Persona.id == persona_id, Persona.user_id == user.id))
    ).scalar_one_or_none()
    if not p:
        raise HTTPException(status_code=404, detail="人设不存在")

    raw = await file.read()
    if len(raw) < 1000:
        raise HTTPException(status_code=400, detail="音频文件过短，请录制或上传 3-15 秒清晰人声")

    user_voice_dir = settings.voices_dir / "users" / user.id
    user_voice_dir.mkdir(parents=True, exist_ok=True)
    voice_id = f"u_{user.id[:8]}_{persona_id[:8]}_{uuid.uuid4().hex[:6]}"
    wav_path = user_voice_dir / f"{voice_id}.wav"

    # Normalize any input format to clean 24kHz mono PCM16 WAV (trimmed <= 6s for ~120ms TTS TTFA!)
    proc = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            "pipe:0",
            "-t",
            "6",
            "-ac",
            "1",
            "-ar",
            "24000",
            "-c:a",
            "pcm_s16le",
            str(wav_path),
        ],
        input=raw,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0 or not wav_path.exists():
        raise HTTPException(
            status_code=400,
            detail=f"音频转码失败: {proc.stderr.decode(errors='ignore')[:200]}",
        )

    endpoints = await resolve_model_endpoints(db)
    resolved_ref_text = ref_text.strip()

    # Auto-transcribe via local Qwen3-ASR-0.6B if ref_text omitted
    if not resolved_ref_text:
        try:
            async with httpx.AsyncClient(timeout=20.0) as client:
                with open(wav_path, "rb") as f:
                    resp = await client.post(
                        endpoints["asr_url"].rstrip("/") + "/v1/audio/transcriptions",
                        files={"file": (wav_path.name, f.read(), "audio/wav")},
                    )
                if resp.status_code == 200:
                    resolved_ref_text = (resp.json().get("text") or "").strip()
        except Exception:
            pass

    # Pre-warm voice_clone_prompt on Qwen3-TTS-0.6B-Base
    warmed = False
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            r = await client.post(
                endpoints["tts_url"].rstrip("/") + "/v1/voices/prepare",
                json={
                    "voice_id": voice_id,
                    "ref_audio_path": str(wav_path),
                    "ref_text": resolved_ref_text,
                    "x_vector_only_mode": not bool(resolved_ref_text),
                },
            )
            warmed = r.status_code == 200
    except Exception:
        pass

    # Clean up previous custom wav if present
    if p.voice_ref_audio_path and p.voice_ref_audio_path != str(wav_path):
        try:
            Path(p.voice_ref_audio_path).unlink(missing_ok=True)
        except OSError:
            pass

    p.voice_id = voice_id
    p.voice_ref_audio_path = str(wav_path)
    p.voice_ref_text = resolved_ref_text
    await db.commit()
    await db.refresh(p)
    return {
        "persona": serialize_persona(p),
        "auto_transcribed_text": resolved_ref_text,
        "tts_cached": warmed,
    }


@router.get("/{persona_id}/voice-preview")
async def preview_persona_voice(
    persona_id: str,
    text: str = "你好，这是我的专属声音预览，随时都可以直接和我全双工对话。",
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    p = (
        await db.execute(select(Persona).where(Persona.id == persona_id, Persona.user_id == user.id))
    ).scalar_one_or_none()
    if not p:
        raise HTTPException(status_code=404, detail="人设不存在")
    endpoints = await resolve_model_endpoints(db)
    payload: dict[str, Any] = {
        "input": text[:160],
        "voice": p.voice_id or "preset_warm_female",
        "response_format": "wav",
        "language": p.voice_language or "auto",
    }
    if p.voice_ref_audio_path:
        payload["ref_audio_path"] = p.voice_ref_audio_path
        payload["ref_text"] = p.voice_ref_text
    async with httpx.AsyncClient(timeout=45.0) as client:
        r = await client.post(endpoints["tts_url"].rstrip("/") + "/v1/audio/speech", json=payload)
        if r.status_code != 200:
            raise HTTPException(status_code=502, detail=f"TTS 合成失败: {r.text[:200]}")
    from fastapi.responses import Response

    return Response(content=r.content, media_type="audio/wav")


@router.get("/{persona_id}/voice-ref-audio")
async def get_ref_audio(
    persona_id: str,
    user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    p = (
        await db.execute(select(Persona).where(Persona.id == persona_id, Persona.user_id == user.id))
    ).scalar_one_or_none()
    if not p or not p.voice_ref_audio_path or not Path(p.voice_ref_audio_path).exists():
        raise HTTPException(status_code=404, detail="未找到参考音频")
    return FileResponse(p.voice_ref_audio_path, media_type="audio/wav")

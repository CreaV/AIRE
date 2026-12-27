"""AIRE Application configuration loaded from environment and runtime defaults."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Annotated, Any, Optional

from pydantic import AliasChoices, Field, PrivateAttr, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_CORS_ORIGINS = [
    "http://localhost:8000",
    "http://127.0.0.1:8000",
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    app_name: str = "AIRE"
    host: str = "0.0.0.0"
    port: int = 8000

    # Explicit CORS origins (override via CORS_ORIGINS comma-separated or JSON array in .env)
    cors_origins: Annotated[list[str], NoDecode] = Field(default_factory=lambda: list(_DEFAULT_CORS_ORIGINS))

    # Portable storage paths (override via AIRE_DATA_ROOT / DATA_ROOT and AIRE_MODELS_ROOT / MODELS_ROOT)
    data_root: Path = Field(
        default=_REPO_ROOT / "runtime",
        validation_alias=AliasChoices("AIRE_DATA_ROOT", "DATA_ROOT"),
    )
    models_root: Path = Field(
        default=_REPO_ROOT / "models",
        validation_alias=AliasChoices("AIRE_MODELS_ROOT", "MODELS_ROOT"),
    )
    plugins_dir: Path = _REPO_ROOT / "backend" / "plugins"
    frontend_dist_dir: Path = _REPO_ROOT / "frontend" / "dist"

    # Local GPU / CPU microservices
    asr_url: str = "http://127.0.0.1:8101"
    tts_url: str = "http://127.0.0.1:8102"
    jev_url: str = "http://127.0.0.1:8103"  # TurnGate: Smart Turn v3.2 + ERes2Net Speaker + Qwen3.5-2B Semantic
    local_llm_url: str = "http://127.0.0.1:8104"
    local_llm_model: str = "qwen3.5-2b-offline"

    # Default Cloud LLM (GCP Vertex AI Global Endpoint; set project ID & key in Settings UI or .env)
    llm_mode: str = "auto"  # cloud | auto | local
    cloud_llm_base_url: str = (
        "https://aiplatform.googleapis.com/v1/projects/YOUR_GCP_PROJECT_ID/locations/global/publishers/google"
    )
    cloud_llm_api_key: str = ""
    cloud_llm_fast_model: str = "gemini-3-flash-preview"
    cloud_llm_strong_model: str = "gemini-4-hydrogen"

    # Embedding (local_cpu | cloud) - default local_cpu uses 0 GPU VRAM
    embedding_mode: str = "local_cpu"
    local_embedding_model_path: str = ""
    cloud_embedding_base_url: str = ""
    cloud_embedding_api_key: str = ""
    cloud_embedding_model: str = "text-embedding-3-small"

    # Static token for /ws/edge hardware device connections; when empty only loopback is allowed unless explicitly opted-in
    edge_api_token: str = ""
    allow_unauthenticated_lan_edge: bool = False

    # JWT secret (auto-persisted to data_root/.jwt_secret if empty)
    jwt_secret: str = ""
    jwt_expire_hours: int = 24 * 14
    _jwt_secret_root: Optional[Path] = PrivateAttr(default=None)

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _parse_cors_origins(cls, v: Any) -> list[str]:
        if isinstance(v, list):
            return [str(x).strip() for x in v if str(x).strip()]
        if isinstance(v, str):
            raw = v.strip()
            if not raw:
                return list(_DEFAULT_CORS_ORIGINS)
            if raw.startswith("["):
                try:
                    parsed = json.loads(raw)
                    if isinstance(parsed, list):
                        return [str(x).strip() for x in parsed if str(x).strip()]
                except Exception:
                    pass
            return [item.strip() for item in raw.split(",") if item.strip()]
        return list(_DEFAULT_CORS_ORIGINS)

    @model_validator(mode="after")
    def _resolve_derived_paths(self) -> "Settings":
        if not self.local_embedding_model_path:
            self.local_embedding_model_path = str(self.models_root / "bge-small-zh-v1.5")
        return self

    @property
    def db_path(self) -> Path:
        return self.data_root / "db" / "app.db"

    @property
    def lancedb_dir(self) -> Path:
        return self.data_root / "lancedb"

    @property
    def uploads_dir(self) -> Path:
        return self.data_root / "uploads"

    @property
    def voices_dir(self) -> Path:
        return self.data_root / "voices"

    def ensure_dirs(self) -> None:
        for p in (
            self.data_root,
            self.db_path.parent,
            self.lancedb_dir,
            self.uploads_dir,
            self.voices_dir / "presets",
            self.voices_dir / "users",
            self.voices_dir / "speakers",
            self.plugins_dir,
        ):
            p.mkdir(parents=True, exist_ok=True)

    def get_jwt_secret(self) -> str:
        # Return cached secret unless data_root was dynamically changed (e.g. in tests)
        if self.jwt_secret and (self._jwt_secret_root is None or self._jwt_secret_root == self.data_root):
            return self.jwt_secret
        secret_file = self.data_root / ".jwt_secret"
        if secret_file.exists():
            secret = secret_file.read_text(encoding="utf-8").strip()
            if secret:
                self.jwt_secret = secret
                self._jwt_secret_root = self.data_root
                return secret
        secret = os.urandom(32).hex()
        self.data_root.mkdir(parents=True, exist_ok=True)
        secret_file.write_text(secret, encoding="utf-8")
        try:
            os.chmod(secret_file, 0o600)
        except OSError:
            pass
        self.jwt_secret = secret
        self._jwt_secret_root = self.data_root
        return secret


settings = Settings()

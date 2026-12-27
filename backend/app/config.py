"""AIRE Application configuration loaded from environment and runtime defaults."""

from __future__ import annotations

import os
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

_REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "AIRE"
    host: str = "0.0.0.0"
    port: int = 8000

    # Portable storage paths (override via AIRE_DATA_ROOT / AIRE_MODELS_ROOT in .env or start_all.sh)
    data_root: Path = Path(os.getenv("AIRE_DATA_ROOT", str(_REPO_ROOT / "runtime")))
    models_root: Path = Path(os.getenv("AIRE_MODELS_ROOT", str(_REPO_ROOT / "models")))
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
    local_embedding_model_path: str = os.getenv(
        "LOCAL_EMBEDDING_MODEL_PATH",
        str(Path(os.getenv("AIRE_MODELS_ROOT", str(_REPO_ROOT / "models"))) / "bge-small-zh-v1.5"),
    )
    cloud_embedding_base_url: str = ""
    cloud_embedding_api_key: str = ""
    cloud_embedding_model: str = "text-embedding-3-small"

    # Optional token for /ws/edge hardware device connections (empty = allow LAN default admin binding)
    edge_api_token: str = ""

    # JWT secret (auto-persisted to data_root/.jwt_secret if empty)
    jwt_secret: str = ""
    jwt_expire_hours: int = 24 * 14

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
        if self.jwt_secret:
            return self.jwt_secret
        secret_file = self.data_root / ".jwt_secret"
        if secret_file.exists():
            return secret_file.read_text(encoding="utf-8").strip()
        secret = os.urandom(32).hex()
        self.data_root.mkdir(parents=True, exist_ok=True)
        secret_file.write_text(secret, encoding="utf-8")
        try:
            os.chmod(secret_file, 0o600)
        except OSError:
            pass
        return secret


settings = Settings()

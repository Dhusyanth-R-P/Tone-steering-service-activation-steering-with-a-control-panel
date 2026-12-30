"""Configuration settings for the Tone Steering Service."""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env file."""

    app_name: str = "Tone Steering Service"
    app_version: str = "1.0.0"

    # Model configuration
    model_name: str = "Qwen/Qwen2.5-0.5B-Instruct"
    fallback_model_name: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    device: str = "cpu"
    default_steering_layer: int = 8
    max_new_tokens_limit: int = 256
    default_max_new_tokens: int = 128

    # Paths
    database_path: Path = BASE_DIR / "storage" / "tone_steering.db"
    vectors_dir: Path = BASE_DIR / "data" / "vectors"
    presets_dir: Path = BASE_DIR / "data" / "presets"
    frontend_dir: Path = BASE_DIR / "frontend"

    # Server
    host: str = "127.0.0.1"
    port: int = 8000
    log_level: str = "info"

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )


settings = Settings()

# Ensure required data directories exist
settings.database_path.parent.mkdir(parents=True, exist_ok=True)
settings.vectors_dir.mkdir(parents=True, exist_ok=True)
settings.presets_dir.mkdir(parents=True, exist_ok=True)

"""Configuration settings for Chat Proxy."""

from pathlib import Path
from pydantic_settings import BaseSettings

_BASE_DIR = Path(__file__).parent.parent


class Settings(BaseSettings):
    # Anthropic
    anthropic_api_key: str = ""

    # Phoenix observability
    phoenix_host: str = "http://localhost:6006"

    # LM Studio (for local models)
    lmstudio_base_url: str = "http://localhost:1234/v1"

    # Evaluations
    eval_model: str = "claude-sonnet-4-20250514"

    class Config:
        env_file = str(_BASE_DIR / ".env")
        extra = "ignore"


settings = Settings()

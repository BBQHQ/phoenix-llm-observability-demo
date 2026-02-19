"""Configuration settings for Weather Agent."""

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings from environment variables."""

    # API Keys
    anthropic_api_key: str = ""
    openweathermap_api_key: str = ""

    # Phoenix observability
    phoenix_host: str = "http://localhost:6006"

    # Models
    member_model: str = "claude-sonnet-4-20250514"
    eval_model: str = "claude-sonnet-4-20250514"

    class Config:
        env_file = ".env"
        extra = "ignore"


settings = Settings()

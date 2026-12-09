"""Application configuration loaded from environment variables."""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings.

    Values are read from environment variables prefixed with ``LLM_EVAL_``
    (e.g. ``LLM_EVAL_DATABASE_URL``) and from an optional ``.env`` file.

    When ``api_key`` (``LLM_EVAL_API_KEY``) is set, mutating endpoints
    require it in the ``X-API-Key`` request header. When unset, the
    service runs without authentication, which is intended for local
    development only.
    """

    model_config = SettingsConfigDict(
        env_prefix="LLM_EVAL_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "LLM Evaluation Platform"
    database_url: str = "postgresql+asyncpg://postgres:postgres@localhost:5432/llm_eval"
    api_key: str | None = None
    debug: bool = False


@lru_cache
def get_settings() -> Settings:
    """Return the cached application settings instance."""
    return Settings()

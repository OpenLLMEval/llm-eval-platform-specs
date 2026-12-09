"""Application configuration loaded from environment variables."""

from functools import lru_cache

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings.

    Values are read from environment variables prefixed with ``LLM_EVAL_``
    (e.g. ``LLM_EVAL_DATABASE_URL``) and from an optional ``.env`` file.

    Authentication fails closed: constructing settings without an API
    key is rejected unless unauthenticated access is explicitly opted
    into via ``LLM_EVAL_ALLOW_UNAUTHENTICATED=true`` (intended for local
    development only). Blank or whitespace-only keys are always
    rejected. When ``api_key`` (``LLM_EVAL_API_KEY``) is set, mutating
    endpoints require it in the ``X-API-Key`` request header.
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
    allow_unauthenticated: bool = False
    debug: bool = False

    @model_validator(mode="after")
    def _check_auth_configuration(self) -> "Settings":
        """Fail closed on missing or blank API-key configuration."""
        if self.api_key is not None and not self.api_key.strip():
            raise ValueError(
                "LLM_EVAL_API_KEY must be a non-empty, non-blank key when set"
            )
        if self.api_key is None and not self.allow_unauthenticated:
            raise ValueError(
                "LLM_EVAL_API_KEY is not configured: refusing to run without "
                "authentication. Set LLM_EVAL_API_KEY, or set "
                "LLM_EVAL_ALLOW_UNAUTHENTICATED=true to explicitly allow "
                "unauthenticated access (local development only)."
            )
        return self


@lru_cache
def get_settings() -> Settings:
    """Return the cached application settings instance."""
    return Settings()

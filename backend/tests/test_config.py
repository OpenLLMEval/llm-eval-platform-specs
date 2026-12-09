"""Tests for application settings."""

import pytest
from pydantic import ValidationError

from llm_eval.config import Settings


def test_default_settings() -> None:
    settings = Settings()
    assert settings.app_name == "LLM Evaluation Platform"
    assert settings.database_url.startswith("postgresql+asyncpg://")
    assert settings.debug is False


def test_settings_read_environment_variables(monkeypatch) -> None:
    monkeypatch.setenv("LLM_EVAL_DATABASE_URL", "sqlite+aiosqlite:///:memory:")
    monkeypatch.setenv("LLM_EVAL_DEBUG", "true")
    settings = Settings()
    assert settings.database_url == "sqlite+aiosqlite:///:memory:"
    assert settings.debug is True


def test_settings_fail_closed_without_api_key() -> None:
    """No API key and no explicit opt-out is invalid configuration."""
    with pytest.raises(ValidationError, match="LLM_EVAL_API_KEY"):
        Settings(api_key=None, allow_unauthenticated=False)


def test_settings_allow_unauthenticated_opt_out() -> None:
    """The explicit opt-out permits running without an API key."""
    settings = Settings(api_key=None, allow_unauthenticated=True)
    assert settings.api_key is None
    assert settings.allow_unauthenticated is True


def test_settings_reject_blank_api_key() -> None:
    """A blank key is invalid configuration even with the opt-out."""
    with pytest.raises(ValidationError, match="non-empty"):
        Settings(api_key="   ", allow_unauthenticated=True)


def test_settings_reject_empty_api_key() -> None:
    """An empty-string key is invalid configuration, not a valid key."""
    with pytest.raises(ValidationError, match="non-empty"):
        Settings(api_key="", allow_unauthenticated=True)

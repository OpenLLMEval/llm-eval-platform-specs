"""Tests for application settings."""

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

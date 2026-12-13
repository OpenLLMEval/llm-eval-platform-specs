"""Tests that Alembic migrations apply cleanly to a fresh database."""

import sqlite3
from pathlib import Path

import sqlalchemy as sa
from alembic import command
from alembic.config import Config

BACKEND_DIR = Path(__file__).resolve().parents[1]


def test_migrations_apply_cleanly(tmp_path, monkeypatch) -> None:
    db_file = tmp_path / "fresh.db"
    monkeypatch.setenv(
        "LLM_EVAL_DATABASE_URL", f"sqlite+aiosqlite:///{db_file}"
    )

    alembic_config = Config(str(BACKEND_DIR / "alembic.ini"))
    command.upgrade(alembic_config, "head")

    # The migrated schema must contain the expected tables and columns.
    engine = sa.create_engine(f"sqlite:///{db_file}")
    try:
        inspector = sa.inspect(engine)
        assert "datasets" in inspector.get_table_names()
        assert "dataset_entries" in inspector.get_table_names()
        assert "execution_runs" in inspector.get_table_names()
        assert "execution_results" in inspector.get_table_names()

        dataset_columns = {
            column["name"]
            for column in inspector.get_columns("datasets")
        }
        assert dataset_columns == {
            "id",
            "name",
            "description",
            "created_at",
            "updated_at",
        }

        entry_columns = {
            column["name"]
            for column in inspector.get_columns("dataset_entries")
        }
        assert entry_columns == {
            "id",
            "dataset_id",
            "position",
            "user_query",
            "retrieved_context",
            "expected_answer",
            "evaluation_criteria",
            "created_at",
            "updated_at",
        }

        run_columns = {
            column["name"]
            for column in inspector.get_columns("execution_runs")
        }
        assert run_columns == {
            "id",
            "dataset_id",
            "dataset_name",
            "adapter_name",
            "adapter_config",
            "created_at",
            "updated_at",
        }

        result_columns = {
            column["name"]
            for column in inspector.get_columns("execution_results")
        }
        assert result_columns == {
            "id",
            "run_id",
            "position",
            "entry_id",
            "prompt",
            "response",
            "error",
            "latency_ms",
            "prompt_tokens",
            "completion_tokens",
            "adapter_metadata",
            "created_at",
            "updated_at",
        }
    finally:
        engine.dispose()


def test_migrated_schema_matches_models(tmp_path, monkeypatch) -> None:
    from llm_eval.models import Base

    db_file = tmp_path / "metadata.db"
    monkeypatch.setenv(
        "LLM_EVAL_DATABASE_URL", f"sqlite+aiosqlite:///{db_file}"
    )

    alembic_config = Config(str(BACKEND_DIR / "alembic.ini"))
    command.upgrade(alembic_config, "head")

    metadata = sa.MetaData()
    engine = sa.create_engine(f"sqlite:///{db_file}")
    try:
        metadata.reflect(engine)
        # alembic_version tracks the migration state itself.
        assert set(metadata.tables) - {"alembic_version"} == set(
            Base.metadata.tables
        )
    finally:
        engine.dispose()

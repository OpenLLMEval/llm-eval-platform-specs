"""Tests for the /health endpoint."""

from collections.abc import AsyncIterator

from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.pool import StaticPool

from llm_eval import db
from llm_eval.config import Settings
from llm_eval.main import create_app


def app_with_session_override(session_dependency) -> FastAPI:
    app = create_app()
    app.dependency_overrides[db.get_session] = session_dependency
    return app


def test_health_reports_connected_database() -> None:
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )
    factory = async_sessionmaker(engine, expire_on_commit=False)

    async def override() -> AsyncIterator[AsyncSession]:
        async with factory() as session:
            yield session

    app = app_with_session_override(override)
    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "database": "connected"}


def test_health_reports_unreachable_database() -> None:
    # A path that cannot be connected to simulates database downtime.
    engine = create_async_engine("sqlite+aiosqlite:///./nonexistent-dir/db.sqlite")
    factory = async_sessionmaker(engine, expire_on_commit=False)

    async def override() -> AsyncIterator[AsyncSession]:
        async with factory() as session:
            yield session

    app = app_with_session_override(override)
    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "degraded"
    assert body["database"] == "unreachable"


def test_create_app_binds_custom_settings_database(tmp_path) -> None:
    # An app built with custom settings must use the custom database
    # (here: a reachable SQLite file), not the globally configured one.
    custom = Settings(
        app_name="Custom instance",
        database_url=f"sqlite+aiosqlite:///{tmp_path}/custom.db",
    )
    app = create_app(custom)

    assert app.state.settings is custom
    assert app.title == "Custom instance"

    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "database": "connected"}


def test_create_app_reports_unreachable_custom_database(tmp_path) -> None:
    custom = Settings(
        database_url=f"sqlite+aiosqlite:///{tmp_path}/missing-dir/db.sqlite"
    )
    app = create_app(custom)

    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "degraded"
    assert body["database"] == "unreachable"

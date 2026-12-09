"""Shared pytest fixtures for the backend test suite.

The unit tests run against an in-memory SQLite database via aiosqlite,
so no PostgreSQL instance is required. Production deployments use
PostgreSQL through ``LLM_EVAL_DATABASE_URL``.
"""

import os

# The API-key configuration fails closed, so the suite runs under the
# explicit local-development opt-out. Ambient LLM_EVAL_API_KEY values
# are cleared to keep the default-settings fixtures hermetic.
os.environ.pop("LLM_EVAL_API_KEY", None)
os.environ.setdefault("LLM_EVAL_ALLOW_UNAUTHENTICATED", "true")

from collections.abc import AsyncIterator

import pytest
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import StaticPool

from llm_eval.models import Base


@pytest.fixture
async def engine() -> AsyncIterator[AsyncEngine]:
    """A fresh async engine with the schema created via metadata."""
    engine = create_async_engine(
        "sqlite+aiosqlite:///:memory:",
        poolclass=StaticPool,
        connect_args={"check_same_thread": False},
    )
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    yield engine
    await engine.dispose()


@pytest.fixture
async def session(engine: AsyncEngine) -> AsyncIterator[AsyncSession]:
    """A database session bound to the test engine."""
    factory = async_sessionmaker(engine, expire_on_commit=False)
    async with factory() as session:
        yield session

"""FastAPI application entrypoint."""

from collections.abc import AsyncIterator

from fastapi import Depends, FastAPI
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from .config import Settings, get_settings
from .db import get_session


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the FastAPI application.

    Database access is bound to the resolved settings: when custom
    settings are passed, a dedicated engine is built from
    ``settings.database_url`` and backs the app's session dependency,
    so ``create_app(custom_settings)`` fully controls the app's
    behavior. Without custom settings, the app uses the globally
    cached engine from :mod:`llm_eval.db`.
    """
    if settings is None:
        settings = get_settings()
        session_dependency = get_session
    else:
        engine = create_async_engine(settings.database_url, pool_pre_ping=True)
        session_factory = async_sessionmaker(engine, expire_on_commit=False)

        async def session_dependency() -> AsyncIterator[AsyncSession]:
            """Yield a session from the custom-settings engine."""
            async with session_factory() as session:
                yield session

    app = FastAPI(title=settings.app_name, debug=settings.debug)
    app.state.settings = settings

    @app.get("/health", tags=["health"], response_model=None)
    async def health(
        session: AsyncSession = Depends(session_dependency),
    ) -> dict[str, str] | JSONResponse:
        """Report service health, including database connectivity."""
        try:
            await session.execute(text("SELECT 1"))
        except Exception:
            return JSONResponse(
                status_code=503,
                content={"status": "degraded", "database": "unreachable"},
            )
        return {"status": "ok", "database": "connected"}

    return app


app = create_app()

"""FastAPI application entrypoint."""

from collections.abc import AsyncIterator

from fastapi import Depends, FastAPI
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from .config import Settings, get_settings
from .db import get_session


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the FastAPI application."""
    settings = settings or get_settings()
    app = FastAPI(title=settings.app_name, debug=settings.debug)
    app.state.settings = settings

    @app.get("/health", tags=["health"], response_model=None)
    async def health(
        session: AsyncSession = Depends(get_session),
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

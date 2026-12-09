"""FastAPI application entrypoint."""

import secrets
from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    Header,
    HTTPException,
    Request,
    UploadFile,
)
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from .config import Settings, get_settings
from .db import get_session
from .ingestion import DatasetFileError, DatasetValidationError, load_entries
from .repositories import DatasetRepository
from .schemas import (
    DatasetCreate,
    DatasetDetail,
    DatasetEntryRead,
)

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
"""Maximum accepted dataset upload size (10 MiB)."""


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

    @app.post(
        "/datasets/upload",
        tags=["datasets"],
        status_code=201,
        response_model=DatasetDetail,
        dependencies=[Depends(_require_api_key)],
    )
    async def upload_dataset(
        file: UploadFile = File(
            ..., description="Golden dataset file (.json or .csv)"
        ),
        name: str | None = Form(
            None, description="Dataset name; defaults to the file's stem"
        ),
        description: str | None = Form(None),
        session: AsyncSession = Depends(session_dependency),
    ) -> DatasetDetail:
        """Upload a golden dataset file, validating every entry.

        The file is parsed (JSON array of entries or CSV with a
        header row) and every entry is validated against the entry
        schema. Invalid files are rejected with 400; invalid entries
        are rejected with 422, reporting every invalid entry (field
        and entry position) in a single response. Valid uploads
        persist all entries. Files larger than ``MAX_UPLOAD_BYTES``
        are rejected with 413. Requires the configured API key in the
        ``X-API-Key`` header (unless unauthenticated access was
        explicitly opted into at startup).
        """
        # Read at most one byte past the cap so oversized uploads are
        # detected whether or not their size is known up front.
        content = await file.read(MAX_UPLOAD_BYTES + 1)
        if len(content) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"uploaded file exceeds the {MAX_UPLOAD_BYTES}-byte limit",
            )
        try:
            entries = load_entries(file.filename, content)
        except DatasetFileError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except DatasetValidationError as exc:
            raise HTTPException(
                status_code=422,
                detail={
                    "message": "dataset entries failed validation",
                    "errors": exc.errors,
                },
            ) from exc

        dataset_name = (name or "").strip() or _name_from_filename(file.filename)
        if not dataset_name:
            raise HTTPException(
                status_code=400,
                detail="dataset name is required (pass 'name' or use a named file)",
            )
        if len(dataset_name) > 255:
            raise HTTPException(
                status_code=400,
                detail="dataset name must be at most 255 characters",
            )

        datasets = DatasetRepository(session)
        if await datasets.get_by_name(dataset_name) is not None:
            raise HTTPException(
                status_code=409,
                detail=f"a dataset named {dataset_name!r} already exists",
            )

        try:
            # The dataset and its entries are persisted atomically; a
            # concurrent duplicate insert surfaces as an IntegrityError
            # from the unique constraint on datasets.name.
            dataset, created = await datasets.create_with_entries(
                DatasetCreate(name=dataset_name, description=description),
                entries,
            )
        except IntegrityError as exc:
            await session.rollback()
            raise HTTPException(
                status_code=409,
                detail=f"a dataset named {dataset_name!r} already exists",
            ) from exc

        return DatasetDetail(
            id=dataset.id,
            name=dataset.name,
            description=dataset.description,
            created_at=dataset.created_at,
            updated_at=dataset.updated_at,
            entries=[DatasetEntryRead.model_validate(entry) for entry in created],
        )

    return app


def _name_from_filename(filename: str | None) -> str:
    """Derive a dataset name from an uploaded filename's stem."""
    if not filename:
        return ""
    basename = filename.replace("\\", "/").rsplit("/", 1)[-1]
    return basename.rsplit(".", 1)[0].strip() if "." in basename else basename.strip()


async def _require_api_key(
    request: Request,
    x_api_key: Annotated[str | None, Header()] = None,
) -> None:
    """Authenticate mutating requests against the configured API key.

    The required key is read from the app's settings
    (``LLM_EVAL_API_KEY``). Settings validation at startup fails
    closed, so ``required`` is either a non-blank key or ``None`` with
    an explicit ``LLM_EVAL_ALLOW_UNAUTHENTICATED`` opt-out in effect.
    The comparison uses ``secrets.compare_digest`` over UTF-8 bytes to
    avoid timing leaks and to stay well-defined for non-ASCII header
    values (which ASGI decodes as latin-1 text).
    """
    required = request.app.state.settings.api_key
    if required is None:
        # Explicit LLM_EVAL_ALLOW_UNAUTHENTICATED opt-out at startup.
        return
    if x_api_key is None or not secrets.compare_digest(
        x_api_key.encode("utf-8"), required.encode("utf-8")
    ):
        raise HTTPException(
            status_code=401, detail="missing or invalid API key"
        )


app = create_app()

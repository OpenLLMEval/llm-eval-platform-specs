"""FastAPI application entrypoint."""

import secrets
import uuid
from collections.abc import AsyncIterator, Sequence
from typing import Annotated

from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    Header,
    HTTPException,
    Query,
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

from .adapters import (
    UnknownAdapterError,
    available_adapters,
    get_adapter,
)
from .config import Settings, get_settings
from .db import get_session
from .ingestion import (
    DatasetFileError,
    DatasetValidationError,
    load_entries,
    validate_entry,
)
from .models import Dataset, DatasetEntry, ExecutionResult, ExecutionRun
from .orchestrator import ExecutionOrchestrator
from .repositories import (
    DatasetEntryRepository,
    DatasetRepository,
    ExecutionRunRepository,
)
from .schemas import (
    MAX_DESCRIPTION_LENGTH,
    DatasetCreate,
    DatasetDetail,
    DatasetEntryRead,
    DatasetEntryUpdate,
    DatasetUpdate,
    ExecutionRunDetail,
    ExecutionRunRequest,
    ExecutionResultRead,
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
        if (
            description is not None
            and len(description) > MAX_DESCRIPTION_LENGTH
        ):
            raise HTTPException(
                status_code=400,
                detail=(
                    "dataset description must be at most "
                    f"{MAX_DESCRIPTION_LENGTH} characters"
                ),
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

        return _dataset_detail(dataset, created)

    @app.get("/datasets", tags=["datasets"], response_model=list[DatasetDetail])
    async def list_datasets(
        limit: Annotated[int, Query(ge=1, le=1000)] = 100,
        offset: Annotated[int, Query(ge=0)] = 0,
        session: AsyncSession = Depends(session_dependency),
    ) -> list[DatasetDetail]:
        """List datasets ordered by creation time, with their entries.

        Results are paginated with ``limit`` and ``offset`` query
        parameters.
        """
        datasets = await DatasetRepository(session).list(
            limit=limit, offset=offset
        )
        return [DatasetDetail.model_validate(dataset) for dataset in datasets]

    @app.get(
        "/datasets/{dataset_id}",
        tags=["datasets"],
        response_model=DatasetDetail,
    )
    async def get_dataset(
        dataset_id: uuid.UUID,
        session: AsyncSession = Depends(session_dependency),
    ) -> DatasetDetail:
        """Return one dataset together with its entries."""
        dataset = await DatasetRepository(session).get(dataset_id)
        if dataset is None:
            raise HTTPException(status_code=404, detail="dataset not found")
        return DatasetDetail.model_validate(dataset)

    @app.patch(
        "/datasets/{dataset_id}",
        tags=["datasets"],
        response_model=DatasetDetail,
        dependencies=[Depends(_require_api_key)],
    )
    async def update_dataset(
        dataset_id: uuid.UUID,
        payload: DatasetUpdate,
        session: AsyncSession = Depends(session_dependency),
    ) -> DatasetDetail:
        """Partially update a dataset.

        Only fields present in the payload are changed: ``name`` follows
        the same rules as ingestion (stripped, non-empty, at most 255
        characters, unique) and may be omitted or sent as null to keep
        the current name; invalid names return 400 with the same error
        shape as the upload endpoint. ``description`` may be set to
        null to clear it and is capped at 4096 characters. Renaming to
        an existing name returns 409; unknown dataset ids return 404.
        """
        datasets = DatasetRepository(session)

        changes = payload.model_dump(exclude_unset=True)
        new_name: str | None = None
        if changes.get("name") is not None:
            new_name = changes["name"].strip()
            if not new_name:
                raise HTTPException(
                    status_code=400,
                    detail="dataset name must be a non-empty string",
                )
            if len(new_name) > 255:
                raise HTTPException(
                    status_code=400,
                    detail="dataset name must be at most 255 characters",
                )
            changes["name"] = new_name
        else:
            # An explicit null leaves the name unchanged.
            changes.pop("name", None)

        # Collisions and missing datasets are both resolved through a
        # single path: a duplicate rename surfaces as an IntegrityError
        # from the unique constraint on datasets.name, and update()
        # returns None for unknown ids.
        try:
            updated = await datasets.update(
                dataset_id, DatasetUpdate(**changes)
            )
        except IntegrityError as exc:
            await session.rollback()
            raise HTTPException(
                status_code=409,
                detail=f"a dataset named {new_name!r} already exists",
            ) from exc
        if updated is None:
            raise HTTPException(status_code=404, detail="dataset not found")

        entry_records = await DatasetEntryRepository(
            session
        ).list_for_dataset(dataset_id)
        return _dataset_detail(updated, entry_records)

    @app.delete(
        "/datasets/{dataset_id}",
        tags=["datasets"],
        status_code=204,
        response_model=None,
        dependencies=[Depends(_require_api_key)],
    )
    async def delete_dataset(
        dataset_id: uuid.UUID,
        session: AsyncSession = Depends(session_dependency),
    ) -> None:
        """Delete a dataset and all of its entries.

        Returns 204 on success; unknown dataset ids return 404, and a
        deleted dataset returns 404 on subsequent access.
        """
        if not await DatasetRepository(session).delete(dataset_id):
            raise HTTPException(status_code=404, detail="dataset not found")

    @app.get(
        "/datasets/{dataset_id}/entries",
        tags=["entries"],
        response_model=list[DatasetEntryRead],
    )
    async def list_dataset_entries(
        dataset_id: uuid.UUID,
        limit: Annotated[int, Query(ge=1, le=1000)] = 100,
        offset: Annotated[int, Query(ge=0)] = 0,
        session: AsyncSession = Depends(session_dependency),
    ) -> list[DatasetEntryRead]:
        """List the entries of a dataset in insertion order.

        Results are paginated with ``limit`` and ``offset`` query
        parameters. Unknown dataset ids return 404.
        """
        if await DatasetRepository(session).get(dataset_id) is None:
            raise HTTPException(status_code=404, detail="dataset not found")
        entries = await DatasetEntryRepository(session).list_for_dataset(
            dataset_id, limit=limit, offset=offset
        )
        return [DatasetEntryRead.model_validate(entry) for entry in entries]

    @app.get(
        "/datasets/{dataset_id}/entries/{entry_id}",
        tags=["entries"],
        response_model=DatasetEntryRead,
    )
    async def get_dataset_entry(
        dataset_id: uuid.UUID,
        entry_id: uuid.UUID,
        session: AsyncSession = Depends(session_dependency),
    ) -> DatasetEntryRead:
        """Return one entry of a dataset.

        Returns 404 when the dataset or the entry is unknown, or when
        the entry belongs to a different dataset.
        """
        if await DatasetRepository(session).get(dataset_id) is None:
            raise HTTPException(status_code=404, detail="dataset not found")
        entry = await DatasetEntryRepository(session).get_for_dataset(
            dataset_id, entry_id
        )
        if entry is None:
            raise HTTPException(
                status_code=404, detail="dataset entry not found"
            )
        return DatasetEntryRead.model_validate(entry)

    @app.put(
        "/datasets/{dataset_id}/entries/{entry_id}",
        tags=["entries"],
        response_model=DatasetEntryRead,
        dependencies=[Depends(_require_api_key)],
    )
    async def update_dataset_entry(
        dataset_id: uuid.UUID,
        entry_id: uuid.UUID,
        payload: DatasetEntryUpdate,
        session: AsyncSession = Depends(session_dependency),
    ) -> DatasetEntryRead:
        """Replace a dataset entry's content.

        The full entry payload is required and validated with the same
        rules as ingestion (``user_query`` required; ``retrieved_context``
        a JSON array; ``expected_answer`` an optional string;
        ``evaluation_criteria`` a JSON object). Invalid payloads return
        422 with the same error shape as the upload endpoint, each
        error naming the entry's position and the offending field. The
        entry's position within the dataset is preserved. Returns 404
        when the dataset or the entry is unknown.
        """
        if await DatasetRepository(session).get(dataset_id) is None:
            raise HTTPException(status_code=404, detail="dataset not found")
        entries = DatasetEntryRepository(session)
        current = await entries.get_for_dataset(dataset_id, entry_id)
        if current is None:
            raise HTTPException(
                status_code=404, detail="dataset entry not found"
            )

        validation_errors, entry = validate_entry(
            payload.model_dump(exclude_unset=True), current.position
        )
        if validation_errors:
            raise HTTPException(
                status_code=422,
                detail={
                    "message": "dataset entry failed validation",
                    "errors": validation_errors,
                },
            )

        updated = await entries.update(entry_id, entry)
        if updated is None:
            raise HTTPException(
                status_code=404, detail="dataset entry not found"
            )
        return DatasetEntryRead.model_validate(updated)

    @app.delete(
        "/datasets/{dataset_id}/entries/{entry_id}",
        tags=["entries"],
        status_code=204,
        response_model=None,
        dependencies=[Depends(_require_api_key)],
    )
    async def delete_dataset_entry(
        dataset_id: uuid.UUID,
        entry_id: uuid.UUID,
        session: AsyncSession = Depends(session_dependency),
    ) -> None:
        """Delete one entry from a dataset.

        Returns 204 on success; unknown dataset or entry ids return
        404, and a deleted entry returns 404 on subsequent access. The
        positions of the remaining entries are left unchanged, so
        dataset ordering stays stable.
        """
        if await DatasetRepository(session).get(dataset_id) is None:
            raise HTTPException(status_code=404, detail="dataset not found")
        if not await DatasetEntryRepository(session).delete_for_dataset(
            dataset_id, entry_id
        ):
            raise HTTPException(
                status_code=404, detail="dataset entry not found"
            )

    @app.post(
        "/execution-runs",
        tags=["execution"],
        status_code=201,
        response_model=ExecutionRunDetail,
        dependencies=[Depends(_require_api_key)],
    )
    async def create_execution_run(
        payload: ExecutionRunRequest,
        session: AsyncSession = Depends(session_dependency),
    ) -> ExecutionRunDetail:
        """Execute a stored golden dataset with a configured adapter.

        The named adapter (see ``GET /execution-runs/adapters`` for the
        registry) runs over every entry of the dataset, and a complete
        execution run is recorded: the dataset, the adapter and its
        configuration, the run timestamp, and one capture per entry
        (prompt sent, response received, latency, and token usage when
        the adapter reports it). A failing invocation is recorded as a
        capture with a generic error marker instead of a response;
        invalid adapter configuration and unknown adapters return 400,
        and unknown datasets return 404. Requires
        the configured API key in the ``X-API-Key`` header (unless
        unauthenticated access was explicitly opted into at startup).
        """
        try:
            adapter = get_adapter(payload.adapter)
        except UnknownAdapterError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        try:
            adapter.validate_config(payload.adapter_config)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        run = await ExecutionOrchestrator(session).run(
            payload.dataset_id, adapter, payload.adapter_config
        )
        if run is None:
            raise HTTPException(status_code=404, detail="dataset not found")
        return _execution_run_detail(*run)

    @app.get(
        "/execution-runs/adapters",
        tags=["execution"],
        response_model=list[str],
    )
    async def list_adapters() -> list[str]:
        """List the names of the registered execution adapters."""
        return available_adapters()

    @app.get(
        "/execution-runs",
        tags=["execution"],
        response_model=list[ExecutionRunDetail],
        dependencies=[Depends(_require_api_key)],
    )
    async def list_execution_runs(
        limit: Annotated[int, Query(ge=1, le=1000)] = 100,
        offset: Annotated[int, Query(ge=0)] = 0,
        session: AsyncSession = Depends(session_dependency),
    ) -> list[ExecutionRunDetail]:
        """List recorded execution runs, with their captured results.

        Runs are ordered by creation time and paginated with
        ``limit`` and ``offset`` query parameters. Captured prompts,
        responses, and configuration are sensitive evaluation data, so
        reading runs requires the configured API key in the
        ``X-API-Key`` header (unless unauthenticated access was
        explicitly opted into at startup).
        """
        runs = await ExecutionRunRepository(session).list(
            limit=limit, offset=offset
        )
        return [
            _execution_run_detail(run, list(run.results)) for run in runs
        ]

    @app.get(
        "/execution-runs/{run_id}",
        tags=["execution"],
        response_model=ExecutionRunDetail,
        dependencies=[Depends(_require_api_key)],
    )
    async def get_execution_run(
        run_id: uuid.UUID,
        session: AsyncSession = Depends(session_dependency),
    ) -> ExecutionRunDetail:
        """Return one recorded execution run with its captured results.

        Captured prompts, responses, and configuration are sensitive
        evaluation data, so reading a run requires the configured API
        key in the ``X-API-Key`` header (unless unauthenticated access
        was explicitly opted into at startup)."""
        run = await ExecutionRunRepository(session).get(run_id)
        if run is None:
            raise HTTPException(
                status_code=404, detail="execution run not found"
            )
        return _execution_run_detail(run, list(run.results))

    return app


def _dataset_detail(
    dataset: Dataset, entries: Sequence[DatasetEntry]
) -> DatasetDetail:
    """Build the detailed dataset representation from explicit records."""
    return DatasetDetail(
        id=dataset.id,
        name=dataset.name,
        description=dataset.description,
        created_at=dataset.created_at,
        updated_at=dataset.updated_at,
        entries=[DatasetEntryRead.model_validate(entry) for entry in entries],
    )


def _execution_run_detail(
    run: ExecutionRun, results: Sequence[ExecutionResult]
) -> ExecutionRunDetail:
    """Build the detailed execution-run representation from records."""
    return ExecutionRunDetail(
        id=run.id,
        dataset_id=run.dataset_id,
        dataset_name=run.dataset_name,
        adapter_name=run.adapter_name,
        adapter_config=run.adapter_config,
        created_at=run.created_at,
        updated_at=run.updated_at,
        results=[ExecutionResultRead.model_validate(result) for result in results],
    )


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

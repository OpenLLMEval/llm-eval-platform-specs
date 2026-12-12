"""The evaluation orchestrator: execute a dataset, capture the run.

The orchestrator runs a configured execution adapter
(:mod:`llm_eval.adapters`) over every entry of a stored golden
dataset and records a complete execution run: which dataset was
executed, which adapter (and configuration) ran, the run timestamp,
and one capture per dataset entry — the prompt sent, the response
received, and execution metadata (latency, plus token usage when the
adapter reports it).

Adapters are only used through the :class:`~llm_eval.adapters.\
ExecutionAdapter` interface, so adding a new adapter requires no
changes here.
"""

import time
import uuid
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from .adapters import AdapterRequest, ExecutionAdapter
from .models import ExecutionResult, ExecutionRun
from .repositories import DatasetRepository, ExecutionRunRepository
from .schemas import ExecutionResultCreate, ExecutionRunCreate


class ExecutionOrchestrator:
    """Run an adapter over a stored golden dataset and record the run."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def run(
        self,
        dataset_id: uuid.UUID,
        adapter: ExecutionAdapter,
        adapter_config: dict[str, Any] | None = None,
    ) -> tuple[ExecutionRun, list[ExecutionResult]] | None:
        """Execute every entry of the dataset with the adapter.

        Returns the recorded run and its captured results, or None
        when the dataset does not exist. Every entry is executed even
        if one fails: a failed invocation is recorded as a result with
        the error message and no response, so the run stays complete.
        The run and all of its captures are persisted atomically.
        """
        dataset = await DatasetRepository(self._session).get(dataset_id)
        if dataset is None:
            return None

        captured: list[ExecutionResultCreate] = []
        for entry in dataset.entries:  # ordered by position
            request = AdapterRequest(
                user_query=entry.user_query,
                retrieved_context=entry.retrieved_context,
            )
            response = None
            error = None
            started = time.perf_counter()
            try:
                response = await adapter.execute(request, adapter_config)
            except Exception as exc:  # noqa: BLE001 - recorded as a result
                error = str(exc)
            latency_ms = round((time.perf_counter() - started) * 1000, 3)

            captured.append(
                ExecutionResultCreate(
                    position=entry.position,
                    entry_id=entry.id,
                    prompt=response.prompt if response else request.user_query,
                    response=response.response if response else None,
                    error=error,
                    latency_ms=latency_ms,
                    prompt_tokens=(
                        response.usage.prompt_tokens
                        if response and response.usage
                        else None
                    ),
                    completion_tokens=(
                        response.usage.completion_tokens
                        if response and response.usage
                        else None
                    ),
                    adapter_metadata=response.metadata if response else None,
                )
            )

        run, results = await ExecutionRunRepository(
            self._session
        ).create_with_results(
            ExecutionRunCreate(
                dataset_id=dataset.id,
                dataset_name=dataset.name,
                adapter_name=adapter.name,
                adapter_config=adapter_config,
            ),
            captured,
        )
        return run, results

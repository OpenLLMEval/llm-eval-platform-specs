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

import logging
import time
import uuid
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from .adapters import (
    AdapterRequest,
    ExecutionAdapter,
    recordable_config,
)
from .models import ExecutionResult, ExecutionRun
from .repositories import DatasetRepository, ExecutionRunRepository
from .schemas import ExecutionResultCreate, ExecutionRunCreate

logger = logging.getLogger(__name__)

ADAPTER_FAILURE_MARKER = "adapter invocation failed"
"""Generic error recorded on a capture whose invocation failed.

The detailed failure message (which for a live adapter can contain
internal endpoint URLs, headers, or credential fragments) is written
to the service log instead of the stored capture, so recorded runs
never retain raw exception messages. Row presence of ``error`` —
not its content — marks a failed invocation.
"""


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
        a generic error marker, no prompt, and no response, so the run
        stays complete without retaining raw failure messages (the
        detailed message goes to the service log). The adapter
        configuration is recorded with non-recordable values redacted
        (see :func:`llm_eval.adapters.recordable_config`).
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
                logger.warning(
                    "adapter %r failed for entry %s of dataset %s: %s",
                    adapter.name,
                    entry.id,
                    dataset.id,
                    exc,
                )
                error = ADAPTER_FAILURE_MARKER
            latency_ms = round((time.perf_counter() - started) * 1000, 3)

            captured.append(
                ExecutionResultCreate(
                    position=entry.position,
                    entry_id=entry.id,
                    prompt=response.prompt if response else None,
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
                adapter_config=recordable_config(adapter, adapter_config),
            ),
            captured,
        )
        return run, results

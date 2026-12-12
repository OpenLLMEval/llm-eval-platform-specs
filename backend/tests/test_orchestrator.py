"""Tests for the execution orchestrator running against stored datasets."""

import uuid
from typing import Any

from llm_eval.adapters import (
    AdapterRequest,
    AdapterResponse,
    ExecutionAdapter,
    REDACTED_CONFIG_VALUE,
    get_adapter,
)
from llm_eval.orchestrator import ADAPTER_FAILURE_MARKER, ExecutionOrchestrator
from llm_eval.repositories import DatasetRepository, ExecutionRunRepository
from llm_eval.schemas import DatasetCreate, DatasetEntryCreate

SEED_ENTRIES = [
    {
        "user_query": "What is the refund policy?",
        "retrieved_context": ["docs/refunds.md"],
        "expected_answer": "Refunds within 30 days.",
    },
    {"user_query": "How do I reset my password?"},
    {
        "user_query": "Do you ship internationally?",
        "retrieved_context": [],
    },
]


class ExtraAdapter(ExecutionAdapter):
    """A second adapter exercising the interface's pluggability."""

    name = "extra"

    async def execute(
        self,
        request: AdapterRequest,
        config: dict[str, Any] | None = None,
    ) -> AdapterResponse:
        prompt = f"built by ExtraAdapter: {request.user_query}"
        response = f"answer for {request.user_query}"
        # No token usage is reported on purpose: the capture must
        # record None instead of failing on a missing usage report.
        return AdapterResponse(prompt=prompt, response=response)


class ExplodingAdapter(ExecutionAdapter):
    """An adapter whose invocation always fails."""

    name = "exploding"

    async def execute(
        self,
        request: AdapterRequest,
        config: dict[str, Any] | None = None,
    ) -> AdapterResponse:
        raise RuntimeError("provider unavailable")


async def seed_dataset(session, name: str, entries: list[dict]) -> uuid.UUID:
    """Create a stored golden dataset and return its id."""
    dataset, _ = await DatasetRepository(session).create_with_entries(
        DatasetCreate(name=name),
        [DatasetEntryCreate(**entry) for entry in entries],
    )
    return dataset.id


async def test_stub_adapter_runs_over_every_entry(session) -> None:
    """Acceptance criterion: the stub adapter against a stored golden
    dataset captures a response and metadata for every entry."""
    dataset_id = await seed_dataset(session, "support-faq", SEED_ENTRIES)

    run_pair = await ExecutionOrchestrator(session).run(
        dataset_id,
        get_adapter("stub"),
        {"response_prefix": "golden-echo"},
    )
    assert run_pair is not None
    run, results = run_pair

    assert run.dataset_id == dataset_id
    assert run.dataset_name == "support-faq"
    assert run.adapter_name == "stub"
    assert run.adapter_config == {"response_prefix": "golden-echo"}
    assert run.created_at is not None

    assert [result.position for result in results] == [0, 1, 2]
    assert [result.entry_id for result in results] == [
        entry.id for entry in (await DatasetRepository(session).get(dataset_id)).entries
    ]
    for result in results:
        assert "User query:" in result.prompt
        assert result.response is not None
        assert result.error is None
        assert result.latency_ms >= 0
        assert result.prompt_tokens > 0
        assert result.completion_tokens > 0
    assert results[0].response == (
        "golden-echo: What is the refund policy?"
    )
    # The prompt records what the adapter actually sent, including the
    # retrieved context the entry carries.
    assert "docs/refunds.md" in results[0].prompt
    assert "Context:" not in results[1].prompt


async def test_new_adapter_requires_no_orchestrator_changes(session) -> None:
    """Acceptance criterion: adding a new adapter is plug-and-play."""
    dataset_id = await seed_dataset(
        session, "extra-dataset", [{"user_query": "Hello"}]
    )

    run_pair = await ExecutionOrchestrator(session).run(
        dataset_id, ExtraAdapter()
    )
    assert run_pair is not None
    run, results = run_pair

    assert run.adapter_name == "extra"
    assert run.adapter_config is None
    assert len(results) == 1
    assert results[0].prompt == "built by ExtraAdapter: Hello"
    assert results[0].response == "answer for Hello"
    assert results[0].prompt_tokens is None
    assert results[0].completion_tokens is None


async def test_run_unknown_dataset_returns_none(session) -> None:
    result = await ExecutionOrchestrator(session).run(
        uuid.uuid4(), ExtraAdapter()
    )
    assert result is None


async def test_adapter_failure_is_recorded_not_raised(session) -> None:
    dataset_id = await seed_dataset(
        session,
        "boom-dataset",
        [{"user_query": "first"}, {"user_query": "second"}],
    )

    run_pair = await ExecutionOrchestrator(session).run(
        dataset_id, ExplodingAdapter()
    )
    assert run_pair is not None
    _, results = run_pair

    # The run stays complete: every entry is captured, with the error.
    assert len(results) == 2
    assert all(result.response is None for result in results)
    assert all(result.prompt is None for result in results)
    assert all(result.error == ADAPTER_FAILURE_MARKER for result in results)
    assert all(result.latency_ms >= 0 for result in results)


async def test_recorded_adapter_config_redacts_non_recordable_values(
    session,
) -> None:
    """Only keys the adapter declares safe are recorded verbatim."""
    dataset_id = await seed_dataset(
        session, "redact-dataset", [{"user_query": "q"}]
    )

    run_pair = await ExecutionOrchestrator(session).run(
        dataset_id,
        get_adapter("stub"),
        {"response_prefix": "golden-echo", "api_key": "s3cret"},
    )
    assert run_pair is not None
    run, results = run_pair

    assert run.adapter_config == {
        "response_prefix": "golden-echo",
        "api_key": REDACTED_CONFIG_VALUE,
    }
    # The redaction only affects the recorded run; execution itself
    # still received the caller-supplied configuration.
    assert results[0].response == "golden-echo: q"


async def test_third_party_adapter_config_defaults_to_redacted(
    session,
) -> None:
    """Adapters that declare no recordable keys record no raw values."""
    dataset_id = await seed_dataset(
        session, "extra-secret", [{"user_query": "q"}]
    )

    run_pair = await ExecutionOrchestrator(session).run(
        dataset_id,
        ExtraAdapter(),
        {"endpoint": "http://internal.invalid:8080", "token": "abc"},
    )
    assert run_pair is not None
    run, _ = run_pair

    assert run.adapter_config == {
        "endpoint": REDACTED_CONFIG_VALUE,
        "token": REDACTED_CONFIG_VALUE,
    }


async def test_recorded_run_survives_dataset_deletion(session) -> None:
    """Recorded runs are evaluation history: deleting the dataset
    they ran over leaves them readable."""
    dataset_id = await seed_dataset(
        session, "to-delete", [{"user_query": "q"}]
    )
    run_pair = await ExecutionOrchestrator(session).run(
        dataset_id, ExtraAdapter()
    )
    assert run_pair is not None
    run, _ = run_pair

    assert await DatasetRepository(session).delete(dataset_id) is True

    stored = await ExecutionRunRepository(session).get(run.id)
    assert stored is not None
    assert stored.dataset_name == "to-delete"
    assert stored.results[0].prompt == "built by ExtraAdapter: q"


async def test_run_over_empty_dataset_records_empty_run(session) -> None:
    dataset_id = await seed_dataset(session, "empty-dataset", [])

    run_pair = await ExecutionOrchestrator(session).run(
        dataset_id, ExtraAdapter()
    )
    assert run_pair is not None
    run, results = run_pair
    assert results == []
    assert run.dataset_name == "empty-dataset"


async def test_run_is_retrievable_through_the_repository(session) -> None:
    dataset_id = await seed_dataset(
        session, "retrievable", [{"user_query": "q"}]
    )
    run_pair = await ExecutionOrchestrator(session).run(
        dataset_id, ExtraAdapter()
    )
    assert run_pair is not None
    run, _ = run_pair

    stored = await ExecutionRunRepository(session).get(run.id)
    assert stored is not None
    assert stored.id == run.id
    assert stored.results[0].prompt == "built by ExtraAdapter: q"

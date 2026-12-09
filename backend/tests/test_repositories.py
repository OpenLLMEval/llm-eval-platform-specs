"""Tests for the dataset and dataset entry repositories."""

import uuid

import pytest
from sqlalchemy.exc import IntegrityError

from llm_eval.models import DatasetEntry
from llm_eval.repositories import DatasetEntryRepository, DatasetRepository
from llm_eval.schemas import DatasetCreate, DatasetEntryCreate


async def test_dataset_round_trip(session) -> None:
    repo = DatasetRepository(session)
    created = await repo.create(
        DatasetCreate(name="support-faq", description="Support FAQ golden set")
    )

    fetched = await repo.get(created.id)
    assert fetched is not None
    assert fetched.id == created.id
    assert fetched.name == "support-faq"
    assert fetched.description == "Support FAQ golden set"
    assert fetched.created_at is not None
    assert fetched.updated_at is not None


async def test_dataset_get_missing_returns_none(session) -> None:
    repo = DatasetRepository(session)
    assert await repo.get(uuid.uuid4()) is None


async def test_dataset_get_by_name(session) -> None:
    repo = DatasetRepository(session)
    await repo.create(DatasetCreate(name="dataset-a"))
    await repo.create(DatasetCreate(name="dataset-b"))

    fetched = await repo.get_by_name("dataset-b")
    assert fetched is not None
    assert fetched.name == "dataset-b"
    assert await repo.get_by_name("missing") is None


async def test_dataset_names_must_be_unique(session) -> None:
    repo = DatasetRepository(session)
    await repo.create(DatasetCreate(name="unique-name"))
    with pytest.raises(IntegrityError):
        await repo.create(DatasetCreate(name="unique-name"))


async def test_dataset_list_is_paginated(session) -> None:
    repo = DatasetRepository(session)
    for index in range(5):
        await repo.create(DatasetCreate(name=f"dataset-{index}"))

    page = await repo.list(limit=2, offset=0)
    assert [dataset.name for dataset in page] == ["dataset-0", "dataset-1"]

    page = await repo.list(limit=2, offset=4)
    assert [dataset.name for dataset in page] == ["dataset-4"]


async def test_dataset_delete(session) -> None:
    repo = DatasetRepository(session)
    created = await repo.create(DatasetCreate(name="to-delete"))

    assert await repo.delete(created.id) is True
    assert await repo.get(created.id) is None
    assert await repo.delete(created.id) is False


async def test_multi_entry_dataset_round_trip(session) -> None:
    datasets = DatasetRepository(session)
    entries = DatasetEntryRepository(session)

    dataset = await datasets.create(
        DatasetCreate(name="rag-eval", description="RAG evaluation set")
    )
    created = await entries.create_many(
        dataset.id,
        [
            DatasetEntryCreate(
                user_query="What is the refund policy?",
                retrieved_context=[
                    {"source": "policy.md", "text": "Refunds within 30 days."}
                ],
                expected_answer="Refunds are allowed within 30 days.",
                evaluation_criteria={
                    "metric": "faithfulness",
                    "threshold": 0.8,
                },
            ),
            DatasetEntryCreate(
                user_query="How do I reset my password?",
                retrieved_context=["docs/reset.md"],
                evaluation_criteria={"metric": "relevance"},
            ),
            DatasetEntryCreate(user_query="What are your support hours?"),
        ],
    )
    assert created is not None
    assert len(created) == 3

    fetched = await entries.list_for_dataset(dataset.id)
    assert len(fetched) == 3
    assert [entry.position for entry in fetched] == [0, 1, 2]

    first = fetched[0]
    assert first.user_query == "What is the refund policy?"
    assert first.retrieved_context == [
        {"source": "policy.md", "text": "Refunds within 30 days."}
    ]
    assert first.expected_answer == "Refunds are allowed within 30 days."
    assert first.evaluation_criteria == {"metric": "faithfulness", "threshold": 0.8}

    # Second entry omits the optional expected answer but keeps the rest.
    second = fetched[1]
    assert second.user_query == "How do I reset my password?"
    assert second.retrieved_context == ["docs/reset.md"]
    assert second.expected_answer is None
    assert second.evaluation_criteria == {"metric": "relevance"}

    # Third entry has only the required user query.
    third = fetched[2]
    assert third.user_query == "What are your support hours?"
    assert third.retrieved_context is None
    assert third.expected_answer is None
    assert third.evaluation_criteria is None


async def test_entry_with_only_required_fields_persists(session) -> None:
    datasets = DatasetRepository(session)
    entries = DatasetEntryRepository(session)

    dataset = await datasets.create(DatasetCreate(name="minimal"))
    created = await entries.create(
        dataset.id, DatasetEntryCreate(user_query="Only a query")
    )

    assert created is not None
    fetched = await entries.get(created.id)
    assert fetched is not None
    assert fetched.user_query == "Only a query"
    assert fetched.retrieved_context is None
    assert fetched.expected_answer is None
    assert fetched.evaluation_criteria is None


async def test_entries_append_after_existing_positions(session) -> None:
    datasets = DatasetRepository(session)
    entries = DatasetEntryRepository(session)

    dataset = await datasets.create(DatasetCreate(name="ordered"))
    await entries.create_many(
        dataset.id,
        [DatasetEntryCreate(user_query=f"q{i}") for i in range(3)],
    )
    await entries.create(dataset.id, DatasetEntryCreate(user_query="appended"))

    fetched = await entries.list_for_dataset(dataset.id)
    assert [entry.user_query for entry in fetched] == [
        "q0",
        "q1",
        "q2",
        "appended",
    ]


async def test_entry_for_missing_dataset_returns_none(session) -> None:
    entries = DatasetEntryRepository(session)

    assert (
        await entries.create(
            uuid.uuid4(), DatasetEntryCreate(user_query="orphan")
        )
        is None
    )
    assert (
        await entries.create_many(
            uuid.uuid4(), [DatasetEntryCreate(user_query="orphan")]
        )
        is None
    )


async def test_entries_pagination(session) -> None:
    datasets = DatasetRepository(session)
    entries = DatasetEntryRepository(session)

    dataset = await datasets.create(DatasetCreate(name="paged"))
    await entries.create_many(
        dataset.id,
        [DatasetEntryCreate(user_query=f"q{i}") for i in range(5)],
    )

    page = await entries.list_for_dataset(dataset.id, limit=2, offset=3)
    assert [entry.user_query for entry in page] == ["q3", "q4"]


async def test_entry_positions_are_unique_per_dataset(session) -> None:
    """The (dataset_id, position) pair is enforced unique by the schema."""
    datasets = DatasetRepository(session)
    entries = DatasetEntryRepository(session)

    dataset = await datasets.create(DatasetCreate(name="unique-positions"))
    created = await entries.create(
        dataset.id, DatasetEntryCreate(user_query="first")
    )
    assert created is not None

    duplicate = DatasetEntry(
        dataset_id=dataset.id,
        position=created.position,
        user_query="duplicate position",
    )
    session.add(duplicate)
    with pytest.raises(IntegrityError):
        await session.commit()


async def test_create_many_retries_on_position_collision(
    session, monkeypatch
) -> None:
    """A position collision with a concurrent writer is retried.

    Simulates a concurrent create_many() committing an entry between
    our max-position read and our insert: the first attempt collides
    on the (dataset_id, position) unique constraint, and the retry
    recomputes positions from the committed maximum.
    """
    datasets = DatasetRepository(session)
    entries = DatasetEntryRepository(session)

    dataset = await datasets.create(DatasetCreate(name="retry"))
    first = await entries.create(
        dataset.id, DatasetEntryCreate(user_query="first")
    )
    assert first is not None

    original_next_position = DatasetEntryRepository._next_position
    calls = 0

    async def stale_then_fresh(
        repo: DatasetEntryRepository, dataset_id: uuid.UUID
    ) -> int:
        nonlocal calls
        calls += 1
        if calls == 1:
            # Stale max: a concurrent writer already took position 0.
            return 0
        return await original_next_position(repo, dataset_id)

    monkeypatch.setattr(
        DatasetEntryRepository, "_next_position", stale_then_fresh
    )

    created = await entries.create_many(
        dataset.id, [DatasetEntryCreate(user_query="second")]
    )
    assert calls == 2
    assert created is not None
    assert [record.position for record in created] == [1]

    fetched = await entries.list_for_dataset(dataset.id)
    assert [entry.user_query for entry in fetched] == ["first", "second"]


async def test_deleting_dataset_cascades_to_entries(session) -> None:
    datasets = DatasetRepository(session)
    entries = DatasetEntryRepository(session)

    dataset = await datasets.create(DatasetCreate(name="cascade"))
    created = await entries.create(
        dataset.id, DatasetEntryCreate(user_query="to be removed")
    )
    assert created is not None

    assert await datasets.delete(dataset.id) is True
    assert await entries.get(created.id) is None
    assert await entries.list_for_dataset(dataset.id) == []

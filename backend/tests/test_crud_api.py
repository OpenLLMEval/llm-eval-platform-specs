"""API tests for the dataset and dataset entry CRUD endpoints."""

import json
import uuid
from collections.abc import AsyncIterator

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
)

from llm_eval import db
from llm_eval.main import create_app
from llm_eval.repositories import DatasetEntryRepository, DatasetRepository

SEED_ENTRIES = [
    {
        "user_query": "What is the refund policy?",
        "retrieved_context": ["docs/refunds.md"],
        "expected_answer": "Refunds within 30 days.",
    },
    {"user_query": "How do I reset my password?"},
]


@pytest.fixture
async def client(engine: AsyncEngine) -> AsyncIterator[AsyncClient]:
    """An HTTP client bound to an app using the test database."""
    factory = async_sessionmaker(engine, expire_on_commit=False)

    async def override() -> AsyncIterator[AsyncSession]:
        async with factory() as session:
            yield session

    app = create_app()
    app.dependency_overrides[db.get_session] = override
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        yield client


@pytest.fixture
async def auth_client(engine: AsyncEngine) -> AsyncIterator[AsyncClient]:
    """An HTTP client for an app configured to require an API key."""
    factory = async_sessionmaker(engine, expire_on_commit=False)

    async def override() -> AsyncIterator[AsyncSession]:
        async with factory() as session:
            yield session

    app = create_app()
    app.state.settings = app.state.settings.model_copy(
        update={"api_key": "test-api-key"}
    )
    app.dependency_overrides[db.get_session] = override
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        yield client


async def create_dataset(
    client: AsyncClient,
    *,
    name: str = "support-faq",
    entries: list[dict] | None = None,
    headers: dict[str, str] | None = None,
) -> dict:
    """Seed a dataset through the ingestion endpoint and return its body."""
    if entries is None:
        entries = SEED_ENTRIES
    response = await client.post(
        "/datasets/upload",
        files={
            "file": (
                "dataset.json",
                json.dumps(entries).encode("utf-8"),
                "application/json",
            )
        },
        data={"name": name},
        headers=headers,
    )
    assert response.status_code == 201
    return response.json()


async def test_list_datasets_includes_entries(client: AsyncClient) -> None:
    # Names match the (created_at, name) ordering used by the list
    # endpoint, which stays deterministic when timestamps tie.
    await create_dataset(client, name="dataset-a")
    await create_dataset(client, name="dataset-b", entries=[{"user_query": "q"}])

    response = await client.get("/datasets")

    assert response.status_code == 200
    body = response.json()
    assert [dataset["name"] for dataset in body] == ["dataset-a", "dataset-b"]
    assert [entry["position"] for entry in body[0]["entries"]] == [0, 1]
    assert body[0]["entries"][0]["user_query"] == "What is the refund policy?"
    assert body[1]["entries"][0]["user_query"] == "q"

async def test_list_datasets_is_paginated(client: AsyncClient) -> None:
    for index in range(3):
        await create_dataset(client, name=f"dataset-{index}", entries=[])

    response = await client.get("/datasets", params={"limit": 2, "offset": 1})

    assert response.status_code == 200
    body = response.json()
    assert [dataset["name"] for dataset in body] == ["dataset-1", "dataset-2"]


async def test_get_dataset_includes_entries(client: AsyncClient) -> None:
    created = await create_dataset(client)

    response = await client.get(f"/datasets/{created['id']}")

    assert response.status_code == 200
    body = response.json()
    assert body["id"] == created["id"]
    assert body["name"] == "support-faq"
    assert len(body["entries"]) == 2
    assert body["entries"][1]["user_query"] == "How do I reset my password?"


async def test_get_unknown_dataset_returns_404(client: AsyncClient) -> None:
    response = await client.get(f"/datasets/{uuid.uuid4()}")

    assert response.status_code == 404
    assert response.json()["detail"] == "dataset not found"


async def test_update_dataset_renames_and_keeps_entries(
    client: AsyncClient, session: AsyncSession
) -> None:
    created = await create_dataset(client)

    response = await client.patch(
        f"/datasets/{created['id']}", json={"name": "renamed"}
    )

    assert response.status_code == 200
    body = response.json()
    assert body["name"] == "renamed"
    assert len(body["entries"]) == 2

    # The rename is persisted and the old name is gone.
    datasets = DatasetRepository(session)
    assert await datasets.get_by_name("renamed") is not None
    assert await datasets.get_by_name("support-faq") is None


async def test_update_dataset_description(
    client: AsyncClient, session: AsyncSession
) -> None:
    created = await create_dataset(client)

    set_response = await client.patch(
        f"/datasets/{created['id']}",
        json={"description": "Support FAQ golden set"},
    )
    assert set_response.status_code == 200
    assert set_response.json()["description"] == "Support FAQ golden set"

    # An explicit null clears the description.
    clear_response = await client.patch(
        f"/datasets/{created['id']}", json={"description": None}
    )
    assert clear_response.status_code == 200
    assert clear_response.json()["description"] is None

    # An omitted field leaves the description unchanged.
    keep_response = await client.patch(
        f"/datasets/{created['id']}", json={}
    )
    assert keep_response.status_code == 200
    assert keep_response.json()["description"] is None


async def test_update_dataset_null_name_keeps_name(client: AsyncClient) -> None:
    created = await create_dataset(client)

    response = await client.patch(
        f"/datasets/{created['id']}", json={"name": None}
    )

    assert response.status_code == 200
    assert response.json()["name"] == "support-faq"


async def test_update_unknown_dataset_returns_404(client: AsyncClient) -> None:
    response = await client.patch(
        f"/datasets/{uuid.uuid4()}", json={"name": "renamed"}
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "dataset not found"


async def test_update_dataset_rename_to_existing_name_returns_409(
    client: AsyncClient,
) -> None:
    first = await create_dataset(client, name="first")
    await create_dataset(client, name="second")

    response = await client.patch(
        f"/datasets/{first['id']}", json={"name": "second"}
    )

    assert response.status_code == 409
    assert "already exists" in response.json()["detail"]


async def test_update_dataset_strips_surrounding_whitespace_from_name(
    client: AsyncClient,
) -> None:
    """Names are stripped first, like ingestion — a long-but-blank
    padded name is not rejected for length."""
    created = await create_dataset(client)

    response = await client.patch(
        f"/datasets/{created['id']}", json={"name": "  renamed  "}
    )

    assert response.status_code == 200
    assert response.json()["name"] == "renamed"

    # A name over 255 characters only before stripping stays valid.
    padded = " " * 100 + "x" * 200
    response = await client.patch(
        f"/datasets/{created['id']}", json={"name": padded}
    )
    assert response.status_code == 200
    assert response.json()["name"] == "x" * 200


async def test_update_dataset_blank_name_returns_400(client: AsyncClient) -> None:
    """Invalid names use the upload endpoint's 400 string detail."""
    created = await create_dataset(client)

    for invalid_name in ("", "   "):
        response = await client.patch(
            f"/datasets/{created['id']}", json={"name": invalid_name}
        )

        assert response.status_code == 400
        assert response.json()["detail"] == "dataset name must be a non-empty string"


async def test_update_dataset_name_too_long_returns_400(
    client: AsyncClient,
) -> None:
    """A name longer than 255 characters after stripping is rejected
    with the same status and error shape as ingestion."""
    created = await create_dataset(client)

    response = await client.patch(
        f"/datasets/{created['id']}", json={"name": "x" * 256}
    )

    assert response.status_code == 400
    assert (
        response.json()["detail"] == "dataset name must be at most 255 characters"
    )


async def test_update_dataset_description_too_long_returns_422(
    client: AsyncClient,
) -> None:
    """Descriptions are capped, bounding per-dataset storage."""
    created = await create_dataset(client)

    response = await client.patch(
        f"/datasets/{created['id']}",
        json={"description": "x" * 4097},
    )

    assert response.status_code == 422


async def test_delete_dataset_returns_204_then_404(
    client: AsyncClient, session: AsyncSession
) -> None:
    created = await create_dataset(client)
    entry_id = uuid.UUID(created["entries"][0]["id"])

    response = await client.delete(f"/datasets/{created['id']}")

    assert response.status_code == 204

    # Deleted datasets (and their entries) return not-found afterwards.
    response = await client.get(f"/datasets/{created['id']}")
    assert response.status_code == 404
    response = await client.get(f"/datasets/{created['id']}/entries/{entry_id}")
    assert response.status_code == 404
    response = await client.delete(f"/datasets/{created['id']}")
    assert response.status_code == 404
    assert await DatasetRepository(session).list() == []
    assert await DatasetEntryRepository(session).get(entry_id) is None


async def test_delete_unknown_dataset_returns_404(client: AsyncClient) -> None:
    response = await client.delete(f"/datasets/{uuid.uuid4()}")

    assert response.status_code == 404
    assert response.json()["detail"] == "dataset not found"


async def test_list_dataset_entries(client: AsyncClient) -> None:
    created = await create_dataset(client)

    response = await client.get(f"/datasets/{created['id']}/entries")

    assert response.status_code == 200
    body = response.json()
    assert [entry["position"] for entry in body] == [0, 1]
    assert body[0]["dataset_id"] == created["id"]
    assert body[0]["user_query"] == "What is the refund policy?"


async def test_list_dataset_entries_is_paginated(client: AsyncClient) -> None:
    entries = [{"user_query": f"q{index}"} for index in range(4)]
    created = await create_dataset(client, entries=entries)

    response = await client.get(
        f"/datasets/{created['id']}/entries", params={"limit": 2, "offset": 2}
    )

    assert response.status_code == 200
    assert [entry["user_query"] for entry in response.json()] == ["q2", "q3"]


async def test_list_entries_of_unknown_dataset_returns_404(
    client: AsyncClient,
) -> None:
    response = await client.get(f"/datasets/{uuid.uuid4()}/entries")

    assert response.status_code == 404
    assert response.json()["detail"] == "dataset not found"


async def test_get_dataset_entry(client: AsyncClient) -> None:
    created = await create_dataset(client)
    entry_id = created["entries"][1]["id"]

    response = await client.get(f"/datasets/{created['id']}/entries/{entry_id}")

    assert response.status_code == 200
    body = response.json()
    assert body["id"] == entry_id
    assert body["user_query"] == "How do I reset my password?"
    assert body["position"] == 1


async def test_get_unknown_dataset_entry_returns_404(client: AsyncClient) -> None:
    created = await create_dataset(client)

    response = await client.get(
        f"/datasets/{created['id']}/entries/{uuid.uuid4()}"
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "dataset entry not found"


async def test_get_entry_of_other_dataset_returns_404(client: AsyncClient) -> None:
    """An entry id is only addressable within its own dataset."""
    first = await create_dataset(client, name="first")
    second = await create_dataset(client, name="second")
    first_entry_id = first["entries"][0]["id"]

    response = await client.get(
        f"/datasets/{second['id']}/entries/{first_entry_id}"
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "dataset entry not found"


async def test_update_dataset_entry_replaces_content(
    client: AsyncClient, session: AsyncSession
) -> None:
    created = await create_dataset(client)
    entry_id = uuid.UUID(created["entries"][0]["id"])
    payload = {
        "user_query": "What is the return policy?",
        "retrieved_context": ["docs/returns.md"],
        "expected_answer": "Returns within 45 days.",
        "evaluation_criteria": {"metric": "faithfulness"},
    }

    response = await client.put(
        f"/datasets/{created['id']}/entries/{entry_id}", json=payload
    )

    assert response.status_code == 200
    body = response.json()
    assert body["id"] == str(entry_id)
    assert body["user_query"] == "What is the return policy?"
    assert body["retrieved_context"] == ["docs/returns.md"]
    assert body["expected_answer"] == "Returns within 45 days."
    assert body["evaluation_criteria"] == {"metric": "faithfulness"}
    # The entry keeps its position within the dataset.
    assert body["position"] == 0

    # The update is persisted.
    stored = await DatasetEntryRepository(session).get(entry_id)
    assert stored is not None
    assert stored.user_query == "What is the return policy?"
    assert stored.retrieved_context == ["docs/returns.md"]
    assert stored.position == 0

    # The other entry is untouched.
    other = await DatasetEntryRepository(session).get(
        uuid.UUID(created["entries"][1]["id"])
    )
    assert other is not None
    assert other.user_query == "How do I reset my password?"


async def test_update_entry_requires_full_payload(client: AsyncClient) -> None:
    """Updates are validated with the same rules as ingestion."""
    created = await create_dataset(client)
    entry_id = created["entries"][0]["id"]

    response = await client.put(
        f"/datasets/{created['id']}/entries/{entry_id}",
        json={"expected_answer": "missing the query"},
    )

    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail["message"] == "dataset entry failed validation"
    assert detail["errors"] == [
        {
            "entry": 0,
            "field": "user_query",
            "message": "required field is missing",
        }
    ]


async def test_update_entry_reports_every_invalid_field(
    client: AsyncClient,
) -> None:
    created = await create_dataset(client)
    entry_id = created["entries"][1]["id"]

    response = await client.put(
        f"/datasets/{created['id']}/entries/{entry_id}",
        json={
            "user_query": "   ",
            "retrieved_context": "not an array",
            "expected_answer": 42,
        },
    )

    assert response.status_code == 422
    detail = response.json()["detail"]
    # The entry position (1) identifies the entry, like the upload errors.
    assert [error["entry"] for error in detail["errors"]] == [1, 1, 1]
    assert [error["field"] for error in detail["errors"]] == [
        "user_query",
        "retrieved_context",
        "expected_answer",
    ]


async def test_update_unknown_dataset_entry_returns_404(
    client: AsyncClient,
) -> None:
    created = await create_dataset(client)

    response = await client.put(
        f"/datasets/{created['id']}/entries/{uuid.uuid4()}",
        json={"user_query": "valid query"},
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "dataset entry not found"


async def test_update_entry_of_unknown_dataset_returns_404(
    client: AsyncClient,
) -> None:
    response = await client.put(
        f"/datasets/{uuid.uuid4()}/entries/{uuid.uuid4()}",
        json={"user_query": "valid query"},
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "dataset not found"


async def test_update_entry_of_other_dataset_returns_404(
    client: AsyncClient,
) -> None:
    first = await create_dataset(client, name="first")
    second = await create_dataset(client, name="second")
    first_entry_id = first["entries"][0]["id"]

    response = await client.put(
        f"/datasets/{second['id']}/entries/{first_entry_id}",
        json={"user_query": "valid query"},
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "dataset entry not found"


async def test_delete_dataset_entry_returns_204_then_404(
    client: AsyncClient, session: AsyncSession
) -> None:
    created = await create_dataset(client)
    dataset_id = created["id"]
    entry_id = uuid.UUID(created["entries"][0]["id"])

    response = await client.delete(
        f"/datasets/{dataset_id}/entries/{entry_id}"
    )

    assert response.status_code == 204

    # The deleted entry returns not-found on every subsequent access.
    response = await client.get(f"/datasets/{dataset_id}/entries/{entry_id}")
    assert response.status_code == 404
    response = await client.delete(f"/datasets/{dataset_id}/entries/{entry_id}")
    assert response.status_code == 404
    response = await client.put(
        f"/datasets/{dataset_id}/entries/{entry_id}",
        json={"user_query": "valid query"},
    )
    assert response.status_code == 404

    # The dataset itself survives, with the remaining entry.
    remaining = await client.get(f"/datasets/{dataset_id}/entries")
    assert remaining.status_code == 200
    assert [entry["user_query"] for entry in remaining.json()] == [
        "How do I reset my password?"
    ]
    assert await DatasetEntryRepository(session).get(entry_id) is None


async def test_delete_unknown_dataset_entry_returns_404(
    client: AsyncClient,
) -> None:
    created = await create_dataset(client)

    response = await client.delete(
        f"/datasets/{created['id']}/entries/{uuid.uuid4()}"
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "dataset entry not found"


async def test_delete_entry_of_unknown_dataset_returns_404(
    client: AsyncClient,
) -> None:
    response = await client.delete(
        f"/datasets/{uuid.uuid4()}/entries/{uuid.uuid4()}"
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "dataset not found"


async def test_mutating_endpoints_require_api_key(
    auth_client: AsyncClient,
) -> None:
    auth_headers = {"X-API-Key": "test-api-key"}
    created = await create_dataset(auth_client, headers=auth_headers)
    dataset_id = created["id"]
    entry_id = uuid.UUID(created["entries"][0]["id"])

    response = await auth_client.patch(
        f"/datasets/{dataset_id}", json={"name": "renamed"}
    )
    assert response.status_code == 401
    response = await auth_client.put(
        f"/datasets/{dataset_id}/entries/{entry_id}",
        json={"user_query": "q"},
    )
    assert response.status_code == 401
    response = await auth_client.delete(
        f"/datasets/{dataset_id}/entries/{entry_id}"
    )
    assert response.status_code == 401
    response = await auth_client.delete(f"/datasets/{dataset_id}")
    assert response.status_code == 401

    # Reads stay open, and the failed mutations changed nothing.
    listing = await auth_client.get(f"/datasets/{dataset_id}")
    assert listing.status_code == 200
    assert listing.json()["name"] == "support-faq"


async def test_mutating_endpoints_accept_api_key(
    auth_client: AsyncClient,
) -> None:
    headers = {"X-API-Key": "test-api-key"}
    created = await create_dataset(auth_client, headers=headers)

    rename = await auth_client.patch(
        f"/datasets/{created['id']}",
        json={"name": "renamed"},
        headers=headers,
    )
    assert rename.status_code == 200

    deletion = await auth_client.delete(
        f"/datasets/{created['id']}", headers=headers
    )
    assert deletion.status_code == 204

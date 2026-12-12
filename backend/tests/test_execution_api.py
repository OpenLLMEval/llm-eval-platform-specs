"""API tests for the execution run endpoints.

Covers the acceptance criterion end to end: the stub adapter executed
against a dataset *stored through the ingestion API* captures a
response and metadata for every entry.
"""

import io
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

SEED_ENTRIES = [
    {
        "user_query": "What is the refund policy?",
        "retrieved_context": ["docs/refunds.md"],
        "expected_answer": "Refunds within 30 days.",
    },
    {"user_query": "How do I reset my password?"},
]

API_KEY_HEADERS = {"X-API-Key": "test-api-key"}


@pytest.fixture
async def client(engine: AsyncEngine) -> AsyncIterator[AsyncClient]:
    """An HTTP client bound to an app using the test database."""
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


async def upload_dataset(
    client: AsyncClient, name: str = "support-faq"
) -> dict:
    """Store a golden dataset through the ingestion API."""
    content = json.dumps(SEED_ENTRIES).encode("utf-8")
    response = await client.post(
        "/datasets/upload",
        files={"file": (f"{name}.json", io.BytesIO(content), "application/json")},
        data={"name": name},
        headers=API_KEY_HEADERS,
    )
    assert response.status_code == 201, response.text
    return response.json()


async def test_adapter_registry_lists_the_stub(client: AsyncClient) -> None:
    response = await client.get("/execution-runs/adapters")
    assert response.status_code == 200
    assert response.json() == ["stub"]


async def test_execute_stub_adapter_over_stored_dataset(
    client: AsyncClient,
) -> None:
    dataset = await upload_dataset(client)

    response = await client.post(
        "/execution-runs",
        json={
            "dataset_id": dataset["id"],
            "adapter": "stub",
            "adapter_config": {"response_prefix": "golden-echo"},
        },
        headers=API_KEY_HEADERS,
    )
    assert response.status_code == 201, response.text
    run = response.json()

    assert run["dataset_id"] == dataset["id"]
    assert run["dataset_name"] == "support-faq"
    assert run["adapter_name"] == "stub"
    assert run["adapter_config"] == {"response_prefix": "golden-echo"}
    assert run["created_at"] is not None

    assert [result["position"] for result in run["results"]] == [0, 1]
    assert [result["entry_id"] for result in run["results"]] == [
        entry["id"] for entry in dataset["entries"]
    ]
    for result, entry in zip(run["results"], SEED_ENTRIES, strict=True):
        assert result["prompt"].startswith("User query: ")
        assert result["response"] == (
            f"golden-echo: {entry['user_query']}"
        )
        assert result["error"] is None
        assert result["latency_ms"] >= 0
        assert result["prompt_tokens"] > 0
        assert result["completion_tokens"] > 0
        assert result["adapter_metadata"] == {"adapter": "stub"}


async def test_execute_requires_the_api_key(client: AsyncClient) -> None:
    dataset = await upload_dataset(client)
    response = await client.post(
        "/execution-runs",
        json={"dataset_id": dataset["id"], "adapter": "stub"},
    )
    assert response.status_code == 401


async def test_execution_run_reads_require_the_api_key(
    client: AsyncClient,
) -> None:
    """Captured prompts, responses, and config are protected reads."""
    assert (
        await client.get("/execution-runs", params={"limit": 10})
    ).status_code == 401
    assert (
        await client.get(f"/execution-runs/{uuid.uuid4()}")
    ).status_code == 401


async def test_execute_invalid_adapter_config_returns_400(
    client: AsyncClient,
) -> None:
    """Invalid adapter configuration is rejected before executing, so
    it produces a 400 instead of a recorded run of error captures."""
    dataset = await upload_dataset(client, name="bad-config")
    response = await client.post(
        "/execution-runs",
        json={
            "dataset_id": dataset["id"],
            "adapter": "stub",
            "adapter_config": {"response_prefix": 42},
        },
        headers=API_KEY_HEADERS,
    )
    assert response.status_code == 400
    assert "response_prefix" in response.json()["detail"]

    listed = (
        await client.get("/execution-runs", headers=API_KEY_HEADERS)
    ).json()
    assert listed == []


async def test_recorded_run_redacts_non_recordable_config(
    client: AsyncClient,
) -> None:
    """Non-recordable config values never reach the recorded run."""
    dataset = await upload_dataset(client, name="redacted-config")
    run = (
        await client.post(
            "/execution-runs",
            json={
                "dataset_id": dataset["id"],
                "adapter": "stub",
                "adapter_config": {
                    "response_prefix": "golden-echo",
                    "api_key": "s3cret",
                },
            },
            headers=API_KEY_HEADERS,
        )
    ).json()

    assert run["adapter_config"] == {
        "response_prefix": "golden-echo",
        "api_key": "<redacted>",
    }
    # Execution still used the caller-supplied configuration.
    assert (
        run["results"][0]["response"]
        == "golden-echo: What is the refund policy?"
    )


async def test_execute_unknown_adapter_returns_400(
    client: AsyncClient,
) -> None:
    dataset = await upload_dataset(client)
    response = await client.post(
        "/execution-runs",
        json={"dataset_id": dataset["id"], "adapter": "nonexistent"},
        headers=API_KEY_HEADERS,
    )
    assert response.status_code == 400
    assert "nonexistent" in response.json()["detail"]
    assert "stub" in response.json()["detail"]


async def test_execute_unknown_dataset_returns_404(
    client: AsyncClient,
) -> None:
    response = await client.post(
        "/execution-runs",
        json={"dataset_id": str(uuid.uuid4()), "adapter": "stub"},
        headers=API_KEY_HEADERS,
    )
    assert response.status_code == 404


async def test_execution_run_round_trip(client: AsyncClient) -> None:
    dataset = await upload_dataset(client, name="round-trip")
    created = (
        await client.post(
            "/execution-runs",
            json={"dataset_id": dataset["id"], "adapter": "stub"},
            headers=API_KEY_HEADERS,
        )
    ).json()

    listed = (
        await client.get(
            "/execution-runs", params={"limit": 10}, headers=API_KEY_HEADERS
        )
    ).json()
    assert [run["id"] for run in listed] == [created["id"]]
    assert listed[0]["results"][0]["prompt"] == created["results"][0]["prompt"]

    fetched = (
        await client.get(
            f"/execution-runs/{created['id']}", headers=API_KEY_HEADERS
        )
    ).json()
    assert fetched["id"] == created["id"]
    assert [r["position"] for r in fetched["results"]] == [0, 1]


async def test_execution_run_pagination(client: AsyncClient) -> None:
    dataset = await upload_dataset(client, name="paginate")
    created_ids = set()
    for _ in range(3):
        response = await client.post(
            "/execution-runs",
            json={"dataset_id": dataset["id"], "adapter": "stub"},
            headers=API_KEY_HEADERS,
        )
        assert response.status_code == 201
        created_ids.add(response.json()["id"])

    page = (
        await client.get(
            "/execution-runs",
            params={"limit": 2, "offset": 1},
            headers=API_KEY_HEADERS,
        )
    ).json()
    assert len(page) == 2
    assert {run["id"] for run in page} <= created_ids

    empty = (
        await client.get(
            "/execution-runs",
            params={"limit": 2, "offset": 3},
            headers=API_KEY_HEADERS,
        )
    ).json()
    assert empty == []


async def test_get_unknown_execution_run_returns_404(
    client: AsyncClient,
) -> None:
    response = await client.get(
        f"/execution-runs/{uuid.uuid4()}", headers=API_KEY_HEADERS
    )
    assert response.status_code == 404

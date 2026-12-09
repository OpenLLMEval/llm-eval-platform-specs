"""API tests for the golden dataset upload endpoint."""

import json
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

VALID_JSON_ENTRIES = [
    {
        "user_query": "What is the refund policy?",
        "retrieved_context": [
            {"source": "policy.md", "text": "Refunds within 30 days."}
        ],
        "expected_answer": "Refunds are allowed within 30 days.",
        "evaluation_criteria": {"metric": "faithfulness", "threshold": 0.8},
    },
    {
        "user_query": "How do I reset my password?",
        "retrieved_context": ["docs/reset.md"],
        "evaluation_criteria": {"metric": "relevance"},
    },
    {"user_query": "What are your support hours?"},
]

VALID_CSV = (
    "user_query,retrieved_context,expected_answer,evaluation_criteria\n"
    '"What is the refund policy?","[{""source"": ""policy.md""}]",'
    '"Refunds within 30 days.","{""metric"": ""faithfulness""}"\n'
    '"How do I reset my password?",,,\n'
)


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


def upload_json(
    client: AsyncClient,
    payload: bytes | str,
    *,
    filename: str = "dataset.json",
    name: str | None = None,
    description: str | None = None,
):
    if isinstance(payload, str):
        payload = payload.encode("utf-8")
    data = {}
    if name is not None:
        data["name"] = name
    if description is not None:
        data["description"] = description
    return client.post(
        "/datasets/upload",
        files={"file": (filename, payload, "application/json")},
        data=data,
    )


def upload_csv(
    client: AsyncClient,
    content: bytes | str,
    *,
    filename: str = "dataset.csv",
):
    if isinstance(content, str):
        content = content.encode("utf-8")
    return client.post(
        "/datasets/upload",
        files={"file": (filename, content, "text/csv")},
    )


async def test_upload_json_persists_every_entry(
    client: AsyncClient, session: AsyncSession
) -> None:
    response = await upload_json(
        client,
        json.dumps(VALID_JSON_ENTRIES),
        name="support-faq",
        description="Support FAQ golden set",
    )

    assert response.status_code == 201
    body = response.json()
    assert body["name"] == "support-faq"
    assert body["description"] == "Support FAQ golden set"
    assert len(body["entries"]) == 3

    first = body["entries"][0]
    assert first["user_query"] == "What is the refund policy?"
    assert first["retrieved_context"] == [
        {"source": "policy.md", "text": "Refunds within 30 days."}
    ]
    assert first["expected_answer"] == "Refunds are allowed within 30 days."
    assert first["evaluation_criteria"] == {"metric": "faithfulness", "threshold": 0.8}
    assert [entry["position"] for entry in body["entries"]] == [0, 1, 2]

    # The entries are actually persisted with all defined fields.
    datasets = DatasetRepository(session)
    dataset = await datasets.get_by_name("support-faq")
    assert dataset is not None
    stored = await DatasetEntryRepository(session).list_for_dataset(dataset.id)
    assert len(stored) == 3
    assert stored[0].user_query == "What is the refund policy?"
    assert stored[0].retrieved_context == [
        {"source": "policy.md", "text": "Refunds within 30 days."}
    ]
    assert stored[0].expected_answer == "Refunds are allowed within 30 days."
    assert stored[0].evaluation_criteria == {"metric": "faithfulness", "threshold": 0.8}
    assert stored[2].expected_answer is None


async def test_upload_csv_persists_every_entry(
    client: AsyncClient, session: AsyncSession
) -> None:
    response = await upload_csv(client, VALID_CSV, filename="faq.csv")

    assert response.status_code == 201
    body = response.json()
    # The dataset name defaults to the uploaded file's stem.
    assert body["name"] == "faq"
    assert len(body["entries"]) == 2

    first = body["entries"][0]
    assert first["user_query"] == "What is the refund policy?"
    assert first["retrieved_context"] == [{"source": "policy.md"}]
    assert first["expected_answer"] == "Refunds within 30 days."
    assert first["evaluation_criteria"] == {"metric": "faithfulness"}

    second = body["entries"][1]
    assert second["user_query"] == "How do I reset my password?"
    assert second["retrieved_context"] is None
    assert second["expected_answer"] is None
    assert second["evaluation_criteria"] is None


async def test_partially_invalid_upload_reports_all_entries(
    client: AsyncClient, session: AsyncSession
) -> None:
    payload = json.dumps(
        [
            {"user_query": "valid entry"},
            {"expected_answer": "missing query"},
            {"user_query": "   ", "retrieved_context": "not an array"},
            {"user_query": "valid again"},
        ]
    )

    response = await upload_json(client, payload, name="partial")

    assert response.status_code == 422
    detail = response.json()["detail"]
    assert detail["message"] == "dataset entries failed validation"
    errors = detail["errors"]
    assert [error["entry"] for error in errors] == [1, 2, 2]
    assert errors[0] == {
        "entry": 1,
        "field": "user_query",
        "message": "required field is missing",
    }
    assert errors[1]["field"] == "user_query"
    assert errors[2]["field"] == "retrieved_context"

    # Nothing is persisted for a rejected upload.
    assert await DatasetRepository(session).list() == []


async def test_upload_malformed_json_returns_400(client: AsyncClient) -> None:
    response = await upload_json(client, "{not json")

    assert response.status_code == 400
    assert "not valid JSON" in response.json()["detail"]


async def test_upload_json_object_returns_400(client: AsyncClient) -> None:
    response = await upload_json(client, '{"user_query": "q"}')

    assert response.status_code == 400
    assert "array of entries" in response.json()["detail"]


async def test_upload_csv_without_user_query_column_returns_400(
    client: AsyncClient,
) -> None:
    response = await upload_csv(client, "expected_answer\nan answer\n")

    assert response.status_code == 400
    assert "user_query" in response.json()["detail"]


async def test_upload_unsupported_format_returns_400(client: AsyncClient) -> None:
    response = await client.post(
        "/datasets/upload",
        files={"file": ("dataset.txt", b"user_query\na query\n", "text/plain")},
    )

    assert response.status_code == 400
    assert "unsupported file" in response.json()["detail"]


async def test_upload_duplicate_name_returns_409(client: AsyncClient) -> None:
    first = await upload_json(
        client, json.dumps([{"user_query": "q"}]), name="taken"
    )
    assert first.status_code == 201

    second = await upload_json(
        client, json.dumps([{"user_query": "q2"}]), name="taken"
    )

    assert second.status_code == 409
    assert "already exists" in second.json()["detail"]


async def test_upload_empty_dataset_is_allowed(client: AsyncClient) -> None:
    response = await upload_json(client, "[]", name="empty")

    assert response.status_code == 201
    body = response.json()
    assert body["name"] == "empty"
    assert body["entries"] == []

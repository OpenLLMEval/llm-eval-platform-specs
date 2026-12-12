"""Pydantic schemas for dataset, entry, and execution run payloads."""

import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

MAX_DESCRIPTION_LENGTH = 4096
"""Maximum length of a dataset description (characters)."""


class DatasetCreate(BaseModel):
    """Payload for creating a dataset."""

    name: str = Field(min_length=1, max_length=255)
    description: str | None = Field(None, max_length=MAX_DESCRIPTION_LENGTH)


class DatasetUpdate(BaseModel):
    """Payload for partially updating a dataset.

    Only fields present in the payload are changed. ``name`` may be
    omitted (or sent as null) to keep the current name; ``description``
    may be explicitly set to null to clear it. Names follow the same
    rules as ingestion — stripped, then non-empty and at most 255
    characters — and are validated by the endpoint handler so both
    endpoints return the same errors.
    """

    name: str | None = None
    description: str | None = Field(None, max_length=MAX_DESCRIPTION_LENGTH)


class DatasetRead(BaseModel):
    """Representation of a stored dataset."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    name: str
    description: str | None
    created_at: datetime
    updated_at: datetime


class DatasetDetail(DatasetRead):
    """A stored dataset together with its entries."""

    entries: list[DatasetEntryRead]


class DatasetEntryCreate(BaseModel):
    """Payload for creating a dataset entry.

    Only ``user_query`` is required, matching the spec's dataset
    structure; the expected answer is explicitly optional.
    """

    user_query: str = Field(min_length=1)
    retrieved_context: list[Any] | None = None
    expected_answer: str | None = None
    evaluation_criteria: dict[str, Any] | None = None


class DatasetEntryUpdate(BaseModel):
    """Request payload for replacing a dataset entry's content.

    Mirrors the entry contract, but every field is optional and
    untyped: the endpoint passes the payload on to
    :func:`llm_eval.ingestion.validate_entry`, so entry updates are
    validated with exactly the same rules — and report the same error
    shapes — as dataset uploads.
    """

    model_config = ConfigDict(extra="allow")

    user_query: Any = None
    retrieved_context: Any = None
    expected_answer: Any = None
    evaluation_criteria: Any = None


class DatasetEntryRead(BaseModel):
    """Representation of a stored dataset entry."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    dataset_id: uuid.UUID
    position: int
    user_query: str
    retrieved_context: list[Any] | None
    expected_answer: str | None
    evaluation_criteria: dict[str, Any] | None
    created_at: datetime
    updated_at: datetime


class ExecutionRunCreate(BaseModel):
    """Payload for creating an execution run record."""

    dataset_id: uuid.UUID
    dataset_name: str = Field(min_length=1)
    adapter_name: str = Field(min_length=1)
    adapter_config: dict[str, Any] | None = None


class ExecutionResultCreate(BaseModel):
    """Payload for one captured entry of an execution run."""

    position: int = Field(ge=0)
    entry_id: uuid.UUID
    prompt: str | None = Field(None, min_length=1)
    response: str | None = None
    error: str | None = None
    latency_ms: float = Field(ge=0)
    prompt_tokens: int | None = Field(default=None, ge=0)
    completion_tokens: int | None = Field(default=None, ge=0)
    adapter_metadata: dict[str, Any] | None = None


class ExecutionRunRequest(BaseModel):
    """Request to execute a stored dataset with a configured adapter."""

    dataset_id: uuid.UUID
    adapter: str = Field(min_length=1)
    adapter_config: dict[str, Any] | None = None


class ExecutionResultRead(BaseModel):
    """Representation of one captured entry of an execution run.

    ``prompt`` is the exact prompt the adapter sent, or ``None`` when
    the invocation failed before a prompt was sent.
    """

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    run_id: uuid.UUID
    position: int
    entry_id: uuid.UUID
    prompt: str | None
    response: str | None
    error: str | None
    latency_ms: float
    prompt_tokens: int | None
    completion_tokens: int | None
    adapter_metadata: dict[str, Any] | None
    created_at: datetime
    updated_at: datetime


class ExecutionRunRead(BaseModel):
    """Summary representation of a stored execution run."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    dataset_id: uuid.UUID
    dataset_name: str
    adapter_name: str
    adapter_config: dict[str, Any] | None
    created_at: datetime
    updated_at: datetime


class ExecutionRunDetail(ExecutionRunRead):
    """A stored execution run together with its captured results."""

    results: list[ExecutionResultRead]

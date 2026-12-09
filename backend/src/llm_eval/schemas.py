"""Pydantic schemas for dataset and dataset entry payloads."""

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

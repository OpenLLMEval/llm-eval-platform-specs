"""SQLAlchemy ORM models for golden datasets and their entries."""

import uuid
from datetime import datetime
from typing import Any

import sqlalchemy as sa
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """Declarative base for all ORM models."""


class Dataset(Base):
    """A curated golden dataset grouping evaluation entries."""

    __tablename__ = "datasets"

    id: Mapped[uuid.UUID] = mapped_column(
        sa.Uuid, primary_key=True, default=uuid.uuid4
    )
    name: Mapped[str] = mapped_column(sa.Text, nullable=False, unique=True)
    description: Mapped[str | None] = mapped_column(sa.Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        server_default=sa.func.now(),
        onupdate=sa.func.now(),
        nullable=False,
    )

    entries: Mapped[list["DatasetEntry"]] = relationship(
        back_populates="dataset",
        cascade="all, delete-orphan",
        order_by="DatasetEntry.position",
    )


class DatasetEntry(Base):
    """A single entry of a golden dataset.

    Field shapes follow the dataset structure from the platform spec:

    - ``user_query`` (required): the user's question or prompt.
    - ``retrieved_context``: the retrieved context / source documents
      attached to the query, as a JSON array.
    - ``expected_answer`` (optional): the reference answer.
    - ``evaluation_criteria``: criteria the execution and metrics stages
      should apply to this entry, as a JSON object.
    """

    __tablename__ = "dataset_entries"
    __table_args__ = (
        sa.UniqueConstraint(
            "dataset_id", "position", name="uq_dataset_entries_dataset_id_position"
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        sa.Uuid, primary_key=True, default=uuid.uuid4
    )
    dataset_id: Mapped[uuid.UUID] = mapped_column(
        sa.ForeignKey("datasets.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    position: Mapped[int] = mapped_column(sa.Integer, nullable=False, default=0)
    user_query: Mapped[str] = mapped_column(sa.Text, nullable=False)
    retrieved_context: Mapped[list[Any] | None] = mapped_column(
        sa.JSON, nullable=True
    )
    expected_answer: Mapped[str | None] = mapped_column(sa.Text, nullable=True)
    evaluation_criteria: Mapped[dict[str, Any] | None] = mapped_column(
        sa.JSON, nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        server_default=sa.func.now(),
        onupdate=sa.func.now(),
        nullable=False,
    )

    dataset: Mapped[Dataset] = relationship(back_populates="entries")


class ExecutionRun(Base):
    """A complete execution run of an adapter over a golden dataset.

    The run records what was executed and how: the dataset (id plus a
    name snapshot, so the run stays readable even if the dataset is
    later renamed — or deleted: the id deliberately carries no
    foreign key, mirroring :class:`ExecutionResult` ``entry_id`, so
    recorded evaluation history survives dataset deletion), the
    adapter name and the (redacted) adapter configuration, and the
    run timestamp. The per-entry captures live in
    :class:`ExecutionResult`.
    """

    __tablename__ = "execution_runs"

    id: Mapped[uuid.UUID] = mapped_column(
        sa.Uuid, primary_key=True, default=uuid.uuid4
    )
    dataset_id: Mapped[uuid.UUID] = mapped_column(
        sa.Uuid, nullable=False, index=True
    )
    dataset_name: Mapped[str] = mapped_column(sa.Text, nullable=False)
    adapter_name: Mapped[str] = mapped_column(sa.Text, nullable=False)
    adapter_config: Mapped[dict[str, Any] | None] = mapped_column(
        sa.JSON, nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        server_default=sa.func.now(),
        onupdate=sa.func.now(),
        nullable=False,
    )

    results: Mapped[list["ExecutionResult"]] = relationship(
        back_populates="run",
        cascade="all, delete-orphan",
        order_by="ExecutionResult.position",
    )


class ExecutionResult(Base):
    """The captured prompt, response, and metadata for one entry.

    A result belongs to one execution run and mirrors its dataset
    entry's position. ``prompt`` is the exact prompt the adapter sent,
    or ``None`` when the invocation failed before a prompt was sent.
    ``response`` holds the application's reply on success, while a
    failed invocation records a generic error marker in ``error``
    instead (the detailed message goes to the service log).
    Latency (milliseconds) is always captured; token usage is stored
    when the adapter can report it (``None`` columns otherwise).
    """

    __tablename__ = "execution_results"
    __table_args__ = (
        sa.UniqueConstraint(
            "run_id", "position", name="uq_execution_results_run_id_position"
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        sa.Uuid, primary_key=True, default=uuid.uuid4
    )
    run_id: Mapped[uuid.UUID] = mapped_column(
        sa.ForeignKey("execution_runs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    position: Mapped[int] = mapped_column(sa.Integer, nullable=False, default=0)
    entry_id: Mapped[uuid.UUID] = mapped_column(
        sa.Uuid, nullable=False
    )
    prompt: Mapped[str | None] = mapped_column(sa.Text, nullable=True)
    response: Mapped[str | None] = mapped_column(sa.Text, nullable=True)
    error: Mapped[str | None] = mapped_column(sa.Text, nullable=True)
    latency_ms: Mapped[float] = mapped_column(sa.Float, nullable=False)
    prompt_tokens: Mapped[int | None] = mapped_column(
        sa.Integer, nullable=True
    )
    completion_tokens: Mapped[int | None] = mapped_column(
        sa.Integer, nullable=True
    )
    adapter_metadata: Mapped[dict[str, Any] | None] = mapped_column(
        sa.JSON, nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        sa.DateTime(timezone=True),
        server_default=sa.func.now(),
        onupdate=sa.func.now(),
        nullable=False,
    )

    run: Mapped[ExecutionRun] = relationship(back_populates="results")

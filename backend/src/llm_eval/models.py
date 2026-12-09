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

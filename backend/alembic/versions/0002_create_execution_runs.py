"""create execution_runs and execution_results tables

Revision ID: 0002_create_execution_runs
Revises: 0001_create_datasets
Create Date: 2026-12-12

"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0002_create_execution_runs"
down_revision: Union[str, None] = "0001_create_datasets"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "execution_runs",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("dataset_id", sa.Uuid(), nullable=False),
        sa.Column("dataset_name", sa.Text(), nullable=False),
        sa.Column("adapter_name", sa.Text(), nullable=False),
        sa.Column("adapter_config", sa.JSON(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        # dataset_id deliberately carries no foreign key: recorded
        # runs are evaluation history and must survive dataset deletion
        # (mirroring execution_results.entry_id below). The dataset is
        # still identified by id plus the denormalized dataset_name
        # snapshot.
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        op.f("ix_execution_runs_dataset_id"),
        "execution_runs",
        ["dataset_id"],
    )
    op.create_table(
        "execution_results",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("run_id", sa.Uuid(), nullable=False),
        sa.Column("position", sa.Integer(), nullable=False),
        sa.Column("entry_id", sa.Uuid(), nullable=False),
        sa.Column("prompt", sa.Text(), nullable=True),
        sa.Column("response", sa.Text(), nullable=True),
        sa.Column("error", sa.Text(), nullable=True),
        sa.Column("latency_ms", sa.Float(), nullable=False),
        sa.Column("prompt_tokens", sa.Integer(), nullable=True),
        sa.Column("completion_tokens", sa.Integer(), nullable=True),
        sa.Column("adapter_metadata", sa.JSON(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(["run_id"], ["execution_runs.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint(
            "run_id", "position", name="uq_execution_results_run_id_position"
        ),
    )
    op.create_index(
        op.f("ix_execution_results_run_id"),
        "execution_results",
        ["run_id"],
    )


def downgrade() -> None:
    op.drop_index(
        op.f("ix_execution_results_run_id"), table_name="execution_results"
    )
    op.drop_table("execution_results")
    op.drop_index(
        op.f("ix_execution_runs_dataset_id"), table_name="execution_runs"
    )
    op.drop_table("execution_runs")

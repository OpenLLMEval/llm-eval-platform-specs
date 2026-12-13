"""Repository (DAO) layer for datasets, dataset entries, and execution runs."""

import uuid
from collections.abc import Sequence

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from .models import Dataset, DatasetEntry, ExecutionResult, ExecutionRun
from .schemas import (
    DatasetCreate,
    DatasetEntryCreate,
    DatasetUpdate,
    ExecutionResultCreate,
    ExecutionRunCreate,
)


class DatasetRepository:
    """Create, fetch, and query golden datasets."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create(self, dataset: DatasetCreate) -> Dataset:
        """Create a new dataset and return the persisted record."""
        record = Dataset(**dataset.model_dump())
        self._session.add(record)
        await self._session.commit()
        await self._session.refresh(record)
        return record

    async def create_with_entries(
        self,
        dataset: DatasetCreate,
        entries: Sequence[DatasetEntryCreate],
    ) -> tuple[Dataset, list[DatasetEntry]]:
        """Create a dataset and all of its entries in one transaction.

        The dataset and its entries are committed atomically, so a
        failure while inserting entries leaves no partially-populated
        dataset row behind. A duplicate dataset name surfaces as
        :class:`sqlalchemy.exc.IntegrityError` from the unique
        constraint on ``datasets.name``; callers translate it into a
        duplicate-name response. Entries get sequential ``position``
        values starting at 0, as the dataset is new.
        """
        record = Dataset(**dataset.model_dump())
        self._session.add(record)
        await self._session.flush()  # assigns the dataset's primary key

        entry_records = [
            DatasetEntry(
                dataset_id=record.id,
                position=index,
                **entry.model_dump(),
            )
            for index, entry in enumerate(entries)
        ]
        self._session.add_all(entry_records)
        await self._session.commit()
        await self._session.refresh(record)
        for entry_record in entry_records:
            await self._session.refresh(entry_record)
        return record, entry_records

    async def get(self, dataset_id: uuid.UUID) -> Dataset | None:
        """Return the dataset with the given id, or None.

        The dataset's entries are eagerly loaded so async callers can
        read them without triggering a lazy load.
        """
        result = await self._session.execute(
            select(Dataset)
            .where(Dataset.id == dataset_id)
            .options(selectinload(Dataset.entries))
        )
        return result.scalar_one_or_none()

    async def get_by_name(self, name: str) -> Dataset | None:
        """Return the dataset with the given unique name, or None."""
        result = await self._session.execute(
            select(Dataset).where(Dataset.name == name)
        )
        return result.scalar_one_or_none()

    async def list(
        self, *, limit: int = 100, offset: int = 0
    ) -> Sequence[Dataset]:
        """List datasets ordered by creation time, with pagination.

        Each dataset's entries are eagerly loaded, ordered by position.
        """
        result = await self._session.execute(
            select(Dataset)
            .options(selectinload(Dataset.entries))
            .order_by(Dataset.created_at, Dataset.name)
            .limit(limit)
            .offset(offset)
        )
        return result.scalars().all()

    async def update(
        self, dataset_id: uuid.UUID, data: DatasetUpdate
    ) -> Dataset | None:
        """Apply a partial update to a dataset.

        Only fields present in ``data`` are changed; a ``name`` that
        collides with another dataset surfaces as
        :class:`sqlalchemy.exc.IntegrityError` from the unique
        constraint on ``datasets.name``. Returns None when the dataset
        does not exist.
        """
        record = await self.get(dataset_id)
        if record is None:
            return None
        for field, value in data.model_dump(exclude_unset=True).items():
            setattr(record, field, value)
        await self._session.commit()
        await self._session.refresh(record)
        return record

    async def delete(self, dataset_id: uuid.UUID) -> bool:
        """Delete the dataset with the given id.

        Returns True when a dataset was removed, False when it did not
        exist. Cascades to the dataset's entries.
        """
        dataset = await self.get(dataset_id)
        if dataset is None:
            return False
        await self._session.delete(dataset)
        await self._session.commit()
        return True


class DatasetEntryRepository:
    """Create, fetch, and query entries of a golden dataset."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create(
        self,
        dataset_id: uuid.UUID,
        *,
        user_query: str,
        retrieved_context: list | None = None,
        expected_answer: str | None = None,
        evaluation_criteria: dict | None = None,
    ) -> DatasetEntry | None:
        """Create an entry in the given dataset.

        Returns None when the dataset does not exist.
        """
        records = await self.create_many(
            dataset_id,
            [
                DatasetEntryCreate(
                    user_query=user_query,
                    retrieved_context=retrieved_context,
                    expected_answer=expected_answer,
                    evaluation_criteria=evaluation_criteria,
                )
            ],
        )
        if records is None:
            return None
        return records[0]

    async def create_many(
        self,
        dataset_id: uuid.UUID,
        entries: Sequence[DatasetEntryCreate],
    ) -> list[DatasetEntry] | None:
        """Create multiple entries in the given dataset, in order.

        Entries are assigned sequential ``position`` values so that
        dataset ordering is stable for downstream consumers. Returns
        None when the dataset does not exist.
        """
        if await self._session.get(Dataset, dataset_id) is None:
            return None

        position = await self._next_position(dataset_id)
        records = [
            DatasetEntry(
                dataset_id=dataset_id,
                position=position + index,
                **entry.model_dump(),
            )
            for index, entry in enumerate(entries)
        ]
        self._session.add_all(records)
        await self._session.commit()
        for record in records:
            await self._session.refresh(record)
        return records

    async def get(self, entry_id: uuid.UUID) -> DatasetEntry | None:
        """Return the entry with the given id, or None."""
        return await self._session.get(DatasetEntry, entry_id)

    async def get_for_dataset(
        self, dataset_id: uuid.UUID, entry_id: uuid.UUID
    ) -> DatasetEntry | None:
        """Return the entry with the given id within the given dataset.

        Returns None when the entry does not exist or belongs to a
        different dataset.
        """
        result = await self._session.execute(
            select(DatasetEntry).where(
                DatasetEntry.dataset_id == dataset_id,
                DatasetEntry.id == entry_id,
            )
        )
        return result.scalar_one_or_none()

    async def update(
        self, entry_id: uuid.UUID, entry: DatasetEntryCreate
    ) -> DatasetEntry | None:
        """Replace an entry's content, keeping its position.

        Returns None when the entry does not exist.
        """
        record = await self._session.get(DatasetEntry, entry_id)
        if record is None:
            return None
        for field, value in entry.model_dump().items():
            setattr(record, field, value)
        await self._session.commit()
        await self._session.refresh(record)
        return record

    async def delete_for_dataset(
        self, dataset_id: uuid.UUID, entry_id: uuid.UUID
    ) -> bool:
        """Delete the entry with the given id from the given dataset.

        Returns True when an entry was removed, False when it did not
        exist in that dataset. Positions of the remaining entries are
        left unchanged, so dataset ordering stays stable.
        """
        record = await self.get_for_dataset(dataset_id, entry_id)
        if record is None:
            return False
        await self._session.delete(record)
        await self._session.commit()
        return True

    async def list_for_dataset(
        self, dataset_id: uuid.UUID, *, limit: int = 100, offset: int = 0
    ) -> Sequence[DatasetEntry]:
        """List the entries of a dataset in insertion order."""
        result = await self._session.execute(
            select(DatasetEntry)
            .where(DatasetEntry.dataset_id == dataset_id)
            .order_by(DatasetEntry.position)
            .limit(limit)
            .offset(offset)
        )
        return result.scalars().all()

    async def _next_position(self, dataset_id: uuid.UUID) -> int:
        result = await self._session.execute(
            select(func.max(DatasetEntry.position)).where(
                DatasetEntry.dataset_id == dataset_id
            )
        )
        current = result.scalar_one_or_none()
        return 0 if current is None else current + 1


class ExecutionRunRepository:
    """Create, fetch, and query recorded execution runs."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create_with_results(
        self,
        run: ExecutionRunCreate,
        results: Sequence[ExecutionResultCreate],
    ) -> tuple[ExecutionRun, list[ExecutionResult]]:
        """Create a run and all of its captured results in one transaction.

        The run and its per-entry captures are committed atomically, so
        a recorded run is always complete: there is never a partially
        recorded execution in the store. Results get sequential
        ``position`` values matching their dataset entry positions.
        """
        run_record = ExecutionRun(**run.model_dump())
        self._session.add(run_record)
        await self._session.flush()  # assigns the run's primary key

        result_records = [
            ExecutionResult(run_id=run_record.id, **result.model_dump())
            for result in results
        ]
        self._session.add_all(result_records)
        await self._session.commit()
        await self._session.refresh(run_record)
        for result_record in result_records:
            await self._session.refresh(result_record)
        return run_record, result_records

    async def get(self, run_id: uuid.UUID) -> ExecutionRun | None:
        """Return the execution run with the given id, or None.

        The run's captured results are eagerly loaded (ordered by
        position) so async callers can read them without triggering a
        lazy load.
        """
        result = await self._session.execute(
            select(ExecutionRun)
            .where(ExecutionRun.id == run_id)
            .options(selectinload(ExecutionRun.results))
        )
        return result.scalar_one_or_none()

    async def list(
        self, *, limit: int = 100, offset: int = 0
    ) -> Sequence[ExecutionRun]:
        """List execution runs ordered by creation time, with pagination.

        Each run's captured results are eagerly loaded, ordered by
        position.
        """
        result = await self._session.execute(
            select(ExecutionRun)
            .options(selectinload(ExecutionRun.results))
            .order_by(ExecutionRun.created_at, ExecutionRun.id)
            .limit(limit)
            .offset(offset)
        )
        return result.scalars().all()

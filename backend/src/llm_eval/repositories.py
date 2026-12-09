"""Repository (DAO) layer for datasets and dataset entries."""

import uuid
from collections.abc import Sequence

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from .models import Dataset, DatasetEntry
from .schemas import DatasetCreate, DatasetEntryCreate

# Number of attempts create_many() makes when a concurrent writer
# claims the same (dataset_id, position) pairs.
_POSITION_ATTEMPTS = 3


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

    async def get(self, dataset_id: uuid.UUID) -> Dataset | None:
        """Return the dataset with the given id, or None."""
        return await self._session.get(Dataset, dataset_id)

    async def get_by_name(self, name: str) -> Dataset | None:
        """Return the dataset with the given unique name, or None."""
        result = await self._session.execute(
            select(Dataset).where(Dataset.name == name)
        )
        return result.scalar_one_or_none()

    async def list(
        self, *, limit: int = 100, offset: int = 0
    ) -> Sequence[Dataset]:
        """List datasets ordered by creation time, with pagination."""
        result = await self._session.execute(
            select(Dataset)
            .order_by(Dataset.created_at, Dataset.name)
            .limit(limit)
            .offset(offset)
        )
        return result.scalars().all()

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
        self, dataset_id: uuid.UUID, entry: DatasetEntryCreate
    ) -> DatasetEntry | None:
        """Create an entry in the given dataset.

        Returns None when the dataset does not exist.
        """
        records = await self.create_many(dataset_id, [entry])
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

        Positions are computed as ``max(position) + 1``. When a
        concurrent writer commits entries for the same dataset between
        the max read and this insert, the ``(dataset_id, position)``
        unique constraint rejects the collision; the insert is then
        retried with freshly computed positions.
        """
        for attempt in range(1, _POSITION_ATTEMPTS + 1):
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
            try:
                await self._session.commit()
            except IntegrityError:
                await self._session.rollback()
                if attempt == _POSITION_ATTEMPTS:
                    raise
                continue
            for record in records:
                await self._session.refresh(record)
            return records
        raise RuntimeError("unreachable: create_many retry loop exhausted")

    async def get(self, entry_id: uuid.UUID) -> DatasetEntry | None:
        """Return the entry with the given id, or None."""
        return await self._session.get(DatasetEntry, entry_id)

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

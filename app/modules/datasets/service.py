"""Dataset upload, versions and previews."""

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.core.db import Database
from app.core.errors import AppError, NotFound
from app.core.schemas import ApiModel
from app.modules.datasets.models import Dataset, DatasetVersion
from app.modules.datasets.parse import DatasetError, parse_dataset, preview_columns
from app.modules.projects.access import require_project
from app.modules.projects.models import Role

PREVIEW_ROWS = 50


class ColumnOut(ApiModel):
    name: str
    type: str
    non_empty: int
    sample: list[str]
    localized_base: str | None


class IssueOut(ApiModel):
    line: int
    column: str | None
    message: str


class DatasetSummary(ApiModel):
    id: uuid.UUID
    project_id: uuid.UUID
    name: str
    current_version: int
    row_count: int
    column_count: int
    issue_count: int
    localized: list[str]
    updated_at: datetime


class DatasetDetail(DatasetSummary):
    columns: list[ColumnOut]
    issues: list[IssueOut]
    preview: list[dict[str, Any]]
    versions: list[dict[str, Any]]
    filename: str


def _summary(dataset: Dataset, version: DatasetVersion) -> DatasetSummary:
    return DatasetSummary(
        id=dataset.id,
        project_id=dataset.project_id,
        name=dataset.name,
        current_version=dataset.current_version,
        row_count=version.row_count,
        column_count=len(version.columns),
        issue_count=len(version.issues),
        localized=list(version.localized),
        updated_at=dataset.updated_at,
    )


async def current_version(session: AsyncSession, dataset_id: uuid.UUID) -> DatasetVersion:
    version = await session.scalar(
        select(DatasetVersion)
        .join(Dataset, Dataset.id == DatasetVersion.dataset_id)
        .where(
            DatasetVersion.dataset_id == dataset_id,
            DatasetVersion.version == Dataset.current_version,
        )
    )
    if version is None:
        raise NotFound("Dataset version")
    return version


def _parse(data: bytes, filename: str, settings: Settings) -> Any:
    if len(data) > settings.dataset_max_bytes:
        raise AppError(
            "DATASET_TOO_LARGE",
            f"Files are limited to {settings.dataset_max_bytes // (1024 * 1024)} MB",
            413,
        )
    if not filename.lower().endswith((".csv", ".json", ".tsv", ".txt")):
        raise AppError("UNSUPPORTED_FILE", "Upload a .csv or .json file", 422)
    try:
        return parse_dataset(
            data,
            filename,
            max_rows=settings.dataset_max_rows,
            max_columns=settings.dataset_max_columns,
        )
    except DatasetError as exc:
        raise AppError("INVALID_DATASET", str(exc), 422) from exc


def _version(
    dataset_id: uuid.UUID, number: int, filename: str, data: bytes, parsed: Any, user_id: uuid.UUID
) -> DatasetVersion:
    return DatasetVersion(
        dataset_id=dataset_id,
        version=number,
        filename=filename[:200],
        size_bytes=len(data),
        row_count=len(parsed.rows),
        columns=preview_columns(parsed.columns),
        localized=parsed.localized,
        rows=parsed.rows,
        issues=[
            {"line": i.line, "column": i.column, "message": i.message} for i in parsed.issues[:500]
        ],
        created_by=user_id,
    )


async def create_dataset(
    db: Database,
    settings: Settings,
    project_id: uuid.UUID,
    name: str,
    filename: str,
    data: bytes,
    user_id: uuid.UUID,
) -> DatasetDetail:
    parsed = _parse(data, filename, settings)
    async with db.session() as session, session.begin():
        await require_project(session, project_id, user_id, Role.EDITOR)
        dataset = Dataset(
            project_id=project_id, name=name.strip()[:120] or filename, current_version=1
        )
        session.add(dataset)
        await session.flush()
        session.add(_version(dataset.id, 1, filename, data, parsed, user_id))
        await session.flush()
        dataset_id = dataset.id
    return await get_dataset(db, dataset_id, user_id)


async def add_version(
    db: Database,
    settings: Settings,
    dataset_id: uuid.UUID,
    filename: str,
    data: bytes,
    user_id: uuid.UUID,
) -> DatasetDetail:
    parsed = _parse(data, filename, settings)
    async with db.session() as session, session.begin():
        dataset = await session.get(Dataset, dataset_id, with_for_update=True)
        if dataset is None:
            raise NotFound("Dataset")
        await require_project(session, dataset.project_id, user_id, Role.EDITOR)
        number = dataset.current_version + 1
        session.add(_version(dataset.id, number, filename, data, parsed, user_id))
        dataset.current_version = number
    return await get_dataset(db, dataset_id, user_id)


async def list_datasets(
    db: Database, project_id: uuid.UUID, user_id: uuid.UUID
) -> list[DatasetSummary]:
    async with db.session() as session:
        await require_project(session, project_id, user_id)
        rows = (
            await session.execute(
                select(Dataset, DatasetVersion)
                .join(
                    DatasetVersion,
                    (DatasetVersion.dataset_id == Dataset.id)
                    & (DatasetVersion.version == Dataset.current_version),
                )
                .where(Dataset.project_id == project_id)
                .order_by(Dataset.created_at)
            )
        ).all()
    return [_summary(d, v) for d, v in rows]


async def get_dataset(db: Database, dataset_id: uuid.UUID, user_id: uuid.UUID) -> DatasetDetail:
    async with db.session() as session:
        dataset = await session.get(Dataset, dataset_id)
        if dataset is None:
            raise NotFound("Dataset")
        await require_project(session, dataset.project_id, user_id)
        version = await current_version(session, dataset_id)
        history = (
            await session.execute(
                select(
                    DatasetVersion.version,
                    DatasetVersion.filename,
                    DatasetVersion.row_count,
                    DatasetVersion.created_at,
                    func.jsonb_array_length(DatasetVersion.issues),
                )
                .where(DatasetVersion.dataset_id == dataset_id)
                .order_by(DatasetVersion.version.desc())
            )
        ).all()
    summary = _summary(dataset, version)
    return DatasetDetail(
        **summary.model_dump(),
        columns=[ColumnOut.model_validate(c) for c in version.columns],
        issues=[IssueOut.model_validate(i) for i in version.issues[:200]],
        preview=version.rows[:PREVIEW_ROWS],
        versions=[
            {
                "version": h[0],
                "filename": h[1],
                "rowCount": h[2],
                "createdAt": h[3].isoformat(),
                "issues": h[4],
            }
            for h in history
        ],
        filename=version.filename,
    )


async def dataset_rows(
    db: Database, dataset_id: uuid.UUID, user_id: uuid.UUID, offset: int, limit: int
) -> list[dict[str, Any]]:
    async with db.session() as session:
        dataset = await session.get(Dataset, dataset_id)
        if dataset is None:
            raise NotFound("Dataset")
        await require_project(session, dataset.project_id, user_id)
        version = await current_version(session, dataset_id)
    return version.rows[offset : offset + limit]

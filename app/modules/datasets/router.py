import uuid
from typing import Annotated, Any

from fastapi import APIRouter, File, Form, Query, UploadFile

from app.core.schemas import ERROR_RESPONSES
from app.modules.auth.deps import AuthUser, DbDep, SettingsDep
from app.modules.datasets import service
from app.modules.datasets.service import DatasetDetail, DatasetSummary

router = APIRouter(tags=["datasets"], responses=ERROR_RESPONSES)


async def _read(upload: UploadFile, limit: int) -> bytes:
    # Read at most limit+1 bytes so an oversized upload is rejected without buffering it all.
    return await upload.read(limit + 1)


@router.get("/projects/{project_id}/datasets", response_model=list[DatasetSummary])
async def list_datasets(project_id: uuid.UUID, user: AuthUser, db: DbDep) -> list[DatasetSummary]:
    return await service.list_datasets(db, project_id, user.id)


@router.post("/projects/{project_id}/datasets", response_model=DatasetDetail, status_code=201)
async def upload_dataset(
    project_id: uuid.UUID,
    user: AuthUser,
    db: DbDep,
    settings: SettingsDep,
    file: Annotated[UploadFile, File(description="CSV (comma, semicolon or tab) or JSON")],
    name: Annotated[str, Form(max_length=120)] = "",
) -> DatasetDetail:
    data = await _read(file, settings.dataset_max_bytes)
    filename = file.filename or "upload.csv"
    return await service.create_dataset(
        db, settings, project_id, name or filename, filename, data, user.id
    )


@router.get("/datasets/{dataset_id}", response_model=DatasetDetail)
async def get_dataset(dataset_id: uuid.UUID, user: AuthUser, db: DbDep) -> DatasetDetail:
    return await service.get_dataset(db, dataset_id, user.id)


@router.post("/datasets/{dataset_id}/versions", response_model=DatasetDetail, status_code=201)
async def upload_version(
    dataset_id: uuid.UUID,
    user: AuthUser,
    db: DbDep,
    settings: SettingsDep,
    file: Annotated[UploadFile, File()],
) -> DatasetDetail:
    data = await _read(file, settings.dataset_max_bytes)
    return await service.add_version(
        db, settings, dataset_id, file.filename or "upload.csv", data, user.id
    )


@router.get("/datasets/{dataset_id}/rows")
async def dataset_rows(
    dataset_id: uuid.UUID,
    user: AuthUser,
    db: DbDep,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
) -> list[dict[str, Any]]:
    return await service.dataset_rows(db, dataset_id, user.id, offset, limit)

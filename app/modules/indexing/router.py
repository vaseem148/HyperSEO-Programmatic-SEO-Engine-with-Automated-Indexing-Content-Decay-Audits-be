import uuid
from typing import Annotated, Any

from fastapi import APIRouter, Query

from app.core.schemas import ERROR_RESPONSES
from app.modules.auth.deps import AuthUser, DbDep, SettingsDep
from app.modules.deps import BoxDep, HttpDep
from app.modules.indexing import service
from app.modules.indexing.service import IndexNowIn, IndexNowOut, InspectIn, InspectOut, QuotaIn

router = APIRouter(tags=["indexing"], responses=ERROR_RESPONSES)


@router.get("/projects/{project_id}/indexing/summary")
async def indexing_summary(
    project_id: uuid.UUID, user: AuthUser, db: DbDep, settings: SettingsDep
) -> dict[str, Any]:
    """Funnel, indexation by template and quality bucket, coverage reasons, time to index,
    URL Inspection quota."""
    return await service.summary(db, settings, project_id, user.id)


@router.get("/projects/{project_id}/indexing/submissions")
async def submissions(
    project_id: uuid.UUID,
    user: AuthUser,
    db: DbDep,
    status: str | None = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> dict[str, Any]:
    return await service.submissions_log(
        db, project_id, user.id, status=status, limit=limit, offset=offset
    )


@router.post("/projects/{project_id}/indexing/indexnow", response_model=IndexNowOut)
async def submit_indexnow(
    project_id: uuid.UUID,
    data: IndexNowIn,
    user: AuthUser,
    db: DbDep,
    settings: SettingsDep,
    http: HttpDep,
) -> IndexNowOut:
    """Submit live URLs whose current content was not submitted yet (deduped by content hash)."""
    return await service.submit_indexnow(db, settings, http, project_id, data.page_ids, user.id)


@router.post("/projects/{project_id}/indexing/inspect", response_model=InspectOut)
async def inspect(
    project_id: uuid.UUID,
    data: InspectIn,
    user: AuthUser,
    db: DbDep,
    settings: SettingsDep,
    box: BoxDep,
    http: HttpDep,
) -> InspectOut:
    """URL Inspection, one quota unit per page; pages over quota are deferred."""
    return await service.inspect_pages(
        db, settings, box, http, project_id, data.page_ids, user_id=user.id
    )


@router.put("/projects/{project_id}/indexing/quota")
async def set_quota(
    project_id: uuid.UUID, data: QuotaIn, user: AuthUser, db: DbDep, settings: SettingsDep
) -> dict[str, object]:
    """Simulated projects only: set today's remaining inspection quota (to demo deferral)."""
    return await service.set_quota_remaining(db, settings, project_id, data.remaining, user.id)


@router.post("/projects/{project_id}/indexing/sitemap")
async def submit_sitemap(
    project_id: uuid.UUID,
    user: AuthUser,
    db: DbDep,
    settings: SettingsDep,
    box: BoxDep,
    http: HttpDep,
) -> dict[str, Any]:
    """Submit the sitemap index through the Search Console API (no deprecated ping)."""
    return await service.submit_sitemap(db, settings, box, http, project_id, user.id)

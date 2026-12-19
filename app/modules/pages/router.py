import uuid
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Query

from app.core.schemas import ERROR_RESPONSES
from app.modules.auth.deps import AuthUser, DbDep, SettingsDep
from app.modules.pages import service
from app.modules.pages.models import PageStatus
from app.modules.pages.service import LinkGraph, PageFilters, PageList

router = APIRouter(tags=["pages"], responses=ERROR_RESPONSES)


@router.get("/projects/{project_id}/pages", response_model=PageList)
async def list_pages(
    project_id: uuid.UUID,
    user: AuthUser,
    db: DbDep,
    status: PageStatus | None = None,
    bucket: Literal["pass", "warn", "fail"] | None = None,
    locale: str | None = None,
    kind: Literal["page", "hub", "home"] | None = None,
    template_id: Annotated[uuid.UUID | None, Query(alias="templateId")] = None,
    index_state: Annotated[str | None, Query(alias="indexState")] = None,
    gate: str | None = None,
    q: Annotated[str | None, Query(max_length=200)] = None,
) -> PageList:
    """Compact rows for the virtualised explorer (up to 20,000; `truncated` says if cut)."""
    filters = PageFilters(
        status=status,
        bucket=bucket,
        locale=locale,
        kind=kind,
        template_id=template_id,
        index_state=index_state,
        gate=gate,
        q=q,
    )
    return await service.list_pages(db, project_id, filters, user.id)


@router.get("/projects/{project_id}/links", response_model=LinkGraph)
async def link_graph(
    project_id: uuid.UUID,
    user: AuthUser,
    db: DbDep,
    locale: Annotated[str, Query(max_length=5)] = "en",
    limit: Annotated[int, Query(ge=10, le=1000)] = 400,
) -> LinkGraph:
    """The internal link graph of one language: page ids and index pairs, small enough to draw."""
    return await service.link_graph(db, project_id, user.id, locale, limit)


@router.get("/pages/{page_id}")
async def page_detail(
    page_id: uuid.UUID, user: AuthUser, db: DbDep, settings: SettingsDep
) -> dict[str, Any]:
    """Content, quality breakdown, links in/out, index timeline and performance of one page."""
    return await service.page_detail(db, settings, page_id, user.id)

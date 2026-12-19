import re
import uuid
from typing import Annotated, Any

from fastapi import APIRouter, Query, Response

from app.core.errors import NotFound
from app.core.schemas import ERROR_RESPONSES
from app.modules.auth.deps import AuthUser, DbDep, SettingsDep
from app.modules.deps import RunnerDep, wake
from app.modules.publishing import service
from app.modules.publishing.service import PublishIn, PublishOut

router = APIRouter(tags=["publishing"], responses=ERROR_RESPONSES)
public = APIRouter(prefix="/public", tags=["public"], responses=ERROR_RESPONSES)

PATH_RE = re.compile(r"^/[^\s]{0,400}$")
XML = "application/xml; charset=utf-8"
CACHE = "public, max-age=60, stale-while-revalidate=600"


@router.post("/projects/{project_id}/publish", response_model=PublishOut)
async def publish(
    project_id: uuid.UUID, data: PublishIn, user: AuthUser, db: DbDep, runner: RunnerDep
) -> PublishOut:
    """Publish drafts: all at once, or drip N per day (hubs first, then by value score). Pages
    failing a quality gate go live as `held` (noindex, not in sitemaps)."""
    result = await service.publish(db, project_id, data, user.id)
    wake(runner)
    return result


@router.post("/projects/{project_id}/unpublish")
async def unpublish(project_id: uuid.UUID, user: AuthUser, db: DbDep) -> dict[str, int]:
    return {"unpublished": await service.unpublish(db, project_id, user.id)}


# ---------------------------------------------------------------------------------------------
# Public (no auth): what the web app renders and what crawlers fetch.


@public.get("/sites/{slug}")
async def site(slug: str, db: DbDep) -> dict[str, Any]:
    async with db.session() as session:
        project = await service.project_by_slug(session, slug)
        return service.site_info(project)


@public.get("/sites/{slug}/page")
async def page(
    slug: str,
    db: DbDep,
    settings: SettingsDep,
    response: Response,
    locale: Annotated[str, Query(pattern="^(en|ar)$")],
    path: Annotated[str, Query(max_length=400)] = "/",
) -> dict[str, Any]:
    """A published page with robots, canonical, reciprocal hreflang and JSON-LD. Drafts are 404,
    removed pages 410."""
    if not PATH_RE.match(path):
        raise NotFound("Page")
    response.headers["Cache-Control"] = CACHE
    return await service.public_page(db, settings, slug, locale, path)


@public.get("/sites/{slug}/sitemap.xml", response_class=Response)
async def sitemap_index(slug: str, db: DbDep, settings: SettingsDep) -> Response:
    body = await service.sitemap_index(db, settings, slug)
    return Response(body, media_type=XML, headers={"Cache-Control": CACHE})


@public.get("/sites/{slug}/sitemaps/pages-{number}.xml", response_class=Response)
async def sitemap_chunk(slug: str, number: int, db: DbDep, settings: SettingsDep) -> Response:
    body = await service.sitemap_chunk(db, settings, slug, number)
    return Response(body, media_type=XML, headers={"Cache-Control": CACHE})


@public.get("/sites/{slug}/robots.txt", response_class=Response)
async def robots(slug: str, db: DbDep, settings: SettingsDep) -> Response:
    body = await service.robots_txt(db, settings, slug)
    return Response(body, media_type="text/plain; charset=utf-8")


@public.get("/indexnow/{key}", response_class=Response)
async def indexnow_key(key: str, db: DbDep) -> Response:
    """Serves the IndexNow key file content (the web app maps `/{key}.txt` here)."""
    if not re.fullmatch(r"[A-Za-z0-9-]{8,128}", key):
        raise NotFound("Key")
    body = await service.indexnow_key_file(db, key)
    return Response(body, media_type="text/plain; charset=utf-8")

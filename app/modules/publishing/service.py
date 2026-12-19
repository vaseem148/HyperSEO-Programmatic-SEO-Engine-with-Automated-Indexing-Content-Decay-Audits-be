"""Publishing: draft -> published/held, drip waves, cache revalidation, sitemaps and the public
page payload the web app renders.

URLs. A simulated (demo) project lives on the web app itself, under
`{WEB_ORIGIN}/site/{slug}/{locale}{path}`. A project with a real domain is canonical at
`https://{domain}/{locale}{path}`. Both locales share the English slug (`/en/villas-for-rent-in-
dubai-marina` and `/ar/villas-for-rent-in-dubai-marina`), so the hreflang pairs are found by path
and an Arabic URL never needs percent-encoding when it is shared or submitted.
"""

import uuid
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Literal

import httpx
import structlog
from pydantic import Field
from sqlalchemy import case, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import Settings
from app.core.db import Database
from app.core.errors import AppError, NotFound
from app.core.jobs import enqueue
from app.core.schemas import ApiModel
from app.engine import seo
from app.modules.pages.models import Page, PageStatus
from app.modules.projects.access import require_project
from app.modules.projects.models import Project, Role
from app.modules.projects.service import brand_of, settings_of

log = structlog.get_logger("publishing")

LIVE = (PageStatus.PUBLISHED, PageStatus.HELD)


# ---------------------------------------------------------------------------------------------
# URLs


def site_base(project: Project, settings: Settings) -> str:
    if project.domain and not project.simulated:
        return f"https://{project.domain}"
    return f"{settings.public_web_url}/site/{project.slug}"


def locale_path(locale: str, path: str) -> str:
    return f"/{locale}" if path == "/" else f"/{locale}{path}"


def public_url(project: Project, settings: Settings, locale: str, path: str) -> str:
    return site_base(project, settings) + locale_path(locale, path)


def live_path(project: Project, locale: str, path: str) -> str:
    """Relative link into the web app (the browser stays on whatever host serves the app)."""
    return f"/site/{project.slug}{locale_path(locale, path)}"


def sitemap_index_url(project: Project, settings: Settings) -> str:
    return f"{site_base(project, settings)}/sitemap.xml"


# ---------------------------------------------------------------------------------------------
# Publish


class PublishIn(ApiModel):
    mode: Literal["all", "drip"] = "all"
    per_day: int | None = Field(default=None, ge=1, le=5000)


class PublishOut(ApiModel):
    published: int
    held: int
    remaining_drafts: int
    mode: str


@dataclass
class WaveResult:
    published: int
    held: int


async def publish_wave(
    session: AsyncSession, project: Project, limit: int | None, now: datetime
) -> WaveResult:
    """Publish drafts: hubs and the home page first, then by value score. Pages that fail a
    quality gate go live as `held`: served with noindex and kept out of sitemaps."""
    order = (
        case((Page.kind == "home", 0), (Page.kind == "hub", 1), else_=2),
        Page.value_score.desc(),
        Page.path,
        Page.locale,
    )
    ids_q = (
        select(Page.id)
        .where(Page.project_id == project.id, Page.status == PageStatus.DRAFT)
        .order_by(*order)
    )
    if limit is not None:
        ids_q = ids_q.limit(limit)
    ids = list((await session.scalars(ids_q)).all())
    if not ids:
        return WaveResult(0, 0)
    result = await session.execute(
        update(Page)
        .where(Page.id.in_(ids))
        .values(
            status=case(
                (Page.bucket == "fail", PageStatus.HELD.value), else_=PageStatus.PUBLISHED.value
            ),
            published_at=now,
            first_published_at=func.coalesce(Page.first_published_at, now),
        )
        .returning(Page.status)
    )
    statuses = [r[0] for r in result.all()]
    return WaveResult(
        published=sum(1 for s in statuses if s == PageStatus.PUBLISHED),
        held=sum(1 for s in statuses if s == PageStatus.HELD),
    )


async def count_drafts(session: AsyncSession, project_id: uuid.UUID) -> int:
    total = await session.scalar(
        select(func.count())
        .select_from(Page)
        .where(Page.project_id == project_id, Page.status == PageStatus.DRAFT)
    )
    return int(total or 0)


async def publish(
    db: Database, project_id: uuid.UUID, data: PublishIn, user_id: uuid.UUID
) -> PublishOut:
    async with db.session() as session, session.begin():
        project, _ = await require_project(session, project_id, user_id, Role.EDITOR, lock=True)
        current = settings_of(project)
        now = project.now()
        if data.mode == "drip":
            # At most one wave per project day: asking again only changes the rate.
            per_day = data.per_day or current.drip_per_day
            today = project.today()
            spent = current.drip_last_day is not None and current.drip_last_day >= today
            current.publish_mode = "drip"
            current.drip_per_day = per_day
            current.drip_last_day = today
            wave = WaveResult(0, 0) if spent else await publish_wave(session, project, per_day, now)
        else:
            current.publish_mode = "all"
            wave = await publish_wave(session, project, None, now)
        project.settings = current.model_dump(mode="json")
        remaining = await count_drafts(session, project.id)
        if wave.published or wave.held:
            await enqueue_after_live_change(session, project, reason="publish")
    return PublishOut(
        published=wave.published, held=wave.held, remaining_drafts=remaining, mode=data.mode
    )


async def drip_due(session: AsyncSession, project: Project, today: date) -> WaveResult:
    """One drip wave per project-clock day (called by the scheduler and the simulation clock)."""
    current = settings_of(project)
    if current.publish_mode != "drip":
        return WaveResult(0, 0)
    if current.drip_last_day is not None and current.drip_last_day >= today:
        return WaveResult(0, 0)
    wave = await publish_wave(session, project, current.drip_per_day, project.now())
    current.drip_last_day = today
    if not await count_drafts(session, project.id):
        current.publish_mode = "all"
    project.settings = current.model_dump(mode="json")
    if wave.published or wave.held:
        await enqueue_after_live_change(session, project, reason="drip")
    return wave


async def unpublish(db: Database, project_id: uuid.UUID, user_id: uuid.UUID) -> int:
    """Take every live page back to draft (demo reset; real sites would rarely do this)."""
    async with db.session() as session, session.begin():
        project, _ = await require_project(session, project_id, user_id, Role.OWNER, lock=True)
        result = await session.execute(
            update(Page)
            .where(Page.project_id == project.id, Page.status.in_(LIVE))
            .values(status=PageStatus.DRAFT)
        )
        await enqueue_after_live_change(session, project, reason="unpublish")
        return int(result.rowcount or 0)  # type: ignore[attr-defined]


async def enqueue_after_live_change(session: AsyncSession, project: Project, reason: str) -> None:
    """Live pages changed: refresh the web cache and tell search engines (IndexNow)."""
    await enqueue(
        session,
        "revalidate",
        {"projectId": str(project.id), "reason": reason},
        project_id=project.id,
        dedupe_key=f"revalidate:{project.id}",
    )
    if settings_of(project).indexnow_auto:
        await enqueue(
            session,
            "indexnow_sync",
            {"projectId": str(project.id), "reason": reason},
            project_id=project.id,
            dedupe_key=f"indexnow:{project.id}",
        )


async def revalidate(
    settings: Settings, slug: str, client: httpx.AsyncClient | None = None
) -> bool:
    """Ask the web app to drop its cached copies of this site (Next.js `revalidateTag`)."""
    if not settings.web_revalidate_url or not settings.revalidate_secret:
        return False
    url = f"{settings.web_revalidate_url.rstrip('/')}/site/{slug}/revalidate"
    own = client is None
    http = client or httpx.AsyncClient(timeout=10)
    try:
        response = await http.post(url, headers={"x-revalidate-secret": settings.revalidate_secret})
        ok = response.status_code < 300
        if not ok:
            log.warning("revalidate_failed", slug=slug, status=response.status_code)
        return ok
    except httpx.HTTPError as exc:
        log.warning("revalidate_error", slug=slug, error=str(exc))
        return False
    finally:
        if own:
            await http.aclose()


# ---------------------------------------------------------------------------------------------
# Public site payloads


async def project_by_slug(session: AsyncSession, slug: str) -> Project:
    project = await session.scalar(select(Project).where(Project.slug == slug))
    if project is None:
        raise NotFound("Site")
    return project


def site_info(project: Project) -> dict[str, Any]:
    brand = brand_of(project)
    return {
        "slug": project.slug,
        "name": project.name,
        "nameAr": project.name_ar or project.name,
        "locales": list(project.locales),
        "simulated": project.simulated,
        "brand": brand.model_dump(by_alias=True),
    }


async def public_page(
    db: Database, settings: Settings, slug: str, locale: str, path: str
) -> dict[str, Any]:
    async with db.session() as session:
        project = await project_by_slug(session, slug)
        if locale not in project.locales:
            raise NotFound("Page")
        page = await session.scalar(
            select(Page).where(
                Page.project_id == project.id, Page.locale == locale, Page.path == path
            )
        )
        if page is None or page.status == PageStatus.DRAFT:
            raise NotFound("Page")
        if page.status == PageStatus.GONE:
            raise AppError("GONE", "This page has been removed", 410)
        link_paths = set(page.links_out or []) | {
            c["path"] for c in page.content.get("breadcrumbs", [])
        }
        live_links = set(
            (
                await session.scalars(
                    select(Page.path).where(
                        Page.project_id == project.id,
                        Page.locale == locale,
                        Page.status == PageStatus.PUBLISHED,
                        Page.path.in_(link_paths),
                    )
                )
            ).all()
        )
        siblings = (
            await session.execute(
                select(Page.locale, Page.status).where(
                    Page.project_id == project.id, Page.path == path
                )
            )
        ).all()
    return build_public_page(project, settings, page, live_links, siblings)


def build_public_page(
    project: Project,
    settings: Settings,
    page: Page,
    live_links: set[str],
    siblings: Any,
) -> dict[str, Any]:
    content = page.content
    locale = page.locale
    indexable = page.status == PageStatus.PUBLISHED
    canonical = public_url(project, settings, locale, page.path)

    def href(path: str) -> str:
        return live_path(project, locale, path)

    sections = []
    for section in content.get("sections", []):
        out = dict(section)
        if "links" in section:
            links = [
                {**link, "href": href(link["path"])}
                for link in section["links"]
                if link["path"] in live_links
            ]
            if not links:
                continue
            out["links"] = links
        if section.get("kind") == "cta" and str(section.get("href", "")).startswith("/"):
            out["href"] = href(section["href"])
        sections.append(out)
    crumbs = [
        {**c, "href": href(c["path"])}
        for c in content.get("breadcrumbs", [])
        if c["path"] in live_links or c["path"] == page.path
    ]

    alternates: list[dict[str, str]] = []
    if indexable:
        urls = {
            loc: public_url(project, settings, loc, page.path)
            for loc, status in siblings
            if status == PageStatus.PUBLISHED and loc in project.locales
        }
        alternates = [{"hreflang": a.hreflang, "href": a.href} for a in seo.alternates_for(urls)]
    other_locales = [
        {"locale": loc, "href": live_path(project, loc, page.path)}
        for loc, status in siblings
        if loc != locale and status in LIVE
    ]

    json_ld: list[dict[str, Any]] = []
    if len(crumbs) > 1:
        json_ld.append(
            seo.breadcrumb_list(
                [(c["name"], public_url(project, settings, locale, c["path"])) for c in crumbs]
            )
        )
    for section in sections:
        if section.get("kind") == "faq" and section.get("items"):
            json_ld.append(seo.faq_page([(i["q"], _plain(i["a"])) for i in section["items"]]))
        if page.kind in ("hub", "home") and section.get("kind") == "links":
            json_ld.append(
                seo.item_list(
                    section.get("title") or content.get("h1", ""),
                    [
                        (link["title"], public_url(project, settings, locale, link["path"]))
                        for link in section["links"]
                    ],
                )
            )
    brand = brand_of(project)
    place = content.get("place")
    if page.kind == "page" and brand.vertical == "services":
        json_ld.append(
            seo.service(
                content.get("h1", ""),
                place["name"] if place else page.area_name,
                project.name_ar if locale == "ar" and project.name_ar else project.name,
                canonical,
            )
        )
    elif place and page.kind in ("page", "hub"):
        json_ld.append(seo.place(place["name"], place["lat"], place["lng"], canonical))

    return {
        "site": site_info(project),
        "page": {
            "locale": locale,
            "dir": "rtl" if locale == "ar" else "ltr",
            "path": page.path,
            "kind": page.kind,
            "status": page.status.value,
            "robots": "index,follow" if indexable else "noindex,follow",
            "title": content.get("title", page.title),
            "meta": content.get("meta", ""),
            "h1": content.get("h1", page.title),
            "breadcrumbs": crumbs,
            "sections": sections,
            "facts": content.get("facts", {}),
            "place": place,
            "canonical": canonical,
            "alternates": alternates,
            "otherLocales": other_locales,
            "jsonLd": json_ld,
            "lastmod": page.lastmod.isoformat(),
            "homeHref": live_path(project, locale, "/"),
        },
    }


def _plain(html: str) -> str:
    from app.engine.textutil import strip_tags

    return " ".join(strip_tags(html).split())


# ---------------------------------------------------------------------------------------------
# Sitemaps and robots


def _chunk_size(project: Project) -> int:
    return max(100, min(settings_of(project).sitemap_chunk_size, seo.MAX_URLS_PER_SITEMAP))


async def indexable_count(session: AsyncSession, project_id: uuid.UUID) -> int:
    total = await session.scalar(
        select(func.count())
        .select_from(Page)
        .where(Page.project_id == project_id, Page.status == PageStatus.PUBLISHED)
    )
    return int(total or 0)


async def sitemap_index(db: Database, settings: Settings, slug: str) -> str:
    async with db.session() as session:
        project = await project_by_slug(session, slug)
        size = _chunk_size(project)
        rows = (
            await session.execute(
                select(Page.lastmod)
                .where(Page.project_id == project.id, Page.status == PageStatus.PUBLISHED)
                .order_by(Page.path, Page.locale)
            )
        ).all()
    base = site_base(project, settings)
    entries: list[tuple[str, datetime | None]] = []
    for n in range(seo.chunk_count(len(rows), size)):
        chunk = rows[n * size : (n + 1) * size]
        last = max((r[0] for r in chunk), default=None)
        entries.append((f"{base}/sitemaps/pages-{n + 1}.xml", last))
    return seo.render_index(entries)


async def sitemap_chunk(db: Database, settings: Settings, slug: str, number: int) -> str:
    async with db.session() as session:
        project = await project_by_slug(session, slug)
        size = _chunk_size(project)
        if number < 1:
            raise NotFound("Sitemap")
        rows = (
            await session.execute(
                select(Page.locale, Page.path, Page.lastmod)
                .where(Page.project_id == project.id, Page.status == PageStatus.PUBLISHED)
                .order_by(Page.path, Page.locale)
                .offset((number - 1) * size)
                .limit(size)
            )
        ).all()
        if not rows and number > 1:
            raise NotFound("Sitemap")
        paths = sorted({r[1] for r in rows})
        group_rows = (
            await session.execute(
                select(Page.locale, Page.path).where(
                    Page.project_id == project.id,
                    Page.status == PageStatus.PUBLISHED,
                    Page.path.in_(paths),
                )
            )
        ).all()
    groups: dict[str, dict[str, str]] = {}
    for loc, path in group_rows:
        groups.setdefault(path, {})[loc] = public_url(project, settings, loc, path)
    urls = [
        seo.SitemapUrl(
            loc=public_url(project, settings, loc, path),
            lastmod=lastmod,
            alternates=seo.alternates_for(groups.get(path, {})),
        )
        for loc, path, lastmod in rows
    ]
    return seo.render_urlset(urls)


async def robots_txt(db: Database, settings: Settings, slug: str) -> str:
    async with db.session() as session:
        project = await project_by_slug(session, slug)
    return seo.render_robots(sitemap_index_url(project, settings))


async def indexnow_key_file(db: Database, key: str) -> str:
    async with db.session() as session:
        found = await session.scalar(
            select(Project.indexnow_key).where(Project.indexnow_key == key)
        )
    if found is None:
        raise NotFound("Key")
    return found

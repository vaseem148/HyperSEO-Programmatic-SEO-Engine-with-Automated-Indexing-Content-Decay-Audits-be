"""Demo data: three users, one workspace, two fictional simulated projects with ~16 months of
history (publishing, indexing timelines, search metrics, decay scenarios and refresh tasks).

Everything goes through the real code paths (dataset parser, template validation, generation,
publishing, the simulator, the decay detector); only timestamps are backdated so the history
exists on first start. Prices are illustrative demo data, not market data.
"""

import random
import time
import uuid
from collections import defaultdict
from datetime import UTC, date, datetime, timedelta
from typing import Any

import asyncpg
import structlog
from sqlalchemy import delete, func, select, text, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.ai.features import fallback_recommendation
from app.core.config import Settings
from app.core.db import Database
from app.core.security import hash_password
from app.modules.audits.models import DecayFinding, RefreshTask, TaskStatus
from app.modules.audits.service import advance_tasks, run_audit
from app.modules.auth.models import User
from app.modules.datasets.service import create_dataset
from app.modules.indexing.models import IndexState, PageIndex
from app.modules.indexing.states import transition
from app.modules.pages.generation import run_generation
from app.modules.pages.models import Page, PageRevision, PageStatus
from app.modules.projects.models import Membership, Project, Role, Workspace
from app.modules.projects.schemas import ProjectSettings
from app.modules.search.models import SimScenario
from app.modules.templates.service import TemplateCreate, create_template
from app.seed import data
from app.sim.clock import sync_metrics
from app.sim.service import apply_sim_index, at_day, expected_daily_clicks, load_sim_pages

log = structlog.get_logger("seed")

DEMO_PASSWORD = "Demo@123"
DEMO_USERS = [
    ("owner@hyperseo.demo", "Layla Haddad", "#2563eb", Role.OWNER),
    ("editor@hyperseo.demo", "Omar Farouk", "#16a34a", Role.EDITOR),
    ("viewer@hyperseo.demo", "Sara Nasser", "#d97706", Role.VIEWER),
]
HISTORY_DAYS = 480
WORKSPACE = "HyperSEO Demo"
UNFINISHED = "HyperSEO Demo (unfinished)"  # its name until everything in it exists
SEED_LOCK = 4006


async def seed_if_empty(db: Database, settings: Settings) -> bool:
    """Fill an empty database. A seed that was cut off, for example by Ctrl+C, starts over."""
    guard = await asyncpg.connect(db.urls.asyncpg)
    try:
        # Held until this connection closes: a second instance waits here, then finds the data.
        await guard.execute("SELECT pg_advisory_lock($1)", SEED_LOCK)
        await _remove_unfinished(db)
        async with db.session() as session:
            if await session.scalar(select(func.count()).select_from(User)):
                return False
        started = time.perf_counter()
        await seed(db, settings)
        log.info("seed_done", seconds=round(time.perf_counter() - started, 1))
        return True
    finally:
        await guard.close()


async def _remove_unfinished(db: Database) -> None:
    async with db.session() as session, session.begin():
        removed = await session.scalars(
            delete(Workspace).where(Workspace.name == UNFINISHED).returning(Workspace.id)
        )
        if removed.all():
            emails = [email for email, *_ in DEMO_USERS]
            await session.execute(delete(User).where(User.email.in_(emails)))
            log.warning("unfinished_seed_removed")


async def seed(
    db: Database, settings: Settings, *, history_days: int = HISTORY_DAYS
) -> dict[str, Any]:
    password = hash_password(DEMO_PASSWORD, settings)
    async with db.session() as session, session.begin():
        workspace = Workspace(name=UNFINISHED)
        session.add(workspace)
        await session.flush()
        ids: dict[Role, uuid.UUID] = {}
        for email, name, color, role in DEMO_USERS:
            user = User(email=email, name=name, password_hash=password, color=color, is_demo=True)
            session.add(user)
            await session.flush()
            session.add(Membership(workspace_id=workspace.id, user_id=user.id, role=role))
            ids[role] = user.id
        workspace_id = workspace.id
    owner = ids[Role.OWNER]
    realty = await seed_real_estate(db, settings, workspace_id, owner, history_days)
    services = await seed_services(db, settings, workspace_id, owner, history_days)
    async with db.session() as session, session.begin():
        await session.execute(
            update(Workspace).where(Workspace.id == workspace_id).values(name=WORKSPACE)
        )
    return {"workspaceId": str(workspace_id), "projects": [str(realty), str(services)]}


async def _project(
    db: Database,
    workspace_id: uuid.UUID,
    *,
    slug: str,
    name: str,
    name_ar: str,
    brand: dict[str, Any],
    glossary: list[dict[str, str]],
    chunk: int,
    domain: str,
) -> uuid.UUID:
    settings = ProjectSettings(sitemap_chunk_size=chunk)
    async with db.session() as session, session.begin():
        project = Project(
            id=uuid.uuid5(uuid.NAMESPACE_URL, f"hyperseo:{slug}"),
            workspace_id=workspace_id,
            slug=slug,
            name=name,
            name_ar=name_ar,
            domain=domain,  # reserved .example TLD: real IndexNow refuses it
            locales=["en", "ar"],
            brand=brand,
            settings=settings.model_dump(mode="json"),
            glossary=glossary,
            simulated=True,
            clock_offset_days=0,
            indexnow_key=uuid.uuid4().hex,
            sim={"seed": random.Random(slug).randint(1, 2**31 - 1)},
        )
        session.add(project)
        await session.flush()
        return project.id


async def seed_real_estate(
    db: Database, settings: Settings, workspace_id: uuid.UUID, owner: uuid.UUID, history_days: int
) -> uuid.UUID:
    today = datetime.now(UTC).date()
    project_id = await _project(
        db,
        workspace_id,
        slug="qamar-keys",
        name="Qamar Keys Realty",
        name_ar="قمر كيز العقارية",
        brand={
            "color": "#0f766e",
            "tagline_en": "Dubai homes, compared by the numbers",
            "tagline_ar": "منازل دبي مقارنةً بالأرقام",
            "phone": "+971 4 000 0000",
            "vertical": "real_estate",
        },
        glossary=data.GLOSSARY_REAL_ESTATE,
        chunk=150,
        domain="qamarkeys.example",
    )
    rows = data.real_estate_rows(today)
    dataset = await create_dataset(
        db,
        settings,
        project_id,
        "Dubai communities (illustrative)",
        "communities.csv",
        data.to_csv(rows),
        owner,
    )
    template = await create_template(
        db,
        project_id,
        TemplateCreate(
            name="Property type x deal x community",
            dataset_id=dataset.id,
            library_key="real_estate_listing",
        ),
        owner,
    )
    await run_generation(db, settings, template.id, user_id=owner)
    await backdate_and_publish(
        db, project_id, today - timedelta(days=history_days), settings.public_web_url
    )
    as_of = today - timedelta(days=3)
    await add_scenarios(db, project_id, as_of, vertical="real_estate")
    await finish_history(db, project_id, as_of)
    return project_id


async def seed_services(
    db: Database, settings: Settings, workspace_id: uuid.UUID, owner: uuid.UUID, history_days: int
) -> uuid.UUID:
    today = datetime.now(UTC).date()
    project_id = await _project(
        db,
        workspace_id,
        slug="sahm-services",
        name="Sahm Home Services",
        name_ar="سهم للخدمات المنزلية",
        brand={
            "color": "#7c3aed",
            "tagline_en": "Vetted technicians across Dubai, same-day slots",
            "tagline_ar": "فنيون موثوقون في أنحاء دبي ومواعيد في نفس اليوم",
            "phone": "+971 4 000 0001",
            "vertical": "services",
        },
        glossary=data.GLOSSARY_SERVICES,
        chunk=200,
        domain="sahmservices.example",
    )
    services = await create_dataset(
        db,
        settings,
        project_id,
        "Services",
        "services.csv",
        data.to_csv(data.service_rows()),
        owner,
    )
    areas = await create_dataset(
        db,
        settings,
        project_id,
        "Service areas",
        "areas.json",
        data.to_json(data.area_rows()),
        owner,
    )
    template = await create_template(
        db,
        project_id,
        TemplateCreate(
            name="Service x area",
            dataset_id=services.id,
            join_dataset_id=areas.id,
            filter_expr='service_key != "pool-cleaning" or has_villas',
            library_key="services_area",
        ),
        owner,
    )
    await run_generation(db, settings, template.id, user_id=owner)
    await backdate_and_publish(
        db, project_id, today - timedelta(days=history_days - 30), settings.public_web_url
    )
    as_of = today - timedelta(days=3)
    await add_scenarios(db, project_id, as_of, vertical="services")
    await finish_history(db, project_id, as_of)
    return project_id


# ---------------------------------------------------------------------------------------------
# History


async def backdate_and_publish(
    db: Database, project_id: uuid.UUID, start: date, base_url: str
) -> None:
    """Publish everything as if it went live over ~6 weeks starting at `start` (hubs first,
    then by value), with IndexNow submissions on the publish day."""
    async with db.session() as session, session.begin():
        project = await session.get(Project, project_id)
        assert project is not None
        pages = (
            (
                await session.execute(
                    select(Page)
                    .where(Page.project_id == project_id)
                    .order_by(Page.kind.desc(), Page.value_score.desc(), Page.path, Page.locale)
                )
            )
            .scalars()
            .all()
        )
        per_day = max(10, len(pages) // 40)
        for i, page in enumerate(pages):
            day = start if page.kind != "page" else start + timedelta(days=1 + i // per_day)
            when = at_day(day, f"{page.id}:publish")
            page.status = PageStatus.HELD if page.bucket == "fail" else PageStatus.PUBLISHED
            page.published_at = when
            page.first_published_at = when
            page.lastmod = when
        await session.flush()
        await session.execute(
            update(PageRevision)
            .where(PageRevision.page_id == Page.id, Page.project_id == project_id)
            .values(created_at=Page.first_published_at)
        )
        for page in pages:
            state = PageIndex(
                page_id=page.id,
                project_id=project_id,
                state=IndexState.DISCOVERED,
                discovered_at=page.first_published_at,
                updated_at=page.first_published_at,
            )
            session.add(state)
            if page.status == PageStatus.PUBLISHED:
                assert page.first_published_at is not None
                at = page.first_published_at + timedelta(minutes=5)
                event = transition(
                    state, IndexState.SUBMITTED, reason="IndexNow", source="indexnow", at=at
                )
                if event is not None:
                    session.add(event)
        await session.execute(
            text(
                """
                INSERT INTO index_events (project_id, page_id, from_state, to_state, reason,
                                          source, occurred_at)
                SELECT project_id, page_id, NULL, 'discovered',
                       'Published: in sitemap / linked internally', 'publish', discovered_at
                  FROM index_states WHERE project_id = :p
                """
            ),
            {"p": project_id},
        )
        await session.execute(
            text(
                """
                INSERT INTO indexnow_submissions (project_id, page_id, url, content_hash, batch_id,
                    provider, status, http_status, attempts, created_at, sent_at)
                SELECT p.project_id, p.id,
                       :base || '/' || p.locale || CASE WHEN p.path = '/' THEN '' ELSE p.path END,
                       p.content_hash, :batch, 'simulated', 'sent', 200, 1,
                       p.first_published_at + interval '5 minutes',
                       p.first_published_at + interval '5 minutes'
                  FROM pages p WHERE p.project_id = :p AND p.status = 'published'
                """
            ),
            {"p": project_id, "batch": uuid.uuid4(), "base": f"{base_url}/site/{project.slug}"},
        )
        await apply_sim_index(session, project, project.today())


async def _candidates(session: AsyncSession, project: Project, as_of: date) -> list[Page]:
    """Indexed pages with measurable traffic (>= ~3 clicks/day expected), busiest first and
    round-robin over page types so scenarios do not pile up on one type."""
    sims, _ = await load_sim_pages(session, project)
    expected = {s.key: expected_daily_clicks(s, as_of) for s in sims if s.index_day is not None}
    pages = (
        await session.scalars(
            select(Page).where(
                Page.project_id == project.id,
                Page.kind == "page",
                Page.status == PageStatus.PUBLISHED,
                Page.bucket == "pass",
            )
        )
    ).all()
    groups: dict[str, list[Page]] = defaultdict(list)
    for page in pages:
        if expected.get(str(page.id), 0.0) >= 3.0:
            groups[page.type_key or ""].append(page)
    for members in groups.values():
        members.sort(key=lambda p: (-expected[str(p.id)], p.path, p.locale))
    out: list[Page] = []
    for rank in range(max((len(g) for g in groups.values()), default=0)):
        out.extend(groups[key][rank] for key in sorted(groups) if rank < len(groups[key]))
    return out


async def add_scenarios(db: Database, project_id: uuid.UUID, as_of: date, *, vertical: str) -> None:
    """Ground-truth decay scenarios on high-traffic pages (labels for the detector evaluation)."""
    async with db.session() as session, session.begin():
        project = await session.get(Project, project_id)
        assert project is not None
        rng = random.Random(f"{project.slug}:scenarios")
        pool = await _candidates(session, project, as_of)
        en = [p for p in pool if p.locale == "en"]
        ar = [p for p in pool if p.locale == "ar"]
        used: set[uuid.UUID] = set()

        def take(source: list[Page], predicate: Any = None) -> Page | None:
            for page in source:
                if page.id in used or (predicate and not predicate(page)):
                    continue
                used.add(page.id)
                return page
            return None

        def add(page: Page | None, kind: str, start: date, magnitude: float, **params: Any) -> None:
            if page is None:
                return
            partner = params.pop("partner", None)
            session.add(
                SimScenario(
                    project_id=project_id,
                    page_id=page.id,
                    kind=kind,
                    start_day=start,
                    magnitude=magnitude,
                    partner_page_id=partner.id if partner else None,
                    params=params,
                )
            )

        def recent() -> date:
            return as_of - timedelta(days=rng.randint(26, 33))

        stale_names = {n.lower() for n in data.STALE_COMMUNITIES}

        def is_stale(p: Page) -> bool:
            return (p.area_name or "").lower() in stale_names

        def fresh(p: Page) -> bool:
            return not is_stale(p)

        plan: list[tuple[str, int]] = (
            [
                ("ranking_loss", 3),
                ("ctr_loss", 3),
                ("demand_drop", 2),
                ("seasonal_demand", 2),
                ("cannibalization", 2),
                ("stale_data", 3),
                ("recovered", 2),
            ]
            if vertical == "real_estate"
            else [
                ("ranking_loss", 2),
                ("ctr_loss", 2),
                ("demand_drop", 1),
                ("seasonal_demand", 1),
                ("cannibalization", 2),
                ("recovered", 1),
            ]
        )
        for kind, count in plan:
            for n in range(count):
                source = ar if (n == count - 1 and count > 1 and kind != "cannibalization") else en
                if kind == "stale_data":
                    page = take(source, is_stale) or take(en, is_stale)
                    add(page, kind, as_of - timedelta(days=125), rng.uniform(4.5, 6.0))
                elif kind == "ranking_loss":
                    add(take(source, fresh), kind, recent(), rng.uniform(4.0, 7.0))
                elif kind in {"ctr_loss", "demand_drop"}:
                    add(take(source, fresh), kind, recent(), rng.uniform(0.4, 0.55))
                elif kind == "seasonal_demand":
                    page = take(source, fresh)
                    start = recent()
                    m = rng.uniform(0.35, 0.5)
                    add(page, kind, start, m)
                    last_year = start - timedelta(days=364)
                    add(
                        page,
                        kind,
                        last_year,
                        m,
                        history=True,
                        refreshDay=(last_year + timedelta(days=42)).toordinal(),
                        recovers=True,
                    )
                elif kind == "cannibalization":
                    victim = take(en, fresh)
                    if victim is None:
                        continue
                    partner = next(
                        (
                            p
                            for p in pool
                            if p.id not in used
                            and p.locale == victim.locale
                            and p.type_key == victim.type_key
                            and p.area_key != victim.area_key
                        ),
                        None,
                    )
                    if partner is None:
                        continue
                    used.add(partner.id)
                    add(victim, kind, recent(), rng.uniform(0.6, 0.8), partner=partner)
                elif kind == "recovered":
                    page = take(source, fresh)
                    start = as_of - timedelta(days=150)
                    add(
                        page,
                        kind,
                        start,
                        rng.uniform(4.0, 6.0),
                        refreshDay=(as_of - timedelta(days=95)).toordinal(),
                        recovers=True,
                        refreshedAt=(as_of - timedelta(days=95)).isoformat(),
                    )
        # A demand drop that was "refreshed" anyway (content changes cannot fix demand).
        page = take(en, fresh)
        add(
            page,
            "demand_drop",
            as_of - timedelta(days=150),
            0.45,
            refreshDay=(as_of - timedelta(days=90)).toordinal(),
            recovers=False,
            refreshedAt=(as_of - timedelta(days=90)).isoformat(),
        )
        # A market-wide slowdown for the whole cohort (not a page problem): the detector's
        # cohort control should not flag these pages.
        shocks = []
        if vertical == "real_estate":
            for cohort in {f"{p.template_id}:{loc}" for p in pool for loc in ("en", "ar")}:
                shocks.append(
                    {
                        "cohort": cohort,
                        "startDay": (as_of - timedelta(days=38)).toordinal(),
                        "factor": 0.68,
                        "rampDays": 10,
                    }
                )
        project.sim = {**(project.sim or {}), "shocks": shocks}


async def finish_history(db: Database, project_id: uuid.UUID, as_of: date) -> None:
    await sync_metrics(db, project_id)
    async with db.session() as session, session.begin():
        project = await session.get(Project, project_id)
        assert project is not None
        scenarios = (
            (
                await session.execute(
                    select(SimScenario).where(
                        SimScenario.project_id == project_id,
                        SimScenario.params["refreshedAt"].astext.is_not(None),
                    )
                )
            )
            .scalars()
            .all()
        )
        for scenario in scenarios:
            refreshed = date.fromisoformat(scenario.params["refreshedAt"])
            created = at_day(refreshed - timedelta(days=4), f"{scenario.page_id}:task")
            session.add(
                RefreshTask(
                    project_id=project_id,
                    page_id=scenario.page_id,
                    diagnosis="ranking_loss" if scenario.kind == "recovered" else scenario.kind,
                    status=TaskStatus.MONITORING,
                    recommendations=None,
                    recommendation_source="fallback",
                    notes="Seeded: refreshed earlier in the simulated history",
                    refreshed_at=at_day(refreshed, f"{scenario.page_id}:refresh"),
                    created_at=created,
                )
            )
    await advance_tasks(db, project_id)
    await run_audit(db, project_id)
    # Open tasks for the two highest-priority actionable findings, with rule-based plans.
    async with db.session() as session, session.begin():
        project = await session.get(Project, project_id)
        assert project is not None
        findings = (
            (
                await session.execute(
                    select(DecayFinding)
                    .where(
                        DecayFinding.project_id == project_id,
                        DecayFinding.diagnosis.in_(
                            ["ranking_loss", "ctr_loss", "stale_data", "cannibalization"]
                        ),
                    )
                    .order_by(DecayFinding.priority.desc())
                    .limit(2)
                )
            )
            .scalars()
            .all()
        )
        for finding in findings:
            page = await session.get(Page, finding.page_id)
            assert page is not None
            exists = await session.scalar(
                select(RefreshTask.id).where(RefreshTask.page_id == page.id)
            )
            if exists:
                continue
            session.add(
                RefreshTask(
                    project_id=project_id,
                    page_id=page.id,
                    finding_id=finding.id,
                    diagnosis=finding.diagnosis,
                    status=TaskStatus.OPEN,
                    recommendations=fallback_recommendation(project, page, finding),
                    recommendation_source="fallback",
                )
            )
    log.info("seed_project_done", project_id=str(project_id), as_of=as_of.isoformat())

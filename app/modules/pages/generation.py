"""Generation job: plan pages in memory, then write only what changed, in batches.

Concurrency: the job takes `pg_advisory_xact_lock` on the template (and on the project, because
hubs and structural gates are shared by every template), so two runs never interleave. The API
also dedupes the job itself (one queued/running generate job per template), so ten clicks on
"Generate" become one job.

Idempotency: pages are keyed by (project, locale, path). The upsert only touches a row when its
content hash differs (or the page was gone); only then does the revision number go up, a revision
row get written and `lastmod` move. A second run over unchanged data writes zero revisions.
"""

import asyncio
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import structlog
from sqlalchemy import case, select, text, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.core import metrics
from app.core.config import Settings
from app.core.db import Database
from app.core.errors import NotFound
from app.core.jobs import enqueue
from app.engine.pipeline import (
    ExistingPage,
    GenerationPlan,
    PageDraft,
    TemplateInput,
    plan_generation,
)
from app.engine.quality import Gate
from app.engine.spec import TemplateSpec
from app.modules.pages.models import GenerationRun, Page, PageRevision, PageStatus
from app.modules.projects.models import Project
from app.modules.templates.models import Template, TemplateVersion
from app.modules.templates.service import project_context, template_rows

log = structlog.get_logger("generation")

JOB_KIND = "generate"
Progress = Callable[[int, str], Awaitable[None]]


@dataclass
class ExistingRow:
    id: uuid.UUID
    content_hash: str
    status: PageStatus
    revision: int
    template_id: uuid.UUID | None
    kind: str
    derived: tuple[Any, ...]


def lock_key(kind: str, value: uuid.UUID) -> str:
    return f"hyperseo:{kind}:{value}"


async def advisory_lock(session: AsyncSession, key: str) -> None:
    await session.execute(text("SELECT pg_advisory_xact_lock(hashtextextended(:k, 0))"), {"k": key})


def _gates_from(quality: dict[str, Any]) -> list[Gate]:
    return [
        Gate(
            gate=g["gate"],
            status=g["status"],
            value=g.get("value"),
            threshold=g.get("threshold", ""),
            message=g.get("message", ""),
        )
        for g in quality.get("gates", [])
    ]


async def load_others(
    session: AsyncSession, project_id: uuid.UUID, template_id: uuid.UUID
) -> list[ExistingPage]:
    rows = (
        await session.execute(
            select(Page).where(
                Page.project_id == project_id,
                Page.kind == "page",
                Page.template_id != template_id,
                Page.status != PageStatus.GONE,
            )
        )
    ).scalars()
    return [
        ExistingPage(
            template_id=str(p.template_id) if p.template_id else None,
            locale=p.locale,
            path=p.path,
            kind=p.kind,
            title=p.title,
            h1=str((p.content or {}).get("h1") or p.title),
            meta=str((p.content or {}).get("meta") or ""),
            keyword_norm=p.keyword_norm,
            area_key=p.area_key,
            area_name=p.area_name,
            type_key=p.type_key,
            type_name=p.type_name,
            lat=p.lat,
            lng=p.lng,
            value_score=p.value_score,
            links_out=list(p.links_out or []),
            gates=_gates_from(p.quality or {}),
            held=p.bucket == "fail",
        )
        for p in rows
    ]


def diff_counts(plan: GenerationPlan, existing: dict[tuple[str, str], str]) -> dict[str, int]:
    planned = {(p.locale, p.path): p.content_hash for p in plan.pages}
    new = sum(1 for key in planned if key not in existing)
    changed = sum(1 for key, h in planned.items() if key in existing and existing[key] != h)
    unchanged = sum(1 for key, h in planned.items() if existing.get(key) == h)
    gone = sum(1 for key in existing if key not in planned)
    return {"new": new, "changed": changed, "unchanged": unchanged, "gone": gone}


def _derived(
    status: PageStatus,
    quality: dict[str, Any],
    depth: int | None,
    inlinks: int,
    pagerank: float,
    links_out: list[str],
) -> tuple[Any, ...]:
    return (status.value, quality, depth, inlinks, round(pagerank, 7), tuple(links_out))


def next_status(current: PageStatus | None, held: bool) -> PageStatus:
    """Status after a generation run. Live pages flip between published and held with quality;
    drafts stay drafts until published; a page that comes back after being gone is a draft."""
    if current is None or current in (PageStatus.DRAFT, PageStatus.GONE):
        return PageStatus.DRAFT
    return PageStatus.HELD if held else PageStatus.PUBLISHED


def _values(
    draft: PageDraft, project_id: uuid.UUID, status: PageStatus, now: datetime
) -> dict[str, Any]:
    return {
        # Deterministic: the same site always gets the same page ids (stable links and history).
        "id": uuid.uuid5(project_id, f"{draft.locale}:{draft.path}"),
        "project_id": project_id,
        "template_id": uuid.UUID(draft.template_id) if draft.template_id else None,
        "kind": draft.kind,
        "locale": draft.locale,
        "path": draft.path,
        "status": status,
        "title": draft.title[:300],
        "content": draft.content,
        "content_hash": draft.content_hash,
        "revision": 1,
        "quality": draft.quality_json(),
        "quality_score": draft.score,
        "bucket": draft.bucket,
        "words": draft.words,
        "unique_ratio": round(draft.unique_ratio, 4),
        "keyword": draft.keyword[:300],
        "keyword_norm": draft.keyword_norm[:300],
        "area_key": draft.area_key,
        "area_name": draft.area_name,
        "type_key": draft.type_key,
        "type_name": draft.type_name,
        "lat": draft.lat,
        "lng": draft.lng,
        "value_score": draft.value_score,
        "links_out": draft.links_out,
        "depth": draft.depth,
        "inlinks": draft.inlinks,
        "pagerank": draft.pagerank,
        "row_index": draft.row_index,
        "lastmod": now,
    }


UPSERT_UPDATE_COLUMNS = (
    "template_id",
    "kind",
    "title",
    "content",
    "content_hash",
    "quality",
    "quality_score",
    "bucket",
    "words",
    "unique_ratio",
    "keyword",
    "keyword_norm",
    "area_key",
    "area_name",
    "type_key",
    "type_name",
    "lat",
    "lng",
    "value_score",
    "links_out",
    "depth",
    "inlinks",
    "pagerank",
    "row_index",
    "lastmod",
    "status",
)


async def upsert_pages(
    session: AsyncSession, rows: list[dict[str, Any]]
) -> list[tuple[uuid.UUID, str, str, int]]:
    """INSERT ... ON CONFLICT (project, locale, path) DO UPDATE, only when the content changed
    (or the page was gone). Returns (id, locale, path, revision) of every row written."""
    if not rows:
        return []
    base = insert(Page).values(rows)
    excluded = base.excluded
    table = Page.__table__.c
    changed = table.content_hash != excluded.content_hash
    set_: dict[str, Any] = {name: excluded[name] for name in UPSERT_UPDATE_COLUMNS}
    set_["revision"] = case((changed, table.revision + 1), else_=table.revision)
    set_["gone_at"] = None
    stmt = base.on_conflict_do_update(
        index_elements=["project_id", "locale", "path"],
        set_=set_,
        where=changed | (table.status == PageStatus.GONE.value),
    ).returning(Page.id, Page.locale, Page.path, Page.revision)
    result = await session.execute(stmt)
    return [(r[0], r[1], r[2], r[3]) for r in result.all()]


async def run_generation(
    db: Database,
    settings: Settings,
    template_id: uuid.UUID,
    *,
    job_id: int | None = None,
    user_id: uuid.UUID | None = None,
    progress: Progress | None = None,
) -> dict[str, Any]:
    started = time.perf_counter()

    async def report(pct: int, message: str) -> None:
        if progress is not None:
            await progress(pct, message)

    async with db.session() as session, session.begin():
        template = await session.get(Template, template_id)
        if template is None:
            raise NotFound("Template")
        await advisory_lock(session, lock_key("template", template.id))
        await advisory_lock(session, lock_key("project", template.project_id))
        await session.refresh(template)
        project = await session.get(Project, template.project_id)
        assert project is not None
        spec_row = await session.scalar(
            select(TemplateVersion.spec).where(
                TemplateVersion.template_id == template.id,
                TemplateVersion.version == template.current_version,
            )
        )
        spec = TemplateSpec.model_validate(spec_row)
        rows, localized, _fields = await template_rows(session, template)
        others = await load_others(session, project.id, template.id)
        existing = await _load_existing(session, project.id)
        await report(15, f"Loaded {len(rows)} rows")

        plan = await asyncio.to_thread(
            plan_generation,
            TemplateInput(str(template.id), spec, rows, localized),
            project_context(project),
            others,
            max_pages=settings.max_pages_per_template,
        )
        await report(50, f"Planned {len(plan.pages)} pages")
        now = project.now()
        stats = await _write(session, settings, project, template, plan, existing, now, report)

        template.last_generated_at = now
        duration = time.perf_counter() - started
        stats.update(
            plan=plan.summary(),
            rowErrors=[
                {"row": e.row, "field": e.field, "message": e.message} for e in plan.row_errors[:50]
            ],
            durationMs=round(duration * 1000),
        )
        session.add(
            GenerationRun(
                project_id=project.id,
                template_id=template.id,
                template_version=template.current_version,
                job_id=job_id,
                status="done",
                stats=stats,
                created_by=user_id,
                finished_at=now,
            )
        )
        live_changed = stats["liveChanged"]
        if live_changed:
            from app.modules.publishing.service import enqueue_after_live_change

            await enqueue_after_live_change(session, project, reason="generation")
    metrics.GENERATION_SECONDS.observe(duration)
    for outcome in ("created", "updated", "unchanged", "gone"):
        metrics.PAGES_GENERATED.labels(outcome).inc(stats[outcome])
    log.info(
        "generation_done",
        template_id=str(template_id),
        **{k: stats[k] for k in ("created", "updated", "unchanged", "gone")},
    )
    return stats


async def _load_existing(
    session: AsyncSession, project_id: uuid.UUID
) -> dict[tuple[str, str], ExistingRow]:
    result = await session.execute(
        select(
            Page.id,
            Page.locale,
            Page.path,
            Page.content_hash,
            Page.status,
            Page.revision,
            Page.template_id,
            Page.kind,
            Page.quality,
            Page.depth,
            Page.inlinks,
            Page.pagerank,
            Page.links_out,
        ).where(Page.project_id == project_id)
    )
    out: dict[tuple[str, str], ExistingRow] = {}
    for r in result.all():
        out[(r.locale, r.path)] = ExistingRow(
            id=r.id,
            content_hash=r.content_hash,
            status=r.status,
            revision=r.revision,
            template_id=r.template_id,
            kind=r.kind,
            derived=_derived(
                r.status, r.quality or {}, r.depth, r.inlinks, r.pagerank, list(r.links_out or [])
            ),
        )
    return out


async def _write(
    session: AsyncSession,
    settings: Settings,
    project: Project,
    template: Template,
    plan: GenerationPlan,
    existing: dict[tuple[str, str], ExistingRow],
    now: datetime,
    report: Progress,
) -> dict[str, Any]:
    drafts = [*plan.pages, *plan.hubs]
    to_write: list[dict[str, Any]] = []
    derived_updates: list[dict[str, Any]] = []
    created = updated = unchanged = resurrected = 0
    live_changed = 0
    for draft in drafts:
        key = (draft.locale, draft.path)
        old = existing.get(key)
        status = next_status(old.status if old else None, draft.held)
        if old is None or old.content_hash != draft.content_hash or old.status == PageStatus.GONE:
            to_write.append(_values(draft, project.id, status, now))
            if old is None:
                created += 1
            elif old.status == PageStatus.GONE:
                resurrected += 1
            else:
                updated += 1
                live_changed += old.status in (PageStatus.PUBLISHED, PageStatus.HELD)
            continue
        unchanged += 1
        quality = draft.quality_json()
        derived = _derived(
            status, quality, draft.depth, draft.inlinks, draft.pagerank, draft.links_out
        )
        if derived != old.derived:
            live_changed += old.status != status
            derived_updates.append(
                {
                    "id": old.id,
                    "status": status,
                    "quality": quality,
                    "quality_score": draft.score,
                    "bucket": draft.bucket,
                    "depth": draft.depth,
                    "inlinks": draft.inlinks,
                    "pagerank": draft.pagerank,
                    "links_out": draft.links_out,
                    "template_id": uuid.UUID(draft.template_id) if draft.template_id else None,
                }
            )

    revisions = 0
    batch_size = max(50, settings.generation_batch_size)
    total_batches = max(1, -(-len(to_write) // batch_size))
    for n, start in enumerate(range(0, len(to_write), batch_size)):
        batch = to_write[start : start + batch_size]
        written = await upsert_pages(session, batch)
        by_key = {(r["locale"], r["path"]): r for r in batch}
        revision_rows = []
        for page_id, locale, path, revision in written:
            old = existing.get((locale, path))
            if old is not None and old.content_hash == by_key[(locale, path)]["content_hash"]:
                continue  # resurrected without a content change: no new revision
            values = by_key[(locale, path)]
            revision_rows.append(
                {
                    "page_id": page_id,
                    "revision": revision,
                    "content_hash": values["content_hash"],
                    "content": values["content"],
                    "created_at": now,
                }
            )
        if revision_rows:
            await session.execute(insert(PageRevision).values(revision_rows))
            revisions += len(revision_rows)
        await report(50 + int(40 * (n + 1) / total_batches), f"Wrote batch {n + 1}/{total_batches}")

    for start in range(0, len(derived_updates), 1000):
        await session.execute(update(Page), derived_updates[start : start + 1000])

    planned = {(d.locale, d.path) for d in drafts}
    gone_ids = [
        row.id
        for key, row in existing.items()
        if key not in planned
        and row.status != PageStatus.GONE
        and (row.template_id == template.id or row.kind in ("hub", "home"))
    ]
    for start in range(0, len(gone_ids), 1000):
        chunk = gone_ids[start : start + 1000]
        await session.execute(
            update(Page).where(Page.id.in_(chunk)).values(status=PageStatus.GONE, gone_at=now)
        )
    gone_set = set(gone_ids)
    live_changed += sum(
        1
        for row in existing.values()
        if row.id in gone_set and row.status in (PageStatus.PUBLISHED, PageStatus.HELD)
    )

    other_updates = []
    for (locale, path), (gates, score, depth, pagerank) in plan.others.items():
        row = existing.get((locale, path))
        if row is None:
            continue
        bucket = (
            "fail"
            if any(g.status == "fail" for g in gates)
            else ("warn" if any(g.status == "warn" for g in gates) else "pass")
        )
        other_updates.append(
            {
                "id": row.id,
                "quality": {
                    "score": score,
                    "bucket": bucket,
                    "gates": [g.to_dict() for g in gates],
                },
                "quality_score": score,
                "bucket": bucket,
                "depth": depth,
                "pagerank": pagerank,
            }
        )
    for start in range(0, len(other_updates), 1000):
        await session.execute(update(Page), other_updates[start : start + 1000])
    await report(95, "Saved")
    return {
        "created": created,
        "updated": updated,
        "unchanged": unchanged,
        "resurrected": resurrected,
        "gone": len(gone_ids),
        "revisions": revisions,
        "held": sum(1 for p in plan.pages if p.held),
        "pages": len(plan.pages),
        "hubs": len(plan.hubs),
        "liveChanged": live_changed,
    }


async def enqueue_generation(
    session: AsyncSession, project_id: uuid.UUID, template_id: uuid.UUID, user_id: uuid.UUID
) -> tuple[int, bool]:
    queued = await enqueue(
        session,
        JOB_KIND,
        {"templateId": str(template_id), "userId": str(user_id)},
        project_id=project_id,
        dedupe_key=f"generate:{template_id}",
        max_attempts=2,
    )
    return queued.id, queued.joined


async def latest_runs(
    session: AsyncSession, template_id: uuid.UUID, limit: int = 10
) -> list[dict[str, Any]]:
    rows = (
        await session.execute(
            select(GenerationRun)
            .where(GenerationRun.template_id == template_id)
            .order_by(GenerationRun.started_at.desc())
            .limit(limit)
        )
    ).scalars()
    return [
        {
            "id": str(r.id),
            "jobId": r.job_id,
            "version": r.template_version,
            "status": r.status,
            "stats": r.stats,
            "startedAt": r.started_at.isoformat(),
        }
        for r in rows
    ]

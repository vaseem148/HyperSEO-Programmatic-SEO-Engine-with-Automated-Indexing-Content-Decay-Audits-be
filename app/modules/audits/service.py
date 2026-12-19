"""Decay audits: load series from Postgres, run the detector, store findings, manage refresh
tasks and measure refresh impact (diff-in-diff)."""

import csv
import io
import uuid
from collections import defaultdict
from datetime import date, timedelta
from typing import Any

import numpy as np
import structlog
from pydantic import Field
from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core import realtime
from app.core.db import Database
from app.core.errors import AppError, NotFound
from app.core.jobs import Enqueued, enqueue
from app.core.schemas import ApiModel
from app.decay.detect import DetectionResult, PageSeries, QueryRow, detect, evaluate
from app.decay.did import LAG, POST, PRE, did, match_controls
from app.modules.audits.models import (
    DecayAudit,
    DecayFinding,
    RefreshTask,
    TaskStatus,
    manual_transitions,
)
from app.modules.indexing.models import IndexState, PageIndex
from app.modules.indexing.states import transition
from app.modules.pages.models import Page, PageStatus
from app.modules.projects.access import require_project
from app.modules.projects.models import Project, Role
from app.modules.projects.service import data_as_of
from app.modules.search.models import PageDaily, PageQueryWeekly, SimScenario
from app.modules.templates.models import Template
from app.sim.core import Scenario, recovery_factor, stable_hash

log = structlog.get_logger("audits")

HISTORY_DAYS = 420
AUDIT_JOB = "decay_audit"
AUDIT_EVERY_DAYS = 7


# ---------------------------------------------------------------------------------------------
# Loading series


async def load_daily(
    session: AsyncSession,
    project_id: uuid.UUID,
    start: date,
    end: date,
    page_ids: list[uuid.UUID] | None = None,
) -> dict[uuid.UUID, tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any]]]:
    n = (end - start).days + 1
    query = select(
        PageDaily.page_id,
        PageDaily.day,
        PageDaily.clicks,
        PageDaily.impressions,
        PageDaily.position_sum,
    ).where(PageDaily.project_id == project_id, PageDaily.day >= start, PageDaily.day <= end)
    if page_ids is not None:
        query = query.where(PageDaily.page_id.in_(page_ids))
    out: dict[uuid.UUID, tuple[Any, Any, Any]] = {}
    for page_id, day, clicks, impressions, position_sum in (await session.execute(query)).all():
        arrays = out.get(page_id)
        if arrays is None:
            arrays = (np.zeros(n), np.zeros(n), np.zeros(n))
            out[page_id] = arrays
        i = (day - start).days
        arrays[0][i] = clicks
        arrays[1][i] = impressions
        arrays[2][i] = position_sum
    return out


def data_age(content: dict[str, Any], as_of: date) -> int | None:
    raw = (content.get("facts") or {}).get("dataAsOf")
    if not raw:
        return None
    try:
        return (as_of - date.fromisoformat(str(raw)[:10])).days
    except ValueError:
        return None


async def load_inputs(
    session: AsyncSession, project: Project, as_of: date
) -> tuple[list[PageSeries], np.ndarray[Any, Any], list[QueryRow], dict[str, Page]]:
    start = as_of - timedelta(days=HISTORY_DAYS - 1)
    pages = {
        str(p.id): p
        for p in (
            await session.execute(
                select(Page).where(
                    Page.project_id == project.id,
                    Page.status == PageStatus.PUBLISHED,
                    Page.kind == "page",
                )
            )
        ).scalars()
    }
    daily = await load_daily(session, project.id, start, as_of)
    type_sizes: dict[tuple[Any, ...], int] = defaultdict(int)
    for page in pages.values():
        type_sizes[(page.template_id, page.type_key, page.locale)] += 1
    series = []
    for key, page in pages.items():
        arrays = daily.get(page.id)
        if arrays is None:
            continue
        series.append(
            PageSeries(
                key=key,
                cohort=cohort_key(page, type_sizes),
                locale=page.locale,
                clicks=arrays[0],
                impressions=arrays[1],
                position_sum=arrays[2],
                data_age_days=data_age(page.content, as_of),
            )
        )
    days = np.arange(start.toordinal(), as_of.toordinal() + 1, dtype=np.int64)
    week_floor = as_of - timedelta(days=as_of.weekday() + 7 * 9)
    query_rows = [
        QueryRow(str(r[0]), r[1].toordinal(), r[2], int(r[3]), int(r[4]))
        for r in (
            await session.execute(
                select(
                    PageQueryWeekly.page_id,
                    PageQueryWeekly.week_start,
                    PageQueryWeekly.query,
                    PageQueryWeekly.clicks,
                    PageQueryWeekly.impressions,
                ).where(
                    PageQueryWeekly.project_id == project.id,
                    PageQueryWeekly.week_start >= week_floor,
                )
            )
        ).all()
    ]
    return series, days, query_rows, pages


MIN_TYPE_COHORT = 8


def cohort_key(page: Page, type_sizes: dict[tuple[Any, ...], int]) -> str:
    """Same template, locale and (when there are enough pages) the same type: a service or a
    property type shares its seasonality and market shocks with its siblings."""
    if (
        page.type_key
        and type_sizes[(page.template_id, page.type_key, page.locale)] >= MIN_TYPE_COHORT
    ):
        return f"{page.template_id}:{page.type_key}:{page.locale}"
    return f"{page.template_id}:{page.locale}"


async def ground_truth(session: AsyncSession, project: Project, as_of: date) -> dict[str, str]:
    """Scenario labels as of `as_of`: active scenarios with a visible effect; refreshed pages
    whose recovery has kicked in count as `recovered` (negatives)."""
    labels: dict[str, str] = {}
    seed = project.sim.get("seed", 0) if project.sim else 0
    rows = (
        await session.execute(select(SimScenario).where(SimScenario.project_id == project.id))
    ).scalars()
    for s in rows:
        if s.start_day.toordinal() > as_of.toordinal() - 14:
            continue
        params = s.params or {}
        if params.get("history"):
            continue  # last year's occurrence of a seasonal pattern
        kind = s.kind
        if kind != "recovered" and params.get("refreshDay") is not None:
            scenario = Scenario(
                str(s.page_id),
                kind,
                s.start_day.toordinal(),
                s.magnitude,
                refresh_day=params.get("refreshDay"),
                recovers=params.get("recovers"),
            )
            fade = recovery_factor(scenario, np.array([as_of.toordinal()]), int(seed))
            if float(fade[0]) < 0.5:
                kind = "recovered"
        labels[str(s.page_id)] = kind
    return labels


# ---------------------------------------------------------------------------------------------
# Running an audit


async def run_audit(db: Database, project_id: uuid.UUID) -> dict[str, Any]:
    async with db.session() as session, session.begin():
        project = await session.get(Project, project_id, with_for_update=True)
        if project is None:
            raise NotFound("Project")
        as_of = data_as_of(project)
        series, days, queries, pages = await load_inputs(session, project, as_of)
        result: DetectionResult = detect(series, days, queries)
        stats: dict[str, Any] = {
            "scanned": result.scanned,
            "eligible": result.eligible,
            "flagged": len(result.findings),
            "lostClicksMonth": round(sum(f.lost_clicks_month for f in result.findings), 1),
            "byDiagnosis": _count_by(result.findings),
        }
        if project.simulated:
            labels = await ground_truth(session, project, as_of)
            stats["evaluation"] = evaluate(result.findings, labels)
            plain = detect(series, days, queries, use_cohort=False)
            stats["evaluationWithoutCohort"] = evaluate(plain.findings, labels)
        audit = DecayAudit(project_id=project.id, as_of=as_of, status="done", stats=stats)
        session.add(audit)
        await session.flush()
        id_by_key = {key: page.id for key, page in pages.items()}
        for f in result.findings:
            session.add(
                DecayFinding(
                    audit_id=audit.id,
                    project_id=project.id,
                    page_id=id_by_key[f.key],
                    diagnosis=f.diagnosis,
                    seasonal=f.seasonal,
                    confidence=f.confidence,
                    lost_clicks_month=f.lost_clicks_month,
                    priority=f.priority,
                    changepoint=date.fromordinal(f.changepoint_day) if f.changepoint_day else None,
                    signals=f.signals,
                    evidence={
                        **f.evidence,
                        "partnerPageId": f.evidence.get("partnerKey"),
                    },
                )
            )
        # Keep the last 8 audits per project.
        old = (
            (
                await session.execute(
                    select(DecayAudit.id)
                    .where(DecayAudit.project_id == project.id)
                    .order_by(DecayAudit.created_at.desc())
                    .offset(8)
                )
            )
            .scalars()
            .all()
        )
        if old:
            await session.execute(delete(DecayAudit).where(DecayAudit.id.in_(old)))
        await realtime.publish(
            session,
            realtime.project_message(
                project.id, {"type": "audit.done", "auditId": str(audit.id), **stats}
            ),
        )
    return {"auditId": str(audit.id), "asOf": as_of.isoformat(), **stats}


def _count_by(findings: Any) -> dict[str, int]:
    out: dict[str, int] = defaultdict(int)
    for f in findings:
        out[f.diagnosis] += 1
    return dict(out)


async def latest_audit(session: AsyncSession, project_id: uuid.UUID) -> DecayAudit | None:
    return await session.scalar(
        select(DecayAudit)
        .where(DecayAudit.project_id == project_id)
        .order_by(DecayAudit.created_at.desc())
        .limit(1)
    )


async def queue_audit(session: AsyncSession, project_id: uuid.UUID) -> Enqueued:
    """Queue an audit job. The button and the weekly schedule share one dedupe key, so a project
    never has two audits queued or running."""
    return await enqueue(
        session,
        AUDIT_JOB,
        {"projectId": str(project_id)},
        project_id=project_id,
        dedupe_key=f"audit:{project_id}",
    )


async def queue_weekly_audits(db: Database) -> int:
    """Queue an audit for every project with a week of new search data since its last one."""
    queued = 0
    async with db.session() as session, session.begin():
        for project in (await session.scalars(select(Project))).all():
            audit = await latest_audit(session, project.id)
            if audit is None or (data_as_of(project) - audit.as_of).days >= AUDIT_EVERY_DAYS:
                queued += not (await queue_audit(session, project.id)).joined
    return queued


def audit_out(audit: DecayAudit | None) -> dict[str, Any] | None:
    if audit is None:
        return None
    return {
        "id": str(audit.id),
        "asOf": audit.as_of.isoformat(),
        "stats": audit.stats,
        "createdAt": audit.created_at.isoformat(),
    }


async def list_findings(
    db: Database, project_id: uuid.UUID, user_id: uuid.UUID, diagnosis: str | None = None
) -> dict[str, Any]:
    async with db.session() as session:
        project, _ = await require_project(session, project_id, user_id)
        audit = await latest_audit(session, project.id)
        if audit is None:
            return {"audit": None, "findings": [], "simulated": project.simulated}
        query = (
            select(DecayFinding, Page.path, Page.locale, Page.title, Template.name)
            .join(Page, Page.id == DecayFinding.page_id)
            .outerjoin(Template, Template.id == Page.template_id)
            .where(DecayFinding.audit_id == audit.id)
            .order_by(DecayFinding.priority.desc())
        )
        if diagnosis:
            query = query.where(DecayFinding.diagnosis == diagnosis)
        rows = (await session.execute(query)).all()
        tasks = {
            t.page_id: t
            for t in (
                await session.execute(
                    select(RefreshTask).where(RefreshTask.project_id == project.id)
                )
            ).scalars()
        }
    return {
        "audit": audit_out(audit),
        "simulated": project.simulated,
        "findings": [
            {
                "id": str(f.id),
                "pageId": str(f.page_id),
                "path": path,
                "locale": locale,
                "title": title,
                "template": template,
                "diagnosis": f.diagnosis,
                "seasonal": f.seasonal,
                "confidence": f.confidence,
                "lostClicksMonth": f.lost_clicks_month,
                "priority": f.priority,
                "changepoint": f.changepoint.isoformat() if f.changepoint else None,
                "last28": f.signals.get("last28"),
                "prev28": f.signals.get("prev28"),
                "task": (
                    {"id": str(tasks[f.page_id].id), "status": tasks[f.page_id].status.value}
                    if f.page_id in tasks
                    else None
                ),
            }
            for f, path, locale, title, template in rows
        ],
    }


async def finding_detail(db: Database, finding_id: uuid.UUID, user_id: uuid.UUID) -> dict[str, Any]:
    async with db.session() as session:
        finding = await session.get(DecayFinding, finding_id)
        if finding is None:
            raise NotFound("Finding")
        project, _ = await require_project(session, finding.project_id, user_id)
        page = await session.get(Page, finding.page_id)
        assert page is not None
        audit = await session.get(DecayAudit, finding.audit_id)
        assert audit is not None
        as_of = audit.as_of
        start = as_of - timedelta(days=179)
        cohort_ids = list(
            (
                await session.scalars(
                    select(Page.id).where(
                        Page.project_id == project.id,
                        Page.template_id == page.template_id,
                        Page.locale == page.locale,
                        Page.status == PageStatus.PUBLISHED,
                    )
                )
            ).all()
        )
        daily = await load_daily(session, project.id, start, as_of, cohort_ids)
        partner = None
        partner_id = finding.evidence.get("partnerPageId")
        if partner_id and finding.diagnosis == "cannibalization":
            other = await session.get(Page, uuid.UUID(partner_id))
            if other is not None:
                partner = {"id": str(other.id), "path": other.path, "title": other.title}
        task = await session.scalar(
            select(RefreshTask)
            .where(RefreshTask.page_id == page.id)
            .order_by(RefreshTask.created_at.desc())
            .limit(1)
        )
    n = 180
    own = daily.get(page.id, (np.zeros(n), np.zeros(n), np.zeros(n)))
    cohort_index = _cohort_index([v[0] for k, v in daily.items() if k != page.id], n)
    signals = finding.signals
    base_window = slice(n - 56, n - 28)
    base_mean = float(own[0][base_window].mean())
    base_index = float(cohort_index[base_window].mean()) or 1.0
    baseline = cohort_index / base_index * base_mean
    smooth = _mean7(own[0])
    series = [
        {
            "day": (start + timedelta(days=i)).isoformat(),
            "clicks": int(own[0][i]),
            "impressions": int(own[1][i]),
            "position": round(own[2][i] / own[1][i], 2) if own[1][i] else None,
            "avg7": round(float(smooth[i]), 2),
            "baseline": round(float(baseline[i]), 2),
        }
        for i in range(n)
    ]
    return {
        "id": str(finding.id),
        "projectId": str(project.id),
        "simulated": project.simulated,
        "page": {
            "id": str(page.id),
            "path": page.path,
            "locale": page.locale,
            "title": page.title,
            "keyword": page.keyword,
            "content": page.content,
        },
        "diagnosis": finding.diagnosis,
        "seasonal": finding.seasonal,
        "confidence": finding.confidence,
        "lostClicksMonth": finding.lost_clicks_month,
        "priority": finding.priority,
        "changepoint": finding.changepoint.isoformat() if finding.changepoint else None,
        "signals": signals,
        "evidence": finding.evidence,
        "partner": partner,
        "asOf": as_of.isoformat(),
        "series": series,
        "task": task_out(task) if task else None,
    }


def _cohort_index(rows: list[np.ndarray[Any, Any]], n: int) -> np.ndarray[Any, Any]:
    usable = [r / r.mean() for r in rows if r.mean() >= 1]
    if len(usable) < 3:
        return np.ones(n)
    median = np.median(np.vstack(usable), axis=0)
    return _mean7(median)


def _mean7(values: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """Centred 7-day average; at the edges it averages the days that exist."""
    window = np.ones(7)
    return np.convolve(values, window, mode="same") / np.convolve(
        np.ones(len(values)), window, mode="same"
    )


# ---------------------------------------------------------------------------------------------
# Refresh tasks


class TaskCreate(ApiModel):
    finding_id: uuid.UUID
    notes: str = Field(default="", max_length=2000)


class TaskUpdate(ApiModel):
    status: TaskStatus | None = None
    notes: str | None = Field(default=None, max_length=2000)


def task_out(task: RefreshTask) -> dict[str, Any]:
    return {
        "id": str(task.id),
        "pageId": str(task.page_id),
        "findingId": str(task.finding_id) if task.finding_id else None,
        "diagnosis": task.diagnosis,
        "status": task.status.value,
        "allowed": sorted(s.value for s in manual_transitions(task.status)),
        "recommendations": task.recommendations,
        "recommendationSource": task.recommendation_source,
        "notes": task.notes,
        "refreshedAt": task.refreshed_at.isoformat() if task.refreshed_at else None,
        "evaluatedAt": task.evaluated_at.isoformat() if task.evaluated_at else None,
        "did": task.did,
        "createdAt": task.created_at.isoformat(),
        "updatedAt": task.updated_at.isoformat() if task.updated_at else None,
    }


async def create_task(
    db: Database, data: TaskCreate, user_id: uuid.UUID, recommender: Any
) -> dict[str, Any]:
    active = RefreshTask.status.not_in([TaskStatus.RECOVERED, TaskStatus.NOT_RECOVERED])
    async with db.session() as session:
        finding = await session.get(DecayFinding, data.finding_id)
        if finding is None:
            raise NotFound("Finding")
        project, _ = await require_project(session, finding.project_id, user_id, Role.EDITOR)
        page = await session.get(Page, finding.page_id)
        assert page is not None
        existing = await session.scalar(
            select(RefreshTask).where(RefreshTask.page_id == page.id, active)
        )
        if existing is not None:
            return task_out(existing)
    # The recommender may call Claude: no transaction or connection is held while it runs.
    recommendations, source = await recommender(project, page, finding)
    async with db.session() as session, session.begin():
        # Lock the page row so two parallel requests cannot both create a task.
        await session.execute(select(Page.id).where(Page.id == page.id).with_for_update())
        existing = await session.scalar(
            select(RefreshTask).where(RefreshTask.page_id == page.id, active)
        )
        if existing is not None:
            return task_out(existing)
        task = RefreshTask(
            project_id=project.id,
            page_id=page.id,
            finding_id=finding.id,
            diagnosis=finding.diagnosis,
            status=TaskStatus.OPEN,
            recommendations=recommendations,
            recommendation_source=source,
            notes=data.notes,
            created_by=user_id,
        )
        session.add(task)
        await session.flush()
        await session.refresh(task)
        return task_out(task)


async def list_tasks(
    db: Database, project_id: uuid.UUID, user_id: uuid.UUID
) -> list[dict[str, Any]]:
    async with db.session() as session:
        project, _ = await require_project(session, project_id, user_id)
        rows = (
            await session.execute(
                select(RefreshTask, Page.path, Page.locale, Page.title)
                .join(Page, Page.id == RefreshTask.page_id)
                .where(RefreshTask.project_id == project.id)
                .order_by(RefreshTask.updated_at.desc())
            )
        ).all()
    return [
        {**task_out(t), "path": path, "locale": locale, "title": title}
        for t, path, locale, title in rows
    ]


async def get_task(db: Database, task_id: uuid.UUID, user_id: uuid.UUID) -> dict[str, Any]:
    async with db.session() as session:
        task = await session.get(RefreshTask, task_id)
        if task is None:
            raise NotFound("Task")
        await require_project(session, task.project_id, user_id)
        page = await session.get(Page, task.page_id)
        out = task_out(task)
        out["page"] = (
            {"id": str(page.id), "path": page.path, "locale": page.locale, "title": page.title}
            if page
            else None
        )
        return out


async def update_task(
    db: Database, task_id: uuid.UUID, data: TaskUpdate, user_id: uuid.UUID
) -> dict[str, Any]:
    async with db.session() as session, session.begin():
        task = await session.get(RefreshTask, task_id, with_for_update=True)
        if task is None:
            raise NotFound("Task")
        project, _ = await require_project(session, task.project_id, user_id, Role.EDITOR)
        if data.notes is not None:
            task.notes = data.notes
        if data.status is not None and data.status != task.status:
            if data.status not in manual_transitions(task.status):
                raise AppError(
                    "INVALID_TRANSITION",
                    f"A task cannot move from {task.status.value} to {data.status.value}",
                    409,
                    {"allowed": sorted(s.value for s in manual_transitions(task.status))},
                )
            task.status = data.status
            if data.status == TaskStatus.REFRESHED:
                await _mark_refreshed(session, project, task)
        task.updated_at = project.now()
        await session.flush()
        return task_out(task)


async def _mark_refreshed(session: AsyncSession, project: Project, task: RefreshTask) -> None:
    now = project.now()
    task.refreshed_at = now
    task.did = None
    task.evaluated_at = None
    if project.simulated:
        # Ground truth: the simulated page reacts to the refresh (recovers with the scenario's
        # success rate). Real pages react to real edits.
        scenarios = (
            await session.execute(
                select(SimScenario).where(
                    SimScenario.page_id == task.page_id, SimScenario.kind != "recovered"
                )
            )
        ).scalars()
        for scenario in scenarios:
            if (scenario.params or {}).get("history"):
                continue
            scenario.params = {**(scenario.params or {}), "refreshDay": now.date().toordinal()}
    state = await session.get(PageIndex, task.page_id, with_for_update=True)
    if state is not None:
        event = transition(
            state, IndexState.SUBMITTED, reason="Refreshed", source="refresh", at=now
        )
        if event is not None:
            session.add(event)


async def advance_tasks(db: Database, project_id: uuid.UUID) -> dict[str, int]:
    """refreshed -> monitoring after the recrawl lag; monitoring -> recovered/not recovered once
    the 28-day post window is complete (diff-in-diff)."""
    moved = evaluated = 0
    async with db.session() as session, session.begin():
        project = await session.get(Project, project_id)
        if project is None:
            return {}
        as_of = data_as_of(project)
        tasks = (
            (
                await session.execute(
                    select(RefreshTask)
                    .where(
                        RefreshTask.project_id == project.id,
                        RefreshTask.status.in_([TaskStatus.REFRESHED, TaskStatus.MONITORING]),
                    )
                    .with_for_update()
                )
            )
            .scalars()
            .all()
        )
        for task in tasks:
            if task.refreshed_at is None:
                continue
            refresh_day = task.refreshed_at.date()
            if task.status == TaskStatus.REFRESHED and as_of >= refresh_day + timedelta(days=LAG):
                task.status = TaskStatus.MONITORING
                task.updated_at = project.now()
                moved += 1
            if task.status == TaskStatus.MONITORING and as_of >= refresh_day + timedelta(
                days=LAG + POST - 1
            ):
                result = await measure_did(session, project, task)
                if result is not None:
                    task.did = result
                    task.status = (
                        TaskStatus.RECOVERED if result["recovered"] else TaskStatus.NOT_RECOVERED
                    )
                    task.evaluated_at = project.now()
                    task.updated_at = project.now()
                    evaluated += 1
    return {"monitoring": moved, "evaluated": evaluated}


async def measure_did(
    session: AsyncSession, project: Project, task: RefreshTask
) -> dict[str, Any] | None:
    assert task.refreshed_at is not None
    page = await session.get(Page, task.page_id)
    if page is None:
        return None
    refresh_day = task.refreshed_at.date()
    start = refresh_day - timedelta(days=PRE)
    end = refresh_day + timedelta(days=LAG + POST - 1)
    touched = set(
        (
            await session.scalars(
                select(RefreshTask.page_id).where(RefreshTask.project_id == project.id)
            )
        ).all()
    )
    touched |= set(
        (
            await session.scalars(
                select(SimScenario.page_id).where(SimScenario.project_id == project.id)
            )
        ).all()
    )
    candidates = [
        pid
        for pid in (
            await session.scalars(
                select(Page.id).where(
                    Page.project_id == project.id,
                    Page.template_id == page.template_id,
                    Page.locale == page.locale,
                    Page.status == PageStatus.PUBLISHED,
                    Page.kind == "page",
                )
            )
        ).all()
        if pid not in touched and pid != page.id
    ]
    daily = await load_daily(session, project.id, start, end, [page.id, *candidates])
    if page.id not in daily:
        return None
    treated = daily[page.id][0]
    pre_controls = {str(k): v[0][:PRE] for k, v in daily.items() if k != page.id}
    chosen = match_controls(treated[:PRE], pre_controls, k=5)
    controls = {key: daily[uuid.UUID(key)][0] for key in chosen}
    labels = [(start + timedelta(days=i)).isoformat() for i in range(PRE + LAG + POST)]
    result = did(treated, controls, day_labels=labels, seed=stable_hash(str(task.id)) % 10_000)
    return result.to_dict() if result else None


# ---------------------------------------------------------------------------------------------
# Evaluation + export


async def evaluation(db: Database, project_id: uuid.UUID, user_id: uuid.UUID) -> dict[str, Any]:
    async with db.session() as session:
        project, _ = await require_project(session, project_id, user_id)
        audit = await latest_audit(session, project.id)
        scenarios = (
            await session.execute(
                select(SimScenario.kind, func.count())
                .where(SimScenario.project_id == project.id)
                .group_by(SimScenario.kind)
            )
        ).all()
    return {
        "simulated": project.simulated,
        "audit": audit_out(audit),
        "scenarios": {k: int(n) for k, n in scenarios},
    }


FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r", "\n")


def csv_safe(value: Any) -> str:
    """Neutralise spreadsheet formula injection (OWASP): prefix risky cells with a quote."""
    text = "" if value is None else str(value)
    if text.startswith(FORMULA_PREFIXES):
        return "'" + text
    return text


async def export_csv(db: Database, project_id: uuid.UUID, user_id: uuid.UUID) -> str:
    data = await list_findings(db, project_id, user_id)
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    header = [
        "priority",
        "diagnosis",
        "seasonal",
        "lost_clicks_month",
        "confidence",
        "locale",
        "path",
        "title",
        "template",
        "changepoint",
        "last28",
        "prev28",
        "task_status",
    ]
    writer.writerow(header)
    for f in data["findings"]:
        writer.writerow(
            [
                csv_safe(f["priority"]),
                csv_safe(f["diagnosis"]),
                csv_safe(f["seasonal"]),
                csv_safe(f["lostClicksMonth"]),
                csv_safe(f["confidence"]),
                csv_safe(f["locale"]),
                csv_safe(f["path"]),
                csv_safe(f["title"]),
                csv_safe(f["template"]),
                csv_safe(f["changepoint"]),
                csv_safe(f["last28"]),
                csv_safe(f["prev28"]),
                csv_safe(f["task"]["status"] if f["task"] else ""),
            ]
        )
    return buffer.getvalue()

"""The demo seed end to end: data sanity, audits against ground truth, tasks with DiD, export."""

import csv
import io
from collections.abc import AsyncIterator

import httpx
import pytest
from fastapi import FastAPI
from sqlalchemy import select, update

from app.core.config import Settings
from app.core.db import Database
from app.core.jobs import JobRunner
from app.modules.audits.models import DecayAudit
from app.modules.audits.service import queue_weekly_audits
from app.modules.indexing.models import IndexNowSubmission, PageIndex
from app.modules.pages.models import Page
from app.seed.runner import DEMO_PASSWORD, seed, seed_if_empty
from app.tasks import register_tasks
from tests.conftest import truncate


@pytest.fixture(scope="module")
async def demo(app: FastAPI, settings: Settings) -> AsyncIterator[httpx.AsyncClient]:
    """Seeded once for the module (10-25 s); these tests only read or add, never reset."""
    db: Database = app.state.db
    await truncate(db)
    await seed(db, settings, history_days=480)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        login = await client.post(
            "/api/auth/login", json={"email": "owner@hyperseo.demo", "password": DEMO_PASSWORD}
        )
        client.headers["authorization"] = f"Bearer {login.json()['accessToken']}"
        yield client
    await truncate(db)


async def _project(client: httpx.AsyncClient, slug: str = "qamar-keys") -> str:
    projects = (await client.get("/api/projects")).json()
    return str(next(p["id"] for p in projects if p["slug"] == slug))


async def test_seed_runs_once_and_creates_two_projects(
    demo: httpx.AsyncClient, app: FastAPI, settings: Settings
) -> None:
    assert not await seed_if_empty(app.state.db, settings)
    projects = (await demo.get("/api/projects")).json()
    assert {p["slug"] for p in projects} == {"qamar-keys", "sahm-services"}
    assert all(p["simulated"] for p in projects)


async def test_history_is_consistent(demo: httpx.AsyncClient, app: FastAPI) -> None:
    async with app.state.db.session() as session:
        rows = (
            await session.execute(
                select(PageIndex, Page.first_published_at, Page.status).join(
                    Page, Page.id == PageIndex.page_id
                )
            )
        ).all()
        providers = set(
            (await session.scalars(select(IndexNowSubmission.provider).distinct())).all()
        )
    assert rows
    for index, published, status in rows:
        assert published is not None
        if index.indexed_at is not None:
            assert index.indexed_at >= published
            assert status in ("published", "gone")
    assert providers == {"simulated"}


@pytest.mark.parametrize("slug", ["qamar-keys", "sahm-services"])
async def test_seeded_scenarios_are_found(demo: httpx.AsyncClient, slug: str) -> None:
    body = (await demo.get(f"/api/projects/{await _project(demo, slug)}/audits/evaluation")).json()
    stats = body["audit"]["stats"]
    result, without = stats["evaluation"], stats["evaluationWithoutCohort"]
    assert result["precision"] >= 0.75, result
    assert result["recall"] >= 0.7, result
    assert without["precision"] < result["precision"]


async def test_weekly_audits_go_through_the_job_queue(
    demo: httpx.AsyncClient, app: FastAPI, settings: Settings
) -> None:
    db: Database = app.state.db
    assert await queue_weekly_audits(db) == 0  # the seed has just audited both projects
    async with db.session() as session, session.begin():
        await session.execute(update(DecayAudit).values(as_of=DecayAudit.as_of - 7))
    assert await queue_weekly_audits(db) == 2
    manual = await demo.post(f"/api/projects/{await _project(demo)}/audits/run")
    assert manual.json()["joined"]  # the button joins the scheduled job
    runner = JobRunner(db)
    register_tasks(runner, db, settings, app.state.box, app.state.http)
    assert await runner.drain() == 2
    assert await queue_weekly_audits(db) == 0


async def test_findings_detail_export_and_tasks(demo: httpx.AsyncClient) -> None:
    project = await _project(demo)
    findings = (await demo.get(f"/api/projects/{project}/audits/findings")).json()["findings"]
    priorities = [f["priority"] for f in findings]
    assert priorities == sorted(priorities, reverse=True)
    detail = (await demo.get(f"/api/findings/{findings[0]['id']}")).json()
    assert len(detail["series"]) == 180
    assert detail["evidence"]

    export = await demo.get(f"/api/projects/{project}/audits/export.csv")
    rows = list(csv.DictReader(io.StringIO(export.text)))
    assert len(rows) == len(findings)
    assert export.headers["content-type"].startswith("text/csv")

    tasks = (await demo.get(f"/api/projects/{project}/tasks")).json()
    measured = [t for t in tasks if t["did"]]
    assert measured
    for task in measured:
        assert task["did"]["ciLow"] <= task["did"]["uplift"] <= task["did"]["ciHigh"]
        assert (task["status"] == "recovered") == task["did"]["recovered"]


async def test_refresh_task_lifecycle_ends_with_a_measured_impact(
    demo: httpx.AsyncClient, app: FastAPI, settings: Settings
) -> None:
    project = await _project(demo, "sahm-services")
    findings = (await demo.get(f"/api/projects/{project}/audits/findings")).json()["findings"]
    finding = next(f for f in findings if not f.get("taskStatus") and not f["seasonal"])
    created = await demo.post("/api/tasks", json={"findingId": finding["id"], "notes": "Fix"})
    task = created.json()
    assert task["recommendationSource"] == "fallback"
    # Without AI only the page's own language is suggested; the other is reported, not invented.
    suggestion = task["recommendations"]
    assert bool(suggestion["titleEn"]) != bool(suggestion["titleAr"])
    assert suggestion["missingLocales"]
    again = (await demo.post("/api/tasks", json={"findingId": finding["id"], "notes": ""})).json()
    assert again["id"] == task["id"]  # one open task per page

    skip = await demo.patch(f"/api/tasks/{task['id']}", json={"status": "recovered"})
    assert skip.status_code == 409
    for status in ("in_progress", "refreshed"):
        moved = await demo.patch(f"/api/tasks/{task['id']}", json={"status": status})
        assert moved.status_code == 200

    runner = JobRunner(app.state.db)
    register_tasks(runner, app.state.db, settings, app.state.box, app.state.http)
    for _ in range(2):
        queued = await demo.post(f"/api/projects/{project}/sim/advance", json={"days": 25})
        await runner.drain()
        job = (await demo.get(f"/api/jobs/{queued.json()['jobId']}")).json()
        assert job["status"] == "done", job["lastError"]
    final = (await demo.get(f"/api/tasks/{task['id']}")).json()
    assert final["status"] in ("recovered", "not_recovered")
    assert final["did"]["controls"]
    assert {p["phase"] for p in final["did"]["series"]} == {"pre", "lag", "post"}


async def test_overview_explains_itself(demo: httpx.AsyncClient) -> None:
    overview = (await demo.get(f"/api/projects/{await _project(demo)}/overview")).json()
    assert overview["pages"]["byStatus"]["published"] > 200
    assert overview["pages"]["byStatus"]["held"] > 0
    assert overview["traffic"]["trend"]

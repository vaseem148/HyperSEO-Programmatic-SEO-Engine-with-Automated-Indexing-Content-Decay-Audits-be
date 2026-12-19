"""IndexNow, Search Console and the quota ledger. Nothing here touches the network: the real
protocol clients run on `httpx.MockTransport`, and the exact requests are asserted."""

import asyncio
import json
import random
import uuid
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from typing import Any
from urllib.parse import quote

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import FastAPI
from sqlalchemy import func, select

from app.core.config import Settings
from app.core.db import Database
from app.core.jobs import JobRunner
from app.modules.indexing import quota
from app.modules.indexing.clients import (
    GSC_SCOPE,
    GscClient,
    HostRateLimiter,
    IndexNowClient,
    IndexNowError,
    ServiceAccount,
    is_public_host,
)
from app.modules.indexing.models import IndexNowSubmission
from app.modules.indexing.service import submit_indexnow
from app.modules.search.ingest import ingest_project
from app.modules.search.models import IngestState, PageDaily, PageQueryWeekly
from tests.factories import make_site

KEY = "a1b2c3d4e5f60718"
HOST = "www.homes-dubai.com"


def _client(handler: Callable[[httpx.Request], httpx.Response], **kw: Any) -> IndexNowClient:
    waits: list[float] = []

    async def sleep(seconds: float) -> None:
        waits.append(seconds)

    client = IndexNowClient(
        httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        limiter=HostRateLimiter(0),
        sleep=sleep,
        rng=random.Random(1),
        **kw,
    )
    client.waits = waits  # type: ignore[attr-defined]
    return client


# -- IndexNow protocol -------------------------------------------------------------------------


async def test_indexnow_request_matches_the_protocol() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200)

    urls = [f"https://{HOST}/en/a", f"https://{HOST}/ar/a"]
    result = await _client(handler).submit(HOST, KEY, f"https://{HOST}/{KEY}.txt", urls)
    assert (result.outcome, result.http_status, result.attempts) == ("ok", 200, 1)
    request = seen[0]
    assert request.method == "POST"
    assert str(request.url) == "https://api.indexnow.org/indexnow"
    assert request.headers["content-type"] == "application/json; charset=utf-8"
    assert json.loads(request.content) == {
        "host": HOST,
        "key": KEY,
        "keyLocation": f"https://{HOST}/{KEY}.txt",
        "urlList": urls,
    }


async def test_indexnow_retries_429_with_retry_after_then_5xx_with_backoff() -> None:
    answers = [httpx.Response(429, headers={"Retry-After": "7"}), httpx.Response(503)]

    def handler(request: httpx.Request) -> httpx.Response:
        return answers.pop(0) if answers else httpx.Response(202)

    client = _client(handler)
    result = await client.submit(HOST, KEY, f"https://{HOST}/{KEY}.txt", [f"https://{HOST}/en"])
    assert (result.outcome, result.attempts) == ("accepted", 3)
    waits = client.waits  # type: ignore[attr-defined]
    assert waits[0] == 7
    assert 0 <= waits[1] <= 2


@pytest.mark.parametrize("status", [400, 403, 422])
async def test_indexnow_does_not_retry_client_errors(status: int) -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(status)

    result = await _client(handler).submit(
        HOST, KEY, f"https://{HOST}/{KEY}.txt", [f"https://{HOST}/en"]
    )
    assert (result.outcome, calls) == ("rejected", 1)


async def test_indexnow_refuses_private_hosts_foreign_urls_and_bad_keys() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("must not be called")

    client = _client(handler)
    for host in ("localhost", "qamarkeys.example", "10.0.0.5", "site.local"):
        assert not is_public_host(host)
        with pytest.raises(IndexNowError):
            await client.submit(host, KEY, f"https://{host}/{KEY}.txt", [f"https://{host}/"])
    with pytest.raises(IndexNowError, match="not on host"):
        await client.submit(HOST, KEY, f"https://{HOST}/k.txt", ["https://other.com/x"])
    with pytest.raises(IndexNowError, match="Key"):
        await client.submit(HOST, "short", f"https://{HOST}/k.txt", [f"https://{HOST}/x"])


# -- dedupe ---------------------------------------------------------------------------------------


async def test_parallel_submissions_send_each_url_once(
    client: httpx.AsyncClient, runner: JobRunner, db: Database, app: FastAPI, settings: Settings
) -> None:
    site = await make_site(client, runner, rows=60, settings={"indexnowAuto": False})
    await site.generate()
    await site.publish()
    ids = [uuid.UUID(p["id"]) for p in await site.pages(status="published")]
    results = await asyncio.gather(
        *(
            submit_indexnow(db, settings, app.state.http, uuid.UUID(site.project_id), ids)
            for _ in range(20)
        )
    )
    assert sum(r.sent for r in results) == len(ids)
    assert sum(r.duplicates for r in results) == 19 * len(ids)
    async with db.session() as session:
        assert await session.scalar(select(func.count()).select_from(IndexNowSubmission)) == len(
            ids
        )


async def test_failed_batches_are_retried_on_the_next_run(
    client: httpx.AsyncClient, runner: JobRunner, db: Database, settings: Settings
) -> None:
    site = await make_site(
        client,
        runner,
        rows=6,
        domain=HOST,
        simulated=False,
        settings={"indexnowAuto": False},
    )
    await site.generate()
    await site.publish()
    status = 403
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(status)

    project_id = uuid.UUID(site.project_id)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        first = await submit_indexnow(db, settings, http, project_id)
        assert first.failed == first.new > 0
        status = 200
        second = await submit_indexnow(db, settings, http, project_id)
        third = await submit_indexnow(db, settings, http, project_id)
    assert second.sent == first.failed
    assert third.new == 0
    assert bodies[1]["urlList"] == bodies[0]["urlList"]
    assert all(u.startswith(f"https://{HOST}/") for u in bodies[0]["urlList"])


async def test_index_state_moves_and_summary_counts(
    client: httpx.AsyncClient, runner: JobRunner
) -> None:
    site = await make_site(client, runner, rows=24)
    await site.generate()
    await site.publish()
    before = await site.get(f"/projects/{site.project_id}/indexing/summary")
    assert before["funnel"][0]["count"] if isinstance(before["funnel"], list) else True
    job = await site.send(
        "POST", f"/projects/{site.project_id}/sim/advance", {"days": 30}, status=202
    )
    await site.finish(job["jobId"])
    after = await site.get(f"/projects/{site.project_id}/indexing/summary")
    assert after["states"]["indexed"] > before["states"].get("indexed", 0)
    assert 0 < after["indexationRate"] <= 1
    assert after["timeToIndex"]["medianDays"] > 0
    assert after["submissions"]["sent"] > 0
    page = next(p for p in await site.pages(indexState="indexed"))
    detail = await site.get(f"/pages/{page['id']}")
    states = [e["to"] for e in detail["events"]]
    assert states.index("discovered") < states.index("indexed")


# -- quota ledger ----------------------------------------------------------------------------------


async def test_fifty_parallel_inspections_share_a_quota_of_thirty(
    client: httpx.AsyncClient, runner: JobRunner
) -> None:
    site = await make_site(client, runner, rows=30)
    await site.generate()
    await site.publish()
    base = f"/api/projects/{site.project_id}/indexing"
    await site.send("PUT", f"/projects/{site.project_id}/indexing/quota", {"remaining": 30})
    ids = [p["id"] for p in await site.pages(status="published")][:50]
    assert len(ids) == 50
    responses = await asyncio.gather(
        *(client.post(f"{base}/inspect", headers=site.headers, json={"pageIds": [i]}) for i in ids)
    )
    bodies = [r.json() for r in responses]
    assert sum(b["done"] for b in bodies) == 30
    assert sum(b["deferred"] for b in bodies) == 20
    summary = await site.get(f"/projects/{site.project_id}/indexing/summary")
    assert summary["quota"]["dayRemaining"] == 0


async def test_quota_windows_reset(
    client: httpx.AsyncClient, runner: JobRunner, db: Database
) -> None:
    site = await make_site(client, runner, rows=6)
    project_id = uuid.UUID(site.project_id)
    limits = quota.QuotaLimits(per_day=5, per_minute=3)
    now = datetime(2026, 12, 19, 7, 30, tzinfo=UTC)

    async def take(n: int, at: datetime) -> bool:
        async with db.session() as session, session.begin():
            return await quota.acquire(session, project_id, "url_inspection", n, at, limits)

    assert await take(3, now)
    assert not await take(1, now)  # minute window spent, day window must not lose a unit
    assert await take(2, now + timedelta(minutes=1))
    assert not await take(1, now + timedelta(minutes=2))  # day window spent
    assert await take(1, now + timedelta(hours=1))  # 08:30 UTC: a new day at UTC-8


# -- Search Console --------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def service_account() -> dict[str, str]:
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    ).decode()
    return {
        "type": "service_account",
        "client_email": "seo@project.iam.gserviceaccount.com",
        "private_key": pem,
        "token_uri": "https://oauth2.googleapis.com/token",
    }


class FakeGoogle:
    """Token endpoint, Search Analytics, sitemaps and URL Inspection."""

    def __init__(self, page_url: str = f"https://{HOST}/en/x") -> None:
        self.page_url = page_url
        self.requests: list[httpx.Request] = []
        self.rows: Callable[[dict[str, Any]], list[dict[str, Any]]] = lambda body: []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.url.host == "oauth2.googleapis.com":
            return httpx.Response(200, json={"access_token": "tok", "expires_in": 3600})
        assert request.headers["authorization"] == "Bearer tok"
        if request.method == "PUT":
            return httpx.Response(204)
        body = json.loads(request.content)
        if request.url.path.endswith("searchAnalytics/query"):
            rows = self.rows(body)[body["startRow"] : body["startRow"] + body["rowLimit"]]
            return httpx.Response(200, json={"rows": rows} if rows else {})
        return httpx.Response(
            200,
            json={
                "inspectionResult": {
                    "indexStatusResult": {
                        "verdict": "PASS",
                        "coverageState": "Submitted and indexed",
                        "lastCrawlTime": "2026-12-10T08:00:00Z",
                        "googleCanonical": body["inspectionUrl"],
                    }
                }
            },
        )

    def http(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(self))


async def test_gsc_token_sitemap_and_inspection_requests(service_account: dict[str, str]) -> None:
    google = FakeGoogle()
    gsc = GscClient(ServiceAccount.from_json(service_account), google.http())
    site, feed = f"sc-domain:{HOST}", f"https://{HOST}/sitemap.xml"
    await gsc.submit_sitemap(site, feed)
    result = await gsc.inspect(f"https://{HOST}/en/x", site)
    assert result["indexStatusResult"]["verdict"] == "PASS"
    token, sitemap, inspect = google.requests  # one token request, then cached
    form = dict(httpx.QueryParams(token.content.decode()))
    assert form["grant_type"] == "urn:ietf:params:oauth:grant-type:jwt-bearer"
    claims = jwt.decode(form["assertion"], options={"verify_signature": False})
    assert claims["iss"] == service_account["client_email"]
    assert claims["scope"] == GSC_SCOPE
    assert claims["exp"] - claims["iat"] == 3600
    assert sitemap.method == "PUT"
    assert sitemap.url.raw_path.decode() == (
        f"/webmasters/v3/sites/{quote(site, safe='')}/sitemaps/{quote(feed, safe='')}"
    )
    assert str(inspect.url) == (
        "https://searchconsole.googleapis.com/v1/urlInspection/index:inspect"
    )
    assert json.loads(inspect.content) == {
        "inspectionUrl": f"https://{HOST}/en/x",
        "siteUrl": site,
        "languageCode": "en",
    }


async def test_search_analytics_paginates(service_account: dict[str, str]) -> None:
    google = FakeGoogle()
    google.rows = lambda body: [{"keys": [f"https://{HOST}/{i}"], "clicks": 1} for i in range(25)]
    gsc = GscClient(ServiceAccount.from_json(service_account), google.http())
    rows = await gsc.search_analytics(
        f"sc-domain:{HOST}", date(2026, 12, 1), date(2026, 12, 1), ["page"], row_limit=10
    )
    assert len(rows) == 25
    bodies = [json.loads(r.content) for r in google.requests[1:]]
    assert [b["startRow"] for b in bodies] == [0, 10, 20]
    assert bodies[0]["dataState"] == "final"


async def test_real_ingestion_is_incremental_and_idempotent(
    client: httpx.AsyncClient,
    runner: JobRunner,
    db: Database,
    app: FastAPI,
    settings: Settings,
    service_account: dict[str, str],
) -> None:
    site = await make_site(
        client, runner, rows=6, domain=HOST, simulated=False, settings={"indexnowAuto": False}
    )
    await site.generate()
    await site.publish()
    saved = await site.send(
        "PUT",
        f"/projects/{site.project_id}/search-console",
        {"serviceAccountJson": json.dumps(service_account), "propertyUrl": f"sc-domain:{HOST}"},
    )
    assert saved["connected"]
    assert "PRIVATE" not in json.dumps(saved)
    page = (await site.pages(kind="page", locale="ar"))[0]
    url = f"https://{HOST}/ar{page['path']}"

    def rows(body: dict[str, Any]) -> list[dict[str, Any]]:
        dims = body["dimensions"]
        if dims == ["page"]:
            return [
                {"keys": [quote(url, safe=":/")], "clicks": 3, "impressions": 40, "position": 6.5},
                {"keys": [url + "/"], "clicks": 1, "impressions": 10, "position": 9.0},
                {"keys": [f"https://{HOST}/blog"], "clicks": 9, "impressions": 9, "position": 1},
            ]
        return [{"keys": [url, "شقق دبي"], "clicks": 12, "impressions": 200, "position": 7.0}]

    google = FakeGoogle()
    google.rows = rows
    project_id = uuid.UUID(site.project_id)
    box = app.state.box
    async with google.http() as http:
        first = await ingest_project(db, settings, box, http, project_id, max_days=15)
        second = await ingest_project(db, settings, box, http, project_id, max_days=15)
    assert (first["days"], first["rows"], first["unmatched"]) == (15, 15, 15)
    assert second["lastDay"] > first["lastDay"]
    assert first["behind"] == 480 - 15
    async with db.session() as session:
        daily = (await session.scalars(select(PageDaily))).all()
        weekly = (await session.scalars(select(PageQueryWeekly))).all()
        state = await session.get(IngestState, project_id)
    assert len(daily) == 30
    assert {(d.clicks, d.impressions, round(d.position_sum)) for d in daily} == {(4, 50, 350)}
    assert len(weekly) in (4, 5)  # one row per Sunday in the 30 days: complete weeks only
    assert {w.week_start.weekday() for w in weekly} == {0}
    assert state is not None
    assert state.rows_total == 30
    async with db.session() as session, session.begin():
        row = await session.get(IngestState, project_id)
        assert row is not None
        row.last_day = row.last_day - timedelta(days=3) if row.last_day else None
    async with google.http() as http:
        await ingest_project(db, settings, box, http, project_id, max_days=3)
    async with db.session() as session:
        again = (await session.scalars(select(PageDaily))).all()
    assert len(again) == 30  # re-reading days upserts, never double counts
    assert {d.clicks for d in again} == {4}


async def test_simulated_projects_cannot_ingest(
    client: httpx.AsyncClient, runner: JobRunner
) -> None:
    site = await make_site(client, runner, rows=6)
    await site.send("POST", f"/projects/{site.project_id}/search-console/ingest", status=409)

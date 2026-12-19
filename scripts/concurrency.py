"""Concurrency checks against a running API (default http://localhost:4006).

    uv run python scripts/concurrency.py

1. 10 parallel "generate" requests join one job; a re-run of unchanged data writes 0 revisions.
2. 20 parallel IndexNow submissions of the same 500 URLs: each URL is submitted exactly once.
3. 50 parallel URL Inspection requests against a remaining quota of 30: exactly 30 run, 20 defer.

It logs in as the demo owner, creates its own throwaway *simulated* project (nothing is sent to
any search engine) and deletes it at the end.
"""

import argparse
import asyncio
import sys
import time
import uuid
from collections.abc import Awaitable, Callable
from functools import partial
from pathlib import Path
from typing import Any

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.seed.data import to_csv
from app.seed.synthetic import property_rows

URLS = 500
QUOTA = 30


class Api:
    def __init__(self, base: str) -> None:
        limits = httpx.Limits(max_connections=60)
        self.http = httpx.AsyncClient(base_url=f"{base}/api", timeout=120, limits=limits)

    async def call(self, method: str, path: str, **kwargs: Any) -> Any:
        response = await self.http.request(method, path, **kwargs)
        if response.status_code >= 400:
            raise SystemExit(f"{method} {path} -> {response.status_code}: {response.text[:300]}")
        return response.json() if response.content else None

    async def wait(self, job_id: int) -> dict[str, Any]:
        while True:
            job: dict[str, Any] = await self.call("GET", f"/jobs/{job_id}")
            if job["status"] == "done":
                return job
            if job["status"] == "dead":
                raise SystemExit(f"job {job_id} failed: {job['lastError']}")
            await asyncio.sleep(0.2)


async def setup(api: Api) -> tuple[str, str]:
    login = await api.call(
        "POST", "/auth/login", json={"email": "owner@hyperseo.demo", "password": "Demo@123"}
    )
    api.http.headers["authorization"] = f"Bearer {login['accessToken']}"
    workspace = (await api.call("GET", "/workspaces"))[0]["id"]
    slug = f"concurrency-{uuid.uuid4().hex[:8]}"
    project = await api.call(
        "POST",
        "/projects",
        json={
            "workspaceId": workspace,
            "slug": slug,
            "name": "Concurrency check",
            "domain": f"{slug}.example",
            "simulated": True,
            "settings": {"indexnowAuto": False},
        },
    )
    dataset = await api.call(
        "POST",
        f"/projects/{project['id']}/datasets",
        data={"name": "Synthetic"},
        files={"file": ("rows.csv", to_csv(property_rows(300)), "text/csv")},
    )
    template = await api.call(
        "POST",
        f"/projects/{project['id']}/templates",
        json={"name": "Listings", "datasetId": dataset["id"], "libraryKey": "real_estate_listing"},
    )
    return project["id"], template["id"]


async def check_generate(api: Api, template: str) -> tuple[bool, str]:
    url = f"/templates/{template}/generate"
    answers = await asyncio.gather(*(api.call("POST", url) for _ in range(10)))
    jobs = {a["jobId"] for a in answers}
    first = [(await api.wait(j))["result"] for j in sorted(jobs)]
    again = (await api.wait((await api.call("POST", url))["jobId"]))["result"]
    ok = (
        len(jobs) == 1
        and sum(a["joined"] for a in answers) == 9
        and first[0]["created"] > 0
        and (again["created"], again["updated"], again["revisions"]) == (0, 0, 0)
    )
    return ok, (
        f"10 requests -> {len(jobs)} job ({first[0]['created']} pages created); "
        f"re-run: {again['created']} created, {again['updated']} updated, "
        f"{again['revisions']} new revisions"
    )


async def check_indexnow(api: Api, project: str) -> tuple[bool, str]:
    await api.call("POST", f"/projects/{project}/publish", json={"mode": "all"})
    listing = await api.call("GET", f"/projects/{project}/pages", params={"status": "published"})
    ids = [row["id"] for row in listing["rows"]][:URLS]
    url = f"/projects/{project}/indexing/indexnow"
    answers = await asyncio.gather(
        *(api.call("POST", url, json={"pageIds": ids}) for _ in range(20))
    )
    sent = sum(a["sent"] for a in answers)
    duplicates = sum(a["duplicates"] for a in answers)
    log = await api.call("GET", f"/projects/{project}/indexing/submissions", params={"limit": 500})
    rows = log["total"]
    urls = {item["url"] for item in log["items"]}
    ok = len(ids) == URLS and sent == rows == len(urls) == URLS and duplicates == 19 * URLS
    return ok, (
        f"20 x {len(ids)} URLs -> {sent} sent, {duplicates} skipped as duplicates, "
        f"{rows} log rows, {len(urls)} distinct URLs (provider: {answers[0]['provider']})"
    )


async def check_quota(api: Api, project: str) -> tuple[bool, str]:
    await api.call("PUT", f"/projects/{project}/indexing/quota", json={"remaining": QUOTA})
    listing = await api.call("GET", f"/projects/{project}/pages", params={"status": "published"})
    ids = [row["id"] for row in listing["rows"]][:50]
    url = f"/projects/{project}/indexing/inspect"
    answers = await asyncio.gather(*(api.call("POST", url, json={"pageIds": [i]}) for i in ids))
    done = sum(a["done"] for a in answers)
    deferred = sum(a["deferred"] for a in answers)
    summary = await api.call("GET", f"/projects/{project}/indexing/summary")
    left = summary["quota"]["dayRemaining"]
    return (done, deferred, left) == (QUOTA, 50 - QUOTA, 0), (
        f"50 inspections, quota {QUOTA} -> {done} ran, {deferred} deferred, {left} left"
    )


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://localhost:4006")
    api = Api(parser.parse_args().base)
    project, template = await setup(api)
    results = []
    try:
        checks: list[tuple[str, Callable[[], Awaitable[tuple[bool, str]]]]] = [
            ("generate", partial(check_generate, api, template)),
            ("indexnow", partial(check_indexnow, api, project)),
            ("quota", partial(check_quota, api, project)),
        ]
        for name, check in checks:
            started = time.perf_counter()
            ok, detail = await check()
            results.append(ok)
            seconds = time.perf_counter() - started
            print(f"{'PASS' if ok else 'FAIL'}  {name:<9} {detail}  [{seconds:.1f}s]")
    finally:
        await api.call("DELETE", f"/projects/{project}")
        await api.http.aclose()
    print(f"\n{sum(results)}/{len(results)} checks passed")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))

"""Generation through the API: idempotency, revisions, gone pages, publishing and public output."""

import asyncio
import json
import xml.etree.ElementTree as ET
from collections import Counter

import httpx
from sqlalchemy import func, select

from app.core.config import Settings
from app.core.db import Database
from app.core.jobs import JobRunner
from app.modules.pages.models import Page, PageRevision
from app.seed.synthetic import property_rows
from tests.factories import make_site

NS = {"s": "http://www.sitemaps.org/schemas/sitemap/0.9", "x": "http://www.w3.org/1999/xhtml"}


async def _count(db: Database, model: type) -> int:
    async with db.session() as session:
        return int(await session.scalar(select(func.count()).select_from(model)) or 0)


async def test_regenerating_unchanged_data_writes_nothing(
    client: httpx.AsyncClient, runner: JobRunner, db: Database
) -> None:
    site = await make_site(client, runner, rows=24)
    first = await site.generate()
    assert first["hubs"] > 0
    assert first["created"] == 48 + first["hubs"]
    pages, revisions = await _count(db, Page), await _count(db, PageRevision)
    second = await site.generate()
    assert (second["created"], second["updated"], second["revisions"]) == (0, 0, 0)
    assert (await _count(db, Page), await _count(db, PageRevision)) == (pages, revisions)


async def test_two_templates_share_hubs_without_flapping(
    client: httpx.AsyncClient, runner: JobRunner, db: Database
) -> None:
    """Hubs list pages of every template. Running the templates in turn must not rewrite them."""
    site = await make_site(client, runner, rows=24)
    guides = await site.send(
        "POST",
        f"/projects/{site.project_id}/templates",
        {
            "name": "Guides",
            "datasetId": site.dataset_id,
            "libraryKey": "area_guide",
            "filterExpr": 'deal == "rent" and property_type_en == "Apartments"',
        },
        status=201,
    )
    await site.generate()
    queued = await site.send("POST", f"/templates/{guides['id']}/generate", status=202)
    await site.finish(queued["jobId"])
    await site.generate()  # settles links to the guides
    for template in (guides["id"], site.template_id, guides["id"]):
        queued = await site.send("POST", f"/templates/{template}/generate", status=202)
        result = await site.finish(queued["jobId"])
        assert (result["created"], result["updated"], result["gone"]) == (0, 0, 0), result


async def test_only_changed_rows_get_a_new_revision_and_lastmod(
    client: httpx.AsyncClient, runner: JobRunner, db: Database
) -> None:
    rows = property_rows(24)
    site = await make_site(client, runner, rows=rows)
    await site.generate()
    async with db.session() as session:
        before = {
            p.id: (p.revision, p.lastmod)
            for p in (await session.scalars(select(Page).where(Page.kind == "page"))).all()
        }
    changed = [dict(r) for r in rows]
    changed[5]["avg_price"] = float(changed[5]["avg_price"]) * 1.1
    await site.upload(changed)
    result = await site.generate()
    assert result["created"] == 0
    assert result["updated"] >= 2  # the EN and AR page (plus hubs/neighbours quoting the price)
    async with db.session() as session:
        after = (await session.scalars(select(Page).where(Page.kind == "page"))).all()
    bumped = [p for p in after if p.revision != before[p.id][0]]
    assert {p.revision for p in bumped} == {2}
    assert any(p.row_index == 5 for p in bumped)
    assert all(p.lastmod == before[p.id][1] for p in after if p not in bumped)
    assert len(bumped) < len(after)


async def test_removed_rows_become_gone_and_come_back(
    client: httpx.AsyncClient, runner: JobRunner
) -> None:
    rows = property_rows(24)
    site = await make_site(client, runner, rows=rows)
    await site.generate()
    await site.publish()
    target = next(
        p for p in await site.pages(locale="en", kind="page") if p["status"] == "published"
    )
    await site.upload(
        [
            r
            for r in rows
            if not target["path"].endswith("-" + r["community_en"].lower().replace(" ", "-"))
        ]
    )
    result = await site.generate()
    assert result["gone"] >= 2
    url = f"/api/public/sites/{site.slug}/page"
    params = {"locale": "en", "path": target["path"]}
    assert (await client.get(url, params=params)).status_code == 410
    sitemap = (await client.get(f"/api/public/sites/{site.slug}/sitemaps/pages-1.xml")).text
    assert f"{target['path']}</loc>" not in sitemap
    await site.upload(rows)
    back = await site.generate()
    assert back["resurrected"] >= 2
    await site.publish()
    assert (await client.get(url, params=params)).status_code == 200


async def test_parallel_generate_requests_join_one_job(
    client: httpx.AsyncClient, runner: JobRunner
) -> None:
    site = await make_site(client, runner, rows=12)
    url = f"/api/templates/{site.template_id}/generate"
    responses = await asyncio.gather(*(client.post(url, headers=site.headers) for _ in range(10)))
    assert {r.status_code for r in responses} == {202}
    assert len({r.json()["jobId"] for r in responses}) == 1
    assert sum(r.json()["joined"] for r in responses) == 9
    assert await runner.drain() == 1


async def test_dry_run_reports_without_writing(
    client: httpx.AsyncClient, runner: JobRunner, db: Database
) -> None:
    rows = property_rows(12)
    rows[0]["avg_price"] = ""
    site = await make_site(client, runner, rows=rows)
    out = await site.send("POST", f"/templates/{site.template_id}/dry-run", {})
    assert out["summary"]["pages"] == 24
    assert out["summary"]["held"] == 2
    assert out["diff"] == {"new": 24, "changed": 0, "unchanged": 0, "gone": 0}
    assert await _count(db, Page) == 0


async def test_preview_shows_both_locales_and_template_errors(
    client: httpx.AsyncClient, runner: JobRunner
) -> None:
    site = await make_site(client, runner, rows=6)
    url = f"/templates/{site.template_id}"
    preview = await site.send("POST", f"{url}/preview", {"rowIndex": 2})
    assert [p["locale"] for p in preview["pages"]] == ["en", "ar"]
    spec = (await site.get(url))["spec"]
    spec["title"]["en"] = "{{ ''.__class__.__mro__ }}"
    broken = await site.send("POST", f"{url}/preview", {"rowIndex": 2, "spec": spec})
    assert broken["issues"]
    assert "title.en" in broken["issues"][0]["field"]
    response = await client.patch(f"/api{url}", headers=site.headers, json={"spec": spec})
    assert response.status_code == 422


# -- publishing --------------------------------------------------------------------------------


async def test_saving_a_changed_template_adds_a_version_that_can_be_loaded_again(
    client: httpx.AsyncClient, runner: JobRunner
) -> None:
    site = await make_site(client, runner, rows=6)
    url = f"/api/templates/{site.template_id}"
    original = (await client.get(url, headers=site.headers)).json()["spec"]
    edited = {**original, "title": {**original["title"], "en": "{{ community }} homes, by price"}}
    for _ in range(2):  # saving the same thing twice is one version, not two
        saved = await client.patch(
            url, headers=site.headers, json={"spec": edited, "note": "Shorter title"}
        )
        assert saved.json()["currentVersion"] == 2
    versions = (await client.get(f"{url}/versions", headers=site.headers)).json()
    assert (versions[0]["version"], versions[0]["note"]) == (2, "Shorter title")
    assert (await client.get(f"{url}/versions/1", headers=site.headers)).json() == original
    assert (await client.get(f"{url}/versions/9", headers=site.headers)).status_code == 404


async def test_held_pages_are_noindex_and_absent_from_sitemaps(
    client: httpx.AsyncClient, runner: JobRunner
) -> None:
    rows = property_rows(30)
    for column in ("avg_price", "price_per_sqft"):
        rows[3][column] = ""
    site = await make_site(client, runner, rows=rows)
    await site.generate()
    out = await site.publish()
    assert out["held"] == 2
    pages = await site.pages()
    held = [p for p in pages if p["status"] == "held"]
    live = {(p["locale"], p["path"]) for p in pages if p["status"] == "published"}
    public = f"/api/public/sites/{site.slug}"

    page = (
        await client.get(
            f"{public}/page", params={"locale": held[0]["locale"], "path": held[0]["path"]}
        )
    ).json()["page"]
    assert page["robots"].startswith("noindex")
    assert page["alternates"] == []

    index = ET.fromstring((await client.get(f"{public}/sitemap.xml")).text)
    locs = []
    for child in index.findall("s:sitemap/s:loc", NS):
        number = (child.text or "").rsplit("pages-", 1)[1]
        urlset = ET.fromstring((await client.get(f"{public}/sitemaps/pages-{number}")).text)
        for entry in urlset.findall("s:url", NS):
            loc = entry.findtext("s:loc", namespaces=NS) or ""
            locs.append(loc)
            links = entry.findall("x:link", NS)
            assert loc in {link.get("href") for link in links}  # self-referencing
    base = f"http://localhost:3006/site/{site.slug}"
    assert len(locs) == len(set(locs)) == len(live)
    assert {u.removeprefix(base + "/")[:2] for u in locs} == {"en", "ar"}
    for p in held:
        assert f"{base}/{p['locale']}{p['path']}" not in locs


async def test_link_graph_matches_the_inlink_counts(
    client: httpx.AsyncClient, runner: JobRunner
) -> None:
    site = await make_site(client, runner, rows=30)
    await site.generate()
    pages = {p["id"]: p for p in await site.pages()}
    graph = await site.get(f"/projects/{site.project_id}/links", locale="ar")
    assert graph["total"] == len(graph["pages"]) == sum(p["locale"] == "ar" for p in pages.values())
    inlinks = Counter(target for _, target in graph["links"])
    for index, page_id in enumerate(graph["pages"]):
        assert pages[page_id]["locale"] == "ar"
        assert pages[page_id]["inlinks"] == inlinks[index]
    small = await site.get(f"/projects/{site.project_id}/links", limit=10)
    assert len(small["pages"]) == 10 < small["total"]
    assert all(source < 10 and target < 10 for source, target in small["links"])


async def test_public_page_has_reciprocal_hreflang_and_parseable_json_ld(
    client: httpx.AsyncClient, runner: JobRunner
) -> None:
    site = await make_site(client, runner, rows=24)
    await site.generate()
    await site.publish()
    page = (await site.pages(locale="en", kind="page", status="published"))[0]
    url = f"/api/public/sites/{site.slug}/page"
    seen = {}
    for locale in ("en", "ar"):
        params = {"locale": locale, "path": page["path"]}
        body = (await client.get(url, params=params)).json()["page"]
        seen[locale] = {a["hreflang"]: a["href"] for a in body["alternates"]}
        assert body["dir"] == ("rtl" if locale == "ar" else "ltr")
        assert seen[locale][locale] == body["canonical"]
        types = {item["@type"] for item in json.loads(json.dumps(body["jsonLd"]))}
        assert {"BreadcrumbList", "FAQPage", "Place"} <= types
    assert seen["en"] == seen["ar"]
    assert seen["en"]["x-default"] == seen["en"]["en"]


async def test_draft_pages_are_not_public_and_robots_lists_the_sitemap(
    client: httpx.AsyncClient, runner: JobRunner
) -> None:
    site = await make_site(client, runner, rows=6)
    await site.generate()
    page = (await site.pages(kind="page"))[0]
    params = {"locale": page["locale"], "path": page["path"]}
    public = f"/api/public/sites/{site.slug}"
    assert (await client.get(f"{public}/page", params=params)).status_code == 404
    robots = (await client.get(f"{public}/robots.txt")).text
    assert f"Sitemap: http://localhost:3006/site/{site.slug}/sitemap.xml" in robots


async def test_drip_publishing_releases_a_wave_per_day(
    client: httpx.AsyncClient, runner: JobRunner
) -> None:
    site = await make_site(client, runner, rows=24)
    await site.generate()
    first = await site.publish(mode="drip", perDay=10)
    assert first["published"] + first["held"] <= 12
    again = await site.publish(mode="drip", perDay=10)
    assert again["published"] == 0  # same project day: the wave is spent
    advance = await site.send(
        "POST", f"/projects/{site.project_id}/sim/advance", {"days": 2}, status=202
    )
    await site.finish(advance["jobId"])
    published = [p for p in await site.pages() if p["status"] == "published"]
    assert len(published) > first["published"]


async def test_revalidation_calls_the_web_app(
    client: httpx.AsyncClient, runner: JobRunner, db: Database, settings: Settings
) -> None:
    from app.modules.publishing.service import revalidate

    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"revalidated": True})

    configured = settings.model_copy(
        update={"web_revalidate_url": "http://web.example", "revalidate_secret": "s3cret"}
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        assert await revalidate(configured, "test-homes", http)
    assert str(seen[0].url) == "http://web.example/site/test-homes/revalidate"
    assert seen[0].headers["x-revalidate-secret"] == "s3cret"

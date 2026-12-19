"""Authentication, roles, workspace isolation, secrets and error shape."""

import json
import uuid

import httpx
from sqlalchemy import text

from app.core.db import Database
from app.core.jobs import JobRunner
from app.modules.projects.models import ProjectSecret, Role
from app.modules.projects.service import GSC_SECRET
from tests.factories import PASSWORD, add_member, make_site, register


async def test_register_login_refresh_logout(client: httpx.AsyncClient) -> None:
    await register(client, "amina@example.com")
    bad = await client.post(
        "/api/auth/login", json={"email": "amina@example.com", "password": "wrong-pass-1"}
    )
    assert bad.status_code == 401
    assert set(bad.json()["error"]) == {"code", "message", "details"}
    login = await client.post(
        "/api/auth/login", json={"email": "AMINA@example.com", "password": PASSWORD}
    )
    assert login.status_code == 200
    cookie = login.headers["set-cookie"]
    assert "HttpOnly" in cookie
    assert "Path=/api/auth" in cookie
    refreshed = await client.post("/api/auth/refresh")
    assert refreshed.status_code == 200
    assert (await client.post("/api/auth/logout")).status_code == 200
    assert (await client.post("/api/auth/refresh")).status_code == 401


async def test_refresh_survives_a_lost_answer_but_not_a_replay(
    client: httpx.AsyncClient, db: Database
) -> None:
    login = await client.post(
        "/api/auth/register",
        json={"email": "amina@example.com", "password": PASSWORD, "name": "Amina"},
    )
    old = login.headers["set-cookie"].split(";")[0]

    async def refresh(cookie: str) -> httpx.Response:
        client.cookies.clear()
        return await client.post("/api/auth/refresh", headers={"Cookie": cookie})

    assert (await refresh(old)).status_code == 200  # answer lost: the browser keeps the old token
    again = await refresh(old)
    assert again.status_code == 200
    newest = again.headers["set-cookie"].split(";")[0]

    async with db.session() as session, session.begin():
        await session.execute(
            text("UPDATE refresh_tokens SET rotated_at = rotated_at - interval '5 minutes'")
        )
    replay = await refresh(old)  # long after rotation: treated as theft
    assert replay.status_code == 401
    assert replay.json()["error"]["code"] == "REFRESH_REUSED"
    assert (await refresh(newest)).status_code == 401


async def test_roles(client: httpx.AsyncClient, runner: JobRunner, db: Database) -> None:
    site = await make_site(client, runner, rows=6)
    viewer = await add_member(client, db, site.workspace_id, "v@example.com", Role.VIEWER)
    editor = await add_member(client, db, site.workspace_id, "e@example.com", Role.EDITOR)
    project = f"/api/projects/{site.project_id}"
    generate = f"/api/templates/{site.template_id}/generate"
    assert (await client.get(project, headers=viewer)).status_code == 200
    denied = await client.post(generate, headers=viewer)
    assert denied.status_code == 403
    assert (await client.post(generate, headers=editor)).status_code == 202
    key = {"key": "abcdef1234567890"}
    assert (
        await client.put(f"{project}/indexnow-key", headers=editor, json=key)
    ).status_code == 403
    assert (
        await client.put(f"{project}/indexnow-key", headers=site.headers, json=key)
    ).status_code == 200
    public = await client.get(f"/api/public/indexnow/{key['key']}")
    assert public.text.strip() == key["key"]


async def test_other_workspaces_see_404(client: httpx.AsyncClient, runner: JobRunner) -> None:
    site = await make_site(client, runner, rows=6)
    stranger = await register(client, "stranger@example.com")
    for path in (
        f"/projects/{site.project_id}",
        f"/templates/{site.template_id}",
        f"/datasets/{site.dataset_id}",
        f"/projects/{site.project_id}/pages",
        f"/projects/{site.project_id}/overview",
    ):
        assert (await client.get(f"/api{path}", headers=stranger)).status_code == 404, path
        assert (await client.get(f"/api{path}")).status_code == 401, path


async def test_service_account_is_encrypted_and_never_returned(
    client: httpx.AsyncClient, runner: JobRunner, db: Database
) -> None:
    site = await make_site(client, runner, rows=6)
    url = f"/projects/{site.project_id}/search-console"
    await site.send(
        "PUT", url, {"serviceAccountJson": "{}", "propertyUrl": "sc-domain:x.com"}, status=422
    )
    secret = "-----BEGIN PRIVATE KEY-----\nMIIsecret\n-----END PRIVATE KEY-----\n"
    account = {
        "type": "service_account",
        "client_email": "seo-bot@project.iam.gserviceaccount.com",
        "private_key": secret,
        "token_uri": "https://oauth2.googleapis.com/token",
    }
    evil = account | {"token_uri": "http://169.254.169.254/latest"}  # SSRF through token_uri
    body = {"serviceAccountJson": json.dumps(evil), "propertyUrl": "sc-domain:x.com"}
    await site.send("PUT", url, body, status=422)
    body["serviceAccountJson"] = json.dumps(account)
    out = await site.send("PUT", url, body)
    assert "MIIsecret" not in json.dumps(out)
    async with db.session() as session:
        row = await session.get(ProjectSecret, (uuid.UUID(site.project_id), GSC_SECRET))
    assert row is not None
    assert b"MIIsecret" not in row.ciphertext
    project = await site.get(f"/projects/{site.project_id}")
    assert project["gscConnected"] is True
    assert "MIIsecret" not in json.dumps(project)


async def test_health_docs_and_request_id(client: httpx.AsyncClient) -> None:
    health = await client.get("/api/health", headers={"X-Request-ID": "abc-123"})
    assert health.json()["status"] == "ok"
    assert health.headers["x-request-id"] == "abc-123"
    assert (
        "/api/projects/{project_id}/overview"
        in (await client.get("/api/openapi.json")).json()["paths"]
    )
    assert "hyperseo" in (await client.get("/metrics")).text
    missing = await client.get("/api/nope")
    assert missing.json()["error"]["code"]

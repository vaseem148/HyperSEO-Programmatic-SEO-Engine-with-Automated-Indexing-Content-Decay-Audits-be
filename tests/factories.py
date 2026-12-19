"""Builds a project with a dataset and a template through the public API."""

import uuid
from dataclasses import dataclass
from typing import Any

import httpx

from app.core.db import Database
from app.core.jobs import JobRunner
from app.modules.auth.models import User
from app.modules.projects.models import Membership, Role
from app.seed.data import to_csv
from app.seed.synthetic import property_rows

PASSWORD = "Str0ng-pass!"


@dataclass
class Site:
    client: httpx.AsyncClient
    runner: JobRunner
    headers: dict[str, str]
    workspace_id: str
    project_id: str
    slug: str
    dataset_id: str
    template_id: str

    async def get(self, path: str, **params: Any) -> Any:
        response = await self.client.get(f"/api{path}", headers=self.headers, params=params)
        assert response.status_code == 200, response.text
        return response.json()

    async def send(self, method: str, path: str, body: Any = None, status: int = 200) -> Any:
        response = await self.client.request(method, f"/api{path}", headers=self.headers, json=body)
        assert response.status_code == status, response.text
        return response.json() if response.content else None

    async def generate(self) -> dict[str, Any]:
        queued = await self.send("POST", f"/templates/{self.template_id}/generate", status=202)
        return await self.finish(queued["jobId"])

    async def finish(self, job_id: int) -> dict[str, Any]:
        await self.runner.drain()
        job = await self.get(f"/jobs/{job_id}")
        assert job["status"] == "done", job["lastError"]
        result: dict[str, Any] = job["result"]
        return result

    async def publish(self, **body: Any) -> dict[str, Any]:
        out: dict[str, Any] = await self.send(
            "POST", f"/projects/{self.project_id}/publish", body or {"mode": "all"}
        )
        await self.runner.drain()
        return out

    async def upload(self, rows: list[dict[str, Any]]) -> None:
        response = await self.client.post(
            f"/api/datasets/{self.dataset_id}/versions",
            headers=self.headers,
            files={"file": ("rows.csv", to_csv(rows), "text/csv")},
        )
        assert response.status_code in (200, 201), response.text

    async def pages(self, **params: Any) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = (
            await self.get(f"/projects/{self.project_id}/pages", **params)
        )["rows"]
        return rows


async def register(client: httpx.AsyncClient, email: str = "maya@example.com") -> dict[str, str]:
    response = await client.post(
        "/api/auth/register", json={"email": email, "password": PASSWORD, "name": "Maya Saleh"}
    )
    assert response.status_code in (200, 201), response.text
    return {"Authorization": f"Bearer {response.json()['accessToken']}"}


async def make_site(
    client: httpx.AsyncClient,
    runner: JobRunner,
    *,
    rows: list[dict[str, Any]] | int = 24,
    slug: str = "test-homes",
    domain: str = "test-homes.example",
    simulated: bool = True,
    settings: dict[str, Any] | None = None,
) -> Site:
    headers = await register(client, f"{slug}@example.com")
    workspaces = (await client.get("/api/workspaces", headers=headers)).json()
    response = await client.post(
        "/api/projects",
        headers=headers,
        json={
            "workspaceId": workspaces[0]["id"],
            "slug": slug,
            "name": "Test Homes",
            "nameAr": "منازل الاختبار",
            "domain": domain,
            "simulated": simulated,
            "settings": settings or {},
        },
    )
    assert response.status_code in (200, 201), response.text
    project_id = response.json()["id"]
    data = property_rows(rows) if isinstance(rows, int) else rows
    response = await client.post(
        f"/api/projects/{project_id}/datasets",
        headers=headers,
        data={"name": "Communities"},
        files={"file": ("communities.csv", to_csv(data), "text/csv")},
    )
    assert response.status_code in (200, 201), response.text
    dataset_id = response.json()["id"]
    response = await client.post(
        f"/api/projects/{project_id}/templates",
        headers=headers,
        json={"name": "Listings", "datasetId": dataset_id, "libraryKey": "real_estate_listing"},
    )
    assert response.status_code in (200, 201), response.text
    return Site(
        client,
        runner,
        headers,
        workspaces[0]["id"],
        project_id,
        slug,
        dataset_id,
        response.json()["id"],
    )


async def add_member(
    client: httpx.AsyncClient, db: Database, workspace_id: str, email: str, role: Role
) -> dict[str, str]:
    from sqlalchemy import select

    headers = await register(client, email)
    async with db.session() as session, session.begin():
        user = (await session.scalars(select(User).where(User.email == email))).one()
        session.add(Membership(workspace_id=uuid.UUID(workspace_id), user_id=user.id, role=role))
    return headers

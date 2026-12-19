"""WebSockets through a real app instance: tickets, origin checks, room access, job progress.

Starlette's TestClient runs the app (and its LISTEN connection) on its own event loop, so this
module is synchronous and creates a dedicated app with the job runner on.
"""

import uuid
from collections.abc import Iterator
from typing import Any

import pytest
from starlette.testclient import TestClient, WebSocketTestSession
from starlette.websockets import WebSocketDisconnect

from app.main import create_app
from app.seed.data import to_csv
from app.seed.synthetic import property_rows
from tests.conftest import WEB_ORIGIN, make_settings
from tests.factories import PASSWORD

ORIGIN = {"origin": WEB_ORIGIN}


@pytest.fixture(scope="module")
def tc(database_url: str) -> Iterator[TestClient]:
    with TestClient(create_app(make_settings(database_url, run_jobs=True))) as client:
        yield client


def _register(tc: TestClient) -> dict[str, str]:
    email = f"{uuid.uuid4().hex[:10]}@example.com"
    response = tc.post(
        "/api/auth/register", json={"email": email, "password": PASSWORD, "name": "Wael Nassar"}
    )
    assert response.status_code == 201, response.text
    tc.cookies.clear()
    return {"Authorization": f"Bearer {response.json()['accessToken']}"}


def _ticket(tc: TestClient, headers: dict[str, str]) -> str:
    ticket: str = tc.post("/api/ws/ticket", headers=headers).json()["ticket"]
    return ticket


def _wait_for(ws: WebSocketTestSession, kind: str, limit: int = 40) -> dict[str, Any]:
    for _ in range(limit):
        message: dict[str, Any] = ws.receive_json()
        if message["type"] == kind:
            return message
    raise AssertionError(f"no {kind} message")


def test_tickets_are_single_use_and_origin_is_checked(tc: TestClient) -> None:
    headers = _register(tc)
    ticket = _ticket(tc, headers)
    with (
        pytest.raises(WebSocketDisconnect) as bad_origin,
        tc.websocket_connect(
            f"/api/ws?ticket={ticket}", headers={"origin": "https://evil.example"}
        ),
    ):
        pass
    assert bad_origin.value.code == 4403
    with tc.websocket_connect(f"/api/ws?ticket={ticket}", headers=ORIGIN) as ws:
        assert ws.receive_json()["type"] == "hello"
        ws.send_json({"type": "ping"})
        assert _wait_for(ws, "pong")
    with (
        pytest.raises(WebSocketDisconnect) as reused,
        tc.websocket_connect(f"/api/ws?ticket={ticket}", headers=ORIGIN),
    ):
        pass
    assert reused.value.code == 4401


def test_generation_progress_reaches_members_only(tc: TestClient) -> None:
    owner, outsider = _register(tc), _register(tc)
    workspace = tc.get("/api/workspaces", headers=owner).json()[0]["id"]
    slug = f"ws-{uuid.uuid4().hex[:8]}"
    project = tc.post(
        "/api/projects",
        headers=owner,
        json={"workspaceId": workspace, "slug": slug, "name": "Live", "domain": "live.example"},
    ).json()
    dataset = tc.post(
        f"/api/projects/{project['id']}/datasets",
        headers=owner,
        data={"name": "Rows"},
        files={"file": ("rows.csv", to_csv(property_rows(12)), "text/csv")},
    ).json()
    template = tc.post(
        f"/api/projects/{project['id']}/templates",
        headers=owner,
        json={"name": "T", "datasetId": dataset["id"], "libraryKey": "real_estate_listing"},
    )
    assert template.status_code in (201, 422), template.text
    template_id = tc.post(
        f"/api/projects/{project['id']}/templates",
        headers=owner,
        json={"name": "Tmpl", "datasetId": dataset["id"], "libraryKey": "real_estate_listing"},
    ).json()["id"]

    subscribe = {"type": "subscribe", "projectId": project["id"]}
    with tc.websocket_connect(f"/api/ws?ticket={_ticket(tc, outsider)}", headers=ORIGIN) as ws:
        ws.send_json(subscribe)
        assert _wait_for(ws, "error")["code"] == "NOT_FOUND"
    with tc.websocket_connect(f"/api/ws?ticket={_ticket(tc, owner)}", headers=ORIGIN) as ws:
        ws.send_json(subscribe)
        _wait_for(ws, "subscribed")
        queued = tc.post(f"/api/templates/{template_id}/generate", headers=owner).json()
        for _ in range(60):
            message = _wait_for(ws, "job.progress")
            if message["status"] == "done":
                break
        assert message["jobId"] == queued["jobId"]
        assert message["result"]["created"] > 0

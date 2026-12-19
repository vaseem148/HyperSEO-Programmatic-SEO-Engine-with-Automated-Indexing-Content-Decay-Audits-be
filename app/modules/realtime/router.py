"""WebSocket endpoint: `/api/ws?ticket=...` (single-use ticket from `POST /api/ws/ticket`).

Client -> server:  {"type": "subscribe", "projectId": "..."}, {"type": "unsubscribe", ...},
                   {"type": "ping"}
Server -> client:  hello, subscribed, job.progress (generation, simulation clock, audits),
                   indexing.submitted, audit.done, resync, pong, error.

Events are published with Postgres NOTIFY inside the writing transaction and fanned out by every
API instance's LISTEN connection, so they work with several instances behind a load balancer.
"""

import json
import time
import uuid
from datetime import UTC, datetime
from typing import Any

import structlog
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from app.core.config import Settings
from app.core.db import Database
from app.core.errors import AppError
from app.core.realtime import Client, RealtimeHub
from app.modules.auth import service as auth_service
from app.modules.projects.access import require_project

router = APIRouter(tags=["realtime"])
log = structlog.get_logger("ws")

MAX_PROJECTS_PER_SOCKET = 5
MESSAGES_PER_SECOND = 10
MAX_MESSAGE_BYTES = 2048


def origin_allowed(origin: str | None, settings: Settings) -> bool:
    """Browsers always send Origin; non-browser clients (tests, scripts) may omit it."""
    if origin is None:
        return True
    return origin.rstrip("/") in settings.allowed_origins


class RateWindow:
    def __init__(self) -> None:
        self.start = time.monotonic()
        self.count = 0

    def allow(self) -> bool:
        now = time.monotonic()
        if now - self.start >= 1:
            self.start, self.count = now, 0
        self.count += 1
        return self.count <= MESSAGES_PER_SECOND


@router.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket, ticket: str | None = None) -> None:
    app = websocket.app
    settings: Settings = app.state.settings
    db: Database = app.state.db
    hub: RealtimeHub = app.state.hub

    if not origin_allowed(websocket.headers.get("origin"), settings):
        await websocket.close(code=4403, reason="Origin not allowed")
        return
    user = await auth_service.consume_ws_ticket(db, ticket) if ticket else None
    if user is None:
        await websocket.close(code=4401, reason="Invalid or expired ticket")
        return

    await websocket.accept()
    client = hub.register(websocket, user.id)
    window = RateWindow()
    client.send(
        {
            "type": "hello",
            "connId": client.conn_id,
            "serverTime": datetime.now(UTC).isoformat(),
            "user": {"id": str(user.id), "name": user.name},
        }
    )
    try:
        while True:
            raw = await websocket.receive_text()
            if not window.allow():
                client.send({"type": "error", "code": "RATE_LIMITED", "message": "Slow down"})
                continue
            message = _parse(raw)
            if message is None:
                client.send({"type": "error", "code": "BAD_MESSAGE", "message": "Invalid JSON"})
                continue
            await handle_message(message, client, hub, db)
    except WebSocketDisconnect:
        pass
    except Exception:
        log.exception("ws_error")
    finally:
        hub.unregister(client)


def _parse(raw: str) -> dict[str, Any] | None:
    if len(raw) > MAX_MESSAGE_BYTES:
        return None
    try:
        value = json.loads(raw)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def _uuid(value: object) -> uuid.UUID | None:
    if not isinstance(value, str):
        return None
    try:
        return uuid.UUID(value)
    except ValueError:
        return None


async def handle_message(
    message: dict[str, Any], client: Client, hub: RealtimeHub, db: Database
) -> None:
    kind = message.get("type")
    if kind == "ping":
        client.send({"type": "pong", "serverTime": datetime.now(UTC).isoformat()})
        return
    project_id = _uuid(message.get("projectId"))
    if kind not in ("subscribe", "unsubscribe") or project_id is None:
        client.send({"type": "error", "code": "BAD_MESSAGE", "message": "Unknown message"})
        return
    if kind == "unsubscribe":
        hub.leave(client, project_id)
        return
    if project_id in client.rooms:
        client.send({"type": "subscribed", "projectId": str(project_id)})
        return
    if len(client.rooms) >= MAX_PROJECTS_PER_SOCKET:
        client.send({"type": "error", "code": "TOO_MANY_PROJECTS", "message": "Too many"})
        return
    try:
        async with db.session() as session:
            await require_project(session, project_id, client.user_id)
    except AppError as exc:
        client.send({"type": "error", "code": exc.code, "message": exc.message})
        return
    hub.join(client, project_id)
    client.send({"type": "subscribed", "projectId": str(project_id)})

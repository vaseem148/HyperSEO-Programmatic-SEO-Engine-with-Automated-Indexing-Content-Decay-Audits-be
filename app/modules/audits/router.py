import uuid
from typing import Any

from fastapi import APIRouter, Response

from app.core.schemas import ERROR_RESPONSES
from app.modules.audits import service
from app.modules.audits.service import TaskCreate, TaskUpdate
from app.modules.auth.deps import AuthUser, DbDep
from app.modules.deps import AiDep, RunnerDep, wake
from app.modules.projects.access import require_project
from app.modules.projects.models import Role
from app.modules.projects.schemas import JobRef

router = APIRouter(tags=["audits"], responses=ERROR_RESPONSES)


@router.get("/projects/{project_id}/audits/findings")
async def findings(
    project_id: uuid.UUID, user: AuthUser, db: DbDep, diagnosis: str | None = None
) -> dict[str, Any]:
    """Prioritised decay findings of the latest audit."""
    return await service.list_findings(db, project_id, user.id, diagnosis)


@router.post("/projects/{project_id}/audits/run", response_model=JobRef, status_code=202)
async def run_audit(project_id: uuid.UUID, user: AuthUser, db: DbDep, runner: RunnerDep) -> JobRef:
    async with db.session() as session, session.begin():
        await require_project(session, project_id, user.id, Role.EDITOR)
        queued = await service.queue_audit(session, project_id)
    wake(runner)
    return JobRef(job_id=queued.id, joined=queued.joined)


@router.get("/projects/{project_id}/audits/evaluation")
async def evaluation(project_id: uuid.UUID, user: AuthUser, db: DbDep) -> dict[str, Any]:
    """Detector precision/recall against the simulator's ground truth (simulated projects)."""
    return await service.evaluation(db, project_id, user.id)


@router.get("/projects/{project_id}/audits/export.csv", response_class=Response)
async def export(project_id: uuid.UUID, user: AuthUser, db: DbDep) -> Response:
    body = await service.export_csv(db, project_id, user.id)
    return Response(
        body,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="decay-findings.csv"'},
    )


@router.get("/findings/{finding_id}")
async def finding(finding_id: uuid.UUID, user: AuthUser, db: DbDep) -> dict[str, Any]:
    return await service.finding_detail(db, finding_id, user.id)


@router.get("/projects/{project_id}/tasks")
async def list_tasks(project_id: uuid.UUID, user: AuthUser, db: DbDep) -> list[dict[str, Any]]:
    return await service.list_tasks(db, project_id, user.id)


@router.post("/tasks", status_code=201)
async def create_task(data: TaskCreate, user: AuthUser, db: DbDep, ai: AiDep) -> dict[str, Any]:
    """Create a refresh task with recommendations (Claude, or deterministic rules)."""
    return await service.create_task(db, data, user.id, ai.recommender)


@router.get("/tasks/{task_id}")
async def get_task(task_id: uuid.UUID, user: AuthUser, db: DbDep) -> dict[str, Any]:
    return await service.get_task(db, task_id, user.id)


@router.patch("/tasks/{task_id}")
async def update_task(
    task_id: uuid.UUID, data: TaskUpdate, user: AuthUser, db: DbDep
) -> dict[str, Any]:
    """open -> in_progress -> refreshed -> monitoring -> recovered | not_recovered."""
    return await service.update_task(db, task_id, data, user.id)

import uuid
from typing import Any

from fastapi import APIRouter, Response
from sqlalchemy import select

from app.core.schemas import ERROR_RESPONSES, ApiModel, OkResponse
from app.modules.auth.deps import AuthUser, DbDep, SettingsDep
from app.modules.deps import BoxDep, RunnerDep, wake
from app.modules.projects import service
from app.modules.projects.models import Membership, Role, Workspace
from app.modules.projects.overview import overview
from app.modules.projects.schemas import (
    AdvanceIn,
    GscCredentialsIn,
    GscStatus,
    IndexNowKeyIn,
    JobOut,
    JobRef,
    MemberOut,
    ProjectCreate,
    ProjectOut,
    ProjectUpdate,
    RoleUpdate,
)
from app.modules.search.ingest import enqueue_ingest
from app.sim.clock import enqueue_advance

router = APIRouter(tags=["projects"], responses=ERROR_RESPONSES)


class WorkspaceOut(ApiModel):
    id: uuid.UUID
    name: str
    role: Role


@router.get("/workspaces", response_model=list[WorkspaceOut])
async def list_workspaces(user: AuthUser, db: DbDep) -> list[WorkspaceOut]:
    async with db.session() as session:
        rows = (
            await session.execute(
                select(Workspace, Membership.role)
                .join(Membership, Membership.workspace_id == Workspace.id)
                .where(Membership.user_id == user.id)
                .order_by(Workspace.created_at)
            )
        ).all()
    return [WorkspaceOut(id=w.id, name=w.name, role=role) for w, role in rows]


@router.get("/projects", response_model=list[ProjectOut])
async def list_projects(user: AuthUser, db: DbDep) -> list[ProjectOut]:
    return await service.list_projects(db, user.id)


@router.post("/projects", response_model=ProjectOut, status_code=201)
async def create_project(data: ProjectCreate, user: AuthUser, db: DbDep) -> ProjectOut:
    return await service.create_project(db, data, user.id)


@router.get("/projects/{project_id}", response_model=ProjectOut)
async def get_project(project_id: uuid.UUID, user: AuthUser, db: DbDep) -> ProjectOut:
    return await service.get_project(db, project_id, user.id)


@router.patch("/projects/{project_id}", response_model=ProjectOut)
async def update_project(
    project_id: uuid.UUID, data: ProjectUpdate, user: AuthUser, db: DbDep
) -> ProjectOut:
    return await service.update_project(db, project_id, data, user.id)


@router.delete("/projects/{project_id}", status_code=204)
async def delete_project(project_id: uuid.UUID, user: AuthUser, db: DbDep) -> Response:
    await service.delete_project(db, project_id, user.id)
    return Response(status_code=204)


@router.get("/projects/{project_id}/overview")
async def project_overview(
    project_id: uuid.UUID, user: AuthUser, db: DbDep, settings: SettingsDep
) -> dict[str, Any]:
    return await overview(db, settings, project_id, user.id)


@router.get("/projects/{project_id}/members", response_model=list[MemberOut])
async def list_members(project_id: uuid.UUID, user: AuthUser, db: DbDep) -> list[MemberOut]:
    return await service.members(db, project_id, user.id)


@router.patch("/projects/{project_id}/members/{member_id}", response_model=list[MemberOut])
async def update_member(
    project_id: uuid.UUID, member_id: uuid.UUID, data: RoleUpdate, user: AuthUser, db: DbDep
) -> list[MemberOut]:
    return await service.set_member_role(db, project_id, member_id, data.role, user.id)


@router.put("/projects/{project_id}/indexnow-key", response_model=ProjectOut)
async def set_indexnow_key(
    project_id: uuid.UUID, data: IndexNowKeyIn, user: AuthUser, db: DbDep
) -> ProjectOut:
    return await service.set_indexnow_key(db, project_id, data.key, user.id)


@router.put("/projects/{project_id}/search-console", response_model=GscStatus)
async def connect_search_console(
    project_id: uuid.UUID, data: GscCredentialsIn, user: AuthUser, db: DbDep, box: BoxDep
) -> GscStatus:
    """Store a service-account key (encrypted with Fernet). The key is never returned."""
    return await service.store_gsc_credentials(
        db, box, project_id, data.service_account_json, data.property_url, user.id
    )


@router.delete("/projects/{project_id}/search-console", response_model=OkResponse)
async def disconnect_search_console(project_id: uuid.UUID, user: AuthUser, db: DbDep) -> OkResponse:
    await service.delete_gsc_credentials(db, project_id, user.id)
    return OkResponse()


@router.post("/projects/{project_id}/search-console/ingest", response_model=JobRef, status_code=202)
async def ingest_search_console(
    project_id: uuid.UUID, user: AuthUser, db: DbDep, runner: RunnerDep
) -> JobRef:
    """Pull new final days from Search Console now (also runs every 6 hours)."""
    job_id, joined = await enqueue_ingest(db, project_id, user.id)
    wake(runner)
    return JobRef(job_id=job_id, joined=joined)


@router.get("/projects/{project_id}/jobs", response_model=list[JobOut])
async def list_jobs(project_id: uuid.UUID, user: AuthUser, db: DbDep) -> list[JobOut]:
    return await service.list_jobs(db, project_id, user.id)


@router.get("/jobs/{job_id}", response_model=JobOut)
async def get_job(job_id: int, user: AuthUser, db: DbDep) -> JobOut:
    return await service.get_job(db, job_id, user.id)


@router.post("/projects/{project_id}/sim/advance", response_model=JobRef, status_code=202)
async def advance_clock(
    project_id: uuid.UUID, data: AdvanceIn, user: AuthUser, db: DbDep, runner: RunnerDep
) -> JobRef:
    """Fast-forward a simulated project's clock (runs as a background job)."""
    job_id, joined = await enqueue_advance(db, project_id, data.days, user.id)
    wake(runner)
    return JobRef(job_id=job_id, joined=joined)

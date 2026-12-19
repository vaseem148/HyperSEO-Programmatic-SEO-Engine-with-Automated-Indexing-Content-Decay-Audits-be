"""Role checks, enforced in the service layer (routers only authenticate).

viewer: read everything in the workspace. editor: also upload datasets, edit templates, generate,
publish, submit for indexing, run audits and manage refresh tasks. owner: also project settings,
credentials, members and deletion. Non-members get 404 rather than 403, so ids leak nothing.
"""

import uuid

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.errors import Forbidden, NotFound
from app.modules.projects.models import ROLE_RANK, Membership, Project, Role


def check_role(role: Role, minimum: Role) -> None:
    if ROLE_RANK[role] < ROLE_RANK[minimum]:
        raise Forbidden(f"This action needs the {minimum.value} role (you are {role.value})")


async def require_workspace(
    session: AsyncSession, workspace_id: uuid.UUID, user_id: uuid.UUID, minimum: Role = Role.VIEWER
) -> Role:
    role: Role | None = await session.scalar(
        select(Membership.role).where(
            Membership.workspace_id == workspace_id, Membership.user_id == user_id
        )
    )
    if role is None:
        raise NotFound("Workspace")
    check_role(role, minimum)
    return role


async def require_project(
    session: AsyncSession,
    project_id: uuid.UUID,
    user_id: uuid.UUID,
    minimum: Role = Role.VIEWER,
    *,
    lock: bool = False,
) -> tuple[Project, Role]:
    stmt = (
        select(Project, Membership.role)
        .join(Membership, Membership.workspace_id == Project.workspace_id)
        .where(Project.id == project_id, Membership.user_id == user_id)
    )
    if lock:
        stmt = stmt.with_for_update(of=Project)
    row = (await session.execute(stmt)).one_or_none()
    if row is None:
        raise NotFound("Project")
    project, role = row
    check_role(role, minimum)
    return project, role

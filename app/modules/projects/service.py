"""Projects, members, credentials and jobs."""

import json
import re
import secrets
import uuid
from datetime import date, timedelta
from typing import Any
from urllib.parse import urlsplit

from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.crypto import SecretBox, fingerprint
from app.core.db import Database
from app.core.errors import AppError, Conflict, NotFound
from app.core.jobs import Job
from app.modules.auth.models import User
from app.modules.projects.access import require_project, require_workspace
from app.modules.projects.models import Membership, Project, ProjectSecret, Role
from app.modules.projects.schemas import (
    Brand,
    GlossaryEntry,
    GscStatus,
    JobOut,
    MemberOut,
    ProjectCreate,
    ProjectOut,
    ProjectSettings,
    ProjectUpdate,
)

INDEXNOW_KEY_RE = re.compile(r"^[A-Za-z0-9-]{8,128}$")
GSC_SECRET = "gsc_service_account"
GOOGLE_TOKEN_HOSTS = {"oauth2.googleapis.com", "accounts.google.com"}


def data_as_of(project: Project) -> date:
    """The last day with complete search data: Search Console reports with a 2-3 day delay. A
    simulated project also never claims data past what its simulator has generated."""
    day = project.today() - timedelta(days=3)
    through = (project.sim or {}).get("metricsThrough") if project.simulated else None
    return min(day, date.fromisoformat(through)) if through else day


def settings_of(project: Project) -> ProjectSettings:
    return ProjectSettings.model_validate(project.settings or {})


def brand_of(project: Project) -> Brand:
    return Brand.model_validate(project.brand or {})


def glossary_of(project: Project) -> list[GlossaryEntry]:
    return [GlossaryEntry.model_validate(e) for e in project.glossary or []]


async def gsc_status(session: AsyncSession, project_id: uuid.UUID) -> GscStatus:
    secret = await session.get(ProjectSecret, (project_id, GSC_SECRET))
    if secret is None:
        return GscStatus(connected=False, client_email=None, fingerprint=None)
    return GscStatus(connected=True, client_email=secret.label, fingerprint=secret.fingerprint)


async def to_out(session: AsyncSession, project: Project, role: Role) -> ProjectOut:
    gsc = await gsc_status(session, project.id)
    return ProjectOut(
        id=project.id,
        workspace_id=project.workspace_id,
        slug=project.slug,
        name=project.name,
        name_ar=project.name_ar,
        domain=project.domain,
        locales=list(project.locales),
        brand=brand_of(project),
        settings=settings_of(project),
        glossary=glossary_of(project),
        simulated=project.simulated,
        sim_today=project.today(),
        indexnow_key=project.indexnow_key,
        gsc_connected=gsc.connected,
        gsc_client_email=gsc.client_email,
        role=role,
        live_path=f"/site/{project.slug}/{project.locales[0]}",
        created_at=project.created_at,
    )


async def list_projects(db: Database, user_id: uuid.UUID) -> list[ProjectOut]:
    async with db.session() as session:
        rows = (
            await session.execute(
                select(Project, Membership.role)
                .join(Membership, Membership.workspace_id == Project.workspace_id)
                .where(Membership.user_id == user_id)
                .order_by(Project.created_at)
            )
        ).all()
        return [await to_out(session, project, role) for project, role in rows]


async def get_project(db: Database, project_id: uuid.UUID, user_id: uuid.UUID) -> ProjectOut:
    async with db.session() as session:
        project, role = await require_project(session, project_id, user_id)
        return await to_out(session, project, role)


async def create_project(db: Database, data: ProjectCreate, user_id: uuid.UUID) -> ProjectOut:
    async with db.session() as session, session.begin():
        role = await require_workspace(session, data.workspace_id, user_id, Role.EDITOR)
        taken = await session.scalar(select(func.count()).where(Project.slug == data.slug))
        if taken:
            raise Conflict("SLUG_TAKEN", "Another project already uses this slug")
        project = Project(
            workspace_id=data.workspace_id,
            slug=data.slug,
            name=data.name,
            name_ar=data.name_ar,
            domain=data.domain,
            locales=list(dict.fromkeys(data.locales)),
            brand=data.brand.model_dump(),
            settings=data.settings.model_dump(mode="json"),
            glossary=[],
            simulated=data.simulated,
            indexnow_key=secrets.token_hex(16),
        )
        session.add(project)
        await session.flush()
        await session.refresh(project)
        return await to_out(session, project, role)


async def update_project(
    db: Database, project_id: uuid.UUID, data: ProjectUpdate, user_id: uuid.UUID
) -> ProjectOut:
    async with db.session() as session, session.begin():
        minimum = Role.OWNER if (data.settings or data.brand or data.name) else Role.EDITOR
        project, role = await require_project(session, project_id, user_id, minimum, lock=True)
        if data.name is not None:
            project.name = data.name
        if data.name_ar is not None:
            project.name_ar = data.name_ar
        if data.brand is not None:
            project.brand = data.brand.model_dump()
        if data.settings is not None:
            project.settings = data.settings.model_dump(mode="json")
        if data.glossary is not None:
            project.glossary = [e.model_dump() for e in data.glossary]
        await session.flush()
        return await to_out(session, project, role)


async def delete_project(db: Database, project_id: uuid.UUID, user_id: uuid.UUID) -> None:
    async with db.session() as session, session.begin():
        project, _ = await require_project(session, project_id, user_id, Role.OWNER, lock=True)
        # Datasets are RESTRICT-referenced by templates: remove templates first.
        from app.modules.templates.models import Template

        await session.execute(delete(Template).where(Template.project_id == project.id))
        await session.delete(project)


async def set_indexnow_key(
    db: Database, project_id: uuid.UUID, key: str | None, user_id: uuid.UUID
) -> ProjectOut:
    key = (key or "").strip() or secrets.token_hex(16)
    if not INDEXNOW_KEY_RE.match(key):
        raise AppError(
            "INVALID_INDEXNOW_KEY",
            "IndexNow keys are 8-128 characters of a-z, A-Z, 0-9 and dashes",
            422,
        )
    async with db.session() as session, session.begin():
        project, role = await require_project(session, project_id, user_id, Role.OWNER, lock=True)
        project.indexnow_key = key
        await session.flush()
        return await to_out(session, project, role)


def parse_service_account(text: str) -> dict[str, Any]:
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise AppError(
            "INVALID_CREDENTIALS", "Service account file is not valid JSON", 422
        ) from exc
    required = ("type", "client_email", "private_key", "token_uri")
    if not isinstance(data, dict) or any(not data.get(k) for k in required):
        raise AppError(
            "INVALID_CREDENTIALS",
            "Expected a Google service-account key with client_email, private_key and token_uri",
            422,
        )
    if data["type"] != "service_account":
        raise AppError("INVALID_CREDENTIALS", "The key type must be service_account", 422)
    if "PRIVATE KEY" not in str(data["private_key"]):
        raise AppError("INVALID_CREDENTIALS", "private_key is not a PEM key", 422)
    # The server POSTs a signed assertion to token_uri, so an uploaded file must not be able to
    # point it anywhere else (SSRF).
    uri = urlsplit(str(data["token_uri"]))
    if uri.scheme != "https" or uri.hostname not in GOOGLE_TOKEN_HOSTS:
        raise AppError("INVALID_CREDENTIALS", "token_uri must be Google's token endpoint", 422)
    return data


def mask_email(email: str) -> str:
    name, _, domain = email.partition("@")
    return f"{name[:3]}***@{domain}"


async def store_gsc_credentials(
    db: Database,
    box: SecretBox,
    project_id: uuid.UUID,
    service_account_json: str,
    property_url: str,
    user_id: uuid.UUID,
) -> GscStatus:
    data = parse_service_account(service_account_json)
    payload = json.dumps({"serviceAccount": data, "propertyUrl": property_url.strip()})
    async with db.session() as session, session.begin():
        await require_project(session, project_id, user_id, Role.OWNER, lock=True)
        await session.execute(
            delete(ProjectSecret).where(
                ProjectSecret.project_id == project_id, ProjectSecret.kind == GSC_SECRET
            )
        )
        session.add(
            ProjectSecret(
                project_id=project_id,
                kind=GSC_SECRET,
                ciphertext=box.encrypt(payload),
                fingerprint=fingerprint(payload),
                label=mask_email(str(data["client_email"])),
            )
        )
        await session.flush()
        return await gsc_status(session, project_id)


async def delete_gsc_credentials(db: Database, project_id: uuid.UUID, user_id: uuid.UUID) -> None:
    async with db.session() as session, session.begin():
        await require_project(session, project_id, user_id, Role.OWNER)
        await session.execute(
            delete(ProjectSecret).where(
                ProjectSecret.project_id == project_id, ProjectSecret.kind == GSC_SECRET
            )
        )


async def load_gsc_credentials(
    session: AsyncSession, box: SecretBox, project_id: uuid.UUID
) -> dict[str, Any] | None:
    secret = await session.get(ProjectSecret, (project_id, GSC_SECRET))
    if secret is None:
        return None
    loaded: dict[str, Any] = json.loads(box.decrypt(secret.ciphertext))
    return loaded


async def members(db: Database, project_id: uuid.UUID, user_id: uuid.UUID) -> list[MemberOut]:
    async with db.session() as session:
        project, _ = await require_project(session, project_id, user_id)
        rows = (
            await session.execute(
                select(User, Membership.role)
                .join(Membership, Membership.user_id == User.id)
                .where(Membership.workspace_id == project.workspace_id)
                .order_by(User.created_at)
            )
        ).all()
    return [
        MemberOut(user_id=u.id, name=u.name, email=u.email, color=u.color, role=role)
        for u, role in rows
    ]


async def set_member_role(
    db: Database, project_id: uuid.UUID, member_id: uuid.UUID, role: Role, user_id: uuid.UUID
) -> list[MemberOut]:
    async with db.session() as session, session.begin():
        project, _ = await require_project(session, project_id, user_id, Role.OWNER)
        membership = await session.get(Membership, (project.workspace_id, member_id))
        if membership is None:
            raise NotFound("Member")
        if membership.role == Role.OWNER and role != Role.OWNER:
            owners = await session.scalar(
                select(func.count()).where(
                    Membership.workspace_id == project.workspace_id,
                    Membership.role == Role.OWNER,
                )
            )
            if (owners or 0) <= 1:
                raise Conflict("LAST_OWNER", "A workspace needs at least one owner")
        membership.role = role
    return await members(db, project_id, user_id)


def job_out(job: Job) -> JobOut:
    return JobOut(
        id=job.id,
        kind=job.kind,
        status=job.status.value,
        progress=job.progress,
        message=job.message,
        result=job.result,
        created_at=job.created_at,
        finished_at=job.finished_at,
        last_error=(job.last_error or "").splitlines()[-1][:300] if job.last_error else None,
    )


async def list_jobs(db: Database, project_id: uuid.UUID, user_id: uuid.UUID) -> list[JobOut]:
    async with db.session() as session:
        await require_project(session, project_id, user_id)
        rows = (
            await session.execute(
                select(Job).where(Job.project_id == project_id).order_by(Job.id.desc()).limit(30)
            )
        ).scalars()
        return [job_out(j) for j in rows]


async def get_job(db: Database, job_id: int, user_id: uuid.UUID) -> JobOut:
    async with db.session() as session:
        job = await session.get(Job, job_id)
        if job is None or job.project_id is None:
            raise NotFound("Job")
        await require_project(session, job.project_id, user_id)
        return job_out(job)

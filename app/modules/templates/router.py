import uuid
from typing import Any

from fastapi import APIRouter
from pydantic import Field

from app.core.errors import NotFound
from app.core.schemas import ERROR_RESPONSES, ApiModel
from app.engine.pipeline import validate_spec
from app.engine.spec import TemplateSpec
from app.modules.auth.deps import AuthUser, DbDep
from app.modules.deps import AiDep, RunnerDep, wake
from app.modules.pages.generation import enqueue_generation, latest_runs
from app.modules.projects.access import require_project
from app.modules.projects.models import Role
from app.modules.projects.schemas import JobRef
from app.modules.projects.service import glossary_of
from app.modules.templates import service
from app.modules.templates.models import Template
from app.modules.templates.service import (
    DryRunIn,
    DryRunOut,
    LibraryEntry,
    PreviewIn,
    PreviewOut,
    TemplateCreate,
    TemplateOut,
    TemplateUpdate,
    template_rows,
)

router = APIRouter(tags=["templates"], responses=ERROR_RESPONSES)


@router.get("/templates/library", response_model=list[LibraryEntry])
async def template_library(user: AuthUser) -> list[LibraryEntry]:
    return service.library()


@router.get("/projects/{project_id}/templates", response_model=list[TemplateOut])
async def list_templates(project_id: uuid.UUID, user: AuthUser, db: DbDep) -> list[TemplateOut]:
    return await service.list_templates(db, project_id, user.id)


@router.post("/projects/{project_id}/templates", response_model=TemplateOut, status_code=201)
async def create_template(
    project_id: uuid.UUID, data: TemplateCreate, user: AuthUser, db: DbDep
) -> TemplateOut:
    return await service.create_template(db, project_id, data, user.id)


@router.get("/templates/{template_id}", response_model=TemplateOut)
async def get_template(template_id: uuid.UUID, user: AuthUser, db: DbDep) -> TemplateOut:
    return await service.get_template(db, template_id, user.id)


@router.patch("/templates/{template_id}", response_model=TemplateOut)
async def update_template(
    template_id: uuid.UUID, data: TemplateUpdate, user: AuthUser, db: DbDep
) -> TemplateOut:
    return await service.update_template(db, template_id, data, user.id)


@router.get("/templates/{template_id}/versions")
async def template_versions(
    template_id: uuid.UUID, user: AuthUser, db: DbDep
) -> list[dict[str, Any]]:
    return await service.versions(db, template_id, user.id)


@router.get("/templates/{template_id}/versions/{version}", response_model=TemplateSpec)
async def template_version(
    template_id: uuid.UUID, version: int, user: AuthUser, db: DbDep
) -> TemplateSpec:
    """The spec of an earlier version, to load back into the studio."""
    return await service.version_spec(db, template_id, version, user.id)


@router.post("/templates/{template_id}/preview", response_model=PreviewOut)
async def preview(template_id: uuid.UUID, data: PreviewIn, user: AuthUser, db: DbDep) -> PreviewOut:
    """Render one data row in every locale with the per-page quality gates (live preview)."""
    return await service.preview(db, template_id, data, user.id)


@router.post("/templates/{template_id}/dry-run", response_model=DryRunOut)
async def dry_run(template_id: uuid.UUID, data: DryRunIn, user: AuthUser, db: DbDep) -> DryRunOut:
    """Plan every page without writing: counts, held pages, duplicate clusters, cannibalization."""
    return await service.dry_run(db, template_id, data, user.id)


@router.post("/templates/{template_id}/generate", response_model=JobRef, status_code=202)
async def generate(template_id: uuid.UUID, user: AuthUser, db: DbDep, runner: RunnerDep) -> JobRef:
    """Queue a generation job. Concurrent requests for the same template join one job."""
    async with db.session() as session, session.begin():
        template = await session.get(Template, template_id)
        if template is None:
            raise NotFound("Template")
        await require_project(session, template.project_id, user.id, Role.EDITOR)
        job_id, joined = await enqueue_generation(
            session, template.project_id, template.id, user.id
        )
    wake(runner)
    return JobRef(job_id=job_id, joined=joined)


@router.get("/templates/{template_id}/runs")
async def generation_runs(
    template_id: uuid.UUID, user: AuthUser, db: DbDep
) -> list[dict[str, Any]]:
    async with db.session() as session:
        template = await session.get(Template, template_id)
        if template is None:
            raise NotFound("Template")
        await require_project(session, template.project_id, user.id)
        return await latest_runs(session, template.id)


class SuggestIn(ApiModel):
    description: str = Field(min_length=5, max_length=1000)
    dataset_id: uuid.UUID


class SuggestOut(ApiModel):
    spec: TemplateSpec
    source: str
    library_key: str | None
    notes: list[str]


@router.post("/projects/{project_id}/ai/template", response_model=SuggestOut)
async def suggest_template(
    project_id: uuid.UUID, data: SuggestIn, user: AuthUser, db: DbDep, ai: AiDep
) -> SuggestOut:
    """Claude drafts a template for the dataset; falls back to the closest library template."""
    async with db.session() as session:
        await require_project(session, project_id, user.id, Role.EDITOR)
        await service.check_dataset(session, data.dataset_id, project_id)
        probe = Template(project_id=project_id, dataset_id=data.dataset_id, filter_expr="")
        _, localized, fields = await template_rows(session, probe)
    columns = {f.name: f.type for f in fields}
    known = {f.name for f in fields if not f.localized} | set(localized)
    result = await ai.writer.write(
        data.description, columns, validate=lambda spec: validate_spec(spec, known)
    )
    return SuggestOut(
        spec=result.spec, source=result.source, library_key=result.library_key, notes=result.notes
    )


class TranslateIn(ApiModel):
    spec: TemplateSpec
    overwrite: bool = False


class TranslateOut(ApiModel):
    spec: TemplateSpec
    source: str
    translated: list[str]
    missing: list[str]
    warnings: list[str]


@router.post("/projects/{project_id}/ai/translate-template", response_model=TranslateOut)
async def translate_template(
    project_id: uuid.UUID, data: TranslateIn, user: AuthUser, db: DbDep, ai: AiDep
) -> TranslateOut:
    """Fill the Arabic side of a template, honouring the project glossary. Nothing is saved."""
    async with db.session() as session:
        project, _ = await require_project(session, project_id, user.id, Role.EDITOR)
        glossary = glossary_of(project)
    result = await ai.translator.translate(data.spec, glossary, overwrite=data.overwrite)
    return TranslateOut(
        spec=result.spec,
        source=result.source,
        translated=result.translated,
        missing=result.missing,
        warnings=result.warnings,
    )

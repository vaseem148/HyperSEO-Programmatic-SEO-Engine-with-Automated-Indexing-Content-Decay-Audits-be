"""Templates: versions, live preview, dry run, and the dataset rows a template reads."""

import asyncio
import uuid
from datetime import datetime
from typing import Any

from pydantic import Field, ValidationError
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.db import Database
from app.core.errors import AppError, NotFound
from app.core.schemas import ApiModel
from app.engine.expr import ExprError, compile_expression
from app.engine.pipeline import (
    ProjectContext,
    TemplateInput,
    plan_generation,
    preview_row,
    row_context,
    validate_spec,
)
from app.engine.render import RenderError
from app.engine.spec import TemplateSpec
from app.modules.datasets.models import Dataset
from app.modules.datasets.service import current_version
from app.modules.pages.models import Page
from app.modules.projects.access import require_project
from app.modules.projects.models import Project, Role
from app.modules.projects.service import brand_of, settings_of
from app.modules.templates.library import LIBRARY, library_spec
from app.modules.templates.models import Template, TemplateVersion

TRIAL_ROWS = 3


class FieldInfo(ApiModel):
    name: str
    type: str
    localized: bool = False


class TemplateCreate(ApiModel):
    name: str = Field(min_length=2, max_length=120)
    dataset_id: uuid.UUID
    join_dataset_id: uuid.UUID | None = None
    filter_expr: str = Field(default="", max_length=500)
    library_key: str | None = None
    spec: TemplateSpec | None = None


class TemplateUpdate(ApiModel):
    name: str | None = Field(default=None, min_length=2, max_length=120)
    filter_expr: str | None = Field(default=None, max_length=500)
    spec: TemplateSpec | None = None
    note: str = Field(default="", max_length=200)


class TemplateOut(ApiModel):
    id: uuid.UUID
    project_id: uuid.UUID
    name: str
    dataset_id: uuid.UUID
    join_dataset_id: uuid.UUID | None
    filter_expr: str
    current_version: int
    spec: TemplateSpec
    fields: list[FieldInfo]
    row_count: int
    page_counts: dict[str, int]
    last_generated_at: datetime | None
    updated_at: datetime


class SpecIssue(ApiModel):
    field: str
    message: str
    line: int | None = None


class PreviewIn(ApiModel):
    row_index: int = Field(default=0, ge=0)
    spec: TemplateSpec | None = None
    filter_expr: str | None = None


class PreviewPage(ApiModel):
    locale: str
    path: str
    title: str
    meta: str
    h1: str
    content: dict[str, Any]
    quality: dict[str, Any]
    words: int
    unique_ratio: float


class PreviewOut(ApiModel):
    row_index: int
    total_rows: int
    row: dict[str, Any]
    pages: list[PreviewPage]
    issues: list[SpecIssue]


class DryRunIn(ApiModel):
    spec: TemplateSpec | None = None
    filter_expr: str | None = None


class DryRunOut(ApiModel):
    summary: dict[str, Any]
    diff: dict[str, int]
    held: list[dict[str, Any]]
    clusters: list[dict[str, Any]]
    cannibalization: list[dict[str, Any]]
    row_errors: list[dict[str, Any]]
    issues: list[SpecIssue]


class LibraryEntry(ApiModel):
    key: str
    name: str
    description: str
    spec: TemplateSpec


def project_context(project: Project) -> ProjectContext:
    settings = settings_of(project)
    brand = brand_of(project)
    return ProjectContext(
        locales=list(project.locales),
        name_en=project.name,
        name_ar=project.name_ar,
        vertical=brand.vertical,
        arabic_digits=settings.arabic_digits,
        static_paths=frozenset(settings.static_paths),
        tagline_en=brand.tagline_en,
        tagline_ar=brand.tagline_ar,
    )


async def template_rows(
    session: AsyncSession, template: Template, filter_expr: str | None = None
) -> tuple[list[dict[str, Any]], frozenset[str], list[FieldInfo]]:
    """The rows a template generates from: one dataset, or the cross-join of two, filtered."""
    base = await current_version(session, template.dataset_id)
    rows: list[dict[str, Any]] = [dict(r) for r in base.rows]
    columns = {c["name"]: c["type"] for c in base.columns}
    localized = set(base.localized)
    if template.join_dataset_id is not None:
        other = await current_version(session, template.join_dataset_id)
        rename = {
            c["name"]: (f"j_{c['name']}" if c["name"] in columns else c["name"])
            for c in other.columns
        }
        joined_rows = [{rename[k]: v for k, v in r.items()} for r in other.rows]
        columns.update({rename[c["name"]]: c["type"] for c in other.columns})
        localized |= {
            base_name
            for base_name in other.localized
            if rename.get(f"{base_name}_en") == f"{base_name}_en"
        }
        rows = [{**a, **b} for a in rows for b in joined_rows]
    fields = [
        FieldInfo(name=name, type=ctype, localized=False) for name, ctype in columns.items()
    ] + [FieldInfo(name=name, type="text", localized=True) for name in sorted(localized)]
    source = template.filter_expr if filter_expr is None else filter_expr
    if source.strip():
        try:
            expression = compile_expression(source, set(columns) | localized)
        except ExprError as exc:
            raise AppError("INVALID_FILTER", str(exc), 422, {"position": exc.position}) from exc
        frozen = frozenset(localized)
        rows = [
            r for r in rows if expression.matches({**r, **{b: r.get(f"{b}_en") for b in frozen}})
        ]
    return rows, frozenset(localized), fields


async def _load(
    session: AsyncSession, template_id: uuid.UUID, user_id: uuid.UUID, minimum: Role
) -> tuple[Template, Project, TemplateSpec]:
    template = await session.get(Template, template_id)
    if template is None:
        raise NotFound("Template")
    project, _ = await require_project(session, template.project_id, user_id, minimum)
    spec_row = await session.scalar(
        select(TemplateVersion.spec).where(
            TemplateVersion.template_id == template.id,
            TemplateVersion.version == template.current_version,
        )
    )
    if spec_row is None:
        raise NotFound("Template version")
    return template, project, TemplateSpec.model_validate(spec_row)


async def _out(session: AsyncSession, template: Template, spec: TemplateSpec) -> TemplateOut:
    rows, _, fields = await template_rows(session, template)
    counts = dict(
        (
            await session.execute(
                select(Page.status, func.count())
                .where(Page.template_id == template.id)
                .group_by(Page.status)
            )
        ).all()
    )
    return TemplateOut(
        id=template.id,
        project_id=template.project_id,
        name=template.name,
        dataset_id=template.dataset_id,
        join_dataset_id=template.join_dataset_id,
        filter_expr=template.filter_expr,
        current_version=template.current_version,
        spec=spec,
        fields=fields,
        row_count=len(rows),
        page_counts={str(k.value if hasattr(k, "value") else k): v for k, v in counts.items()},
        last_generated_at=template.last_generated_at,
        updated_at=template.updated_at,
    )


def _issues(errors: list[RenderError]) -> list[SpecIssue]:
    return [SpecIssue(field=e.field, message=e.message, line=e.line) for e in errors]


async def check_dataset(
    session: AsyncSession, dataset_id: uuid.UUID, project_id: uuid.UUID
) -> None:
    dataset = await session.get(Dataset, dataset_id)
    if dataset is None or dataset.project_id != project_id:
        raise NotFound("Dataset")


def ensure_valid(
    spec: TemplateSpec,
    rows: list[dict[str, Any]],
    localized: frozenset[str],
    fields: list[FieldInfo],
    project: Project,
) -> None:
    """Compile every string, then render a few real rows: typos in field names and anything the
    sandbox blocks only show up at render time, and must not be saved."""
    names = {f.name for f in fields if not f.localized}
    errors = validate_spec(spec, names | set(localized))
    if not errors:
        for row in rows[:TRIAL_ROWS]:
            try:
                preview_row(spec, row, localized, project_context(project), names)
            except RenderError as exc:
                errors = [exc]
                break
    if errors:
        raise AppError(
            "INVALID_TEMPLATE",
            "The template has errors",
            422,
            {"issues": [i.model_dump(by_alias=True) for i in _issues(errors)]},
        )


async def create_template(
    db: Database, project_id: uuid.UUID, data: TemplateCreate, user_id: uuid.UUID
) -> TemplateOut:
    if data.spec is None and data.library_key is None:
        raise AppError("SPEC_REQUIRED", "Provide a spec or a library template key", 422)
    if data.library_key is not None and data.library_key not in LIBRARY:
        raise NotFound("Library template")
    spec = data.spec or library_spec(str(data.library_key))
    async with db.session() as session, session.begin():
        project, _ = await require_project(session, project_id, user_id, Role.EDITOR)
        await check_dataset(session, data.dataset_id, project_id)
        if data.join_dataset_id is not None:
            await check_dataset(session, data.join_dataset_id, project_id)
        template = Template(
            project_id=project_id,
            name=data.name,
            dataset_id=data.dataset_id,
            join_dataset_id=data.join_dataset_id,
            filter_expr=data.filter_expr,
            current_version=1,
        )
        session.add(template)
        await session.flush()
        rows, localized, fields = await template_rows(session, template)
        await asyncio.to_thread(ensure_valid, spec, rows, localized, fields, project)
        session.add(
            TemplateVersion(
                template_id=template.id,
                version=1,
                spec=spec.model_dump(mode="json", by_alias=True),
                note="Created",
                created_by=user_id,
            )
        )
        await session.flush()
        await session.refresh(template)
        return await _out(session, template, spec)


async def update_template(
    db: Database, template_id: uuid.UUID, data: TemplateUpdate, user_id: uuid.UUID
) -> TemplateOut:
    async with db.session() as session, session.begin():
        template, project, spec = await _load(session, template_id, user_id, Role.EDITOR)
        await session.refresh(template, with_for_update=True)
        if data.name is not None:
            template.name = data.name
        if data.filter_expr is not None:
            template.filter_expr = data.filter_expr
        rows, localized, fields = await template_rows(session, template)
        if data.spec is not None:
            await asyncio.to_thread(ensure_valid, data.spec, rows, localized, fields, project)
            if data.spec != spec:
                template.current_version += 1
                session.add(
                    TemplateVersion(
                        template_id=template.id,
                        version=template.current_version,
                        spec=data.spec.model_dump(mode="json", by_alias=True),
                        note=data.note,
                        created_by=user_id,
                    )
                )
                spec = data.spec
        await session.flush()
        await session.refresh(template)
        return await _out(session, template, spec)


async def get_template(db: Database, template_id: uuid.UUID, user_id: uuid.UUID) -> TemplateOut:
    async with db.session() as session:
        template, _, spec = await _load(session, template_id, user_id, Role.VIEWER)
        return await _out(session, template, spec)


async def list_templates(
    db: Database, project_id: uuid.UUID, user_id: uuid.UUID
) -> list[TemplateOut]:
    async with db.session() as session:
        await require_project(session, project_id, user_id)
        templates = (
            await session.execute(
                select(Template)
                .where(Template.project_id == project_id)
                .order_by(Template.created_at)
            )
        ).scalars()
        out = []
        for template in list(templates):
            spec_row = await session.scalar(
                select(TemplateVersion.spec).where(
                    TemplateVersion.template_id == template.id,
                    TemplateVersion.version == template.current_version,
                )
            )
            out.append(await _out(session, template, TemplateSpec.model_validate(spec_row)))
        return out


async def versions(
    db: Database, template_id: uuid.UUID, user_id: uuid.UUID
) -> list[dict[str, Any]]:
    async with db.session() as session:
        await _load(session, template_id, user_id, Role.VIEWER)
        rows = (
            await session.execute(
                select(TemplateVersion.version, TemplateVersion.note, TemplateVersion.created_at)
                .where(TemplateVersion.template_id == template_id)
                .order_by(TemplateVersion.version.desc())
            )
        ).all()
    return [{"version": r[0], "note": r[1], "createdAt": r[2].isoformat()} for r in rows]


async def version_spec(
    db: Database, template_id: uuid.UUID, version: int, user_id: uuid.UUID
) -> TemplateSpec:
    async with db.session() as session:
        await _load(session, template_id, user_id, Role.VIEWER)
        raw = await session.scalar(
            select(TemplateVersion.spec).where(
                TemplateVersion.template_id == template_id, TemplateVersion.version == version
            )
        )
    if raw is None:
        raise NotFound("Template version")
    return TemplateSpec.model_validate(raw)


async def preview(
    db: Database, template_id: uuid.UUID, data: PreviewIn, user_id: uuid.UUID
) -> PreviewOut:
    async with db.session() as session:
        template, project, spec = await _load(session, template_id, user_id, Role.VIEWER)
        rows, localized, fields = await template_rows(session, template, data.filter_expr)
    spec = data.spec or spec
    if not rows:
        return PreviewOut(row_index=0, total_rows=0, row={}, pages=[], issues=[])
    index = min(data.row_index, len(rows) - 1)
    field_names = {f.name for f in fields if not f.localized}
    # Compiling and rendering are CPU work: in a thread, so a slow template only slows its author.
    errors = await asyncio.to_thread(validate_spec, spec, field_names | set(localized))
    pages: list[PreviewPage] = []
    if not errors:
        try:
            drafts = await asyncio.to_thread(
                preview_row, spec, rows[index], localized, project_context(project), field_names
            )
        except RenderError as exc:
            errors = [exc]
        else:
            pages = [
                PreviewPage(
                    locale=p.locale,
                    path=p.path,
                    title=p.title,
                    meta=p.meta,
                    h1=p.h1,
                    content=p.content,
                    quality=p.quality_json(),
                    words=p.words,
                    unique_ratio=round(p.unique_ratio, 3),
                )
                for p in drafts
            ]
    return PreviewOut(
        row_index=index, total_rows=len(rows), row=rows[index], pages=pages, issues=_issues(errors)
    )


async def dry_run(
    db: Database, template_id: uuid.UUID, data: DryRunIn, user_id: uuid.UUID
) -> DryRunOut:
    from app.modules.pages.generation import diff_counts, load_others

    async with db.session() as session:
        template, project, spec = await _load(session, template_id, user_id, Role.VIEWER)
        rows, localized, fields = await template_rows(session, template, data.filter_expr)
        others = await load_others(session, project.id, template.id)
        existing = await diff_counts_source(session, template.id)
    spec = data.spec or spec
    known = {f.name for f in fields if not f.localized} | set(localized)
    errors = await asyncio.to_thread(validate_spec, spec, known)
    if errors:
        return DryRunOut(
            summary={},
            diff={},
            held=[],
            clusters=[],
            cannibalization=[],
            row_errors=[],
            issues=_issues(errors),
        )
    try:
        plan = await asyncio.to_thread(
            plan_generation,
            TemplateInput(str(template.id), spec, rows, localized),
            project_context(project),
            others,
        )
    except RenderError as exc:
        return DryRunOut(
            summary={},
            diff={},
            held=[],
            clusters=[],
            cannibalization=[],
            row_errors=[],
            issues=_issues([exc]),
        )
    held = [
        {
            "locale": p.locale,
            "path": p.path,
            "title": p.title,
            "reasons": [g.message for g in p.gates.values() if g.status == "fail"],
        }
        for p in plan.pages
        if p.held
    ]
    return DryRunOut(
        summary=plan.summary(),
        diff=diff_counts(plan, existing),
        held=held[:200],
        clusters=plan.clusters[:100],
        cannibalization=plan.cannibalization[:100],
        row_errors=[
            {"row": e.row, "field": e.field, "message": e.message} for e in plan.row_errors[:200]
        ],
        issues=[],
    )


async def diff_counts_source(
    session: AsyncSession, template_id: uuid.UUID
) -> dict[tuple[str, str], str]:
    rows = (
        await session.execute(
            select(Page.locale, Page.path, Page.content_hash).where(
                Page.template_id == template_id, Page.status != "gone"
            )
        )
    ).all()
    return {(r[0], r[1]): r[2] for r in rows}


def library() -> list[LibraryEntry]:
    out = []
    for key, entry in LIBRARY.items():
        try:
            spec = TemplateSpec.model_validate(entry["spec"])
        except ValidationError:  # pragma: no cover - library is tested
            continue
        out.append(
            LibraryEntry(key=key, name=entry["name"], description=entry["description"], spec=spec)
        )
    return out


def sample_context(
    row: dict[str, Any], localized: frozenset[str], project: Project
) -> dict[str, Any]:
    return row_context(row, localized, "en", project_context(project))

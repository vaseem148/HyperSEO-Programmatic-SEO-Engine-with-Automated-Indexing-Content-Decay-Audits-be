"""Generation pipeline: dataset rows + template -> pages with links, quality and a content hash.

Pure and synchronous (no database), so the API job, the dry run, the benchmark and the tests all
run exactly the same code. Steps:

1. Render every row in every locale (sandboxed Jinja2). The URL is rendered once, in English.
2. Per-page gates: thin content, unique-data ratio, required fields, title/meta length.
3. Near-duplicates per locale (MinHash + LSH); the richest page of a cluster stays canonical.
4. Pages with a failing gate are *held*. Held pages get no inbound links (hubs, related, nearby).
5. Linking: related (same area, other types), nearby (same type, nearest areas by haversine),
   breadcrumbs, area and type hubs, and a home page per locale.
6. Link graph over the whole project: click depth (BFS from home), orphans, internal PageRank.
7. Structural gates: title uniqueness, cannibalization, broken links, depth, orphans, hreflang.
8. Content hash over everything a visitor sees; only a changed hash becomes a new revision.
"""

import hashlib
import json
import math
import time
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from app.engine import graph as graphlib
from app.engine import quality as q
from app.engine.expr import ExprError, compile_expression
from app.engine.minhash import MinHasher, Vocabulary, near_duplicate_clusters, shingle_hashes
from app.engine.quality import Gate
from app.engine.render import RenderBudgetError, Rendered, Renderer, RenderError
from app.engine.spec import Section, TemplateSpec
from app.engine.textutil import normalize_keyword, slugify, strip_tags, tokens

NEAR_DUP_THRESHOLD = 0.85
TYPE_HUB_LINKS = 200
CTX_NAMES = frozenset({"locale", "is_ar", "brand"})
PATH_SAFE = set("abcdefghijklmnopqrstuvwxyz0123456789-/")

HUB_TEXT: dict[str, dict[str, dict[str, str]]] = {
    "real_estate": {
        "area_title": {"en": "{name} property guide", "ar": "دليل العقارات في {name}"},
        "area_intro": {
            "en": "{n} guides for {name}, covering {types}.",
            "ar": "{n} أدلة عن {name} تشمل {types}.",
        },
        "type_title": {"en": "{name} in Dubai by community", "ar": "{name} في دبي حسب المنطقة"},
        "type_intro": {
            "en": "Compare {name} across {n} guides in {areas} communities.",
            "ar": "قارن {name} عبر {n} دليلاً في {areas} مناطق.",
        },
        "home_areas": {"en": "Browse by community", "ar": "تصفح حسب المنطقة"},
        "home_types": {"en": "Browse by property type", "ar": "تصفح حسب نوع العقار"},
    },
    "services": {
        "area_title": {"en": "Home services in {name}", "ar": "خدمات منزلية في {name}"},
        "area_intro": {
            "en": "{n} services available in {name}: {types}.",
            "ar": "{n} خدمات متوفرة في {name}: {types}.",
        },
        "type_title": {"en": "{name} across Dubai", "ar": "{name} في جميع أنحاء دبي"},
        "type_intro": {
            "en": "{name} in {areas} areas, with local prices and response times.",
            "ar": "{name} في {areas} مناطق مع الأسعار المحلية وأوقات الاستجابة.",
        },
        "home_areas": {"en": "Browse by area", "ar": "تصفح حسب المنطقة"},
        "home_types": {"en": "Browse by service", "ar": "تصفح حسب الخدمة"},
    },
}
HUB_TEXT["other"] = HUB_TEXT["real_estate"]
HOME_CRUMB = {"en": "Home", "ar": "الرئيسية"}
HUB_LINKS_TITLE = {"en": "All guides", "ar": "جميع الأدلة"}


@dataclass(frozen=True)
class ProjectContext:
    locales: Sequence[str]
    name_en: str
    name_ar: str
    vertical: str = "real_estate"
    arabic_digits: bool = False
    static_paths: frozenset[str] = frozenset()
    tagline_en: str = ""
    tagline_ar: str = ""

    def name(self, locale: str) -> str:
        return (self.name_ar or self.name_en) if locale == "ar" else self.name_en


@dataclass
class TemplateInput:
    template_id: str
    spec: TemplateSpec
    rows: Sequence[Mapping[str, Any]]
    localized: frozenset[str]


@dataclass
class ExistingPage:
    """A page of another template (or a hub) loaded from the database, for project-wide checks."""

    template_id: str | None
    locale: str
    path: str
    kind: str
    title: str
    h1: str
    meta: str
    keyword_norm: str
    area_key: str | None
    area_name: str | None
    type_key: str | None
    type_name: str | None
    lat: float | None
    lng: float | None
    value_score: float
    links_out: list[str]
    gates: list[Gate]
    held: bool


@dataclass
class PageDraft:
    locale: str
    path: str
    kind: str  # page | hub | home
    template_id: str | None
    row_index: int | None
    title: str
    meta: str
    h1: str
    keyword: str = ""
    keyword_norm: str = ""
    sections: list[dict[str, Any]] = field(default_factory=list)
    words: int = 0
    data_tokens: int = 0
    total_tokens: int = 0
    missing: list[str] = field(default_factory=list)
    area_key: str | None = None
    area_name: str | None = None
    type_key: str | None = None
    type_name: str | None = None
    lat: float | None = None
    lng: float | None = None
    value_score: float = 0.3
    facts: dict[str, Any] = field(default_factory=dict)
    body_tokens: list[str] = field(default_factory=list)
    identity: frozenset[str] = frozenset()
    breadcrumbs: list[dict[str, str]] = field(default_factory=list)
    links_out: list[str] = field(default_factory=list)
    gates: dict[str, Gate] = field(default_factory=dict)
    held: bool = False
    depth: int | None = None
    inlinks: int = 0
    pagerank: float = 0.0
    score: int = 100
    bucket: str = "pass"
    content: dict[str, Any] = field(default_factory=dict)
    content_hash: str = ""

    @property
    def unique_ratio(self) -> float:
        return self.data_tokens / self.total_tokens if self.total_tokens else 0.0

    def quality_json(self) -> dict[str, Any]:
        ordered = [self.gates[g] for g in q.GATE_ORDER if g in self.gates]
        return {"score": self.score, "bucket": self.bucket, "gates": [g.to_dict() for g in ordered]}


@dataclass
class RowError:
    row: int  # 1-based data row number
    field: str
    message: str


@dataclass
class GenerationPlan:
    pages: list[PageDraft]
    hubs: list[PageDraft]
    others: dict[tuple[str, str], tuple[list[Gate], int, int | None, float]]
    row_errors: list[RowError]
    clusters: list[dict[str, Any]]
    cannibalization: list[dict[str, Any]]
    timings: dict[str, float]
    rows_in: int
    rows_used: int

    def summary(self) -> dict[str, Any]:
        buckets: dict[str, int] = defaultdict(int)
        for page in self.pages:
            buckets[page.bucket] += 1
        return {
            "rowsIn": self.rows_in,
            "rowsUsed": self.rows_used,
            "pages": len(self.pages),
            "hubs": len(self.hubs),
            "held": sum(p.held for p in self.pages),
            "pass": buckets["pass"],
            "warn": buckets["warn"],
            "fail": buckets["fail"],
            "rowErrors": len(self.row_errors),
            "duplicateClusters": len(self.clusters),
            "cannibalizationGroups": len(self.cannibalization),
            "timings": {k: round(v, 3) for k, v in self.timings.items()},
        }


# ---------------------------------------------------------------------------------------------
# Rendering


def row_context(
    row: Mapping[str, Any], localized: Iterable[str], locale: str, project: ProjectContext
) -> dict[str, Any]:
    ctx: dict[str, Any] = {k: v for k, v in row.items() if not k.startswith("_")}
    for base in localized:
        value = row.get(f"{base}_{locale}")
        ctx[base] = value if value not in (None, "") else ""
    ctx.update(
        locale=locale,
        is_ar=locale == "ar",
        arabic_digits=project.arabic_digits,
        brand=project.name(locale),
    )
    return ctx


def _localized_value(row: Mapping[str, Any], base: str | None, locale: str) -> str | None:
    if not base:
        return None
    value = row.get(f"{base}_{locale}") or row.get(base)
    return str(value) if value not in (None, "") else None


def missing_fields(
    row: Mapping[str, Any], required: Sequence[str], localized: frozenset[str], locale: str
) -> list[str]:
    out: list[str] = []
    for name in required:
        key = f"{name}_{locale}" if name in localized else name
        if row.get(key) in (None, ""):
            out.append(key)
    return out


def _clean_path(raw: str) -> str:
    path = "/" + "/".join(slugify(seg) for seg in raw.strip().lower().split("/") if seg.strip())
    return path if path != "/" else ""


def _accumulate(page: PageDraft, rendered: Rendered) -> None:
    """Add a rendered fragment to the page's counters.

    Identity tokens (the page's own area and type names) are row values, but a page that differs
    from its siblings *only* by name is a doorway page. So they don't count as unique data, and
    they are masked before shingling, which makes "same numbers, different name" pages collide
    in the near-duplicate check.
    """
    identity = page.identity
    page.data_tokens += sum(1 for t in rendered.data_words if t not in identity)
    page.total_tokens += rendered.total_tokens
    words = tokens(strip_tags(rendered.text))
    page.words += len(words)
    body = page.body_tokens
    for word in words:
        token = "§" if word in identity else word
        if token == "§" and body and body[-1] == "§":
            continue  # "Al Barsha" and "Al Barsha South" both become one placeholder
        body.append(token)


def render_page(
    renderer: Renderer,
    spec: TemplateSpec,
    template_id: str,
    row: Mapping[str, Any],
    row_index: int,
    locale: str,
    path: str,
    localized: frozenset[str],
    project: ProjectContext,
    conditions: Mapping[str, Any],
) -> PageDraft:
    renderer.start_page()
    ctx = row_context(row, localized, locale, project)
    identity: set[str] = set()
    for base in (spec.area_field, spec.type_field):
        for loc in {locale, "en"}:
            identity.update(tokens(_localized_value(row, base, loc) or ""))
    title = renderer.render_text(f"title.{locale}", spec.title.get(locale), ctx)
    meta = renderer.render_text(f"meta.{locale}", spec.meta.get(locale), ctx)
    h1 = renderer.render_text(f"h1.{locale}", spec.h1.get(locale), ctx)
    keyword = renderer.render_text(
        f"primary_keyword.{locale}", spec.primary_keyword.get(locale), ctx
    )
    page = PageDraft(
        locale=locale,
        path=path,
        kind="page",
        template_id=template_id,
        row_index=row_index,
        title=title.text,
        meta=meta.text,
        h1=h1.text,
        keyword=keyword.text,
        keyword_norm=normalize_keyword(keyword.text),
        identity=frozenset(identity),
    )
    _accumulate(page, h1)
    for i, section in enumerate(spec.sections):
        cond = conditions.get(f"sections[{i}].when")
        if cond is not None and not cond.matches(ctx):
            continue
        rendered_section = _render_section(renderer, section, i, locale, row, ctx, page, conditions)
        if rendered_section is not None:
            page.sections.append(rendered_section)
    page.missing = missing_fields(row, spec.required_fields, localized, locale)
    page.area_key = slugify(_localized_value(row, spec.area_field, "en") or "") or None
    page.area_name = _localized_value(row, spec.area_field, locale)
    page.type_key = slugify(_localized_value(row, spec.type_field, "en") or "") or None
    page.type_name = _localized_value(row, spec.type_field, locale)
    page.lat = _float(row.get("lat") if "lat" in row else row.get("latitude"))
    page.lng = _float(row.get("lng") if "lng" in row else row.get("longitude"))
    if row.get("updated_on"):
        page.facts["dataAsOf"] = str(row.get("updated_on"))
    return page


def _float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _render_section(
    renderer: Renderer,
    section: Section,
    i: int,
    locale: str,
    row: Mapping[str, Any],
    ctx: Mapping[str, Any],
    page: PageDraft,
    conditions: Mapping[str, Any],
) -> dict[str, Any] | None:
    base = f"sections[{i}]"
    title = renderer.render_text(f"{base}.title.{locale}", section.title.get(locale), ctx)
    _accumulate(page, title)
    out: dict[str, Any] = {"kind": section.kind, "title": title.text}
    if section.kind == "intro":
        body = renderer.render_html(f"{base}.body.{locale}", section.body.get(locale), ctx)
        _accumulate(page, body)
        out["html"] = body.text
    elif section.kind == "table":
        rows = []
        for j, table_row in enumerate(section.rows):
            cond = conditions.get(f"{base}.rows[{j}].when")
            if cond is not None and not cond.matches(ctx):
                continue
            label = renderer.render_text(
                f"{base}.rows[{j}].label", table_row.label.get(locale), ctx
            )
            value = renderer.render_text(f"{base}.rows[{j}].value", table_row.value, ctx)
            if not value.text:
                continue
            _accumulate(page, label)
            _accumulate(page, value)
            rows.append({"label": label.text, "value": value.text})
        if not rows:
            return None
        out["rows"] = rows
    elif section.kind == "faq":
        items = []
        for j, item in enumerate(section.items):
            cond = conditions.get(f"{base}.items[{j}].when")
            if cond is not None and not cond.matches(ctx):
                continue
            question = renderer.render_text(f"{base}.items[{j}].q", item.q.get(locale), ctx)
            answer = renderer.render_html(f"{base}.items[{j}].a", item.a.get(locale), ctx)
            if not question.text or not answer.text:
                continue
            _accumulate(page, question)
            _accumulate(page, answer)
            items.append({"q": question.text, "a": answer.text})
        if not items:
            return None
        out["items"] = items
    elif section.kind == "cta":
        body = renderer.render_html(f"{base}.body.{locale}", section.body.get(locale), ctx)
        button = renderer.render_text(f"{base}.button.{locale}", section.button.get(locale), ctx)
        _accumulate(page, body)
        out.update(html=body.text, button=button.text, href=section.href)
    else:  # related / nearby: filled in by the linker
        out.update(links=[], limit=section.limit)
    return out


def compile_conditions(spec: TemplateSpec, fields: set[str] | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for path, source in spec.conditions():
        try:
            out[path] = compile_expression(source, fields)
        except ExprError as exc:
            raise RenderError(path, exc.message) from exc
    return out


def validate_spec(spec: TemplateSpec, fields: set[str]) -> list[RenderError]:
    """Compile every template string and condition; return all problems (not just the first)."""
    renderer = Renderer()
    errors: list[RenderError] = []
    for path, source in spec.text_fields():
        try:
            renderer.compile(path, source)
        except RenderError as exc:
            errors.append(exc)
    known = fields | {f.removesuffix("_en") for f in fields if f.endswith("_en")}
    for path, source in spec.conditions():
        try:
            compile_expression(source, known | {"locale", "is_ar", "brand"})
        except ExprError as exc:
            errors.append(RenderError(path, exc.message))
    for name in spec.required_fields:
        if name not in known:
            errors.append(RenderError("requiredFields", f"unknown field {name!r}"))
    return errors


# ---------------------------------------------------------------------------------------------
# Pipeline


def plan_generation(
    template: TemplateInput,
    project: ProjectContext,
    others: Sequence[ExistingPage] = (),
    *,
    max_pages: int = 40_000,
) -> GenerationPlan:
    timings: dict[str, float] = {}
    started = time.perf_counter()
    spec = template.spec
    renderer = Renderer()
    fields = set().union(*(set(r.keys()) for r in template.rows)) if template.rows else set()
    conditions = compile_conditions(spec, fields | set(template.localized) | CTX_NAMES)
    value_scores = _value_scores(template.rows, spec.value_field)

    pages: list[PageDraft] = []
    errors: list[RowError] = []
    seen_paths: dict[str, int] = {}
    rows_used = 0
    for index, row in enumerate(template.rows):
        try:
            en_ctx = row_context(row, template.localized, "en", project)
            path = _clean_path(renderer.render_text("url", spec.url, en_ctx).text)
            if not path:
                raise RenderError("url", "URL pattern rendered an empty path")
            if path in seen_paths:
                raise RenderError("url", f"same URL as row {seen_paths[path] + 1}: {path}")
            row_pages = [
                render_page(
                    renderer,
                    spec,
                    template.template_id,
                    row,
                    index,
                    locale,
                    path,
                    template.localized,
                    project,
                    conditions,
                )
                for locale in project.locales
            ]
        except RenderBudgetError:
            raise  # every other row would be just as slow: stop here
        except RenderError as exc:
            errors.append(RowError(index + 1, exc.field, exc.message))
            continue
        seen_paths[path] = index
        rows_used += 1
        for page in row_pages:
            page.value_score = value_scores[index]
        pages.extend(row_pages)
        if len(pages) > max_pages:
            errors.append(RowError(index + 1, "rows", f"more than {max_pages} pages; stopped"))
            break
    timings["render"] = time.perf_counter() - started

    started = time.perf_counter()
    for page in pages:
        page.gates["thin_content"] = q.thin_content(page.words, spec.min_words, spec.warn_words)
        page.gates["unique_data"] = q.unique_data(
            page.data_tokens, page.total_tokens, spec.min_unique_ratio, spec.warn_unique_ratio
        )
        page.gates["required_fields"] = q.required_fields(page.missing)
        page.gates["title_length"] = q.title_length(page.title, page.locale)
        page.gates["meta_length"] = q.meta_length(page.meta)
    clusters = _near_duplicates(pages)
    for page in pages:
        page.held = any(g.status == "fail" for g in page.gates.values())
    timings["local_gates"] = time.perf_counter() - started

    started = time.perf_counter()
    hubs = _link_and_build_hubs(pages, others, spec, project)
    timings["linking"] = time.perf_counter() - started

    started = time.perf_counter()
    other_results, cannibal = _structural_gates(pages, hubs, others, project)
    timings["structural_gates"] = time.perf_counter() - started

    for page in [*pages, *hubs]:
        page.score, page.bucket = q.summarize(page.gates.values())
        page.content = build_content(page)
        page.content_hash = content_hash(page.content)
    timings["total"] = sum(timings.values())
    return GenerationPlan(
        pages=pages,
        hubs=hubs,
        others=other_results,
        row_errors=errors,
        clusters=clusters,
        cannibalization=cannibal,
        timings=timings,
        rows_in=len(template.rows),
        rows_used=rows_used,
    )


def _value_scores(rows: Sequence[Mapping[str, Any]], value_field: str | None) -> list[float]:
    if not value_field:
        return [0.5] * len(rows)
    values = [_float(r.get(value_field)) for r in rows]
    known = [v for v in values if v is not None]
    if not known:
        return [0.5] * len(rows)
    low, high = min(known), max(known)
    span = (high - low) or 1.0
    return [0.3 if v is None else round(0.05 + 0.95 * (v - low) / span, 4) for v in values]


def _near_duplicates(pages: list[PageDraft]) -> list[dict[str, Any]]:
    vocab = Vocabulary()
    hasher = MinHasher()
    by_locale: dict[str, list[int]] = defaultdict(list)
    for i, page in enumerate(pages):
        by_locale[page.locale].append(i)
    out: list[dict[str, Any]] = []
    for locale, indices in by_locale.items():
        shingles = [shingle_hashes(vocab.hashes(pages[i].body_tokens)) for i in indices]
        clusters, best = near_duplicate_clusters(
            shingles, threshold=NEAR_DUP_THRESHOLD, hasher=hasher
        )
        canonical: set[int] = set()
        for cluster in clusters:
            members = [indices[m] for m in cluster.members]
            keep = max(members, key=lambda i: (pages[i].value_score, pages[i].data_tokens, -i))
            canonical.add(keep)
            out.append(
                {
                    "locale": locale,
                    "paths": [pages[i].path for i in members],
                    "canonical": pages[keep].path,
                    "similarity": cluster.max_similarity,
                }
            )
        for local, i in enumerate(indices):
            partner = best.get(local)
            if partner is None:
                pages[i].gates["near_duplicate"] = q.near_duplicate(
                    None, 0.0, True, NEAR_DUP_THRESHOLD
                )
            else:
                other = pages[indices[partner[0]]]
                pages[i].gates["near_duplicate"] = q.near_duplicate(
                    other.path, partner[1], i in canonical, NEAR_DUP_THRESHOLD
                )
    return out


def _link_and_build_hubs(
    pages: list[PageDraft],
    others: Sequence[ExistingPage],
    spec: TemplateSpec,
    project: ProjectContext,
) -> list[PageDraft]:
    text = HUB_TEXT.get(project.vertical, HUB_TEXT["real_estate"])
    live = [p for p in pages if not p.held]
    by_area: dict[tuple[str, str], list[PageDraft]] = defaultdict(list)
    by_type: dict[tuple[str, str], list[PageDraft]] = defaultdict(list)
    for page in live:
        if page.area_key:
            by_area[(page.locale, page.area_key)].append(page)
        if page.type_key:
            by_type[(page.locale, page.type_key)].append(page)

    nearby: dict[tuple[str, str], _NearbyIndex] = {}
    for page in pages:
        page.breadcrumbs = [{"path": "/", "name": HOME_CRUMB.get(page.locale, "Home")}]
        if page.area_key and page.area_name:
            page.breadcrumbs.append({"path": f"/areas/{page.area_key}", "name": page.area_name})
        page.breadcrumbs.append({"path": page.path, "name": page.h1 or page.title})
        links: list[str] = [c["path"] for c in page.breadcrumbs[:-1]]
        for section in page.sections:
            if section["kind"] == "related":
                candidates = [
                    p
                    for p in by_area.get((page.locale, page.area_key or ""), [])
                    if p is not page and p.path != page.path
                ]
                candidates.sort(key=lambda p: (p.type_key == page.type_key, -p.value_score, p.path))
                section["links"] = [
                    {"path": p.path, "title": p.h1 or p.title}
                    for p in candidates[: section["limit"]]
                ]
            elif section["kind"] == "nearby":
                group = (page.locale, page.type_key or "")
                if group not in nearby:
                    nearby[group] = _NearbyIndex(by_type.get(group, []))
                section["links"] = nearby[group].nearest(page, section["limit"])
            elif section["kind"] == "cta" and section.get("href", "").startswith("/"):
                links.append(section["href"])
            links.extend(link["path"] for link in section.get("links", []))
        page.links_out = list(dict.fromkeys(links))

    # Hubs cover every template: merge other templates' indexable pages in.
    for other in others:
        if other.held or other.kind != "page":
            continue
        stub = PageDraft(
            locale=other.locale,
            path=other.path,
            kind="page",
            template_id=other.template_id,
            row_index=None,
            title=other.title,
            meta=other.meta,
            h1=other.h1,
            area_key=other.area_key,
            area_name=other.area_name,
            type_key=other.type_key,
            type_name=other.type_name,
            lat=other.lat,
            lng=other.lng,
            value_score=other.value_score,
        )
        if other.area_key:
            by_area[(other.locale, other.area_key)].append(stub)
        if other.type_key:
            by_type[(other.locale, other.type_key)].append(stub)

    hubs: list[PageDraft] = []
    for (locale, key), members in sorted(by_area.items()):
        name = members[0].area_name or key
        types = sorted({m.type_name for m in members if m.type_name})
        hubs.append(
            _hub(
                locale,
                f"/areas/{key}",
                text["area_title"][locale].format(name=name),
                text["area_intro"][locale].format(
                    n=len(members), name=name, types=_join(types[:6], locale)
                ),
                members,
                name,
                area_key=key,
            )
        )
    for (locale, key), members in sorted(by_type.items()):
        name = members[0].type_name or key
        areas = {m.area_key for m in members if m.area_key}
        # Area hubs list every page. A type hub can span the whole site, so past the limit it
        # keeps pages that have no area hub, then the most valuable ones.
        listed = sorted(members, key=lambda m: (bool(m.area_key), -m.value_score, m.path))
        hubs.append(
            _hub(
                locale,
                f"/types/{key}",
                text["type_title"][locale].format(name=name),
                text["type_intro"][locale].format(n=len(members), name=name, areas=len(areas)),
                listed[:TYPE_HUB_LINKS],
                name,
                type_key=key,
            )
        )
    # Breadcrumbs may point at an area hub that was not built (every page in the area is held).
    hub_paths = {(h.locale, h.path) for h in hubs}
    for page in pages:
        page.breadcrumbs = [
            c
            for i, c in enumerate(page.breadcrumbs)
            if i in (0, len(page.breadcrumbs) - 1) or (page.locale, c["path"]) in hub_paths
        ]
        page.links_out = [
            link
            for link in page.links_out
            if not link.startswith("/areas/") or (page.locale, link) in hub_paths
        ]
    for locale in project.locales:
        area_hubs = [h for h in hubs if h.locale == locale and h.path.startswith("/areas/")]
        type_hubs = [h for h in hubs if h.locale == locale and h.path.startswith("/types/")]
        sections: list[dict[str, Any]] = []
        if area_hubs:
            sections.append(_links_section(text["home_areas"][locale], area_hubs))
        if type_hubs:
            sections.append(_links_section(text["home_types"][locale], type_hubs))
        tagline = project.tagline_ar if locale == "ar" else project.tagline_en
        home = PageDraft(
            locale=locale,
            path="/",
            kind="home",
            template_id=None,
            row_index=None,
            title=project.name(locale) + (f" | {tagline}" if tagline else ""),
            meta=tagline or project.name(locale),
            h1=tagline or project.name(locale),
            sections=sections,
        )
        home.breadcrumbs = [{"path": "/", "name": HOME_CRUMB.get(locale, "Home")}]
        home.links_out = [h.path for h in [*area_hubs, *type_hubs]]
        hubs.append(home)
    return hubs


def _join(items: Sequence[str], locale: str) -> str:
    """ "apartments, villas and townhouses" / "شقق، فلل وتاون هاوس"."""
    if locale != "ar":
        items = [i if i[1:2].isupper() else i[:1].lower() + i[1:] for i in items]
    if len(items) < 2:
        return "".join(items)
    head, last = items[:-1], items[-1]
    return "، ".join(head) + f" و{last}" if locale == "ar" else ", ".join(head) + f" and {last}"


def _links_section(title: str, targets: Sequence[PageDraft]) -> dict[str, Any]:
    """A hub's link list. `note` is the target's meta description, so a hub shows the headline
    numbers of every page it lists instead of bare links."""
    return {
        "kind": "links",
        "title": title,
        "links": [{"path": t.path, "title": t.h1 or t.title, "note": t.meta} for t in targets],
    }


def _hub(
    locale: str,
    path: str,
    title: str,
    intro: str,
    members: list[PageDraft],
    name: str,
    *,
    area_key: str | None = None,
    type_key: str | None = None,
) -> PageDraft:
    members = sorted(members, key=lambda p: (-p.value_score, p.path))
    lats = [m.lat for m in members if m.lat is not None]
    lngs = [m.lng for m in members if m.lng is not None]
    hub = PageDraft(
        locale=locale,
        path=path,
        kind="hub",
        template_id=None,
        row_index=None,
        title=title,
        meta=intro,
        h1=title,
        area_key=area_key,
        area_name=name if area_key else None,
        type_key=type_key,
        type_name=name if type_key else None,
        lat=float(np.mean(lats)) if area_key and lats else None,
        lng=float(np.mean(lngs)) if area_key and lngs else None,
        sections=[
            {"kind": "intro", "title": "", "html": f"<p>{_escape(intro)}</p>"},
            _links_section(HUB_LINKS_TITLE.get(locale, ""), members),
        ],
    )
    hub.breadcrumbs = [
        {"path": "/", "name": HOME_CRUMB.get(locale, "Home")},
        {"path": path, "name": name},
    ]
    hub.links_out = ["/", *[m.path for m in members]]
    return hub


def _escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


class _NearbyIndex:
    """Nearest same-type pages. Distances are computed with numpy for the whole group at once:
    a Python loop over every pair was 70% of the run time at 10,000 pages."""

    def __init__(self, members: Iterable[PageDraft]) -> None:
        # Sorted by path so equal distances (same community) always rank the same way.
        self.members = sorted(
            (m for m in members if m.lat is not None and m.lng is not None), key=lambda m: m.path
        )
        self.lats = np.array([m.lat for m in self.members], dtype=np.float64)
        self.lngs = np.array([m.lng for m in self.members], dtype=np.float64)

    def nearest(self, page: PageDraft, limit: int) -> list[dict[str, Any]]:
        if page.lat is None or page.lng is None or not self.members:
            return []
        distances = graphlib.haversine_km(page.lat, page.lng, self.lats, self.lngs)
        out: list[dict[str, Any]] = []
        for i in np.argsort(distances, kind="stable").tolist():
            other = self.members[i]
            if other.path == page.path or other.area_key == page.area_key:
                continue
            out.append(
                {
                    "path": other.path,
                    "title": other.h1 or other.title,
                    "distanceKm": round(float(distances[i]), 1),
                }
            )
            if len(out) == limit:
                break
        return out


def _structural_gates(
    pages: list[PageDraft],
    hubs: list[PageDraft],
    others: Sequence[ExistingPage],
    project: ProjectContext,
) -> tuple[dict[tuple[str, str], tuple[list[Gate], int, int | None, float]], list[dict[str, Any]]]:
    nodes: list[dict[str, Any]] = []
    for page in [*pages, *hubs]:
        nodes.append(
            {
                "locale": page.locale,
                "path": page.path,
                "kind": page.kind,
                "template": page.template_id,
                "title": page.title,
                "keyword": page.keyword_norm,
                "links": page.links_out,
                "held": page.held,
                "draft": page,
            }
        )
    own_templates = {p.template_id for p in pages}
    for other in others:
        if other.kind != "page" or other.template_id in own_templates:
            continue
        nodes.append(
            {
                "locale": other.locale,
                "path": other.path,
                "kind": other.kind,
                "template": other.template_id,
                "title": other.title,
                "keyword": other.keyword_norm,
                "links": other.links_out,
                "held": other.held,
                "draft": None,
                "gates": other.gates,
            }
        )
    index = {(n["locale"], n["path"]): i for i, n in enumerate(nodes)}
    edges: list[tuple[int, int]] = []
    broken: dict[int, list[str]] = defaultdict(list)
    for i, node in enumerate(nodes):
        for target in node["links"]:
            j = index.get((node["locale"], target))
            if j is not None:
                if j != i:
                    edges.append((i, j))
            elif target not in project.static_paths:
                broken[i].append(target)
    roots = [i for i, n in enumerate(nodes) if n["kind"] == "home"]
    metrics = graphlib.graph_metrics(len(nodes), edges, roots)

    title_groups: dict[tuple[str, str], list[int]] = defaultdict(list)
    keyword_groups: dict[tuple[str, str], list[int]] = defaultdict(list)
    hreflang_groups: dict[tuple[str | None, str], list[int]] = defaultdict(list)
    for i, node in enumerate(nodes):
        if node["kind"] != "page":
            continue
        hreflang_groups[(node["template"], node["path"])].append(i)
        if node["held"]:
            continue
        title_groups[(node["locale"], node["title"].strip().lower())].append(i)
        if node["keyword"]:
            keyword_groups[(node["locale"], node["keyword"])].append(i)

    cannibal_out = [
        {"locale": loc, "keyword": kw, "paths": [nodes[i]["path"] for i in members]}
        for (loc, kw), members in keyword_groups.items()
        if len(members) > 1
    ]
    results: dict[tuple[str, str], tuple[list[Gate], int, int | None, float]] = {}
    for i, node in enumerate(nodes):
        gates: dict[str, Gate] = {}
        depth = metrics.depth[i]
        gates["broken_links"] = q.broken_links(broken.get(i, []))
        if node["kind"] == "page":
            same_title = title_groups.get((node["locale"], node["title"].strip().lower()), [])
            gates["title_unique"] = q.title_unique(0 if node["held"] else len(same_title) - 1)
            peers = keyword_groups.get((node["locale"], node["keyword"]), [])
            competitors = [nodes[j]["path"] for j in peers if j != i] if not node["held"] else []
            gates["cannibalization"] = q.cannibalization(node["keyword"], competitors)
            group = hreflang_groups[(node["template"], node["path"])]
            present = [nodes[j]["locale"] for j in group]
            indexable = [nodes[j]["locale"] for j in group if not nodes[j]["held"]]
            gates["hreflang"] = q.hreflang(present, list(project.locales), indexable)
        if node["held"]:
            gates["click_depth"] = q.skipped("click_depth", "Held pages are not linked")
            gates["orphan"] = q.skipped("orphan", "Held pages are not linked")
        else:
            gates["click_depth"] = q.click_depth(depth)
            if node["kind"] != "home":
                gates["orphan"] = q.orphan(metrics.inlinks[i])
        draft: PageDraft | None = node["draft"]
        if draft is not None:
            draft.gates.update(gates)
            draft.depth = depth
            draft.inlinks = metrics.inlinks[i]
            draft.pagerank = float(metrics.pagerank[i])
            if draft.kind != "page":
                draft.gates.setdefault("title_length", q.title_length(draft.title, draft.locale))
        else:
            merged = {g.gate: g for g in node["gates"]}
            merged.update(gates)
            ordered = [merged[g] for g in q.GATE_ORDER if g in merged]
            score, _bucket = q.summarize(ordered)
            results[(node["locale"], node["path"])] = (
                ordered,
                score,
                depth,
                float(metrics.pagerank[i]),
            )
    return results, cannibal_out


# ---------------------------------------------------------------------------------------------
# Content


def build_content(page: PageDraft) -> dict[str, Any]:
    content: dict[str, Any] = {
        "title": page.title,
        "meta": page.meta,
        "h1": page.h1,
        "breadcrumbs": page.breadcrumbs,
        "sections": [{k: v for k, v in s.items() if k != "limit"} for s in page.sections],
    }
    if page.area_name and page.lat is not None and page.lng is not None:
        content["place"] = {"name": page.area_name, "lat": page.lat, "lng": page.lng}
    if page.type_name:
        content["typeName"] = page.type_name
    if page.facts:
        content["facts"] = page.facts
    return content


def content_hash(content: Mapping[str, Any]) -> str:
    canonical = json.dumps(content, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def preview_row(
    spec: TemplateSpec,
    row: Mapping[str, Any],
    localized: frozenset[str],
    project: ProjectContext,
    fields: set[str],
) -> list[PageDraft]:
    """Render one row in every locale with its per-page gates (live preview in the studio)."""
    renderer = Renderer()
    conditions = compile_conditions(spec, fields | set(localized) | CTX_NAMES)
    path = _clean_path(
        renderer.render_text("url", spec.url, row_context(row, localized, "en", project)).text
    )
    out = []
    for locale in project.locales:
        page = render_page(
            renderer, spec, "preview", row, 0, locale, path, localized, project, conditions
        )
        page.gates["thin_content"] = q.thin_content(page.words, spec.min_words, spec.warn_words)
        page.gates["unique_data"] = q.unique_data(
            page.data_tokens, page.total_tokens, spec.min_unique_ratio, spec.warn_unique_ratio
        )
        page.gates["required_fields"] = q.required_fields(page.missing)
        page.gates["title_length"] = q.title_length(page.title, page.locale)
        page.gates["meta_length"] = q.meta_length(page.meta)
        page.score, page.bucket = q.summarize(page.gates.values())
        page.held = page.bucket == "fail"
        page.breadcrumbs = [{"path": "/", "name": HOME_CRUMB.get(locale, "Home")}]
        page.content = build_content(page)
        out.append(page)
    return out

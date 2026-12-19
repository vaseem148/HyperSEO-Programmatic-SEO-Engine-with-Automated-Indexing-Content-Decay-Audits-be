"""AI features. Claude helps with *templates* and *refresh plans*; it never mass-generates page
prose. Pages get their uniqueness from data rows, which is what keeps them clear of Google's
scaled-content-abuse policy.

Every feature has a deterministic fallback and reports its `source` ("ai" or "fallback"):
* template writer -> closest library template for the description and columns;
* Arabic translation of a template -> copies glossary hits and marks everything else as missing
  (never invents a translation);
* refresh recommendations -> rules per diagnosis built from the page's own data.
"""

import re
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from app.ai.claude import Claude, ClientFactory
from app.core import metrics
from app.core.config import Settings
from app.engine.render import RenderError
from app.engine.spec import TemplateSpec
from app.modules.audits.models import DecayFinding
from app.modules.pages.models import Page
from app.modules.projects.models import Project
from app.modules.projects.schemas import GlossaryEntry
from app.modules.templates.library import LIBRARY, closest_template

JINJA_RE = re.compile(r"(\{\{.*?\}\}|\{%.*?%\}|\{#.*?#\})", re.S)
TOKEN_RE = re.compile(r"\[\[(\d+)\]\]")


# ---------------------------------------------------------------------------------------------
# Template writer


class DraftText(BaseModel):
    en: str
    ar: str


class DraftFaq(BaseModel):
    q: DraftText
    a: DraftText


class DraftRow(BaseModel):
    label: DraftText
    value: str


class DraftTemplate(BaseModel):
    url: str = Field(
        description="Path pattern using Jinja, e.g. /{{ service_key }}/{{ area_en|slugify }}"
    )
    title: DraftText
    meta: DraftText
    h1: DraftText
    primary_keyword: DraftText
    intro: DraftText
    table_title: DraftText
    table_rows: list[DraftRow]
    faq: list[DraftFaq]
    cta_title: DraftText
    cta_body: DraftText
    cta_button: DraftText
    required_fields: list[str]
    area_field: str | None
    type_field: str | None
    value_field: str | None


TEMPLATE_SYSTEM = """You write page TEMPLATES for a programmatic SEO engine (Jinja2 syntax).
Rules:
- Every page's uniqueness must come from the data columns. Reference columns with {{ column }};
  localized columns are used without the _en/_ar suffix (e.g. {{ community }}).
- Use filters: aed (currency), num (number formatting), pct, slugify. No other filters.
- Write both English and Gulf-appropriate Modern Standard Arabic. Do not invent facts, prices or
  claims that are not in the data. Keep titles under 60 characters and meta descriptions 120-155.
- URL patterns use English slugs only, e.g. /{{ type_en|slugify }}-in-{{ area_en|slugify }}.
"""


def draft_to_spec(draft: DraftTemplate) -> TemplateSpec:
    def loc(text: DraftText) -> dict[str, str]:
        return {"en": text.en, "ar": text.ar}

    return TemplateSpec.model_validate(
        {
            "url": draft.url,
            "title": loc(draft.title),
            "meta": loc(draft.meta),
            "h1": loc(draft.h1),
            "primaryKeyword": loc(draft.primary_keyword),
            "sections": [
                {"kind": "intro", "body": loc(draft.intro)},
                {
                    "kind": "table",
                    "title": loc(draft.table_title),
                    "rows": [{"label": loc(r.label), "value": r.value} for r in draft.table_rows],
                },
                {
                    "kind": "faq",
                    "items": [{"q": loc(f.q), "a": loc(f.a)} for f in draft.faq],
                },
                {"kind": "related", "title": {"en": "Related pages", "ar": "صفحات ذات صلة"}},
                {"kind": "nearby", "title": {"en": "Nearby", "ar": "مناطق قريبة"}},
                {
                    "kind": "cta",
                    "title": loc(draft.cta_title),
                    "body": loc(draft.cta_body),
                    "button": loc(draft.cta_button),
                    "href": "#contact",
                },
            ],
            "requiredFields": draft.required_fields,
            "areaField": draft.area_field,
            "typeField": draft.type_field,
            "valueField": draft.value_field,
        }
    )


@dataclass
class TemplateSuggestion:
    spec: TemplateSpec
    source: str
    library_key: str | None
    notes: list[str]


class TemplateWriter:
    def __init__(self, claude: Claude) -> None:
        self.claude = claude

    async def write(
        self,
        description: str,
        columns: dict[str, str],
        validate: Any = None,
    ) -> TemplateSuggestion:
        user = f"Describe the pages: {description}\n\nDataset columns (name: type):\n" + "\n".join(
            f"- {name}: {kind}" for name, kind in columns.items()
        )
        draft = await self.claude.parse(
            feature="template_writer",
            system=TEMPLATE_SYSTEM,
            user=user,
            output_format=DraftTemplate,
            max_tokens=4000,
            timeout_seconds=self.claude.settings.ai_timeout_seconds,
            effort="medium",
        )
        notes: list[str] = []
        if draft is not None:
            try:
                spec = draft_to_spec(draft)
                problems: list[RenderError] = validate(spec) if validate else []
                if not problems:
                    return TemplateSuggestion(spec, "ai", None, notes)
                notes.append(f"AI draft failed validation ({problems[0].message}); used library")
            except ValidationError:
                notes.append("AI draft did not match the template schema; used library")
        key = closest_template(description, set(columns))
        metrics.AI_CALLS.labels("template_writer", "fallback").inc()
        spec = TemplateSpec.model_validate(LIBRARY[key]["spec"])
        notes.append(f"Library template '{LIBRARY[key]['name']}' matched your description")
        return TemplateSuggestion(spec, "fallback", key, notes)


# ---------------------------------------------------------------------------------------------
# Arabic translation of a template


class Translated(BaseModel):
    id: int
    ar: str


class TranslationBatch(BaseModel):
    items: list[Translated]


def mask(text: str) -> tuple[str, list[str]]:
    """Replace Jinja expressions with [[n]] tokens the model must keep verbatim."""
    parts: list[str] = []

    def repl(match: re.Match[str]) -> str:
        parts.append(match.group(0))
        return f"[[{len(parts) - 1}]]"

    return JINJA_RE.sub(repl, text), parts


def unmask(text: str, parts: list[str]) -> str | None:
    """Restore tokens; None if any token is missing, duplicated or unknown."""
    found = [int(n) for n in TOKEN_RE.findall(text)]
    if sorted(found) != list(range(len(parts))):
        return None
    return TOKEN_RE.sub(lambda m: parts[int(m.group(1))], text)


def localized_fields(spec: TemplateSpec) -> list[tuple[str, Any]]:
    """(path, Localized) pairs of every translatable string in a template."""
    out: list[tuple[str, Any]] = [
        ("title", spec.title),
        ("meta", spec.meta),
        ("h1", spec.h1),
        ("primaryKeyword", spec.primary_keyword),
    ]
    for i, section in enumerate(spec.sections):
        base = f"sections[{i}]"
        out += [(f"{base}.title", section.title), (f"{base}.body", section.body)]
        out.append((f"{base}.button", section.button))
        out += [(f"{base}.rows[{j}].label", row.label) for j, row in enumerate(section.rows)]
        for j, item in enumerate(section.items):
            out += [(f"{base}.items[{j}].q", item.q), (f"{base}.items[{j}].a", item.a)]
    return [(path, value) for path, value in out if value.en.strip()]


def glossary_hits(text: str, glossary: list[GlossaryEntry]) -> list[GlossaryEntry]:
    lower = text.lower()
    return [g for g in glossary if g.en.lower() in lower]


def glossary_translation(text: str, glossary: list[GlossaryEntry]) -> str | None:
    """Exact glossary match for a whole string (fallback path)."""
    stripped = text.strip().lower()
    for entry in glossary:
        if entry.en.strip().lower() == stripped:
            return entry.en if entry.kind == "keep" else (entry.ar or None)
    return None


@dataclass
class TranslationResult:
    spec: TemplateSpec
    source: str
    translated: list[str]
    missing: list[str]
    warnings: list[str]


TRANSLATE_SYSTEM = """Translate page-template strings from English to Modern Standard Arabic for
UAE readers. Tokens like [[0]] are template placeholders: copy each one exactly once, unchanged.
Use the glossary translations exactly; entries marked KEEP stay in English. Keep the tone
factual. Return one item per input id."""


class TemplateTranslator:
    def __init__(self, claude: Claude) -> None:
        self.claude = claude

    async def translate(
        self, spec: TemplateSpec, glossary: list[GlossaryEntry], overwrite: bool = False
    ) -> TranslationResult:
        fields = [
            (path, value) for path, value in localized_fields(spec) if overwrite or not value.ar
        ]
        translated: list[str] = []
        missing: list[str] = []
        warnings: list[str] = []
        if not fields:
            return TranslationResult(spec, "none", [], [], [])
        masked = [(i, *mask(value.en)) for i, (_, value) in enumerate(fields)]
        lines = "\n".join(f"{i}\t{text}" for i, text, _ in masked)
        terms = "\n".join(
            f"- {g.en} => {'KEEP' if g.kind == 'keep' else g.ar}" for g in glossary if g.en
        )
        batch = await self.claude.parse(
            feature="translate_template",
            system=TRANSLATE_SYSTEM,
            user=f"Glossary:\n{terms or '(none)'}\n\nStrings (id<TAB>text):\n{lines}",
            output_format=TranslationBatch,
            max_tokens=6000,
            timeout_seconds=self.claude.settings.ai_timeout_seconds,
            effort="low",
        )
        answers = {item.id: item.ar for item in batch.items} if batch else {}
        source = "ai" if batch else "fallback"
        for i, text, parts in masked:
            path, value = fields[i]
            result: str | None = None
            if i in answers:
                result = unmask(answers[i], parts)
                if result is None:
                    warnings.append(f"{path}: placeholders changed by the model; not applied")
                else:
                    for entry in glossary_hits(value.en, glossary):
                        expected = entry.en if entry.kind == "keep" else entry.ar
                        if expected and expected not in result:
                            warnings.append(f"{path}: glossary term '{entry.en}' not used")
            if result is None:
                result = glossary_translation(text, glossary) if not parts else None
            if result:
                value.ar = result
                translated.append(path)
            else:
                missing.append(path)
        if source == "fallback":
            metrics.AI_CALLS.labels("translate_template", "fallback").inc()
        return TranslationResult(spec, source, translated, missing, warnings)


# ---------------------------------------------------------------------------------------------
# Refresh recommendations


class Recommendation(BaseModel):
    title_en: str
    title_ar: str
    meta_en: str
    meta_ar: str
    sections: list[str] = Field(description="Sections to add or rewrite")
    faqs: list[str] = Field(description="FAQ questions to add (English)")
    data_to_refresh: list[str]
    internal_links: list[str]
    rationale: str


RECOMMEND_SYSTEM = """You are an SEO analyst for a programmatic landing-page site in Dubai.
Given a decaying page's data and diagnosis, propose a concrete refresh: new title and meta
(English and Arabic, title <= 60 chars, meta 120-155 chars), sections/FAQs to add, which data
fields to refresh, and internal links to add. Use only facts present in the input."""


def _facts(page: Page) -> dict[str, Any]:
    return dict((page.content or {}).get("facts") or {})


def fallback_recommendation(project: Project, page: Page, finding: DecayFinding) -> dict[str, Any]:
    """Deterministic rules per diagnosis, from the page's own content and signals. Title and meta
    suggestions are written in the page's own language; the other language is reported missing
    (no machine translation is faked without AI)."""
    content = page.content or {}
    h1 = content.get("h1") or page.title
    title = page.title
    meta = content.get("meta", "")
    signals = finding.signals or {}
    evidence = finding.evidence or {}
    year = project.today().year
    is_ar = page.locale == "ar"
    sections: list[str] = []
    faqs: list[str] = []
    data: list[str] = []
    links: list[str] = []
    rationale = ""
    new_title, new_meta = title, meta
    diagnosis = finding.diagnosis
    if diagnosis == "stale_data":
        age = signals.get("dataAgeDays")
        data += [
            f"Re-import the dataset rows behind this page (data is {age} days old)",
            "Update prices, price per sq ft and listing counts",
        ]
        new_title = f"{h1} (أسعار {year})" if is_ar else f"{h1} ({year} prices)"
        new_meta = f"محدث {year}: {meta}" if is_ar else f"Updated {year}: {meta}"
        sections.append("Add a 'What changed this quarter' table fed by the refreshed rows")
        rationale = (
            "Position slid as the data aged; fresher figures and lastmod usually recover it."
        )
    elif diagnosis == "ranking_loss":
        sections += [
            "Expand the market snapshot table with 2-3 more data columns",
            "Add a comparison section against the two nearest areas",
        ]
        topic = page.keyword or h1
        faqs += (
            [f"ما متوسط سعر {topic} في {year}؟", f"كيف تقارن أسعار {topic} بالمناطق القريبة؟"]
            if is_ar
            else [
                f"What is the typical price of {topic} in {year}?",
                f"How do prices for {topic} compare with nearby areas?",
            ]
        )
        links.append("Link from the area hub and the 3 nearest same-type pages")
        rationale = f"Average position worsened by {signals.get('positionDelta', 0):.1f} places."
    elif diagnosis == "ctr_loss":
        price = next(
            (r.get("value") for s in content.get("sections", []) for r in s.get("rows", [])), None
        )
        if is_ar:
            new_title = f"{h1} - ابتداءً من {price}" if price else f"{h1} | دليل {year}"
            new_meta = f"{h1}: الأسعار الحالية والتوفر والمناطق القريبة. قارن الخيارات في {year}."
        else:
            new_title = f"{h1} - from {price}" if price else f"{h1} | {year} guide"
            new_meta = (
                f"{h1}: current prices, availability and nearby areas. Compare options in {year}."
            )
        rationale = (
            f"Impressions held (ratio {signals.get('impressionRatio')}) but CTR fell to "
            f"{signals.get('ctrRatio')}x: the snippet is losing to competitors."
        )
    elif diagnosis == "cannibalization":
        partner = evidence.get("partnerKey")
        sections.append("Differentiate the intro and primary keyword from the competing page")
        links.append("Add one contextual link to the competing page with a distinct anchor")
        data.append("Consider merging with the competing page (301) if the data is identical")
        share = round(100 * evidence.get("partnerShare", 0))
        rationale = f"A sibling page ({partner}) captured {share}% of the lost impressions."
    elif diagnosis == "query_loss":
        query = evidence.get("topLostQuery")
        sections.append(f"Add a section that answers '{query}' directly")
        faqs.append(f"{query}?")
        rationale = f"Most of the loss comes from one query: '{query}'."
    else:
        rationale = (
            "Demand fell for this topic (seasonal or market-wide); no content change is likely to "
            "help. Keep monitoring."
            if diagnosis in ("demand_drop", "seasonal_demand")
            else ""
        )
    return {
        "titleEn": "" if is_ar else new_title[:70],
        "titleAr": new_title[:70] if is_ar else "",
        "metaEn": "" if is_ar else new_meta[:155],
        "metaAr": new_meta[:155] if is_ar else "",
        "sections": sections,
        "faqs": faqs,
        "dataToRefresh": data,
        "internalLinks": links,
        "rationale": rationale,
        "missingLocales": ["en"] if is_ar else ["ar"],
    }


class Recommender:
    def __init__(self, claude: Claude) -> None:
        self.claude = claude

    async def __call__(
        self, project: Project, page: Page, finding: DecayFinding
    ) -> tuple[dict[str, Any], str]:
        content = page.content or {}
        user = (
            f"Page ({page.locale}) {page.path}\nTitle: {page.title}\nMeta: {content.get('meta')}\n"
            f"H1: {content.get('h1')}\nFacts: {_facts(page)}\n"
            f"Diagnosis: {finding.diagnosis} (seasonal={finding.seasonal})\n"
            f"Signals: {finding.signals}\nEvidence: {finding.evidence}\n"
            f"Sections: {[s.get('kind') for s in content.get('sections', [])]}"
        )
        result = await self.claude.parse(
            feature="refresh_recommendations",
            system=RECOMMEND_SYSTEM,
            user=user,
            output_format=Recommendation,
            max_tokens=2500,
            timeout_seconds=self.claude.settings.ai_timeout_seconds,
            effort="medium",
        )
        if result is None:
            metrics.AI_CALLS.labels("refresh_recommendations", "fallback").inc()
            return fallback_recommendation(project, page, finding), "fallback"
        return {
            "titleEn": result.title_en,
            "titleAr": result.title_ar,
            "metaEn": result.meta_en,
            "metaAr": result.meta_ar,
            "sections": result.sections,
            "faqs": result.faqs,
            "dataToRefresh": result.data_to_refresh,
            "internalLinks": result.internal_links,
            "rationale": result.rationale,
        }, "ai"


@dataclass
class AiServices:
    claude: Claude
    writer: TemplateWriter
    translator: TemplateTranslator
    recommender: Recommender

    @classmethod
    def create(
        cls, settings: Settings, client_factory: ClientFactory | None = None
    ) -> "AiServices":
        claude = Claude(settings, client_factory)
        return cls(
            claude=claude,
            writer=TemplateWriter(claude),
            translator=TemplateTranslator(claude),
            recommender=Recommender(claude),
        )

"""The template schema: what a programmatic page template is made of.

Every text field is a Jinja2 template (rendered in a sandbox, see `render.py`) with an English
and an Arabic version. The URL pattern is rendered once, in English, and shared by both locales:
`/en/<slug>` and `/ar/<slug>` (see the README for why).
"""

import re
from typing import Literal, Self

from pydantic import Field, field_validator, model_validator

from app.core.schemas import ApiModel

SectionKind = Literal["intro", "table", "nearby", "faq", "related", "cta"]
SchemaType = Literal["Place", "Service", "None"]
# All fields together; the built-in templates have about 5,000. Keeps compiling under a second.
MAX_SPEC_CHARS = 60_000
URL_PATTERN_RE = re.compile(r"^/(?:[^\s{]|\{\{[^}]{1,120}\}\}){1,300}$")


class Localized(ApiModel):
    en: str = Field(default="", max_length=4000)
    ar: str = Field(default="", max_length=4000)

    def get(self, locale: str) -> str:
        return self.ar if locale == "ar" else self.en


class TableRow(ApiModel):
    label: Localized
    value: str = Field(max_length=500, description="Template for the value (both locales)")
    when: str = Field(default="", max_length=500)


class FaqItem(ApiModel):
    q: Localized
    a: Localized
    when: str = Field(default="", max_length=500)


class Section(ApiModel):
    kind: SectionKind
    when: str = Field(
        default="", max_length=500, description="Show only if this expression is true"
    )
    title: Localized = Field(default_factory=Localized)
    body: Localized = Field(default_factory=Localized)
    rows: list[TableRow] = Field(default_factory=list, max_length=40)
    items: list[FaqItem] = Field(default_factory=list, max_length=20)
    limit: int = Field(default=6, ge=1, le=20)
    button: Localized = Field(default_factory=Localized)
    href: str = Field(default="", max_length=300)


class TemplateSpec(ApiModel):
    url: str = Field(description="URL path pattern, e.g. /{{ property_type_en|slugify }}-in-...")
    title: Localized
    meta: Localized
    h1: Localized
    primary_keyword: Localized
    sections: list[Section] = Field(default_factory=list, max_length=30)
    required_fields: list[str] = Field(default_factory=list, max_length=40)
    # Localized base names (e.g. "community" for community_en/community_ar) used for hubs,
    # breadcrumbs and related links.
    area_field: str | None = None
    type_field: str | None = None
    # Numeric column that says how valuable a row is (drives priority and the simulator).
    value_field: str | None = None
    schema_type: SchemaType = "Place"
    min_words: int = Field(default=150, ge=0, le=5000)
    warn_words: int = Field(default=280, ge=0, le=10000)
    min_unique_ratio: float = Field(default=0.12, ge=0, le=1)
    warn_unique_ratio: float = Field(default=0.2, ge=0, le=1)

    @field_validator("url")
    @classmethod
    def _url(cls, value: str) -> str:
        value = value.strip()
        if not URL_PATTERN_RE.match(value):
            raise ValueError("URL pattern must start with / and have no spaces outside {{ ... }}")
        return value

    @model_validator(mode="after")
    def _total_size(self) -> Self:
        if sum(len(source) for _, source in self.text_fields()) > MAX_SPEC_CHARS:
            raise ValueError(f"the template is longer than {MAX_SPEC_CHARS:,} characters in total")
        return self

    def text_fields(self) -> list[tuple[str, str]]:
        """Every template string with a stable path, for compilation and translation."""
        out: list[tuple[str, str]] = [("url", self.url)]
        for name in ("title", "meta", "h1", "primary_keyword"):
            loc: Localized = getattr(self, name)
            out += [(f"{name}.en", loc.en), (f"{name}.ar", loc.ar)]
        for i, section in enumerate(self.sections):
            base = f"sections[{i}]"
            for name in ("title", "body", "button"):
                loc = getattr(section, name)
                out += [(f"{base}.{name}.en", loc.en), (f"{base}.{name}.ar", loc.ar)]
            for j, row in enumerate(section.rows):
                out += [
                    (f"{base}.rows[{j}].label.en", row.label.en),
                    (f"{base}.rows[{j}].label.ar", row.label.ar),
                    (f"{base}.rows[{j}].value", row.value),
                ]
            for j, item in enumerate(section.items):
                for part in ("q", "a"):
                    loc = getattr(item, part)
                    out += [
                        (f"{base}.items[{j}].{part}.en", loc.en),
                        (f"{base}.items[{j}].{part}.ar", loc.ar),
                    ]
        return [(path, src) for path, src in out if src]

    def conditions(self) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []
        for i, section in enumerate(self.sections):
            if section.when:
                out.append((f"sections[{i}].when", section.when))
            out += [
                (f"sections[{i}].rows[{j}].when", r.when)
                for j, r in enumerate(section.rows)
                if r.when
            ]
            out += [
                (f"sections[{i}].items[{j}].when", f.when)
                for j, f in enumerate(section.items)
                if f.when
            ]
        return out

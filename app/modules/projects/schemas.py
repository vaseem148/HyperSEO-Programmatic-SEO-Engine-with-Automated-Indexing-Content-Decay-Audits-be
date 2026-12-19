import re
import uuid
from datetime import date, datetime
from typing import Literal

from pydantic import Field, field_validator

from app.core.schemas import ApiModel
from app.modules.projects.models import Role

SLUG_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{1,58}[a-z0-9])$")
DOMAIN_RE = re.compile(r"^(?=.{4,253}$)([a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}$")
SUPPORTED_LOCALES = ("en", "ar")


class GlossaryEntry(ApiModel):
    en: str = Field(min_length=1, max_length=120)
    ar: str = Field(default="", max_length=120)
    # term: fixed translation; keep: brand/product name copied verbatim in every language
    kind: Literal["term", "keep"] = "term"


class Brand(ApiModel):
    color: str = Field(default="#0f766e", pattern=r"^#[0-9a-fA-F]{6}$")
    tagline_en: str = Field(default="", max_length=160)
    tagline_ar: str = Field(default="", max_length=160)
    phone: str = Field(default="", max_length=30)
    vertical: Literal["real_estate", "services", "other"] = "other"


class ProjectSettings(ApiModel):
    sitemap_chunk_size: int = Field(default=5000, ge=100, le=50_000)
    publish_mode: Literal["all", "drip"] = "all"
    drip_per_day: int = Field(default=50, ge=1, le=5000)
    indexnow_auto: bool = True
    arabic_digits: bool = False
    # Paths outside the generated set that exist on the site (not reported as broken links).
    static_paths: list[str] = Field(default_factory=list, max_length=200)
    # Bookkeeping for drip publishing: the project-clock day of the last wave.
    drip_last_day: date | None = None


class ProjectOut(ApiModel):
    id: uuid.UUID
    workspace_id: uuid.UUID
    slug: str
    name: str
    name_ar: str
    domain: str
    locales: list[str]
    brand: Brand
    settings: ProjectSettings
    glossary: list[GlossaryEntry]
    simulated: bool
    sim_today: date
    indexnow_key: str | None
    gsc_connected: bool
    gsc_client_email: str | None
    role: Role
    live_path: str = Field(description="Relative path of the published home page on the web app")
    created_at: datetime


class ProjectCreate(ApiModel):
    workspace_id: uuid.UUID
    slug: str
    name: str = Field(min_length=2, max_length=120)
    name_ar: str = Field(default="", max_length=120)
    domain: str
    locales: list[Literal["en", "ar"]] = Field(default=["en", "ar"], min_length=1)
    simulated: bool = True
    brand: Brand = Field(default_factory=Brand)
    settings: ProjectSettings = Field(default_factory=ProjectSettings)

    @field_validator("slug")
    @classmethod
    def _slug(cls, value: str) -> str:
        if not SLUG_RE.match(value):
            raise ValueError("Use 3-60 lowercase letters, digits and dashes")
        return value

    @field_validator("domain")
    @classmethod
    def _domain(cls, value: str) -> str:
        value = value.strip().lower()
        if not DOMAIN_RE.match(value):
            raise ValueError("Enter a domain like example.com")
        return value


class ProjectUpdate(ApiModel):
    name: str | None = Field(default=None, min_length=2, max_length=120)
    name_ar: str | None = Field(default=None, max_length=120)
    brand: Brand | None = None
    settings: ProjectSettings | None = None
    glossary: list[GlossaryEntry] | None = Field(default=None, max_length=500)


class MemberOut(ApiModel):
    user_id: uuid.UUID
    name: str
    email: str
    color: str
    role: Role


class RoleUpdate(ApiModel):
    role: Role


class IndexNowKeyIn(ApiModel):
    key: str | None = Field(
        default=None, description="Leave empty to generate a random 32-character key"
    )


class GscCredentialsIn(ApiModel):
    service_account_json: str = Field(min_length=20, max_length=20_000)
    property_url: str = Field(
        min_length=8, max_length=300, description="sc-domain:example.com or https://example.com/"
    )


class GscStatus(ApiModel):
    connected: bool
    client_email: str | None
    fingerprint: str | None


class AdvanceIn(ApiModel):
    days: int = Field(ge=1, le=60)


class JobRef(ApiModel):
    job_id: int
    joined: bool = False


class JobOut(ApiModel):
    id: int
    kind: str
    status: str
    progress: int
    message: str | None
    result: dict[str, object] | None
    created_at: datetime
    finished_at: datetime | None
    last_error: str | None

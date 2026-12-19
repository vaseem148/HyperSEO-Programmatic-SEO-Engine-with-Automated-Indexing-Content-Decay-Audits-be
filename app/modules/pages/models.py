"""Generated pages, their revisions and generation runs.

A page is identified by (project, locale, path): that triple is the idempotency key of generation.
`content_hash` covers everything a visitor sees; only a changed hash creates a revision and moves
`lastmod`.
"""

import uuid
from datetime import datetime
from enum import StrEnum
from typing import Any

from sqlalchemy import (
    BigInteger,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Identity,
    Index,
    Integer,
    String,
    UniqueConstraint,
    false,
    func,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.core.db import Base
from app.core.orm import created_at, str_enum, tz_datetime, user_ref, uuid_pk


class PageStatus(StrEnum):
    DRAFT = "draft"  # generated, not public
    PUBLISHED = "published"  # public, indexable, in sitemaps
    HELD = "held"  # public with noindex, out of sitemaps (a quality gate failed)
    GONE = "gone"  # its data row disappeared: served as 410


class Page(Base):
    __tablename__ = "pages"
    __table_args__ = (
        UniqueConstraint("project_id", "locale", "path"),
        Index("ix_pages_project_status", "project_id", "status"),
        Index("ix_pages_template", "template_id"),
    )

    id: Mapped[uuid.UUID] = uuid_pk()
    project_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"))
    template_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("templates.id", ondelete="SET NULL")
    )
    kind: Mapped[str] = mapped_column(String(10), default="page")
    locale: Mapped[str] = mapped_column(String(5))
    path: Mapped[str] = mapped_column(String(400))
    status: Mapped[PageStatus] = mapped_column(
        str_enum(PageStatus, "page_status"), default=PageStatus.DRAFT
    )
    title: Mapped[str] = mapped_column(String(300), default="")
    content: Mapped[dict[str, Any]] = mapped_column(JSONB)
    content_hash: Mapped[str] = mapped_column(String(64))
    revision: Mapped[int] = mapped_column(Integer, default=1)
    quality: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict)
    quality_score: Mapped[int] = mapped_column(Integer, default=100)
    bucket: Mapped[str] = mapped_column(String(5), default="pass")
    words: Mapped[int] = mapped_column(Integer, default=0)
    unique_ratio: Mapped[float] = mapped_column(Float, default=0.0)
    keyword: Mapped[str] = mapped_column(String(300), default="")
    keyword_norm: Mapped[str] = mapped_column(String(300), default="")
    area_key: Mapped[str | None] = mapped_column(String(120))
    area_name: Mapped[str | None] = mapped_column(String(160))
    type_key: Mapped[str | None] = mapped_column(String(120))
    type_name: Mapped[str | None] = mapped_column(String(160))
    lat: Mapped[float | None] = mapped_column(Float)
    lng: Mapped[float | None] = mapped_column(Float)
    value_score: Mapped[float] = mapped_column(Float, default=0.5)
    links_out: Mapped[list[str]] = mapped_column(ARRAY(String(400)), default=list)
    depth: Mapped[int | None] = mapped_column(Integer)
    inlinks: Mapped[int] = mapped_column(Integer, default=0)
    pagerank: Mapped[float] = mapped_column(Float, default=0.0)
    row_index: Mapped[int | None] = mapped_column(Integer)
    # Last *content* change (drives sitemap lastmod). Times use the project's clock.
    lastmod: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    published_at: Mapped[datetime | None] = tz_datetime()
    first_published_at: Mapped[datetime | None] = tz_datetime()
    gone_at: Mapped[datetime | None] = tz_datetime()
    created_at: Mapped[datetime] = created_at()
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


class PageRevision(Base):
    __tablename__ = "page_revisions"
    __table_args__ = (UniqueConstraint("page_id", "revision"),)

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    page_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("pages.id", ondelete="CASCADE"))
    revision: Mapped[int] = mapped_column(Integer)
    content_hash: Mapped[str] = mapped_column(String(64))
    content: Mapped[dict[str, Any]] = mapped_column(JSONB)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class GenerationRun(Base):
    __tablename__ = "generation_runs"

    id: Mapped[uuid.UUID] = uuid_pk()
    project_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"), index=True
    )
    template_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("templates.id", ondelete="SET NULL"), index=True
    )
    template_version: Mapped[int] = mapped_column(Integer)
    job_id: Mapped[int | None] = mapped_column(BigInteger)
    status: Mapped[str] = mapped_column(String(12), default="running")
    dry_run: Mapped[bool] = mapped_column(Boolean, default=False, server_default=false())
    stats: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict)
    created_by: Mapped[uuid.UUID | None] = user_ref()
    started_at: Mapped[datetime] = created_at()
    finished_at: Mapped[datetime | None] = tz_datetime()

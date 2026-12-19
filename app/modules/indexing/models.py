"""Indexing: per-URL index state machine with history, IndexNow log, inspections, quota ledger."""

import uuid
from datetime import datetime
from enum import StrEnum
from typing import Any

from sqlalchemy import (
    BigInteger,
    DateTime,
    ForeignKey,
    Identity,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.core.db import Base
from app.core.orm import created_at, str_enum, tz_datetime


class IndexState(StrEnum):
    DISCOVERED = "discovered"  # published and listed in a sitemap
    SUBMITTED = "submitted"  # pushed to search engines (IndexNow / sitemap submission)
    CRAWLED = "crawled"
    INDEXED = "indexed"
    EXCLUDED = "excluded"  # crawled or known, but not indexed (with a coverage reason)


# Allowed transitions of the state machine (anything else is rejected).
TRANSITIONS: dict[IndexState, set[IndexState]] = {
    IndexState.DISCOVERED: {IndexState.SUBMITTED, IndexState.CRAWLED, IndexState.EXCLUDED},
    IndexState.SUBMITTED: {IndexState.CRAWLED, IndexState.EXCLUDED, IndexState.INDEXED},
    IndexState.CRAWLED: {IndexState.INDEXED, IndexState.EXCLUDED},
    IndexState.INDEXED: {IndexState.EXCLUDED, IndexState.SUBMITTED},
    IndexState.EXCLUDED: {IndexState.SUBMITTED, IndexState.CRAWLED, IndexState.INDEXED},
}


class PageIndex(Base):
    __tablename__ = "index_states"

    page_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("pages.id", ondelete="CASCADE"), primary_key=True
    )
    project_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"), index=True
    )
    state: Mapped[IndexState] = mapped_column(str_enum(IndexState, "index_state"))
    reason: Mapped[str | None] = mapped_column(String(120))
    discovered_at: Mapped[datetime | None] = tz_datetime()
    submitted_at: Mapped[datetime | None] = tz_datetime()
    crawled_at: Mapped[datetime | None] = tz_datetime()
    indexed_at: Mapped[datetime | None] = tz_datetime()
    excluded_at: Mapped[datetime | None] = tz_datetime()
    last_inspected_at: Mapped[datetime | None] = tz_datetime()
    last_inspected_hash: Mapped[str | None] = mapped_column(String(64))
    verdict: Mapped[str | None] = mapped_column(String(24))
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class IndexEvent(Base):
    __tablename__ = "index_events"
    __table_args__ = (Index("ix_index_events_project_time", "project_id", "occurred_at"),)

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    project_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"))
    page_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("pages.id", ondelete="CASCADE"), index=True
    )
    from_state: Mapped[str | None] = mapped_column(String(12))
    to_state: Mapped[str] = mapped_column(String(12))
    reason: Mapped[str | None] = mapped_column(String(120))
    source: Mapped[str] = mapped_column(String(16))  # simulated | indexnow | inspection | publish
    occurred_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class IndexNowSubmission(Base):
    """One row per (URL, content hash): the unique key is what makes resubmission impossible."""

    __tablename__ = "indexnow_submissions"
    __table_args__ = (
        UniqueConstraint("project_id", "url", "content_hash"),
        Index("ix_indexnow_project_created", "project_id", "created_at"),
    )

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    project_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"))
    page_id: Mapped[uuid.UUID | None] = mapped_column(ForeignKey("pages.id", ondelete="SET NULL"))
    url: Mapped[str] = mapped_column(String(600))
    content_hash: Mapped[str] = mapped_column(String(64))
    batch_id: Mapped[uuid.UUID] = mapped_column()
    provider: Mapped[str] = mapped_column(String(16))  # simulated | indexnow
    status: Mapped[str] = mapped_column(String(12), default="queued")
    http_status: Mapped[int | None] = mapped_column(Integer)
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    error: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    sent_at: Mapped[datetime | None] = tz_datetime()


class Inspection(Base):
    __tablename__ = "url_inspections"
    __table_args__ = (Index("ix_inspections_project_created", "project_id", "created_at"),)

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    project_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"))
    page_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("pages.id", ondelete="CASCADE"), index=True
    )
    status: Mapped[str] = mapped_column(String(10))  # done | deferred | error
    provider: Mapped[str] = mapped_column(String(16))
    priority_reason: Mapped[str] = mapped_column(String(16), default="manual")
    verdict: Mapped[str | None] = mapped_column(String(24))
    coverage_state: Mapped[str | None] = mapped_column(String(120))
    result: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))


class QuotaWindow(Base):
    """Remaining API quota per window. Consumed with a conditional UPDATE ... RETURNING."""

    __tablename__ = "quota_ledger"

    project_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"), primary_key=True
    )
    api: Mapped[str] = mapped_column(String(32), primary_key=True)
    window: Mapped[str] = mapped_column(String(8), primary_key=True)  # day | minute
    window_start: Mapped[datetime] = mapped_column(DateTime(timezone=True), primary_key=True)
    limit: Mapped[int] = mapped_column(Integer)
    remaining: Mapped[int] = mapped_column(Integer)


class SitemapSubmission(Base):
    __tablename__ = "sitemap_submissions"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    project_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"), index=True
    )
    sitemap_url: Mapped[str] = mapped_column(String(600))
    provider: Mapped[str] = mapped_column(String(16))
    status: Mapped[str] = mapped_column(String(12))
    http_status: Mapped[int | None] = mapped_column(Integer)
    created_at: Mapped[datetime] = created_at()

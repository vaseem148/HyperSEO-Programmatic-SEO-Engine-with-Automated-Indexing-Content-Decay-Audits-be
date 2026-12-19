"""Decay audits, their findings (a priority queue) and refresh tasks."""

import uuid
from datetime import date, datetime
from enum import StrEnum
from typing import Any

from sqlalchemy import Boolean, Date, DateTime, Float, ForeignKey, Index, String, Text, false, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.core.db import Base
from app.core.orm import created_at, str_enum, tz_datetime, user_ref, uuid_pk


class DecayAudit(Base):
    __tablename__ = "decay_audits"
    __table_args__ = (Index("ix_decay_audits_project_created", "project_id", "created_at"),)

    id: Mapped[uuid.UUID] = uuid_pk()
    project_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"))
    as_of: Mapped[date] = mapped_column(Date)
    status: Mapped[str] = mapped_column(String(12), default="done")
    stats: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict)
    created_at: Mapped[datetime] = created_at()


class DecayFinding(Base):
    __tablename__ = "decay_findings"
    __table_args__ = (Index("ix_decay_findings_audit_priority", "audit_id", "priority"),)

    id: Mapped[uuid.UUID] = uuid_pk()
    audit_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("decay_audits.id", ondelete="CASCADE"))
    project_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"), index=True
    )
    page_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("pages.id", ondelete="CASCADE"), index=True
    )
    diagnosis: Mapped[str] = mapped_column(String(24))
    seasonal: Mapped[bool] = mapped_column(Boolean, default=False, server_default=false())
    confidence: Mapped[float] = mapped_column(Float)
    lost_clicks_month: Mapped[float] = mapped_column(Float)
    priority: Mapped[float] = mapped_column(Float)
    changepoint: Mapped[date | None] = mapped_column(Date)
    signals: Mapped[dict[str, Any]] = mapped_column(JSONB)
    evidence: Mapped[dict[str, Any]] = mapped_column(JSONB)
    created_at: Mapped[datetime] = created_at()


class TaskStatus(StrEnum):
    OPEN = "open"
    IN_PROGRESS = "in_progress"
    REFRESHED = "refreshed"
    MONITORING = "monitoring"
    RECOVERED = "recovered"
    NOT_RECOVERED = "not_recovered"


TASK_FLOW: dict[TaskStatus, set[TaskStatus]] = {
    TaskStatus.OPEN: {TaskStatus.IN_PROGRESS, TaskStatus.REFRESHED},
    TaskStatus.IN_PROGRESS: {TaskStatus.OPEN, TaskStatus.REFRESHED},
    TaskStatus.REFRESHED: {TaskStatus.MONITORING},
    TaskStatus.MONITORING: {TaskStatus.RECOVERED, TaskStatus.NOT_RECOVERED},
    TaskStatus.RECOVERED: set(),
    TaskStatus.NOT_RECOVERED: {TaskStatus.IN_PROGRESS},
}
# What a person may set. Monitoring and the outcome are measured, never declared.
MANUAL_STATUSES = {TaskStatus.OPEN, TaskStatus.IN_PROGRESS, TaskStatus.REFRESHED}


def manual_transitions(status: TaskStatus) -> set[TaskStatus]:
    return TASK_FLOW[status] & MANUAL_STATUSES


class RefreshTask(Base):
    __tablename__ = "refresh_tasks"

    id: Mapped[uuid.UUID] = uuid_pk()
    project_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"), index=True
    )
    page_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("pages.id", ondelete="CASCADE"), index=True
    )
    finding_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("decay_findings.id", ondelete="SET NULL")
    )
    diagnosis: Mapped[str] = mapped_column(String(24))
    status: Mapped[TaskStatus] = mapped_column(
        str_enum(TaskStatus, "task_status"), default=TaskStatus.OPEN
    )
    recommendations: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    recommendation_source: Mapped[str | None] = mapped_column(String(10))
    notes: Mapped[str] = mapped_column(Text, default="", server_default="")
    created_by: Mapped[uuid.UUID | None] = user_ref()
    refreshed_at: Mapped[datetime | None] = tz_datetime()  # project clock
    evaluated_at: Mapped[datetime | None] = tz_datetime()
    did: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    created_at: Mapped[datetime] = created_at()
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

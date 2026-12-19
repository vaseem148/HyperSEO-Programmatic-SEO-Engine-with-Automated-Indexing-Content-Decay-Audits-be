"""Search performance storage (Search Console shaped) and the simulator's ground truth.

Daily page metrics are append-mostly and always written in date order (one day after another,
from ingestion or the simulator). That physical order is exactly what a BRIN index exploits: it
stores min/max `day` per block range, so it is a few kilobytes instead of a B-tree the size of
the table, and date-range scans over the whole project skip every block outside the range.
Per-page reads use the primary key (page_id, day). Monthly partitions would also work, but they
add partition management (create next month, unique keys must include the partition key) to buy
mainly cheap retention drops, and a 16-month DELETE is fine at this size. See the README.

Position is stored as an impression-weighted sum, so averages stay correct when rows are
aggregated (weekly, per template, per site): avg position = sum(position_sum) / sum(impressions).
"""

import uuid
from datetime import date, datetime
from typing import Any

from sqlalchemy import BigInteger, Date, Float, ForeignKey, Identity, Index, Integer, String, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.core.db import Base
from app.core.orm import created_at


class PageDaily(Base):
    __tablename__ = "page_metrics_daily"
    __table_args__ = (
        Index("ix_page_metrics_daily_day_brin", "day", postgresql_using="brin"),
        Index("ix_page_metrics_daily_project_day", "project_id", "day"),
    )

    page_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("pages.id", ondelete="CASCADE"), primary_key=True
    )
    day: Mapped[date] = mapped_column(Date, primary_key=True)
    project_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"))
    clicks: Mapped[int] = mapped_column(Integer)
    impressions: Mapped[int] = mapped_column(Integer)
    position_sum: Mapped[float] = mapped_column(Float)
    source: Mapped[str] = mapped_column(String(10), default="simulated")


class PageQueryWeekly(Base):
    __tablename__ = "page_query_weekly"
    __table_args__ = (
        Index("ix_page_query_weekly_week_brin", "week_start", postgresql_using="brin"),
        Index("ix_page_query_weekly_project_week", "project_id", "week_start"),
    )

    page_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("pages.id", ondelete="CASCADE"), primary_key=True
    )
    week_start: Mapped[date] = mapped_column(Date, primary_key=True)
    query: Mapped[str] = mapped_column(Text, primary_key=True)
    project_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"))
    clicks: Mapped[int] = mapped_column(Integer)
    impressions: Mapped[int] = mapped_column(Integer)
    position_sum: Mapped[float] = mapped_column(Float)


class SimScenario(Base):
    """Ground-truth label injected by the simulator (used to evaluate the decay detector)."""

    __tablename__ = "sim_scenarios"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    project_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"), index=True
    )
    page_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("pages.id", ondelete="CASCADE"))
    kind: Mapped[str] = mapped_column(String(24))
    start_day: Mapped[date] = mapped_column(Date)
    magnitude: Mapped[float] = mapped_column(Float)
    partner_page_id: Mapped[uuid.UUID | None] = mapped_column(
        ForeignKey("pages.id", ondelete="SET NULL")
    )
    params: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict)
    created_at: Mapped[datetime] = created_at()


class IngestState(Base):
    """Last ingested Search Console day per project (real ingestion only)."""

    __tablename__ = "gsc_ingest_state"

    project_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("projects.id", ondelete="CASCADE"), primary_key=True
    )
    last_day: Mapped[date | None] = mapped_column(Date)
    rows_total: Mapped[int] = mapped_column(BigInteger, default=0)

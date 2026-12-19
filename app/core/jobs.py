"""A small Postgres-backed job queue (no Redis).

* `enqueue` inserts a row; an optional `dedupe_key` makes it join the equal job that is already
  queued or running (partial unique index), so ten "generate" clicks become one job.
* Workers claim with `FOR UPDATE SKIP LOCKED`, so N workers on M instances never grab the same job
  and never block each other.
* Failures retry with exponential backoff; after `max_attempts` the job is parked as `dead`.
* A reaper re-queues jobs whose worker died mid-run (lease expired).
* Jobs report progress (0-100 and a message); the realtime layer fans it out to browsers.
"""

import asyncio
import contextlib
import math
import random
import socket
import traceback
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import StrEnum
from typing import Any

import structlog
from sqlalchemy import (
    BigInteger,
    DateTime,
    Identity,
    Index,
    Integer,
    String,
    Text,
    delete,
    func,
    select,
    text,
    update,
)
from sqlalchemy.dialects.postgresql import JSONB, insert
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import Mapped, mapped_column

from app.core import metrics, realtime
from app.core.db import Base, Database
from app.core.orm import created_at, str_enum, tz_datetime

log = structlog.get_logger("jobs")

LEASE_SECONDS = 600


class JobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    DEAD = "dead"


class Job(Base):
    __tablename__ = "jobs"

    id: Mapped[int] = mapped_column(BigInteger, Identity(), primary_key=True)
    kind: Mapped[str] = mapped_column(String(60))
    project_id: Mapped[uuid.UUID | None] = mapped_column(index=True)
    payload: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict, server_default="{}")
    status: Mapped[JobStatus] = mapped_column(
        str_enum(JobStatus, "status"), default=JobStatus.QUEUED, server_default="queued"
    )
    progress: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    message: Mapped[str | None] = mapped_column(String(200))
    result: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    attempts: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    max_attempts: Mapped[int] = mapped_column(Integer, default=3, server_default="3")
    run_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    locked_at: Mapped[datetime | None] = tz_datetime()
    locked_by: Mapped[str | None] = mapped_column(String(80))
    last_error: Mapped[str | None] = mapped_column(Text)
    dedupe_key: Mapped[str | None] = mapped_column(String(160))
    created_at: Mapped[datetime] = created_at()
    finished_at: Mapped[datetime | None] = tz_datetime()

    __table_args__ = (
        Index("ix_jobs_status_run_at", "status", "run_at"),
        Index(
            "uq_jobs_active_dedupe_key",
            "dedupe_key",
            unique=True,
            postgresql_where=text("status IN ('queued', 'running')"),
        ),
    )


@dataclass(frozen=True)
class Enqueued:
    id: int
    joined: bool


async def enqueue(
    session: AsyncSession,
    kind: str,
    payload: dict[str, Any] | None = None,
    *,
    project_id: uuid.UUID | None = None,
    dedupe_key: str | None = None,
    run_at: datetime | None = None,
    max_attempts: int = 3,
) -> Enqueued:
    """Queue a job inside the caller's transaction.

    With a `dedupe_key`, an equal queued/running job is joined instead (`joined=True`). The insert
    and the lookup race safely: the partial unique index lets exactly one insert win.
    """
    values: dict[str, Any] = {
        "kind": kind,
        "payload": payload or {},
        "project_id": project_id,
        "dedupe_key": dedupe_key,
        "max_attempts": max_attempts,
    }
    if run_at is not None:
        values["run_at"] = run_at
    stmt = insert(Job).values(**values)
    if dedupe_key is not None:
        stmt = stmt.on_conflict_do_nothing(
            index_elements=["dedupe_key"], index_where=text("status IN ('queued', 'running')")
        )
    new_id = (await session.execute(stmt.returning(Job.id))).scalar_one_or_none()
    if new_id is not None:
        return Enqueued(id=new_id, joined=False)
    existing = await session.scalar(
        select(Job.id).where(
            Job.dedupe_key == dedupe_key, Job.status.in_([JobStatus.QUEUED, JobStatus.RUNNING])
        )
    )
    if existing is None:  # the other job finished between our insert and lookup: very rare
        retry = await session.execute(insert(Job).values(**values).returning(Job.id))
        return Enqueued(id=retry.scalar_one(), joined=False)
    return Enqueued(id=existing, joined=True)


@dataclass
class ClaimedJob:
    id: int
    kind: str
    payload: dict[str, Any]
    attempts: int
    max_attempts: int
    project_id: uuid.UUID | None = None


CLAIM_SQL = text(
    """
    UPDATE jobs SET status = 'running', locked_at = now(), locked_by = :worker,
                    attempts = attempts + 1
    WHERE id = (
        SELECT id FROM jobs
        WHERE status = 'queued' AND run_at <= now()
        ORDER BY run_at, id
        FOR UPDATE SKIP LOCKED
        LIMIT 1
    )
    RETURNING id, kind, payload, attempts, max_attempts, project_id
    """
)


async def claim_next(db: Database, worker_id: str) -> ClaimedJob | None:
    async with db.session() as session, session.begin():
        row = (await session.execute(CLAIM_SQL, {"worker": worker_id})).one_or_none()
    if row is None:
        return None
    return ClaimedJob(
        id=row.id,
        kind=row.kind,
        payload=row.payload,
        attempts=row.attempts,
        max_attempts=row.max_attempts,
        project_id=row.project_id,
    )


def backoff_seconds(attempts: int) -> float:
    """2s, 4s, 8s, ... capped at 5 minutes, with +-20% jitter."""
    base: float = min(2.0**attempts, 300.0)
    return base * random.uniform(0.8, 1.2)


def job_event(
    job_id: int, kind: str, status: str, progress: int, message: str | None
) -> dict[str, Any]:
    return {
        "type": "job.progress",
        "jobId": job_id,
        "kind": kind,
        "status": status,
        "progress": progress,
        "message": message,
    }


async def report_progress(
    db: Database, job: ClaimedJob, progress: int, message: str | None = None
) -> None:
    """Persist progress and fan it out (NOTIFY is delivered on commit). Doubles as a heartbeat:
    it renews the lease, so a long job is not mistaken for a lost one."""
    progress = max(0, min(100, progress))
    async with db.session() as session, session.begin():
        await session.execute(
            update(Job)
            .where(Job.id == job.id)
            .values(progress=progress, message=message, locked_at=func.now())
        )
        if job.project_id is not None:
            await realtime.publish(
                session,
                realtime.project_message(
                    job.project_id, job_event(job.id, job.kind, "running", progress, message)
                ),
            )


async def mark_done(db: Database, job: ClaimedJob, result: dict[str, Any] | None) -> None:
    async with db.session() as session, session.begin():
        await session.execute(
            update(Job)
            .where(Job.id == job.id)
            .values(
                status=JobStatus.DONE,
                finished_at=func.now(),
                locked_at=None,
                progress=100,
                result=result,
            )
        )
        if job.project_id is not None:
            event = job_event(job.id, job.kind, "done", 100, None)
            event["result"] = result
            await realtime.publish(session, realtime.project_message(job.project_id, event))


async def mark_failed(db: Database, job: ClaimedJob, error: str) -> JobStatus:
    dead = job.attempts >= job.max_attempts
    status = JobStatus.DEAD if dead else JobStatus.QUEUED
    async with db.session() as session, session.begin():
        await session.execute(
            update(Job)
            .where(Job.id == job.id)
            .values(
                status=status,
                last_error=error[-4000:],
                locked_at=None,
                locked_by=None,
                finished_at=func.now() if dead else None,
                run_at=func.now() + timedelta(seconds=backoff_seconds(job.attempts)),
            )
        )
        if job.project_id is not None and dead:
            await realtime.publish(
                session,
                realtime.project_message(
                    job.project_id, job_event(job.id, job.kind, "dead", 0, "Job failed")
                ),
            )
    return status


async def requeue_expired_leases(db: Database) -> int:
    async with db.session() as session, session.begin():
        result = await session.execute(
            update(Job)
            .where(
                Job.status == JobStatus.RUNNING,
                Job.locked_at < func.now() - timedelta(seconds=LEASE_SECONDS),
            )
            .values(status=JobStatus.QUEUED, locked_at=None, locked_by=None)
            .returning(Job.id)
        )
        return len(result.all())


async def purge_finished(db: Database, older_than: timedelta = timedelta(days=2)) -> None:
    async with db.session() as session, session.begin():
        await session.execute(
            delete(Job).where(
                Job.status == JobStatus.DONE, Job.finished_at < func.now() - older_than
            )
        )


JobHandler = Callable[[ClaimedJob], Awaitable[dict[str, Any] | None]]
PeriodicTask = Callable[[], Awaitable[None]]


@dataclass
class Periodic:
    name: str
    interval: float
    run: PeriodicTask
    # Not 0: the loop clock may count from boot, and a fresh host would then wait a full interval.
    last_run: float = field(default=-math.inf)


class JobRunner:
    """Runs the scheduler loop and N worker loops inside the API process (one per instance)."""

    def __init__(
        self,
        db: Database,
        *,
        workers: int = 2,
        poll_seconds: float = 1.0,
        tick_seconds: float = 1.0,
    ) -> None:
        self.db = db
        self.handlers: dict[str, JobHandler] = {}
        self.periodic: list[Periodic] = []
        self.workers = workers
        self.poll_seconds = poll_seconds
        self.tick_seconds = tick_seconds
        self.worker_prefix = f"{socket.gethostname()}:{uuid.uuid4().hex[:6]}"
        self._wake = asyncio.Event()
        self._tasks: list[asyncio.Task[None]] = []
        self._stopping = asyncio.Event()

    def handler(self, kind: str) -> Callable[[JobHandler], JobHandler]:
        def register(fn: JobHandler) -> JobHandler:
            self.handlers[kind] = fn
            return fn

        return register

    def every(self, name: str, seconds: float, fn: PeriodicTask) -> None:
        self.periodic.append(Periodic(name=name, interval=seconds, run=fn))

    def wake(self) -> None:
        """Nudge idle workers (used right after this instance enqueues something)."""
        self._wake.set()

    async def start(self) -> None:
        self._stopping.clear()
        self._tasks.append(asyncio.create_task(self._scheduler_loop(), name="job-scheduler"))
        for i in range(self.workers):
            self._tasks.append(
                asyncio.create_task(self._worker_loop(f"{self.worker_prefix}#{i}"), name=f"w{i}")
            )

    async def stop(self) -> None:
        self._stopping.set()
        self._wake.set()
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()

    async def run_one(self, worker_id: str = "inline") -> bool:
        """Claim and run a single job (used by tests and the worker loop)."""
        job = await claim_next(self.db, worker_id)
        if job is None:
            return False
        handler = self.handlers.get(job.kind)
        try:
            if handler is None:
                raise RuntimeError(f"No handler registered for job kind {job.kind!r}")
            result = await handler(job)
        except Exception:
            status = await mark_failed(self.db, job, traceback.format_exc())
            metrics.JOBS.labels(job.kind, status.value).inc()
            log.warning("job_failed", job_id=job.id, kind=job.kind, status=status.value)
        else:
            await mark_done(self.db, job, result)
            metrics.JOBS.labels(job.kind, "done").inc()
        return True

    async def drain(self, limit: int = 100) -> int:
        count = 0
        while count < limit and await self.run_one():
            count += 1
        return count

    async def _worker_loop(self, worker_id: str) -> None:
        while not self._stopping.is_set():
            try:
                if await self.run_one(worker_id):
                    continue
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("worker_error", worker=worker_id)
            self._wake.clear()
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._wake.wait(), timeout=self.poll_seconds)

    async def _scheduler_loop(self) -> None:
        loop = asyncio.get_running_loop()
        while not self._stopping.is_set():
            now = loop.time()
            for task in self.periodic:
                if now - task.last_run < task.interval:
                    continue
                task.last_run = now
                try:
                    await task.run()
                except asyncio.CancelledError:
                    raise
                except Exception:
                    log.exception("periodic_task_failed", task=task.name)
            await asyncio.sleep(self.tick_seconds)

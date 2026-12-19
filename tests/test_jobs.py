"""The job queue on its own: retries, lost workers, parallel claims and the scheduler."""

import asyncio

from sqlalchemy import text

from app.core.db import Database
from app.core.jobs import (
    ClaimedJob,
    Job,
    JobRunner,
    JobStatus,
    claim_next,
    enqueue,
    report_progress,
    requeue_expired_leases,
)


async def _queue(db: Database) -> int:
    async with db.session() as session, session.begin():
        return (await enqueue(session, "work")).id


async def _job(db: Database, job_id: int) -> Job:
    async with db.session() as session:
        job = await session.get(Job, job_id)
        assert job is not None
        return job


async def _sql(db: Database, statement: str) -> None:
    async with db.session() as session, session.begin():
        await session.execute(text(statement))


async def test_a_failing_job_is_retried_later_and_then_parked(db: Database) -> None:
    runner = JobRunner(db)

    @runner.handler("work")
    async def fail(job: ClaimedJob) -> None:
        raise RuntimeError(f"attempt {job.attempts}")

    job_id = await _queue(db)
    for attempt in (1, 2, 3):
        assert await runner.drain() == 1  # the retry is due later, so draining stops here
        job = await _job(db, job_id)
        assert job.attempts == attempt
        assert f"attempt {attempt}" in (job.last_error or "")
        await _sql(db, "UPDATE jobs SET run_at = now()")
    assert job.status == JobStatus.DEAD
    assert await runner.drain() == 0


async def test_a_job_of_a_lost_worker_runs_again(db: Database) -> None:
    job_id = await _queue(db)
    assert await claim_next(db, "lost") is not None
    assert await requeue_expired_leases(db) == 0  # still within its lease
    await _sql(db, "UPDATE jobs SET locked_at = now() - interval '1 hour'")
    assert await requeue_expired_leases(db) == 1

    again = await claim_next(db, "other")
    assert again is not None
    assert (again.id, again.attempts) == (job_id, 2)
    await _sql(db, "UPDATE jobs SET locked_at = now() - interval '1 hour'")
    await report_progress(db, again, 50)  # a job that reports progress is not lost
    assert await requeue_expired_leases(db) == 0


async def test_parallel_workers_never_claim_the_same_job(db: Database) -> None:
    ids = [await _queue(db) for _ in range(12)]
    claims = await asyncio.gather(*(claim_next(db, f"w{i}") for i in range(20)))
    assert sorted(job.id for job in claims if job is not None) == ids


async def test_periodic_tasks_run_on_the_first_tick(db: Database) -> None:
    runner = JobRunner(db, workers=0)
    ran = asyncio.Event()

    async def task() -> None:
        ran.set()

    runner.every("yearly", 365 * 24 * 3600, task)
    await runner.start()
    try:
        await asyncio.wait_for(ran.wait(), timeout=5)
    finally:
        await runner.stop()

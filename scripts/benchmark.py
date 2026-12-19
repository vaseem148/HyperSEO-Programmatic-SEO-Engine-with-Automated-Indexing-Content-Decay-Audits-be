"""Generation benchmark: 5,000 synthetic rows -> 10,000 EN/AR pages.

    uv run python scripts/benchmark.py                 # engine only (render, gates, links)
    uv run python scripts/benchmark.py --database-url postgresql://...  # plus database writes

The engine part is pure CPU and needs nothing. With a database URL (use a scratch database: the
script creates and deletes its own project) it also measures a full generation job and the
idempotent re-run.
"""

import argparse
import asyncio
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from sqlalchemy import delete, select

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.config import Settings
from app.core.db import Database, resolve_database_url
from app.core.migrate import upgrade_to_head
from app.engine.pipeline import ProjectContext, TemplateInput, plan_generation
from app.modules.auth.models import User
from app.modules.datasets.parse import parse_dataset
from app.modules.datasets.service import create_dataset
from app.modules.pages.generation import run_generation
from app.modules.projects.models import Membership, Project, Role, Workspace
from app.modules.templates.library import library_spec
from app.modules.templates.service import TemplateCreate, create_template
from app.seed.data import to_csv
from app.seed.synthetic import property_rows


def engine(csv: bytes) -> None:
    started = time.perf_counter()
    parsed = parse_dataset(csv, "rows.csv")
    parse_seconds = time.perf_counter() - started
    started = time.perf_counter()
    plan = plan_generation(
        TemplateInput(
            "bench", library_spec("real_estate_listing"), parsed.rows, frozenset(parsed.localized)
        ),
        ProjectContext(["en", "ar"], "Benchmark Homes", "منازل الاختبار"),
    )
    total = time.perf_counter() - started
    summary = plan.summary()
    print(f"Parse CSV          {parse_seconds:6.2f} s  ({len(parsed.rows)} rows)")
    for name, seconds in summary["timings"].items():
        print(f"  {name:<16} {seconds:6.2f} s")
    pages = summary["pages"] + summary["hubs"]
    print(
        f"Engine total       {total:6.2f} s  {pages} pages ({summary['hubs']} hubs), "
        f"{pages / total:,.0f} pages/s"
    )
    print(
        f"Gates: {summary['pass']} pass, {summary['warn']} warn, {summary['held']} held, "
        f"{summary['duplicateClusters']} duplicate clusters"
    )


async def database(csv: bytes, url: str, rows: int) -> None:
    settings = Settings(database_url=url, dataset_max_rows=max(rows, 50_000))
    urls = resolve_database_url(settings)
    await asyncio.to_thread(upgrade_to_head, urls.sqlalchemy)
    db = Database(urls, pool_size=5, max_overflow=5)
    tag = uuid.uuid4().hex[:8]
    async with db.session() as session, session.begin():
        user = User(email=f"bench-{tag}@example.com", password_hash="x", name="Bench")
        workspace = Workspace(name="Bench")
        session.add_all([user, workspace])
        await session.flush()
        session.add(Membership(workspace_id=workspace.id, user_id=user.id, role=Role.OWNER))
        project = Project(
            workspace_id=workspace.id,
            slug=f"bench-{tag}",
            name="Benchmark Homes",
            domain=f"bench-{tag}.example",
            locales=["en", "ar"],
            simulated=True,
        )
        session.add(project)
    try:
        dataset = await create_dataset(db, settings, project.id, "Bench", "b.csv", csv, user.id)
        template = await create_template(
            db,
            project.id,
            TemplateCreate(name="Bench", dataset_id=dataset.id, library_key="real_estate_listing"),
            user.id,
        )

        async def quiet(_pct: int, _message: str) -> None:
            return None

        for label in ("Full job, first run", "Full job, re-run  "):
            started = time.perf_counter()
            stats: dict[str, Any] = await run_generation(
                db, settings, template.id, job_id=None, user_id=user.id, progress=quiet
            )
            seconds = time.perf_counter() - started
            total = stats["created"] + stats["updated"] + stats["unchanged"]
            print(
                f"{label} {seconds:5.2f} s  {total / seconds:,.0f} pages/s  (created "
                f"{stats['created']}, updated {stats['updated']}, unchanged {stats['unchanged']}, "
                f"new revisions {stats['revisions']})"
            )
    finally:
        async with db.session() as session, session.begin():
            row = await session.scalar(select(Project).where(Project.id == project.id))
            if row is not None:
                await session.delete(row)
            await session.execute(delete(Workspace).where(Workspace.id == workspace.id))
            await session.execute(delete(User).where(User.id == user.id))
        await db.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=5000)
    parser.add_argument("--database-url", default="")
    args = parser.parse_args()
    csv = to_csv(property_rows(args.rows))
    engine(csv)
    if args.database_url:
        asyncio.run(database(csv, args.database_url, args.rows))


if __name__ == "__main__":
    main()

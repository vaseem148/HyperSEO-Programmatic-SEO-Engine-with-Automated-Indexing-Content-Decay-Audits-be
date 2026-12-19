"""The first start: a seed that was cut off starts over, and two instances do not seed twice."""

import asyncio
import uuid

import pytest
from sqlalchemy import func, select

from app.core.config import Settings
from app.core.db import Database
from app.modules.auth.models import User
from app.modules.projects.models import Project, Workspace
from app.seed import runner


@pytest.fixture
def cut_off(monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    """Replaces the two demo projects with empty ones. Put `True` in the list to fail once."""
    fail: list[bool] = []

    def stub(slug: str) -> object:
        async def create(
            db: Database, settings: Settings, workspace: uuid.UUID, owner: uuid.UUID, days: int
        ) -> uuid.UUID:
            if slug == "second" and fail and fail.pop():
                raise RuntimeError("cut off")
            return await runner._project(
                db,
                workspace,
                slug=slug,
                name=slug,
                name_ar=slug,
                brand={},
                glossary=[],
                chunk=1000,
                domain=f"{slug}.example",
            )

        return create

    monkeypatch.setattr(runner, "seed_real_estate", stub("first"))
    monkeypatch.setattr(runner, "seed_services", stub("second"))
    return fail


async def _state(db: Database) -> tuple[list[str], list[str], int]:
    async with db.session() as session:
        workspaces = (await session.scalars(select(Workspace.name))).all()
        projects = (await session.scalars(select(Project.slug).order_by(Project.slug))).all()
        users = await session.scalar(select(func.count()).select_from(User))
    return list(workspaces), list(projects), users or 0


async def test_an_interrupted_seed_starts_over(
    db: Database, settings: Settings, cut_off: list[bool]
) -> None:
    cut_off.append(True)
    with pytest.raises(RuntimeError, match="cut off"):
        await runner.seed_if_empty(db, settings)
    assert await _state(db) == ([runner.UNFINISHED], ["first"], 3)

    assert await runner.seed_if_empty(db, settings)
    assert await _state(db) == ([runner.WORKSPACE], ["first", "second"], 3)
    assert not await runner.seed_if_empty(db, settings)


async def test_two_instances_do_not_seed_twice(
    db: Database, settings: Settings, cut_off: list[bool]
) -> None:
    both = await asyncio.gather(
        runner.seed_if_empty(db, settings), runner.seed_if_empty(db, settings)
    )
    assert sorted(both) == [False, True]
    assert await _state(db) == ([runner.WORKSPACE], ["first", "second"], 3)

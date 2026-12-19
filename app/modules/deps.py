"""Request dependencies for shared application services (set up in the lifespan)."""

from typing import TYPE_CHECKING, Annotated

import httpx
from fastapi import Depends, Request

from app.core.crypto import SecretBox
from app.core.jobs import JobRunner

if TYPE_CHECKING:
    from app.ai.features import AiServices


def get_box(request: Request) -> SecretBox:
    box: SecretBox = request.app.state.box
    return box


def get_http(request: Request) -> httpx.AsyncClient:
    client: httpx.AsyncClient = request.app.state.http
    return client


def get_ai(request: Request) -> "AiServices":
    ai: AiServices = request.app.state.ai
    return ai


def get_runner(request: Request) -> JobRunner | None:
    runner: JobRunner | None = request.app.state.runner
    return runner


BoxDep = Annotated[SecretBox, Depends(get_box)]
HttpDep = Annotated[httpx.AsyncClient, Depends(get_http)]
AiDep = Annotated["AiServices", Depends(get_ai)]
RunnerDep = Annotated[JobRunner | None, Depends(get_runner)]


def wake(runner: JobRunner | None) -> None:
    if runner is not None:
        runner.wake()

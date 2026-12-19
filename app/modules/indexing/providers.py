"""Providers behind small interfaces: the real protocol clients, or the labelled simulator.

Simulated projects (no public host, no Search Console property) always use the simulator, and
the UI shows a "Simulated" badge next to anything it produced. Real projects need a public domain
(IndexNow) and stored service-account credentials (Search Console).
"""

from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from app.core.config import Settings
from app.core.errors import AppError
from app.modules.indexing.clients import (
    GscClient,
    IndexNowClient,
    IndexNowResult,
    ServiceAccount,
    parse_inspection,
)
from app.modules.projects.models import Project
from app.sim.core import inspection_verdict


class IndexNowProvider(Protocol):
    name: str

    async def submit(
        self, host: str, key: str, key_location: str, urls: list[str]
    ) -> IndexNowResult: ...


class InspectionProvider(Protocol):
    name: str

    async def inspect(
        self, url: str, language: str, state: str | None, reason: str | None
    ) -> dict[str, Any]: ...


class SimulatedIndexNow:
    name = "simulated"

    async def submit(
        self, host: str, key: str, key_location: str, urls: list[str]
    ) -> IndexNowResult:
        return IndexNowResult("ok", 200, 1, f"Simulated: {len(urls)} URLs accepted")


@dataclass
class RealIndexNow:
    client: IndexNowClient
    name: str = "indexnow"

    async def submit(
        self, host: str, key: str, key_location: str, urls: list[str]
    ) -> IndexNowResult:
        return await self.client.submit(host, key, key_location, urls)


class SimulatedInspection:
    name = "simulated"

    async def inspect(
        self, url: str, language: str, state: str | None, reason: str | None
    ) -> dict[str, Any]:
        verdict, coverage = inspection_verdict(state or "discovered", reason)
        return {
            "verdict": verdict,
            "coverageState": coverage,
            "indexingState": "INDEXING_ALLOWED",
            "pageFetchState": "SUCCESSFUL" if state in ("crawled", "indexed", "excluded") else None,
            "simulated": True,
        }


@dataclass
class RealInspection:
    client: GscClient
    site_url: str
    name: str = "gsc"

    async def inspect(
        self, url: str, language: str, state: str | None, reason: str | None
    ) -> dict[str, Any]:
        return parse_inspection(await self.client.inspect(url, self.site_url, language))


def indexnow_provider(
    project: Project, settings: Settings, http: httpx.AsyncClient
) -> IndexNowProvider:
    if project.simulated:
        return SimulatedIndexNow()
    if not project.domain:
        raise AppError("NO_DOMAIN", "Set the project's public domain before using IndexNow", 409)
    return RealIndexNow(
        IndexNowClient(http, settings.indexnow_endpoint, settings.indexnow_max_attempts)
    )


def inspection_provider(
    project: Project, credentials: dict[str, Any] | None, http: httpx.AsyncClient
) -> InspectionProvider:
    if project.simulated:
        return SimulatedInspection()
    if credentials is None:
        raise AppError(
            "GSC_NOT_CONNECTED", "Upload a Search Console service account in Settings first", 409
        )
    client = GscClient(ServiceAccount.from_json(credentials["serviceAccount"]), http)
    return RealInspection(client, credentials["propertyUrl"])


def gsc_client(credentials: dict[str, Any], http: httpx.AsyncClient) -> GscClient:
    return GscClient(ServiceAccount.from_json(credentials["serviceAccount"]), http)

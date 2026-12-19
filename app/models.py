"""Imports every ORM model so `Base.metadata` is complete (Alembic, tests, seeding)."""

from app.core.db import Base
from app.core.jobs import Job
from app.modules.audits.models import DecayAudit, DecayFinding, RefreshTask
from app.modules.auth.models import RefreshToken, User, WsTicket
from app.modules.datasets.models import Dataset, DatasetVersion
from app.modules.indexing.models import (
    IndexEvent,
    IndexNowSubmission,
    Inspection,
    PageIndex,
    QuotaWindow,
    SitemapSubmission,
)
from app.modules.pages.models import GenerationRun, Page, PageRevision
from app.modules.projects.models import Membership, Project, ProjectSecret, Workspace
from app.modules.search.models import IngestState, PageDaily, PageQueryWeekly, SimScenario
from app.modules.templates.models import Template, TemplateVersion

__all__ = [
    "Base",
    "Dataset",
    "DatasetVersion",
    "DecayAudit",
    "DecayFinding",
    "GenerationRun",
    "IndexEvent",
    "IndexNowSubmission",
    "IngestState",
    "Inspection",
    "Job",
    "Membership",
    "Page",
    "PageDaily",
    "PageIndex",
    "PageQueryWeekly",
    "PageRevision",
    "Project",
    "ProjectSecret",
    "QuotaWindow",
    "RefreshTask",
    "RefreshToken",
    "SimScenario",
    "SitemapSubmission",
    "Template",
    "TemplateVersion",
    "User",
    "Workspace",
    "WsTicket",
]

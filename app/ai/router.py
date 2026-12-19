from typing import Any

from fastapi import APIRouter

from app.core.schemas import ERROR_RESPONSES
from app.modules.auth.deps import AuthUser
from app.modules.deps import AiDep

router = APIRouter(tags=["ai"], responses=ERROR_RESPONSES)


@router.get("/ai/status")
async def ai_status(user: AuthUser, ai: AiDep) -> dict[str, Any]:
    """Whether Claude is enabled and reachable; every feature has a deterministic fallback."""
    return {
        **ai.claude.status,
        "features": {
            "templateWriter": "library template fallback",
            "translateTemplate": "glossary hits only; the rest is marked missing",
            "refreshRecommendations": "rules per diagnosis",
        },
    }

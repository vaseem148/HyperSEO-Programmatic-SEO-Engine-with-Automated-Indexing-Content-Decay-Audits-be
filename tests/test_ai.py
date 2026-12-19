"""Claude integration. The real SDK runs against a mocked HTTP transport, so these tests check
the exact request we send (effort, server-side fallbacks beta) and every fallback path, without
calling the API."""

import json
from collections.abc import Callable
from typing import Any

import anthropic
import httpx2
import pytest

from app.ai.claude import FALLBACK_BETA, Claude
from app.ai.features import AiServices, TemplateTranslator, TemplateWriter, mask, unmask
from app.core.config import Settings
from app.modules.projects.schemas import GlossaryEntry
from app.modules.templates.library import library_spec
from tests.conftest import make_settings

Handler = Callable[[httpx2.Request], httpx2.Response]
GLOSSARY = [GlossaryEntry(en="Dubai Marina", ar="دبي مارينا", kind="term")]


def _message(payload: dict[str, Any], stop_reason: str = "end_turn") -> dict[str, Any]:
    return {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "model": "claude-opus-5-5",
        "content": [{"type": "text", "text": json.dumps(payload, ensure_ascii=False)}],
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 12, "output_tokens": 34},
    }


class FakeApi:
    """Records requests and answers with a scripted handler."""

    def __init__(self, handler: Handler) -> None:
        self.handler = handler
        self.requests: list[httpx2.Request] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        return self.handler(request)

    def client(self) -> anthropic.AsyncAnthropic:
        return anthropic.AsyncAnthropic(
            api_key="test-key",
            max_retries=0,
            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(self)),
        )


@pytest.fixture
def ai_settings(database_url: str) -> Settings:
    return make_settings(database_url, ai_enabled=True)


def _claude(settings: Settings, api: FakeApi) -> Claude:
    return Claude(settings, client_factory=api.client)


def _echo_translations(request: httpx2.Request) -> httpx2.Response:
    """Answer every "id<TAB>text" line with Arabic text that keeps the [[n]] tokens."""
    prompt = json.loads(request.content)["messages"][0]["content"]
    items = []
    for line in prompt.split("text):\n", 1)[1].splitlines():
        number, _, text = line.partition("\t")
        tokens = " ".join(t for t in text.replace("]]", "]] ").split() if "[[" in t)
        items.append({"id": int(number), "ar": f"نص {tokens}"})
    return httpx2.Response(200, json=_message({"items": items}))


async def test_sdk_accepts_effort_and_server_side_fallbacks(ai_settings: Settings) -> None:
    """Recorded for the README: the installed SDK accepts `output_config.effort` and
    `fallbacks="default"` on `beta.messages.parse` and sends both, plus the beta header."""
    api = FakeApi(_echo_translations)
    spec = library_spec("real_estate_listing")
    for name in ("title", "meta", "h1"):
        getattr(spec, name).ar = ""
    result = await TemplateTranslator(_claude(ai_settings, api)).translate(spec, GLOSSARY)
    body = json.loads(api.requests[0].content)
    assert body["model"] == ai_settings.anthropic_model
    assert body["output_config"]["effort"] == "low"
    assert body["output_config"]["format"]["type"] == "json_schema"
    assert body["fallbacks"] == "default"
    assert FALLBACK_BETA in api.requests[0].headers["anthropic-beta"]
    assert "Dubai Marina => دبي مارينا" in body["messages"][0]["content"]
    assert result.source == "ai"
    assert {"title.ar", "meta.ar", "h1.ar"} <= {
        p if p.endswith(".ar") else p + ".ar" for p in result.translated
    }
    assert "{{" in result.spec.title.ar


def test_placeholders_survive_translation_or_are_rejected() -> None:
    masked, parts = mask("{{ property_type }} in {{ community }}")
    assert masked == "[[0]] in [[1]]"
    assert unmask("[[0]] في [[1]]", parts) == "{{ property_type }} في {{ community }}"
    assert unmask("[[0]] في", parts) is None
    assert unmask("[[0]] [[0]] [[1]]", parts) is None


async def test_without_ai_the_writer_picks_a_library_template(database_url: str) -> None:
    services = AiServices.create(make_settings(database_url))
    out = await services.writer.write(
        "AC repair and cleaning services in every area", {"service_key": "text", "area_en": "text"}
    )
    assert (out.source, out.library_key) == ("fallback", "services_area")


async def test_auth_error_opens_the_breaker(ai_settings: Settings) -> None:
    api = FakeApi(
        lambda _: httpx2.Response(
            401, json={"type": "error", "error": {"type": "authentication_error", "message": "x"}}
        )
    )
    claude = _claude(ai_settings, api)
    writer = TemplateWriter(claude)
    for _ in range(3):
        out = await writer.write("apartments by community", {"community_en": "text"})
        assert out.source == "fallback"
    assert len(api.requests) == 1
    assert claude.status["reason"] == "auth_error"


async def test_server_errors_trip_the_breaker_after_three_failures(ai_settings: Settings) -> None:
    api = FakeApi(
        lambda _: httpx2.Response(
            529, json={"type": "error", "error": {"type": "overloaded_error", "message": "x"}}
        )
    )
    claude = _claude(ai_settings, api)
    for _ in range(5):
        await TemplateWriter(claude).write("apartments", {"community_en": "text"})
    assert len(api.requests) == 3
    assert claude.status["breaker"] == "open"


async def test_refusal_falls_back(ai_settings: Settings) -> None:
    api = FakeApi(lambda _: httpx2.Response(200, json=_message({}, stop_reason="refusal")))
    out = await TemplateWriter(_claude(ai_settings, api)).write("guides", {"community_en": "text"})
    assert out.source == "fallback"

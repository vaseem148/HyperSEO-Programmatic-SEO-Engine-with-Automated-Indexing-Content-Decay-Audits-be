"""Protocol clients: IndexNow and the Google Search Console API.

Both talk HTTP through an injected `httpx.AsyncClient`, so tests hand them a `MockTransport` and
assert the exact request (method, URL, headers, JSON body). Nothing here is called against real
endpoints during tests or the demo: demo projects use the simulated providers in `providers.py`.

What we deliberately do NOT use:
* Google's Indexing API: it only supports pages with JobPosting or BroadcastEvent (in a
  VideoObject) structured data, which property landing pages are not.
* The sitemap "ping" endpoint: Google deprecated it in June 2023 and it now returns 404. Sitemaps
  are submitted through the Search Console API instead (and listed in robots.txt).
"""

import asyncio
import ipaddress
import json
import random
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Literal
from urllib.parse import quote, urlsplit

import httpx
import jwt

INDEXNOW_MAX_URLS = 10_000
GSC_SCOPE = "https://www.googleapis.com/auth/webmasters"
TOKEN_URI = "https://oauth2.googleapis.com/token"
WEBMASTERS = "https://www.googleapis.com/webmasters/v3"
INSPECT_URL = "https://searchconsole.googleapis.com/v1/urlInspection/index:inspect"
SEARCH_ANALYTICS_MAX_ROWS = 25_000

Sleep = Callable[[float], Awaitable[None]]


# ---------------------------------------------------------------------------------------------
# Host checks


def is_public_host(host: str) -> bool:
    """IndexNow (and search engines generally) can only fetch public hosts. Refuse localhost,
    private/reserved IPs and reserved TLDs so a demo never submits URLs nobody can crawl."""
    host = host.strip().lower().rstrip(".")
    if not host or "." not in host:
        return False
    if host.endswith((".localhost", ".local", ".test", ".example", ".invalid", ".internal")):
        return False
    try:
        address = ipaddress.ip_address(host.strip("[]"))
    except ValueError:
        return True
    return address.is_global


# ---------------------------------------------------------------------------------------------
# IndexNow

IndexNowOutcome = Literal["ok", "accepted", "rejected", "rate_limited", "error"]

INDEXNOW_STATUS: dict[int, tuple[IndexNowOutcome, str]] = {
    200: ("ok", "URLs submitted"),
    202: ("accepted", "Accepted; key validation pending"),
    400: ("rejected", "Bad request: invalid format"),
    403: ("rejected", "Key not valid (key file not found or does not match)"),
    422: ("rejected", "URLs do not belong to the host or the key does not match the schema"),
    429: ("rate_limited", "Too many requests (potential spam)"),
}


@dataclass
class IndexNowResult:
    outcome: IndexNowOutcome
    http_status: int | None
    attempts: int
    message: str


class IndexNowError(ValueError):
    pass


def validate_indexnow(host: str, key: str, key_location: str, urls: list[str]) -> None:
    if not 1 <= len(urls) <= INDEXNOW_MAX_URLS:
        raise IndexNowError(f"IndexNow accepts 1 to {INDEXNOW_MAX_URLS} URLs per request")
    if not (8 <= len(key) <= 128) or not all(c.isalnum() or c == "-" for c in key):
        raise IndexNowError("Key must be 8-128 characters of a-z, A-Z, 0-9 and '-'")
    for url in [key_location, *urls]:
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https") or (parts.hostname or "") != host:
            raise IndexNowError(f"URL is not on host {host}: {url}")


class HostRateLimiter:
    """Minimum spacing between requests to the same search-engine host (politeness)."""

    def __init__(self, min_interval: float = 1.0) -> None:
        self.min_interval = min_interval
        self._next: dict[str, float] = {}
        self._lock = asyncio.Lock()

    async def wait(self, host: str, sleep: Sleep = asyncio.sleep) -> None:
        async with self._lock:
            now = time.monotonic()
            ready = max(now, self._next.get(host, 0.0))
            self._next[host] = ready + self.min_interval
        if ready > now:
            await sleep(ready - now)


@dataclass
class IndexNowClient:
    http: httpx.AsyncClient
    endpoint: str = "https://api.indexnow.org/indexnow"
    max_attempts: int = 4
    base_delay: float = 1.0
    max_delay: float = 60.0
    limiter: HostRateLimiter = field(default_factory=HostRateLimiter)
    sleep: Sleep = asyncio.sleep
    rng: random.Random = field(default_factory=random.Random)

    def backoff(self, attempt: int, retry_after: str | None) -> float:
        if retry_after:
            try:
                return min(self.max_delay, max(0.0, float(retry_after)))
            except ValueError:
                pass
        # Exponential backoff with full jitter.
        ceiling = min(self.max_delay, self.base_delay * 2 ** (attempt - 1))
        return self.rng.uniform(0, ceiling)

    async def submit(
        self, host: str, key: str, key_location: str, urls: list[str]
    ) -> IndexNowResult:
        """POST {host, key, keyLocation, urlList} as JSON. Retries 429 and 5xx (and network
        errors) with exponential backoff + jitter; 4xx other than 429 are final."""
        if not is_public_host(host):
            raise IndexNowError(f"Refusing to submit non-public host {host!r} to IndexNow")
        validate_indexnow(host, key, key_location, urls)
        body = {"host": host, "key": key, "keyLocation": key_location, "urlList": urls}
        engine_host = urlsplit(self.endpoint).hostname or self.endpoint
        last_status: int | None = None
        message = ""
        for attempt in range(1, self.max_attempts + 1):
            await self.limiter.wait(engine_host, self.sleep)
            try:
                response = await self.http.post(
                    self.endpoint,
                    content=json.dumps(body).encode(),
                    headers={"Content-Type": "application/json; charset=utf-8"},
                    timeout=30,
                )
            except httpx.HTTPError as exc:
                last_status, message = None, f"Network error: {exc.__class__.__name__}"
                if attempt < self.max_attempts:
                    await self.sleep(self.backoff(attempt, None))
                    continue
                return IndexNowResult("error", None, attempt, message)
            last_status = response.status_code
            outcome, message = INDEXNOW_STATUS.get(
                response.status_code,
                ("error", f"Unexpected HTTP {response.status_code}"),
            )
            retryable = response.status_code == 429 or response.status_code >= 500
            if retryable and attempt < self.max_attempts:
                await self.sleep(self.backoff(attempt, response.headers.get("retry-after")))
                continue
            if response.status_code >= 500:
                outcome = "error"
            return IndexNowResult(outcome, last_status, attempt, message)
        return IndexNowResult("error", last_status, self.max_attempts, message)  # pragma: no cover


# ---------------------------------------------------------------------------------------------
# Google Search Console


class GscError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


@dataclass
class ServiceAccount:
    client_email: str
    private_key: str
    token_uri: str = TOKEN_URI

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "ServiceAccount":
        return cls(
            client_email=data["client_email"],
            private_key=data["private_key"],
            token_uri=data.get("token_uri") or TOKEN_URI,
        )


@dataclass
class GscClient:
    """Search Console API over plain HTTP with a service-account OAuth token (JWT bearer grant)."""

    account: ServiceAccount
    http: httpx.AsyncClient
    clock: Callable[[], float] = time.time
    _token: str | None = None
    _expires: float = 0.0

    def assertion(self) -> str:
        now = int(self.clock())
        claims = {
            "iss": self.account.client_email,
            "scope": GSC_SCOPE,
            "aud": self.account.token_uri,
            "iat": now,
            "exp": now + 3600,
        }
        return jwt.encode(claims, self.account.private_key, algorithm="RS256")

    async def token(self) -> str:
        if self._token and self.clock() < self._expires - 60:
            return self._token
        response = await self.http.post(
            self.account.token_uri,
            data={
                "grant_type": "urn:ietf:params:oauth:grant-type:jwt-bearer",
                "assertion": self.assertion(),
            },
            timeout=20,
        )
        if response.status_code != 200:
            raise GscError(response.status_code, "Could not obtain an access token")
        payload = response.json()
        self._token = str(payload["access_token"])
        self._expires = self.clock() + float(payload.get("expires_in", 3600))
        return self._token

    async def _request(self, method: str, url: str, body: Any = None) -> Any:
        headers = {"Authorization": f"Bearer {await self.token()}"}
        response = await self.http.request(method, url, json=body, headers=headers, timeout=30)
        if response.status_code >= 400:
            try:
                message = response.json().get("error", {}).get("message", "")
            except ValueError:
                message = response.text[:200]
            raise GscError(response.status_code, message or f"HTTP {response.status_code}")
        return response.json() if response.content else {}

    async def submit_sitemap(self, site_url: str, feedpath: str) -> None:
        """PUT webmasters/v3/sites/{siteUrl}/sitemaps/{feedpath} (both URL-encoded)."""
        url = f"{WEBMASTERS}/sites/{quote(site_url, safe='')}/sitemaps/{quote(feedpath, safe='')}"
        await self._request("PUT", url)

    async def inspect(self, page_url: str, site_url: str, language: str = "en") -> dict[str, Any]:
        """URL Inspection: quota 2,000/day and 600/minute per property (enforced by the ledger)."""
        body = {"inspectionUrl": page_url, "siteUrl": site_url, "languageCode": language}
        data = await self._request("POST", INSPECT_URL, body)
        result: dict[str, Any] = data.get("inspectionResult", {})
        return result

    async def search_analytics(
        self,
        site_url: str,
        start: date,
        end: date,
        dimensions: list[str],
        *,
        row_limit: int = SEARCH_ANALYTICS_MAX_ROWS,
        max_pages: int = 40,
    ) -> list[dict[str, Any]]:
        """searchAnalytics.query, paginated with startRow until a short page comes back."""
        url = f"{WEBMASTERS}/sites/{quote(site_url, safe='')}/searchAnalytics/query"
        rows: list[dict[str, Any]] = []
        for page in range(max_pages):
            body = {
                "startDate": start.isoformat(),
                "endDate": end.isoformat(),
                "dimensions": dimensions,
                "rowLimit": row_limit,
                "startRow": page * row_limit,
                "dataState": "final",
            }
            data = await self._request("POST", url, body)
            batch = data.get("rows", [])
            rows.extend(batch)
            if len(batch) < row_limit:
                break
        return rows


def parse_inspection(result: dict[str, Any]) -> dict[str, Any]:
    """Pick the fields we track from an IndexStatusInspectionResult."""
    status = result.get("indexStatusResult", {})
    return {
        "verdict": status.get("verdict"),
        "coverageState": status.get("coverageState"),
        "indexingState": status.get("indexingState"),
        "pageFetchState": status.get("pageFetchState"),
        "robotsTxtState": status.get("robotsTxtState"),
        "lastCrawlTime": status.get("lastCrawlTime"),
        "googleCanonical": status.get("googleCanonical"),
        "userCanonical": status.get("userCanonical"),
    }

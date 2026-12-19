"""Prometheus metrics, exposed at /metrics."""

from prometheus_client import Counter, Gauge, Histogram

HTTP_REQUESTS = Counter(
    "hyperseo_http_requests_total", "HTTP requests", ["method", "route", "status"]
)
HTTP_LATENCY = Histogram(
    "hyperseo_http_request_duration_seconds",
    "HTTP request latency",
    ["method", "route"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5),
)
PAGES_GENERATED = Counter(
    "hyperseo_pages_generated_total", "Pages written by generation runs", ["outcome"]
)
GENERATION_SECONDS = Histogram(
    "hyperseo_generation_seconds",
    "Generation run duration",
    buckets=(0.5, 1, 2.5, 5, 10, 30, 60, 120),
)
INDEXNOW_URLS = Counter(
    "hyperseo_indexnow_urls_total", "URLs submitted to IndexNow", ["provider", "outcome"]
)
INSPECTIONS = Counter("hyperseo_url_inspections_total", "URL inspections", ["provider", "status"])
AI_CALLS = Counter(
    "hyperseo_ai_calls_total", "AI feature calls by feature and source", ["feature", "source"]
)
WS_CONNECTIONS = Gauge("hyperseo_ws_connections", "Open WebSocket connections on this instance")
WS_EVENTS = Counter("hyperseo_ws_events_total", "Realtime events fanned out", ["kind"])
JOBS = Counter("hyperseo_jobs_total", "Background jobs processed", ["kind", "status"])

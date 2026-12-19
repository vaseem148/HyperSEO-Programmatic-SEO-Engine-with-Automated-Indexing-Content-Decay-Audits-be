"""Embedded PostgreSQL for local development and tests.

`pgserver` ships real PostgreSQL 16 binaries as a Python wheel, so `uv run` works on a laptop
with no database installed. It is a dev-only dependency and imported lazily: production always sets
DATABASE_URL and never touches this module.
"""

from pathlib import Path
from typing import Any

_servers: dict[Path, Any] = {}


def embedded_database_url(data_dir: str | Path, database: str = "postgres") -> str:
    """Start (or reuse) an embedded server for `data_dir` and return its postgresql:// URL."""
    try:
        import pgserver
    except ImportError as exc:  # pragma: no cover - only without dev dependencies
        raise RuntimeError(
            "DATABASE_URL is not set and the embedded PostgreSQL (pgserver) is not installed. "
            "Run `uv sync` (with dev dependencies) or set DATABASE_URL."
        ) from exc

    path = Path(data_dir).expanduser().resolve()
    server = _servers.get(path)
    if server is None:
        path.parent.mkdir(parents=True, exist_ok=True)
        # cleanup_mode="stop": the server stops when the last process using it exits.
        server = pgserver.get_server(path, cleanup_mode="stop")  # type: ignore[attr-defined]
        _servers[path] = server
    uri: str = server.get_uri(database)
    return uri

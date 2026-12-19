"""Typed settings loaded from the environment (and `.env` in development)."""

from functools import lru_cache
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DEV_JWT_SECRET = "dev-only-insecure-secret-change-me-0123456789"
# A valid Fernet key for development only (rejected in production).
DEV_SECRETS_KEY = "aHlwZXJzZW8tZGV2LW9ubHktZmVybmV0LWtleS0wMDA="
DEV_REVALIDATE_SECRET = "dev-revalidate-secret"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", env_ignore_empty=True, extra="ignore"
    )

    env: Literal["development", "test", "production"] = "development"
    app_version: str = "1.0.0"

    # Database. When unset, development starts an embedded PostgreSQL (pgserver) in EMBEDDED_PG_DIR.
    database_url: str | None = None
    embedded_pg_dir: str = ".pgdata"
    db_pool_size: int = 10
    db_max_overflow: int = 10

    # Browser origins allowed for CORS and the WebSocket Origin check (comma separated).
    # The first one is also the public URL of the web app (canonical URLs, sitemaps).
    web_origin: str = "http://localhost:3006"
    # Where the API asks the web app to revalidate cached published pages after a publish.
    # Unset: no server-side revalidation (pages still refresh on their ISR interval).
    web_revalidate_url: str | None = "http://localhost:3006"
    revalidate_secret: str | None = DEV_REVALIDATE_SECRET

    jwt_secret: str = DEV_JWT_SECRET
    access_token_ttl_seconds: int = 15 * 60
    refresh_token_ttl_days: int = 30
    refresh_reuse_grace_seconds: int = 15
    cookie_secure: bool = False
    ws_ticket_ttl_seconds: int = 30

    # Fernet key that encrypts stored secrets (Search Console service-account JSON).
    secrets_key: str = DEV_SECRETS_KEY

    # Argon2id cost (OWASP baseline: m=19 MiB, t=2, p=1).
    argon2_memory_kib: int = 19_456
    argon2_time_cost: int = 2

    # Datasets and generation limits.
    dataset_max_bytes: int = 5 * 1024 * 1024
    dataset_max_rows: int = 50_000
    dataset_max_columns: int = 80
    max_pages_per_template: int = 40_000
    generation_batch_size: int = 500

    # Indexing integrations. Real HTTP providers are only used for projects that are not
    # simulated; tests replace the transport.
    indexnow_endpoint: str = "https://api.indexnow.org/indexnow"
    indexnow_max_attempts: int = 4
    inspection_daily_quota: int = 2000
    inspection_minute_quota: int = 600

    # Claude. Credentials come from ANTHROPIC_API_KEY or an `ant auth login` profile; without them
    # every AI feature falls back to its deterministic path.
    ai_enabled: bool = True
    anthropic_model: str = "claude-opus-5-5"
    ai_timeout_seconds: float = 45.0

    # Background work.
    run_jobs: bool = True
    job_workers: int = 2
    scheduler_interval_seconds: float = 1.0
    worker_poll_seconds: float = 1.0
    seed_on_empty: bool = True

    rate_limit_enabled: bool = True
    log_level: str = "INFO"
    log_json: bool | None = Field(default=None, description="Defaults to JSON logs in production.")

    @model_validator(mode="after")
    def _check_production(self) -> "Settings":
        if self.env == "production":
            if self.jwt_secret == DEV_JWT_SECRET or len(self.jwt_secret) < 32:
                raise ValueError("JWT_SECRET must be set to a random value of 32+ characters")
            if not self.database_url:
                raise ValueError("DATABASE_URL is required in production")
            if self.secrets_key == DEV_SECRETS_KEY:
                raise ValueError("SECRETS_KEY must be set to a Fernet key in production")
            if self.revalidate_secret == DEV_REVALIDATE_SECRET:
                # Never accept the published development secret: no revalidation instead.
                self.revalidate_secret = None
        return self

    @property
    def allowed_origins(self) -> list[str]:
        return [o.strip().rstrip("/") for o in self.web_origin.split(",") if o.strip()]

    @property
    def public_web_url(self) -> str:
        return self.allowed_origins[0] if self.allowed_origins else "http://localhost:3006"

    @property
    def json_logs(self) -> bool:
        return self.log_json if self.log_json is not None else self.env == "production"


@lru_cache
def get_settings() -> Settings:
    return Settings()

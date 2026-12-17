"""Application settings, loaded from environment variables (12-factor config).

Every setting is typed and validated once at startup: a missing or malformed value
stops the app immediately (fail fast) instead of breaking a request hours later.
New settings are added here by the task that first needs them (LLM keys in T7,
DATABASE_URL in T11, ...).
"""

from functools import lru_cache
from typing import Annotated, Literal, Self
from urllib.parse import urlsplit

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

AppEnv = Literal["local", "ci", "production"]
LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR"]
FewShotStrategy = Literal["none", "static", "dynamic"]

# The docker compose `db` service (T11): local dev needs no DATABASE_URL. 127.0.0.1, not
# localhost: Windows tries IPv6 (::1) first, and compose only listens on IPv4, which costs a
# 2 s timeout per new connection.
LOCAL_DATABASE_URL = "postgresql+asyncpg://review:review@127.0.0.1:5433/review_insight"
_ASYNC_DRIVER = "postgresql+asyncpg"
_LOCAL_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
# Shorter keys are guessable placeholders ("change-me-local-key"); `secrets.token_urlsafe(32)`
# gives 43 characters.
MIN_PRODUCTION_API_KEY_LENGTH = 32


class Settings(BaseSettings):
    """Typed view of the process environment.

    Precedence (highest first): constructor arguments > environment variables > `.env` file
    > defaults declared below. Env var names are case-insensitive (`APP_ENV` -> `app_env`).
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",  # .env holds keys for later tasks; don't fail on them yet
        # Validation errors must not echo inputs: DATABASE_URL embeds a password.
        hide_input_in_errors=True,
    )

    app_env: AppEnv = "local"
    log_level: LogLevel = "INFO"

    # --- LLM (T7) ---
    # SecretStr: shown as '**********' in repr, logs and dumps; read with get_secret_value().
    # Optional so /healthz, unit tests and CI run without a key; required in production.
    google_api_key: SecretStr | None = None
    # Checkpoint D (2026-12-17): the SPEC §7.3 winner on test_500 (evals/baseline.json).
    primary_model: str = "gemini-3.5-flash-lite"
    fallback_model: str = "gemini-3.1-flash-lite"
    llm_timeout_s: float = Field(default=15, gt=0, le=120)

    # --- Langfuse and prompts (T9) ---
    # Both keys set: tracing on, prompts fetched by label. Neither: off, local YAML prompts.
    langfuse_public_key: str | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_host: str = "https://cloud.langfuse.com"
    # Which Langfuse prompt label to serve; must match a label exactly (case-sensitive).
    prompt_label: str = Field(default="production", pattern=r"^[a-z0-9_-]+$")
    # How the API picks prompt examples (T13b). The example pool (train reviews and their
    # embeddings) is loaded from the private database, never shipped in the image.
    fewshot_strategy: FewShotStrategy = "none"
    fewshot_k: int = Field(default=5, ge=1, le=20)  # dynamic: nearest train reviews shown
    # Static examples, in prompt order (hand-picked in T10 to cover every aspect). Also the
    # fallback when a dynamic selection fails, so never empty.
    fewshot_static_indices: Annotated[tuple[int, ...], NoDecode] = (4064, 4267, 221, 2976, 4441)
    embedding_model: str = "gemini-embedding-2"  # must match the pool's vectors

    # --- Database (T11) ---
    # A secret: the URL embeds the password. Supabase: use the session pooler URL.
    database_url: SecretStr = SecretStr(LOCAL_DATABASE_URL)

    # --- API (T12) ---
    # Keys accepted in the X-API-Key header, as API_KEYS=key1,key2 (several, so a key can be
    # rotated without downtime). None configured = every /v1 request is refused.
    # NoDecode: parse the comma-separated string ourselves instead of expecting JSON.
    api_keys: Annotated[tuple[SecretStr, ...], NoDecode] = ()

    # --- Batch jobs (T15) ---
    # Reviews analysed at the same time across ALL running batch jobs (one shared semaphore).
    # Capped at 50: each in-flight item holds a model call and a DB connection.
    batch_concurrency: int = Field(default=5, ge=1, le=50)

    # --- CORS and rate limiting (T17) ---
    # Browser origins allowed to call the API, as CORS_ORIGINS=https://a.example,http://...
    # Empty = no cross-origin call. CORS only tells browsers what they may read; the API is
    # protected by X-API-Key and the rate limit, which curl and scripts cannot skip.
    cors_origins: Annotated[tuple[str, ...], NoDecode] = ()
    # Requests per minute per API key on /v1 (token bucket, burst = the same number).
    rate_limit_per_minute: int = Field(default=60, ge=1, le=10_000)

    @field_validator("google_api_key", "langfuse_public_key", "langfuse_secret_key", mode="before")
    @classmethod
    def _blank_key_is_missing(cls, value: object) -> object:
        # `.env.example` ships `GOOGLE_API_KEY=`; an empty value is not a key.
        return None if isinstance(value, str) and not value.strip() else value

    @field_validator("database_url")
    @classmethod
    def _database_url_uses_asyncpg(cls, value: SecretStr) -> SecretStr:
        # Dashboards (Supabase included) show `postgresql://`, which makes SQLAlchemy look
        # for a sync driver and fail on the first connection with an unclear error.
        scheme = value.get_secret_value().split("://", 1)[0]
        if scheme != _ASYNC_DRIVER:
            raise ValueError(
                f"DATABASE_URL must start with {_ASYNC_DRIVER}://, got {scheme}:// "
                "(replace the scheme of the URL your provider shows)"
            )
        return value

    @field_validator("api_keys", mode="before")
    @classmethod
    def _split_api_keys(cls, value: object) -> object:
        if isinstance(value, str):
            return tuple(key.strip() for key in value.split(",") if key.strip())
        return value

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _split_cors_origins(cls, value: object) -> object:
        if isinstance(value, str):
            return tuple(origin.strip() for origin in value.split(",") if origin.strip())
        return value

    @field_validator("cors_origins")
    @classmethod
    def _cors_origins_are_exact(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        for origin in value:
            if origin == "*":
                raise ValueError("CORS_ORIGINS must list explicit origins, not *")
            parts = urlsplit(origin)
            if parts.scheme not in {"http", "https"} or not parts.netloc:
                raise ValueError(f"CORS origin {origin!r} needs an http:// or https:// scheme")
            if parts.path or parts.query or parts.fragment:
                # Browsers send `Origin: https://site` with no slash: anything more never matches.
                raise ValueError(f"CORS origin {origin!r} must have no path (not even a /)")
        return value

    @field_validator("fewshot_static_indices", mode="before")
    @classmethod
    def _split_static_indices(cls, value: object) -> object:
        if isinstance(value, str):
            return tuple(part.strip() for part in value.split(",") if part.strip())
        return value

    @field_validator("fewshot_static_indices")
    @classmethod
    def _static_indices_are_usable(cls, value: tuple[int, ...]) -> tuple[int, ...]:
        if not value:
            raise ValueError("FEWSHOT_STATIC_INDICES must list at least one train index")
        if len(set(value)) != len(value):
            raise ValueError("FEWSHOT_STATIC_INDICES must not repeat an index")
        if min(value) < 0:
            raise ValueError("FEWSHOT_STATIC_INDICES must be non-negative")
        return value

    @model_validator(mode="after")
    def _production_needs_strong_api_keys(self) -> Self:
        if self.app_env != "production":
            return self
        if not self.api_keys:
            raise ValueError("API_KEYS must be set when APP_ENV=production")
        weak = sum(
            len(key.get_secret_value()) < MIN_PRODUCTION_API_KEY_LENGTH for key in self.api_keys
        )
        if weak:
            # Count only: never echo a key, even a weak one.
            raise ValueError(
                f"{weak} API key(s) shorter than {MIN_PRODUCTION_API_KEY_LENGTH} characters; "
                'generate one with: python -c "import secrets; print(secrets.token_urlsafe(32))"'
            )
        return self

    @model_validator(mode="after")
    def _production_needs_a_key(self) -> Self:
        if self.app_env == "production" and self.google_api_key is None:
            raise ValueError("GOOGLE_API_KEY must be set when APP_ENV=production")
        return self

    @model_validator(mode="after")
    def _production_needs_a_remote_database(self) -> Self:
        host = urlsplit(self.database_url.get_secret_value()).hostname
        if self.app_env == "production" and host in _LOCAL_HOSTS:
            raise ValueError(
                "DATABASE_URL points to localhost, but APP_ENV=production: "
                "set it to the managed Postgres (Supabase session pooler)"
            )
        return self

    @model_validator(mode="after")
    def _langfuse_keys_come_in_pairs(self) -> Self:
        if (self.langfuse_public_key is None) != (self.langfuse_secret_key is None):
            raise ValueError(
                "set both LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY, or neither "
                "(one without the other would silently disable tracing)"
            )
        return self

    @property
    def langfuse_enabled(self) -> bool:
        return self.langfuse_public_key is not None and self.langfuse_secret_key is not None

    def require_google_api_key(self) -> SecretStr:
        """The key, for code paths that call Gemini; a clear error if it is not configured."""
        if self.google_api_key is None:
            raise ValueError("GOOGLE_API_KEY is not set: add it to .env (see .env.example)")
        return self.google_api_key


@lru_cache
def get_settings() -> Settings:
    """Build settings once per process and reuse them (used by the production entrypoint)."""
    return Settings()

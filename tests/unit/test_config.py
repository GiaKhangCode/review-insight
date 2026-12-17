"""Settings (12-factor config): LLM, Langfuse, database, API keys and few-shot settings."""

import pytest
from pydantic import SecretStr, ValidationError

from review_insight.config import Settings

ENV_VARS = (
    "GOOGLE_API_KEY",
    "PRIMARY_MODEL",
    "FALLBACK_MODEL",
    "LLM_TIMEOUT_S",
    "APP_ENV",
    "LANGFUSE_PUBLIC_KEY",
    "LANGFUSE_SECRET_KEY",
    "LANGFUSE_HOST",
    "PROMPT_LABEL",
    "DATABASE_URL",
    "API_KEYS",
    "FEWSHOT_STRATEGY",
    "FEWSHOT_K",
    "FEWSHOT_STATIC_INDICES",
    "EMBEDDING_MODEL",
    "BATCH_CONCURRENCY",
    "CORS_ORIGINS",
    "RATE_LIMIT_PER_MINUTE",
)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    # Isolate from the developer's shell; `_env_file=None` below isolates from `.env`.
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def test_llm_defaults_match_the_spec() -> None:
    settings = Settings(_env_file=None)

    # Checkpoint D (2026-12-17): the SPEC §7.3 winner, fewshot_dynamic_35, is production.
    assert settings.primary_model == "gemini-3.5-flash-lite"
    assert settings.fallback_model == "gemini-3.1-flash-lite"
    assert settings.llm_timeout_s == 15
    assert settings.google_api_key is None  # not needed for /healthz, tests or CI


def test_llm_settings_are_read_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "secret-value")
    monkeypatch.setenv("PRIMARY_MODEL", "gemini-3.5-flash-lite")
    monkeypatch.setenv("LLM_TIMEOUT_S", "7.5")

    settings = Settings(_env_file=None)

    assert settings.google_api_key == SecretStr("secret-value")
    assert settings.primary_model == "gemini-3.5-flash-lite"
    assert settings.llm_timeout_s == 7.5


def test_the_api_key_never_appears_in_repr_or_dumps(monkeypatch: pytest.MonkeyPatch) -> None:
    # Settings objects end up in logs and tracebacks; the secret must not.
    monkeypatch.setenv("GOOGLE_API_KEY", "secret-value")

    settings = Settings(_env_file=None)

    assert "secret-value" not in repr(settings)
    assert "secret-value" not in str(settings.model_dump())
    assert settings.require_google_api_key().get_secret_value() == "secret-value"


def test_an_empty_key_counts_as_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    # `.env.example` ships `GOOGLE_API_KEY=` (empty); that must not pass as a key.
    monkeypatch.setenv("GOOGLE_API_KEY", "  ")

    assert Settings(_env_file=None).google_api_key is None


def test_requiring_a_missing_key_says_how_to_fix_it() -> None:
    with pytest.raises(ValueError, match=r"GOOGLE_API_KEY.*\.env"):
        Settings(_env_file=None).require_google_api_key()


def test_production_refuses_to_start_without_a_key() -> None:
    # Fail fast at startup, not on the first customer request.
    with pytest.raises(ValidationError, match="GOOGLE_API_KEY"):
        Settings(_env_file=None, app_env="production", database_url=REMOTE_URL, api_keys=STRONG_KEY)


@pytest.mark.parametrize("timeout", [0, -1, 121])
def test_timeout_must_be_a_sane_number_of_seconds(timeout: float) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, llm_timeout_s=timeout)


# --- Langfuse and prompt label (T9) ------------------------------------------------------


def test_langfuse_is_off_by_default() -> None:
    # No keys in tests and CI: tracing and remote prompts are disabled, nothing is sent.
    settings = Settings(_env_file=None)

    assert settings.langfuse_enabled is False
    assert settings.langfuse_host == "https://cloud.langfuse.com"
    assert settings.prompt_label == "production"


def test_langfuse_is_on_when_both_keys_are_set(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-test")

    settings = Settings(_env_file=None)

    assert settings.langfuse_enabled is True
    assert "sk-lf-test" not in repr(settings)  # the secret key is a SecretStr


@pytest.mark.parametrize("only", ["LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"])
def test_half_a_langfuse_config_is_rejected(monkeypatch: pytest.MonkeyPatch, only: str) -> None:
    # One key without the other is a typo, not a choice: fail at startup instead of
    # silently running without traces.
    monkeypatch.setenv(only, "some-value")

    with pytest.raises(ValidationError, match="LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY"):
        Settings(_env_file=None)


@pytest.mark.parametrize("label", ["Production", "prod label", ""])
def test_prompt_label_must_be_a_simple_name(label: str) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, prompt_label=label)


# --- Database (T11) ----------------------------------------------------------------------

LOCAL_URL = "postgresql+asyncpg://review:review@127.0.0.1:5433/review_insight"
REMOTE_URL = "postgresql+asyncpg://user.ref:db-password@pooler.example.com:5432/postgres"


def test_the_database_defaults_to_the_local_compose_postgres() -> None:
    # `docker compose up db` and the default agree, so local dev needs no DATABASE_URL.
    settings = Settings(_env_file=None)

    assert settings.database_url.get_secret_value() == LOCAL_URL


def test_the_database_password_never_appears_in_repr_or_dumps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The URL embeds the password: it is a secret like the API keys.
    monkeypatch.setenv("DATABASE_URL", REMOTE_URL)

    settings = Settings(_env_file=None)

    assert "db-password" not in repr(settings)
    assert "db-password" not in str(settings.model_dump())
    assert settings.database_url.get_secret_value() == REMOTE_URL


@pytest.mark.parametrize(
    "url",
    [
        # What Supabase's dashboard shows: a sync driver URL. It must name asyncpg.
        "postgresql://user:pw@pooler.example.com:5432/postgres",
        "postgres://user:pw@pooler.example.com:5432/postgres",
        "postgresql+psycopg://user:pw@pooler.example.com:5432/postgres",
        "sqlite+aiosqlite:///local.db",
    ],
)
def test_the_database_url_must_use_the_asyncpg_driver(url: str) -> None:
    with pytest.raises(ValidationError, match=r"postgresql\+asyncpg://") as excinfo:
        Settings(_env_file=None, database_url=url)

    assert "pw@" not in str(excinfo.value)  # the error must not leak the password


@pytest.mark.parametrize("host", ["localhost", "127.0.0.1"])
def test_production_refuses_a_local_database(host: str) -> None:
    # A deployed container has no Postgres on localhost: fail at startup, not per request.
    url = f"postgresql+asyncpg://review:review@{host}:5432/review_insight"

    with pytest.raises(ValidationError, match="DATABASE_URL"):
        Settings(
            _env_file=None,
            app_env="production",
            google_api_key="k",
            database_url=url,
            api_keys=STRONG_KEY,
        )


def test_production_accepts_a_remote_database() -> None:
    settings = Settings(
        _env_file=None,
        app_env="production",
        google_api_key="k",
        database_url=REMOTE_URL,
        api_keys=STRONG_KEY,
    )

    assert settings.database_url.get_secret_value() == REMOTE_URL


# --- API keys (T12) ----------------------------------------------------------------------

STRONG_KEY = "k" * 32
PROD = {"app_env": "production", "google_api_key": "k", "database_url": REMOTE_URL}


def test_no_api_keys_by_default() -> None:
    # Fail closed: with no keys configured, every /v1 request is refused.
    assert Settings(_env_file=None).api_keys == ()


def test_api_keys_are_a_comma_separated_list(monkeypatch: pytest.MonkeyPatch) -> None:
    # The format .env.example documents; blanks and surrounding spaces are ignored.
    monkeypatch.setenv("API_KEYS", " key-one, key-two ,, ")

    keys = Settings(_env_file=None).api_keys

    assert [key.get_secret_value() for key in keys] == ["key-one", "key-two"]


def test_api_keys_never_appear_in_repr_or_dumps(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("API_KEYS", "secret-key-one,secret-key-two")

    settings = Settings(_env_file=None)

    assert "secret-key" not in repr(settings)
    assert "secret-key" not in str(settings.model_dump())


def test_production_refuses_to_start_without_api_keys() -> None:
    with pytest.raises(ValidationError, match="API_KEYS"):
        Settings(_env_file=None, **PROD)


def test_production_refuses_short_api_keys() -> None:
    # Placeholders like "change-me-local-key" are guessable; 32+ random characters are not.
    with pytest.raises(ValidationError, match="32") as excinfo:
        Settings(_env_file=None, **PROD, api_keys=f"{STRONG_KEY},change-me-local-key")

    assert "change-me" not in str(excinfo.value)  # never echo a key, even a weak one


def test_production_accepts_strong_api_keys() -> None:
    settings = Settings(_env_file=None, **PROD, api_keys=STRONG_KEY)

    assert [key.get_secret_value() for key in settings.api_keys] == [STRONG_KEY]


def test_short_api_keys_are_fine_outside_production() -> None:
    settings = Settings(_env_file=None, api_keys="change-me-local-key")

    assert len(settings.api_keys) == 1


# --- Few-shot strategy served by the API (T13, T13b) -------------------------------------

# Hand-picked in T10 (evals/configs/fewshot_static_*.yaml): cover every aspect.
STATIC_INDICES = (4064, 4267, 221, 2976, 4441)


def test_the_api_serves_zero_shot_by_default() -> None:
    settings = Settings(_env_file=None)

    assert settings.fewshot_strategy == "none"
    assert settings.fewshot_k == 5
    assert settings.fewshot_static_indices == STATIC_INDICES
    assert settings.embedding_model == "gemini-embedding-2"


@pytest.mark.parametrize("strategy", ["none", "static", "dynamic"])
def test_every_strategy_can_be_served(monkeypatch: pytest.MonkeyPatch, strategy: str) -> None:
    # T13b: the example pool comes from the private database, so all three are served.
    monkeypatch.setenv("FEWSHOT_STRATEGY", strategy)

    assert Settings(_env_file=None).fewshot_strategy == strategy


def test_an_unknown_strategy_is_refused() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, fewshot_strategy="random")


def test_static_indices_are_a_comma_separated_list(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FEWSHOT_STATIC_INDICES", " 7, 3 ,12 ")

    assert Settings(_env_file=None).fewshot_static_indices == (7, 3, 12)  # order kept


@pytest.mark.parametrize("raw", ["", "1,1,2", "1,x", "-1"])
def test_static_indices_must_be_distinct_non_negative_integers(
    monkeypatch: pytest.MonkeyPatch, raw: str
) -> None:
    # They are also the fallback when a dynamic selection fails, so there must be some.
    monkeypatch.setenv("FEWSHOT_STATIC_INDICES", raw)

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


@pytest.mark.parametrize("k", [0, 21])
def test_k_is_a_sane_number_of_examples(k: int) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, fewshot_k=k)


# --- Batch jobs (T15) --------------------------------------------------------------------


def test_batch_concurrency_defaults_to_the_spec_value() -> None:
    assert Settings(_env_file=None).batch_concurrency == 5  # SPEC section 5


def test_batch_concurrency_is_read_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BATCH_CONCURRENCY", "12")

    assert Settings(_env_file=None).batch_concurrency == 12


@pytest.mark.parametrize("value", [0, -1, 51])
def test_batch_concurrency_is_bounded(value: int) -> None:
    # At least one worker; at most 50, far below the paid tier's 4,000 RPM, so a typo
    # (500) cannot start hundreds of simultaneous model calls.
    with pytest.raises(ValidationError):
        Settings(_env_file=None, batch_concurrency=value)


# --- CORS and rate limiting (T17) --------------------------------------------------------


def test_no_cors_origin_is_allowed_by_default() -> None:
    # Cross-origin calls are opt-in: an empty allowlist lets no browser page call the API.
    assert Settings(_env_file=None).cors_origins == ()


def test_cors_origins_are_a_comma_separated_list(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CORS_ORIGINS", "http://localhost:3000, https://review-insight.example.com")

    assert Settings(_env_file=None).cors_origins == (
        "http://localhost:3000",
        "https://review-insight.example.com",
    )


@pytest.mark.parametrize(
    ("origin", "reason"),
    [
        ("*", "explicit origins"),  # an allowlist, not "everyone"
        ("http://localhost:3000/", "no path"),  # browsers send no trailing slash: never matches
        ("https://example.com/app", "no path"),
        ("localhost:3000", "scheme"),
        ("ftp://example.com", "scheme"),
    ],
)
def test_cors_origins_must_be_exact_origins(origin: str, reason: str) -> None:
    with pytest.raises(ValidationError, match=reason):
        Settings(_env_file=None, cors_origins=origin)


def test_rate_limit_defaults_to_60_per_minute() -> None:
    assert Settings(_env_file=None).rate_limit_per_minute == 60


def test_rate_limit_is_read_from_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "120")

    assert Settings(_env_file=None).rate_limit_per_minute == 120


@pytest.mark.parametrize("value", [0, -5, 10_001])
def test_rate_limit_is_bounded(value: int) -> None:
    # 0 would refuse every request; switching the limit off is not an option.
    with pytest.raises(ValidationError):
        Settings(_env_file=None, rate_limit_per_minute=value)

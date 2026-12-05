"""The assembled app: liveness and readiness probes, middleware and error handling."""

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from review_insight import __version__
from review_insight.api.errors import ErrorEnvelope
from review_insight.config import Settings
from review_insight.main import create_app

# Nothing listens on port 1: the database is "down", whether or not Docker is running.
DOWN_DATABASE_URL = "postgresql+asyncpg://review:db-secret@127.0.0.1:1/review_insight"


@pytest.fixture
def client() -> Iterator[TestClient]:
    # Settings are built explicitly, so tests never depend on a developer's .env file.
    settings = Settings(app_env="ci", log_level="WARNING", database_url=DOWN_DATABASE_URL)
    # Using TestClient as a context manager runs the app's startup/shutdown (lifespan).
    with TestClient(create_app(settings)) as test_client:
        yield test_client


def test_healthz_returns_ok_with_version_and_env(client: TestClient) -> None:
    response = client.get("/healthz")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "version": __version__, "env": "ci"}


def test_openapi_schema_exposes_title_and_version(client: TestClient) -> None:
    # The Next.js frontend will generate its TypeScript types from this document.
    response = client.get("/openapi.json")

    assert response.status_code == 200
    info = response.json()["info"]
    assert info["title"] == "ReviewInsight API"
    assert info["version"] == __version__


# --- Readiness and wiring (T12) ----------------------------------------------------------


def test_readyz_is_503_not_ready_when_the_database_is_down(client: TestClient) -> None:
    # A load balancer stops sending traffic to this instance until the DB is back.
    response = client.get("/readyz")

    assert response.status_code == 503
    error = ErrorEnvelope.model_validate(response.json()).error
    assert error.code == "not_ready"
    assert error.request_id == response.headers["X-Request-ID"]
    # Neither the URL nor its password reaches the client.
    assert "db-secret" not in response.text
    assert "127.0.0.1" not in response.text


def test_healthz_stays_ok_when_the_database_is_down(client: TestClient) -> None:
    # Liveness is not readiness: restarting the process would not bring the DB back.
    assert client.get("/healthz").status_code == 200


def test_probes_need_no_api_key(client: TestClient) -> None:
    # SPEC section 5: only /v1 requires X-API-Key; orchestrators call the probes bare.
    assert client.get("/healthz").status_code == 200
    assert client.get("/readyz").status_code == 503  # not 401


def test_every_response_carries_a_request_id(client: TestClient) -> None:
    assert client.get("/healthz").headers["X-Request-ID"]


def test_errors_use_the_envelope_in_the_assembled_app(client: TestClient) -> None:
    response = client.get("/v1/does-not-exist")

    assert response.status_code == 404
    assert ErrorEnvelope.model_validate(response.json()).error.code == "not_found"


def test_starting_the_app_does_not_connect_to_the_database() -> None:
    # The DB is down in this test: startup must still succeed (only /readyz checks it).
    settings = Settings(app_env="ci", log_level="WARNING", database_url=DOWN_DATABASE_URL)
    with TestClient(create_app(settings)) as client:
        assert client.app.state.session_factory is not None  # type: ignore[attr-defined]

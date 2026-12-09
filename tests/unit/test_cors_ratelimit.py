"""CORS allowlist and the per-key rate limit on the assembled app (SPEC §5, T17).

No model and no database are needed: without GOOGLE_API_KEY, POST /v1/analyze answers 503
after authentication and the rate limit, and a rate-limited request is refused before any
route touches the database.
"""

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from review_insight.api.errors import ErrorEnvelope
from review_insight.config import Settings
from review_insight.main import create_app

DOWN_DATABASE_URL = "postgresql+asyncpg://review:db-secret@127.0.0.1:1/review_insight"
KEY_A = "test-key-rate-a-" + "x" * 21
KEY_B = "test-key-rate-b-" + "x" * 21
FRONTEND = "http://localhost:3000"
ANALYZE_BODY = {"text": "Pin trâu"}


def _client(**overrides: object) -> TestClient:
    fields: dict[str, object] = {
        "app_env": "ci",
        "log_level": "WARNING",
        "database_url": DOWN_DATABASE_URL,
        "api_keys": f"{KEY_A},{KEY_B}",
        "cors_origins": FRONTEND,
        **overrides,
    }
    settings = Settings(_env_file=None, **fields)  # type: ignore[arg-type]
    return TestClient(create_app(settings))


@pytest.fixture
def client() -> Iterator[TestClient]:
    with _client(rate_limit_per_minute=2) as test_client:
        yield test_client


def _analyze(client: TestClient, key: str = KEY_A, **headers: str) -> int:
    response = client.post("/v1/analyze", json=ANALYZE_BODY, headers={"X-API-Key": key, **headers})
    return response.status_code


def _code(response_json: object) -> str:
    return ErrorEnvelope.model_validate(response_json).error.code


# --- Rate limit --------------------------------------------------------------------------


def test_requests_over_the_limit_are_429_with_retry_after(client: TestClient) -> None:
    assert [_analyze(client), _analyze(client)] == [503, 503]  # allowed: no model configured

    response = client.post("/v1/analyze", json=ANALYZE_BODY, headers={"X-API-Key": KEY_A})

    assert response.status_code == 429
    assert _code(response.json()) == "rate_limited"
    # 2 per minute = one token every 30 s; a whole number of seconds, rounded up.
    assert response.headers["Retry-After"] == "30"
    assert response.headers["X-Request-ID"]  # errors keep the request id


def test_each_key_has_its_own_limit(client: TestClient) -> None:
    _analyze(client, KEY_A)
    _analyze(client, KEY_A)

    assert _analyze(client, KEY_A) == 429
    assert _analyze(client, KEY_B) == 503


def test_an_invalid_key_is_401_and_does_not_use_a_valid_keys_tokens(client: TestClient) -> None:
    for _ in range(5):
        assert _analyze(client, "not-a-configured-key") == 401

    assert _analyze(client, KEY_A) == 503


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("POST", "/v1/analyze"),
        ("POST", "/v1/batch"),
        ("GET", "/v1/batch/00000000-0000-0000-0000-000000000000"),
        ("GET", "/v1/batch/00000000-0000-0000-0000-000000000000/results"),
        ("GET", "/v1/insights?from=2026-11-01&to=2026-11-02"),
    ],
)
def test_every_v1_route_shares_the_keys_limit(client: TestClient, method: str, path: str) -> None:
    # One bucket per key, whatever the route: once it is empty, every /v1 route is 429,
    # before any of them reaches the (down) database.
    _analyze(client)
    _analyze(client)

    response = client.request(
        method, path, json={"items": [ANALYZE_BODY]}, headers={"X-API-Key": KEY_A}
    )

    assert response.status_code == 429


def test_health_probes_are_not_rate_limited(client: TestClient) -> None:
    assert {client.get("/healthz").status_code for _ in range(10)} == {200}


def test_the_openapi_document_lists_the_429(client: TestClient) -> None:
    responses = client.get("/openapi.json").json()["paths"]["/v1/analyze"]["post"]["responses"]

    assert "429" in responses


# --- CORS --------------------------------------------------------------------------------


def _preflight(client: TestClient, origin: str, method: str = "POST") -> object:
    return client.options(
        "/v1/analyze",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": method,
            "Access-Control-Request-Headers": "content-type,x-api-key",
        },
    )


def test_a_preflight_from_an_allowed_origin_succeeds_without_an_api_key(
    client: TestClient,
) -> None:
    # Browsers send the preflight without credentials or custom headers.
    response = _preflight(client, FRONTEND)

    assert response.status_code == 200  # type: ignore[attr-defined]
    headers = response.headers  # type: ignore[attr-defined]
    assert headers["Access-Control-Allow-Origin"] == FRONTEND
    allowed = {h.strip().lower() for h in headers["Access-Control-Allow-Headers"].split(",")}
    assert {"content-type", "x-api-key"} <= allowed
    assert "access-control-allow-credentials" not in headers  # keys go in a header, no cookies


def test_a_preflight_from_another_origin_is_refused(client: TestClient) -> None:
    response = _preflight(client, "https://evil.example")

    assert response.status_code == 400  # type: ignore[attr-defined]
    assert "access-control-allow-origin" not in response.headers  # type: ignore[attr-defined]


def test_only_the_methods_the_api_uses_are_allowed(client: TestClient) -> None:
    assert _preflight(client, FRONTEND, method="DELETE").status_code == 400  # type: ignore[attr-defined]


def test_error_responses_carry_cors_headers_too(client: TestClient) -> None:
    # Without them the browser hides the 401/429 body and the frontend sees a network error.
    response = client.post("/v1/analyze", json=ANALYZE_BODY, headers={"Origin": FRONTEND})

    assert response.status_code == 401
    assert response.headers["Access-Control-Allow-Origin"] == FRONTEND


def test_the_frontend_can_read_the_api_headers(client: TestClient) -> None:
    _analyze(client)
    _analyze(client)

    response = client.post(
        "/v1/analyze", json=ANALYZE_BODY, headers={"X-API-Key": KEY_A, "Origin": FRONTEND}
    )

    assert response.status_code == 429
    exposed = {
        h.strip().lower() for h in response.headers["Access-Control-Expose-Headers"].split(",")
    }
    # Browsers hide non-standard response headers unless they are exposed.
    assert {"retry-after", "x-request-id", "x-trace-id", "location"} <= exposed


def test_without_configured_origins_there_are_no_cors_headers() -> None:
    with _client(cors_origins="") as client:
        response = client.get("/healthz", headers={"Origin": FRONTEND})

    assert "access-control-allow-origin" not in response.headers

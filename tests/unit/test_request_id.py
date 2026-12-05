"""Request-id middleware: every response carries X-Request-ID; logs and errors share it."""

import logging
import re
from collections.abc import Iterator

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from review_insight.api.errors import ErrorEnvelope, install_error_handlers
from review_insight.api.middleware import RequestIdMiddleware
from review_insight.observability.logging_config import request_id_var

GENERATED = re.compile(r"^[0-9a-f]{32}$")  # uuid4 hex


def _app() -> FastAPI:
    app = FastAPI()
    install_error_handlers(app)
    app.add_middleware(RequestIdMiddleware)

    @app.get("/seen")
    async def seen(request: Request) -> dict[str, str | None]:
        # What code inside the request sees: request.state and the logging context.
        return {"state": request.state.request_id, "context": request_id_var.get()}

    @app.get("/boom")
    async def boom() -> None:
        raise RuntimeError("bug")

    return app


@pytest.fixture
def client() -> Iterator[TestClient]:
    with TestClient(_app(), raise_server_exceptions=False) as test_client:
        yield test_client


def test_a_request_without_an_id_gets_a_generated_one(client: TestClient) -> None:
    response = client.get("/seen")

    request_id = response.headers["X-Request-ID"]
    assert GENERATED.match(request_id)
    assert response.json() == {"state": request_id, "context": request_id}


def test_every_request_gets_its_own_id(client: TestClient) -> None:
    ids = {client.get("/seen").headers["X-Request-ID"] for _ in range(3)}

    assert len(ids) == 3


def test_a_well_formed_incoming_id_is_kept(client: TestClient) -> None:
    # A caller (frontend, gateway, another service) can trace one id across systems.
    response = client.get("/seen", headers={"X-Request-ID": "frontend-42.a_b"})

    assert response.headers["X-Request-ID"] == "frontend-42.a_b"
    assert response.json()["context"] == "frontend-42.a_b"


@pytest.mark.parametrize(
    "incoming",
    [
        "x" * 129,  # too long
        "id with spaces",
        "id\r\nX-Injected: yes",  # header/log injection attempt
        'id","level":"CRITICAL',  # JSON-log field forging attempt
        "mã-tiếng-việt",  # non-ASCII
        "",
    ],
)
def test_a_malformed_incoming_id_is_replaced(client: TestClient, incoming: str) -> None:
    # The id lands in logs and headers: only a safe, short charset is trusted.
    # Sent as raw UTF-8 bytes, as a real client could (httpx refuses non-ASCII str values).
    response = client.get("/seen", headers={"X-Request-ID": incoming.encode()})

    assert GENERATED.match(response.headers["X-Request-ID"])
    assert "X-Injected" not in response.headers


def test_errors_carry_the_same_id_as_the_header(client: TestClient) -> None:
    response = client.get("/nope", headers={"X-Request-ID": "req-404"})

    assert response.status_code == 404
    assert ErrorEnvelope.model_validate(response.json()).error.request_id == "req-404"
    assert response.headers["X-Request-ID"] == "req-404"


def test_a_500_still_carries_the_id(client: TestClient) -> None:
    response = client.get("/boom", headers={"X-Request-ID": "req-500"})

    assert response.status_code == 500
    assert response.headers["X-Request-ID"] == "req-500"
    assert ErrorEnvelope.model_validate(response.json()).error.request_id == "req-500"


def test_the_context_is_cleared_after_the_request(client: TestClient) -> None:
    client.get("/seen")

    assert request_id_var.get() is None  # no id leaks into the next request or task


def test_each_request_is_logged_once_with_status_and_latency(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO, logger="review_insight.access"):
        client.get("/seen?text=secret-review", headers={"X-Request-ID": "req-log"})

    [record] = [r for r in caplog.records if r.name == "review_insight.access"]
    assert record.getMessage() == "GET /seen 200"
    assert getattr(record, "request_id", None) == "req-log"
    assert getattr(record, "status_code", None) == 200
    assert isinstance(getattr(record, "latency_ms", None), float)
    # The path only: a query string may hold user input.
    assert "secret-review" not in record.getMessage()
    assert getattr(record, "path", None) == "/seen"


def test_a_failing_request_is_logged_as_a_500(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO, logger="review_insight.access"):
        client.get("/boom")

    [record] = [r for r in caplog.records if r.name == "review_insight.access"]
    assert getattr(record, "status_code", None) == 500

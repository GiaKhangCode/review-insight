"""Error envelope (SPEC §5): every error, from any source, has the same JSON shape."""

import logging
from collections.abc import Iterator
from typing import get_args

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient
from pydantic import BaseModel, Field

from review_insight.api.errors import (
    ApiError,
    ErrorCode,
    ErrorEnvelope,
    install_error_handlers,
)
from review_insight.llm.errors import InvalidLLMOutput, LLMUnavailable

SECRET_LOOKING_INPUT = "customer-text-that-must-not-be-echoed"


class Payload(BaseModel):
    text: str = Field(min_length=1, max_length=20)
    count: int


def _app() -> FastAPI:
    app = FastAPI()
    install_error_handlers(app)

    @app.middleware("http")
    async def fake_request_id(request: Request, call_next):  # type: ignore[no-untyped-def]
        # Stands in for the request-id middleware (T12 step 3): it sets request.state.
        if "X-Test-Request-ID" in request.headers:
            request.state.request_id = request.headers["X-Test-Request-ID"]
        return await call_next(request)

    @app.get("/api-error")
    async def api_error() -> None:
        raise ApiError(401, "unauthorized", "Missing API key.", headers={"WWW-Authenticate": "X"})

    @app.post("/validate")
    async def validate(payload: Payload) -> Payload:
        return payload

    @app.get("/llm-unavailable")
    async def llm_unavailable() -> None:
        raise LLMUnavailable("both models timed out after 3 attempts")

    @app.get("/llm-invalid")
    async def llm_invalid() -> None:
        raise InvalidLLMOutput("ungrounded", f'evidence not found: "{SECRET_LOOKING_INPUT}"')

    @app.get("/boom")
    async def boom() -> None:
        raise RuntimeError(f"database password=hunter2 near {SECRET_LOOKING_INPUT}")

    return app


@pytest.fixture
def client() -> Iterator[TestClient]:
    # raise_server_exceptions=False: see the 500 response a real client would get.
    with TestClient(_app(), raise_server_exceptions=False) as test_client:
        yield test_client


def _error(response_json: object) -> dict[str, object]:
    envelope = ErrorEnvelope.model_validate(response_json)  # the shape is the contract
    return envelope.error.model_dump()


def test_the_error_codes_are_the_spec_codes_plus_the_t12_additions() -> None:
    assert set(get_args(ErrorCode)) == {
        # SPEC §5
        "unauthorized", "invalid_input", "rate_limited", "llm_invalid_output",
        "llm_unavailable",
        # added in T12
        "not_found", "method_not_allowed", "internal_error", "not_ready",
    }  # fmt: skip


def test_an_api_error_keeps_its_status_code_message_and_headers(client: TestClient) -> None:
    response = client.get("/api-error")

    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"] == "X"
    assert _error(response.json()) == {
        "code": "unauthorized",
        "message": "Missing API key.",
        "request_id": None,  # no request-id middleware in front of this request
    }


def test_the_request_id_is_in_the_body_and_the_header(client: TestClient) -> None:
    # A client quoting the id in a bug report lets us find the matching log lines.
    response = client.get("/api-error", headers={"X-Test-Request-ID": "req-123"})

    assert _error(response.json())["request_id"] == "req-123"
    assert response.headers["X-Request-ID"] == "req-123"


def test_validation_errors_are_invalid_input_and_name_the_fields(client: TestClient) -> None:
    response = client.post("/validate", json={"text": SECRET_LOOKING_INPUT, "count": "many"})

    assert response.status_code == 422
    error = _error(response.json())
    assert error["code"] == "invalid_input"
    message = str(error["message"])
    assert "text" in message and "count" in message  # every failing field is named
    # The rejected values are not echoed: they may be review text or secrets.
    assert SECRET_LOOKING_INPUT not in response.text
    assert "many" not in response.text


def test_a_malformed_json_body_is_invalid_input(client: TestClient) -> None:
    response = client.post(
        "/validate", content=b"{not json", headers={"Content-Type": "application/json"}
    )

    assert response.status_code == 422
    assert _error(response.json())["code"] == "invalid_input"


def test_an_unknown_route_is_not_found(client: TestClient) -> None:
    response = client.get("/nope")

    assert response.status_code == 404
    assert _error(response.json())["code"] == "not_found"


def test_a_wrong_method_is_method_not_allowed_and_keeps_the_allow_header(
    client: TestClient,
) -> None:
    response = client.delete("/validate")

    assert response.status_code == 405
    assert _error(response.json())["code"] == "method_not_allowed"
    assert response.headers["Allow"] == "POST"


def test_no_model_answer_is_llm_unavailable(client: TestClient) -> None:
    response = client.get("/llm-unavailable")

    assert response.status_code == 503
    assert _error(response.json())["code"] == "llm_unavailable"
    assert "Retry-After" in response.headers  # the client may try again later


def test_a_rejected_model_answer_is_llm_invalid_output_without_the_model_text(
    client: TestClient,
) -> None:
    response = client.get("/llm-invalid")

    assert response.status_code == 502
    assert _error(response.json())["code"] == "llm_invalid_output"
    assert SECRET_LOOKING_INPUT not in response.text  # model output stays in the logs


def test_an_unhandled_exception_is_a_generic_500_logged_with_its_request_id(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.ERROR):
        response = client.get("/boom", headers={"X-Test-Request-ID": "req-500"})

    assert response.status_code == 500
    error = _error(response.json())
    assert error == {
        "code": "internal_error",
        "message": "Internal server error. Quote the request_id when reporting it.",
        "request_id": "req-500",
    }
    assert "hunter2" not in response.text  # the exception text never reaches the client
    assert response.headers["X-Request-ID"] == "req-500"
    # ...but it is in the logs, with the traceback, findable by the request id.
    [record] = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert record.exc_info is not None
    assert getattr(record, "request_id", None) == "req-500"

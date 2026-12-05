"""API dependencies: X-API-Key authentication and the per-request DB session."""

import logging
from collections.abc import Iterator
from typing import Annotated, Any

import pytest
from fastapi import Depends, FastAPI
from fastapi.testclient import TestClient

from review_insight.api.deps import get_session, require_api_key
from review_insight.api.errors import ErrorEnvelope, install_error_handlers
from review_insight.api.middleware import RequestIdMiddleware
from review_insight.config import Settings

# Obviously fake, low-entropy keys: real-looking ones trip the gitleaks secret scan.
KEY_ONE = "test-key-one-" + "x" * 24
KEY_TWO = "test-key-two-" + "x" * 24


class FakeSession:
    def __init__(self) -> None:
        self.in_transaction_flag = True
        self.rolled_back = False
        self.closed = False

    def in_transaction(self) -> bool:
        return self.in_transaction_flag

    async def rollback(self) -> None:
        self.rolled_back = True
        self.in_transaction_flag = False

    async def commit(self) -> None:
        self.in_transaction_flag = False


class FakeSessionFactory:
    """Stands in for async_sessionmaker: `async with factory() as session`."""

    def __init__(self) -> None:
        self.sessions: list[FakeSession] = []

    def __call__(self) -> "FakeSessionFactory":
        self.sessions.append(FakeSession())
        return self

    async def __aenter__(self) -> FakeSession:
        return self.sessions[-1]

    async def __aexit__(self, *exc: object) -> None:
        self.sessions[-1].closed = True


def _app(settings: Settings, factory: FakeSessionFactory | None = None) -> FastAPI:
    app = FastAPI()
    install_error_handlers(app)
    app.add_middleware(RequestIdMiddleware)
    app.state.settings = settings
    app.state.session_factory = factory or FakeSessionFactory()

    @app.get("/protected", dependencies=[Depends(require_api_key)])
    async def protected() -> dict[str, str]:
        return {"ok": "yes"}

    @app.post("/commits")
    async def commits(session: Annotated[Any, Depends(get_session)]) -> dict[str, str]:
        await session.commit()  # services commit explicitly, before answering
        return {"ok": "yes"}

    @app.post("/forgets-to-commit")
    async def forgets(session: Annotated[Any, Depends(get_session)]) -> dict[str, str]:
        return {"ok": "yes"}

    @app.post("/fails")
    async def fails(session: Annotated[Any, Depends(get_session)]) -> None:
        raise RuntimeError("bug after a write")

    return app


@pytest.fixture
def client() -> Iterator[TestClient]:
    settings = Settings(app_env="ci", api_keys=f"{KEY_ONE},{KEY_TWO}")
    with TestClient(_app(settings), raise_server_exceptions=False) as test_client:
        yield test_client


def _code(response_json: object) -> str:
    return ErrorEnvelope.model_validate(response_json).error.code


# --- X-API-Key ---------------------------------------------------------------------------


@pytest.mark.parametrize("key", [KEY_ONE, KEY_TWO])
def test_any_configured_key_is_accepted(client: TestClient, key: str) -> None:
    # Several keys: a key is rotated by adding the new one before removing the old one.
    response = client.get("/protected", headers={"X-API-Key": key})

    assert response.status_code == 200


def test_a_missing_key_is_unauthorized_and_says_which_header(client: TestClient) -> None:
    response = client.get("/protected")

    assert response.status_code == 401
    assert _code(response.json()) == "unauthorized"
    assert "X-API-Key" in response.json()["error"]["message"]


@pytest.mark.parametrize("key", ["", "wrong", KEY_ONE[:-1], KEY_ONE + "x", KEY_ONE.upper()])
def test_any_other_key_is_unauthorized(client: TestClient, key: str) -> None:
    response = client.get("/protected", headers={"X-API-Key": key})

    assert response.status_code == 401
    assert _code(response.json()) == "unauthorized"


def test_with_no_keys_configured_everything_is_refused() -> None:
    # Fail closed: a forgotten API_KEYS locks the API instead of opening it.
    with TestClient(_app(Settings(app_env="ci"))) as client:
        response = client.get("/protected", headers={"X-API-Key": "anything"})

    assert response.status_code == 401


def test_a_rejected_key_is_logged_without_its_value(
    client: TestClient, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger="review_insight.api.deps"):
        client.get("/protected", headers={"X-API-Key": "leaked-guess-123"})

    [record] = [r for r in caplog.records if r.name == "review_insight.api.deps"]
    assert "leaked-guess-123" not in record.getMessage()
    assert getattr(record, "request_id", None) is not None  # findable in the logs


def test_the_openapi_document_declares_the_api_key_scheme(client: TestClient) -> None:
    # /docs then shows an "Authorize" button, and generated clients send the header.
    schema = client.get("/openapi.json").json()

    schemes = schema["components"]["securitySchemes"]
    assert {"type": "apiKey", "in": "header", "name": "X-API-Key"}.items() <= next(
        iter(schemes.values())
    ).items()
    assert schema["paths"]["/protected"]["get"]["security"]


# --- Per-request session -----------------------------------------------------------------


def _session_client() -> tuple[TestClient, FakeSessionFactory]:
    factory = FakeSessionFactory()
    app = _app(Settings(app_env="ci", api_keys=KEY_ONE), factory)
    return TestClient(app, raise_server_exceptions=False), factory


def test_each_request_gets_its_own_session_which_is_closed_after() -> None:
    client, factory = _session_client()
    with client:
        client.post("/commits")
        client.post("/commits")

    assert len(factory.sessions) == 2
    assert all(session.closed for session in factory.sessions)


def test_committed_work_is_not_rolled_back() -> None:
    client, factory = _session_client()
    with client:
        client.post("/commits")

    assert factory.sessions[0].rolled_back is False


def test_uncommitted_work_is_rolled_back_not_saved() -> None:
    # The dependency never commits: committing after the response could fail silently
    # while the client already got a 200.
    client, factory = _session_client()
    with client:
        client.post("/forgets-to-commit")

    assert factory.sessions[0].rolled_back is True


def test_an_error_rolls_back_and_still_closes_the_session() -> None:
    client, factory = _session_client()
    with client:
        response = client.post("/fails")

    assert response.status_code == 500
    [session] = factory.sessions
    assert (session.rolled_back, session.closed) == (True, True)

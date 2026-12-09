"""GET /v1/insights end to end (SPEC §5, T16): reviews go in through POST /v1/analyze (fake
model, real Postgres), the aggregates come out over HTTP.

The aggregation rules themselves are tested on seeded data in test_insights_queries.py;
this file covers the HTTP contract: parameters, validation, auth and the response shape.
"""

from collections.abc import Iterator
from datetime import UTC, date, datetime, timedelta
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from tests.integration.fakes import TEXT, FakeAnalyze, make_analysis

from review_insight.api.errors import ErrorEnvelope
from review_insight.config import Settings
from review_insight.main import create_app
from review_insight.services.analysis_service import AnalysisService

pytestmark = pytest.mark.integration

API_KEY = "test-key-insights-" + "x" * 19
AUTH = {"X-API-Key": API_KEY}

# Today in Vietnam, padded by a day on each side so a run at midnight cannot flake.
TODAY = (datetime.now(UTC) + timedelta(hours=7)).date()
AROUND_TODAY = {"from": str(TODAY - timedelta(days=1)), "to": str(TODAY + timedelta(days=1))}


@pytest.fixture
def client(
    database_url: str,
    session_factory: async_sessionmaker[AsyncSession],  # empties the tables first
) -> Iterator[TestClient]:
    settings = Settings(
        app_env="ci", log_level="WARNING", database_url=database_url, api_keys=API_KEY
    )
    service = AnalysisService(
        analyze=FakeAnalyze(make_analysis()),  # DESIGN positive, SER&ACC negative, medium
        prompt_name="analyze_review",
        prompt_version=3,
        fewshot="none",
        cache_model="gemini-3.1-flash-lite",
    )
    with TestClient(create_app(settings, analysis_service=service)) as test_client:
        yield test_client


def _analyze(client: TestClient, text: str, product_id: str | None = None) -> None:
    body: dict[str, Any] = {"text": text, "product_id": product_id}
    response = client.post("/v1/analyze", json=body, headers=AUTH)
    assert response.status_code == 200, response.text


def _insights(client: TestClient, **params: object) -> Any:
    return client.get("/v1/insights", params=params, headers=AUTH)


def _code(response_json: object) -> str:
    return ErrorEnvelope.model_validate(response_json).error.code


# --- Success -----------------------------------------------------------------------------


def test_analysed_reviews_show_up_in_the_insights(client: TestClient) -> None:
    _analyze(client, TEXT)
    _analyze(client, f"{TEXT} nữa")

    response = _insights(client, **AROUND_TODAY)

    assert response.status_code == 200
    assert response.json() == {
        "from": AROUND_TODAY["from"],
        "to": AROUND_TODAY["to"],
        "product_id": None,
        "timezone": "Asia/Ho_Chi_Minh",
        "reviews": 2,
        "urgency": {"low": 0, "medium": 2, "high": 0},
        "top_negative_aspects": [{"aspect": "SER&ACC", "negative": 2, "mentions": 2}],
        "daily": [
            {
                "date": str(TODAY),
                "aspect": "DESIGN",
                "mentions": 2,
                "negative": 0,
                "negative_share": 0.0,
            },
            {
                "date": str(TODAY),
                "aspect": "SER&ACC",
                "mentions": 2,
                "negative": 2,
                "negative_share": 1.0,
            },
        ],
    }


def test_the_product_filter_is_applied_and_echoed(client: TestClient) -> None:
    _analyze(client, TEXT, product_id="ip15-128")
    _analyze(client, f"{TEXT} nữa", product_id="s24")

    body = _insights(client, **AROUND_TODAY, product_id="s24").json()

    assert (body["product_id"], body["reviews"]) == ("s24", 1)


def test_an_empty_range_is_200_with_zeros(client: TestClient) -> None:
    body = _insights(client, **{"from": "2026-01-01", "to": "2026-01-31"}).json()

    assert body["reviews"] == 0
    assert body["urgency"] == {"low": 0, "medium": 0, "high": 0}
    assert (body["top_negative_aspects"], body["daily"]) == ([], [])


def test_a_366_day_range_is_accepted(client: TestClient) -> None:
    # 2024 is a leap year: Jan 1 to Dec 31 is 366 days, both inclusive.
    response = _insights(client, **{"from": "2024-01-01", "to": "2024-12-31"})

    assert response.status_code == 200


def test_top_limits_the_ranking(client: TestClient) -> None:
    _analyze(client, TEXT)

    body = _insights(client, **AROUND_TODAY, top=1).json()

    assert len(body["top_negative_aspects"]) == 1


# --- Validation and auth -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("params", "mentions"),
    [
        ({"to": "2026-11-21"}, "from"),  # both dates are required
        ({"from": "2026-11-01"}, "to"),
        ({"from": "2026-11-21", "to": "2026-11-01"}, "to"),  # reversed range
        ({"from": "2025-01-01", "to": "2026-01-02"}, "366"),  # 367 days
        ({"from": "2026-13-01", "to": "2026-12-01"}, "from"),  # not a date
        ({**AROUND_TODAY, "top": 0}, "top"),
        ({**AROUND_TODAY, "top": 11}, "top"),  # there are 10 aspects
        ({**AROUND_TODAY, "product_id": ""}, "product_id"),
        ({**AROUND_TODAY, "product": "ip15"}, "product"),  # unknown parameter: a typo
    ],
    ids=[
        "no-from", "no-to", "reversed", "too-long", "bad-date", "top-0", "top-11",
        "empty-product", "unknown-param",
    ],
)  # fmt: skip
def test_invalid_parameters_are_422(
    client: TestClient, params: dict[str, object], mentions: str
) -> None:
    response = _insights(client, **params)

    assert response.status_code == 422
    assert _code(response.json()) == "invalid_input"
    assert mentions in response.json()["error"]["message"]


def test_insights_need_an_api_key(client: TestClient) -> None:
    response = client.get("/v1/insights", params=AROUND_TODAY)

    assert response.status_code == 401
    assert _code(response.json()) == "unauthorized"


def test_the_endpoint_is_documented_with_its_parameters(client: TestClient) -> None:
    operation = client.get("/openapi.json").json()["paths"]["/v1/insights"]["get"]
    parameters = {p["name"]: p for p in operation["parameters"]}

    assert parameters["from"]["required"] and parameters["to"]["required"]
    assert not parameters["product_id"]["required"]
    assert not parameters["top"]["required"]
    assert {"200", "401", "422"} <= set(operation["responses"])


def test_the_dates_in_the_response_are_iso_dates(client: TestClient) -> None:
    body = _insights(client, **AROUND_TODAY).json()

    assert date.fromisoformat(body["from"]) == TODAY - timedelta(days=1)

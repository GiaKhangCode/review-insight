"""/readyz against a real Postgres: ready when the database answers."""

import pytest
from fastapi.testclient import TestClient

from review_insight.config import Settings
from review_insight.main import create_app

pytestmark = pytest.mark.integration


def test_readyz_is_ready_when_the_database_answers(database_url: str) -> None:
    settings = Settings(app_env="ci", log_level="WARNING", database_url=database_url)

    with TestClient(create_app(settings)) as client:
        response = client.get("/readyz")

    assert response.status_code == 200
    assert response.json() == {"status": "ready", "checks": {"database": "ok"}}

"""App startup with a few-shot strategy: the pool is loaded from the database first."""

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from review_insight.config import Settings
from review_insight.data.visfd import AspectLabel, GoldReview
from review_insight.db import repositories as repo
from review_insight.domain.enums import Aspect, Sentiment
from review_insight.main import create_app

pytestmark = pytest.mark.integration

REVIEWS = [
    GoldReview(
        split="train", index=i, text=f"ví dụ {aspect.value}", n_star=4, posted_at=None,
        labels=frozenset({AspectLabel(aspect, Sentiment.POSITIVE)}),
    )
    for i, aspect in enumerate(Aspect)
]  # fmt: skip
VECTORS = np.eye(10, dtype=np.float32)


def _settings(database_url: str) -> Settings:
    # A fake Gemini key is enough: building the clients makes no request. INFO: the pool
    # load is reported at that level.
    return Settings(
        app_env="ci", log_level="INFO", database_url=database_url, google_api_key="fake",
        fewshot_strategy="dynamic", fewshot_static_indices="0,1,2,3,4,5,6,7,8,9",
    )  # fmt: skip


async def test_the_app_loads_the_pool_before_serving(
    database_url: str,
    session_factory: async_sessionmaker[AsyncSession],
    capsys: pytest.CaptureFixture[str],
) -> None:
    async with session_factory() as session:
        await repo.upsert_fewshot_examples(
            session, reviews=REVIEWS, vectors=VECTORS, model="gemini-embedding-2"
        )
        await session.commit()

    with TestClient(create_app(_settings(database_url))) as client:
        assert client.app.state.analysis_service is not None  # type: ignore[attr-defined]

    assert "few-shot pool loaded: 10 examples" in capsys.readouterr().out


def test_an_empty_pool_stops_the_app_with_the_fix(
    database_url: str, session_factory: async_sessionmaker[AsyncSession]
) -> None:
    app = create_app(_settings(database_url))
    with pytest.raises(ValueError, match=r"upload_fewshot_pool\.py"), TestClient(app):
        pass

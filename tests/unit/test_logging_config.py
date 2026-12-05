"""Structured logging: one JSON object per line outside local dev."""

import json
import logging
import sys
from collections.abc import Iterator
from typing import Any

import pytest

from review_insight.config import Settings
from review_insight.observability.logging_config import (
    JsonFormatter,
    RequestIdFilter,
    configure_logging,
    request_id_var,
)


def _record(exc_info: Any = None, **extra: Any) -> logging.LogRecord:
    record = logging.LogRecord(
        name="review_insight.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="analyzed %s reviews: %s",
        args=(3, "pin trâu, camera tệ"),
        exc_info=exc_info,
    )
    # Same effect as logger.info("...", extra={...}).
    for key, value in extra.items():
        setattr(record, key, value)
    return record


@pytest.fixture
def restore_root_logger() -> Iterator[None]:
    # configure_logging mutates global state; put it back so other tests are unaffected.
    root = logging.getLogger()
    saved_handlers, saved_level = root.handlers[:], root.level
    yield
    root.handlers[:] = saved_handlers
    root.setLevel(saved_level)


def test_json_formatter_emits_single_line_json_with_core_fields() -> None:
    line = JsonFormatter().format(_record())

    payload = json.loads(line)
    assert payload["level"] == "INFO"
    assert payload["logger"] == "review_insight.test"
    # %-args are interpolated and Vietnamese is kept readable (not \u-escaped).
    assert payload["message"] == "analyzed 3 reviews: pin trâu, camera tệ"
    assert "pin trâu" in line
    assert "ts" in payload
    assert "\n" not in line


def test_json_formatter_promotes_extra_fields_to_top_level() -> None:
    payload = json.loads(JsonFormatter().format(_record(request_id="req-123", latency_ms=42)))

    assert payload["request_id"] == "req-123"
    assert payload["latency_ms"] == 42


def test_json_formatter_drops_uvicorn_terminal_color_field() -> None:
    # Uvicorn attaches `color_message` (ANSI escape codes) for terminals; noise in JSON logs.
    payload = json.loads(JsonFormatter().format(_record(color_message="\x1b[36mhi\x1b[0m")))

    assert "color_message" not in payload


def test_json_formatter_keeps_traceback_inside_the_json_line() -> None:
    try:
        raise ValueError("boom")
    except ValueError:
        line = JsonFormatter().format(_record(exc_info=sys.exc_info()))

    assert "\n" not in line  # multi-line traceback is escaped, so log tools see ONE event
    assert "ValueError: boom" in json.loads(line)["exc_info"]


@pytest.mark.usefixtures("restore_root_logger")
def test_configure_logging_uses_json_outside_local() -> None:
    # A valid production config needs a key (T7), a remote database (T11) and strong API
    # keys (T12); fake ones are enough to build Settings.
    configure_logging(
        Settings(
            app_env="production",
            log_level="WARNING",
            google_api_key="test-key",
            database_url="postgresql+asyncpg://u:p@db.example.com:5432/app",
            api_keys="k" * 32,
        )
    )

    root = logging.getLogger()
    assert root.level == logging.WARNING
    assert len(root.handlers) == 1
    assert isinstance(root.handlers[0].formatter, JsonFormatter)


@pytest.mark.usefixtures("restore_root_logger")
def test_configure_logging_uses_plain_text_locally() -> None:
    configure_logging(Settings(app_env="local", log_level="DEBUG"))

    root = logging.getLogger()
    assert root.level == logging.DEBUG
    assert not isinstance(root.handlers[0].formatter, JsonFormatter)


# --- Request id on every log line (T12) --------------------------------------------------


def test_the_filter_stamps_the_current_request_id() -> None:
    # Code deep in the call stack (analyzer, repositories) logs without knowing the
    # request: the id comes from the context of the request being served.
    record = _record()
    token = request_id_var.set("req-abc")
    try:
        assert RequestIdFilter().filter(record) is True  # stamps, never drops
    finally:
        request_id_var.reset(token)

    assert getattr(record, "request_id", None) == "req-abc"


def test_outside_a_request_the_filter_adds_nothing() -> None:
    record = _record()

    RequestIdFilter().filter(record)

    assert not hasattr(record, "request_id")  # startup logs get no "request_id": null


def test_an_explicit_request_id_extra_is_kept() -> None:
    record = _record(request_id="from-extra")
    token = request_id_var.set("from-context")
    try:
        RequestIdFilter().filter(record)
    finally:
        request_id_var.reset(token)

    assert getattr(record, "request_id", None) == "from-extra"


@pytest.mark.usefixtures("restore_root_logger")
def test_configured_logging_puts_the_request_id_in_json_lines() -> None:
    configure_logging(Settings(app_env="ci", log_level="INFO"))
    [handler] = logging.getLogger().handlers
    record = _record()
    token = request_id_var.set("req-json")
    try:
        assert handler.filter(record)
    finally:
        request_id_var.reset(token)

    assert json.loads(handler.format(record))["request_id"] == "req-json"


@pytest.mark.usefixtures("restore_root_logger")
def test_uvicorns_access_log_is_replaced_by_ours() -> None:
    # review_insight.access already logs each request (with request id and latency, and
    # without the query string, which may hold user input). Uvicorn's own line would
    # duplicate it and include the query string.
    configure_logging(Settings(app_env="ci", log_level="INFO"))

    assert not logging.getLogger("uvicorn.access").isEnabledFor(logging.INFO)
    assert logging.getLogger("uvicorn.error").isEnabledFor(logging.INFO)  # startup lines

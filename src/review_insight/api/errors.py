"""Error envelope and exception handlers (SPEC §5).

Every error response, whether raised by our code, by FastAPI validation or by Starlette
routing, has one shape:

    {"error": {"code": "...", "message": "...", "request_id": "..."}}

Messages are written for API clients and never contain what the client sent (it may be
review text or a secret), model output, or exception details. Those go to the logs, which
carry the same request_id.
"""

import logging
from typing import Literal

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from starlette.exceptions import HTTPException as StarletteHTTPException

from review_insight.llm.errors import InvalidLLMOutput, LLMUnavailable

logger = logging.getLogger(__name__)

ErrorCode = Literal[
    # SPEC §5
    "unauthorized",
    "invalid_input",
    "rate_limited",
    "llm_invalid_output",
    "llm_unavailable",
    # added in T12
    "not_found",
    "method_not_allowed",
    "internal_error",
    "not_ready",
]

REQUEST_ID_HEADER = "X-Request-ID"
# How long a client should wait before retrying a 503. Gemini overloads and rate-limit
# windows are minute-scale.
LLM_RETRY_AFTER_S = 30
_MAX_LISTED_FIELDS = 5

_CODE_BY_STATUS: dict[int, ErrorCode] = {
    401: "unauthorized",
    404: "not_found",
    405: "method_not_allowed",
    422: "invalid_input",
    429: "rate_limited",
}


class ErrorDetail(BaseModel):
    code: ErrorCode
    message: str
    request_id: str | None  # None only if the request-id middleware did not run


class ErrorEnvelope(BaseModel):
    error: ErrorDetail


class ApiError(Exception):
    """Raise from routes and dependencies to answer with an error envelope."""

    def __init__(
        self,
        status_code: int,
        code: ErrorCode,
        message: str,
        *,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message
        self.headers = headers or {}


def request_id_of(request: Request) -> str | None:
    """The id set by the request-id middleware, if it ran."""
    value = getattr(request.state, "request_id", None)
    return value if isinstance(value, str) else None


def error_response(
    request: Request,
    status_code: int,
    code: ErrorCode,
    message: str,
    *,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    request_id = request_id_of(request)
    envelope = ErrorEnvelope(error=ErrorDetail(code=code, message=message, request_id=request_id))
    all_headers = dict(headers or {})
    if request_id is not None:
        # Also set here: a 500 is answered outside the request-id middleware.
        all_headers[REQUEST_ID_HEADER] = request_id
    return JSONResponse(envelope.model_dump(), status_code=status_code, headers=all_headers)


def _field_errors(exc: RequestValidationError) -> str:
    """'body.text: String should have at most 20 characters; ...' without the inputs."""
    parts = []
    for error in exc.errors()[:_MAX_LISTED_FIELDS]:
        location = ".".join(str(part) for part in error.get("loc", ()))
        parts.append(f"{location}: {error.get('msg', 'invalid value')}")
    hidden = len(exc.errors()) - _MAX_LISTED_FIELDS
    if hidden > 0:
        parts.append(f"and {hidden} more")
    return "; ".join(parts)


async def _api_error(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, ApiError)  # noqa: S101 - registered for ApiError only
    return error_response(request, exc.status_code, exc.code, exc.message, headers=exc.headers)


async def _validation_error(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, RequestValidationError)  # noqa: S101
    # exc.errors() also holds each rejected "input": deliberately not returned.
    return error_response(request, 422, "invalid_input", f"Invalid request: {_field_errors(exc)}")


async def _http_error(request: Request, exc: Exception) -> JSONResponse:
    """Errors raised by Starlette itself: unknown route (404), wrong method (405), ..."""
    assert isinstance(exc, StarletteHTTPException)  # noqa: S101
    code = _CODE_BY_STATUS.get(
        exc.status_code, "internal_error" if exc.status_code >= 500 else "invalid_input"
    )
    return error_response(
        request, exc.status_code, code, str(exc.detail), headers=dict(exc.headers or {})
    )


async def _llm_unavailable(request: Request, exc: Exception) -> JSONResponse:
    logger.warning("no model answered: %s", exc, extra={"request_id": request_id_of(request)})
    return error_response(
        request,
        503,
        "llm_unavailable",
        "The language model is unavailable. Try again later.",
        headers={"Retry-After": str(LLM_RETRY_AFTER_S)},
    )


async def _llm_invalid_output(request: Request, exc: Exception) -> JSONResponse:
    assert isinstance(exc, InvalidLLMOutput)  # noqa: S101
    # The failure kind only: the detail quotes model output, which may quote the review.
    logger.warning(
        "model answer rejected after repair (%s)",
        exc.failure,
        extra={"request_id": request_id_of(request)},
    )
    return error_response(
        request,
        502,
        "llm_invalid_output",
        "The language model returned an invalid answer, even after a repair attempt.",
    )


async def _unhandled(request: Request, exc: Exception) -> JSONResponse:
    # Full traceback in the logs, a generic message to the client.
    logger.error(
        "unhandled error on %s %s",
        request.method,
        request.url.path,
        exc_info=exc,
        extra={"request_id": request_id_of(request)},
    )
    return error_response(
        request,
        500,
        "internal_error",
        "Internal server error. Quote the request_id when reporting it.",
    )


def install_error_handlers(app: FastAPI) -> None:
    app.add_exception_handler(ApiError, _api_error)
    app.add_exception_handler(RequestValidationError, _validation_error)
    app.add_exception_handler(StarletteHTTPException, _http_error)
    app.add_exception_handler(LLMUnavailable, _llm_unavailable)
    app.add_exception_handler(InvalidLLMOutput, _llm_invalid_output)
    app.add_exception_handler(Exception, _unhandled)

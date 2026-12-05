"""Request-id middleware (SPEC §5): X-Request-ID on every response, in every log line.

Pure ASGI rather than `BaseHTTPMiddleware`: that one runs the app in a separate task, so a
ContextVar set there may not reach the route, and it has known issues with streaming.

For each HTTP request:
1. keep the caller's X-Request-ID if it is short and safe, else generate one;
2. expose it as `request.state.request_id` and in the logging context (`request_id_var`);
3. add it to the response headers;
4. log one access line: method, path (no query string: it may hold user input), status,
   latency.
"""

import logging
import re
import time
import uuid

from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from review_insight.api.errors import REQUEST_ID_HEADER
from review_insight.observability.logging_config import request_id_var

access_logger = logging.getLogger("review_insight.access")

# The id goes into headers and log lines: anything else (CR/LF, quotes, non-ASCII) could
# inject a header or forge a JSON log field, so it is replaced, not trusted.
_SAFE_REQUEST_ID = re.compile(r"[A-Za-z0-9._-]{1,128}")
_HEADER_KEY = REQUEST_ID_HEADER.lower().encode("latin-1")


def _incoming_request_id(scope: Scope) -> str | None:
    for key, value in scope["headers"]:
        if key == _HEADER_KEY:
            candidate = value.decode("latin-1")
            return candidate if _SAFE_REQUEST_ID.fullmatch(candidate) else None
    return None


class RequestIdMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":  # lifespan, websockets: nothing to tag
            await self.app(scope, receive, send)
            return

        request_id = _incoming_request_id(scope) or uuid.uuid4().hex
        scope.setdefault("state", {})["request_id"] = request_id  # -> request.state
        token = request_id_var.set(request_id)
        started = time.perf_counter()
        # 500 unless a response starts: an exception escaping the app becomes a 500.
        status_code = 500

        async def send_with_request_id(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
                MutableHeaders(scope=message)[REQUEST_ID_HEADER] = request_id
            await send(message)

        try:
            await self.app(scope, receive, send_with_request_id)
        finally:
            access_logger.info(
                "%s %s %d",
                scope["method"],
                scope["path"],
                status_code,
                extra={
                    "request_id": request_id,
                    "method": scope["method"],
                    "path": scope["path"],
                    "status_code": status_code,
                    "latency_ms": round((time.perf_counter() - started) * 1000, 1),
                },
            )
            request_id_var.reset(token)  # nothing leaks into the next request

"""Security middlewares for the NETRA-IDS REST API.

Enforces:
- SECURITY.md §3: Rate limiting per client with route-specific strictness and Retry-After header.
- SECURITY.md §3: Request body size limit (64 KB ceiling enforced during streaming).
- SECURITY.md §3: HTTP security headers (nosniff, DENY, CSP, Referrer-Policy).
"""

from __future__ import annotations

import collections
import logging
import threading
import time
from typing import TYPE_CHECKING

from fastapi import Request, status
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.responses import Response

if TYPE_CHECKING:
    from starlette.types import ASGIApp, Message

logger = logging.getLogger("ids.api.middleware")

DEFAULT_MAX_BODY_BYTES: int = 65_536  # 64 KB ceiling per Part B requirement


class PayloadTooLargeError(Exception):
    """Raised when streaming request body exceeds configured byte limit."""


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Enforces mandatory HTTP security headers (SECURITY.md §3)."""

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; "
            "style-src 'self' 'unsafe-inline'; img-src 'self' data:;"
        )
        response.headers["X-XSS-Protection"] = "1; mode=block"
        return response


class MaxBodySizeMiddleware(BaseHTTPMiddleware):
    """Rejects request payloads exceeding 64 KB, enforced during streaming (SECURITY.md §3)."""

    def __init__(self, app: ASGIApp, max_bytes: int = DEFAULT_MAX_BODY_BYTES) -> None:
        super().__init__(app)
        self.max_bytes = max_bytes

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        # 1. Immediate Content-Length header check
        content_length = request.headers.get("content-length")
        if content_length is not None:
            try:
                if int(content_length) > self.max_bytes:
                    return JSONResponse(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        content={
                            "detail": (
                                f"Request payload exceeds maximum allowed size "
                                f"({self.max_bytes} bytes)."
                            )
                        },
                    )
            except ValueError:
                pass

        # 2. Intercept streaming receive to enforce ceiling on chunked bodies without Content-Length
        original_receive = request._receive
        received_bytes = 0

        async def bounded_receive() -> Message:
            nonlocal received_bytes
            message = await original_receive()
            if message["type"] == "http.request":
                chunk = message.get("body", b"")
                received_bytes += len(chunk)
                if received_bytes > self.max_bytes:
                    raise PayloadTooLargeError(
                        f"Streamed request payload exceeded {self.max_bytes} bytes ceiling."
                    )
            return message

        request._receive = bounded_receive

        try:
            return await call_next(request)
        except PayloadTooLargeError:
            return JSONResponse(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                content={
                    "detail": (
                        f"Request payload exceeds maximum allowed size "
                        f"({self.max_bytes} bytes)."
                    )
                },
            )


class RateLimiter:
    """Thread-safe sliding-window rate limiter per client identifier and route category."""

    def __init__(
        self,
        default_requests_per_minute: int = 120,
        explain_requests_per_minute: int = 30,
        report_requests_per_minute: int = 15,
        requests_per_minute: int | None = None,
    ) -> None:
        if requests_per_minute is not None:
            default_requests_per_minute = requests_per_minute
        self.default_limit = default_requests_per_minute
        self.route_limits: dict[str, int] = {
            "/explain": explain_requests_per_minute,
            "/report": report_requests_per_minute,
        }
        self._history: dict[str, collections.deque[float]] = {}
        self._lock = threading.Lock()

    def get_limit_for_path(self, path: str) -> int:
        """Resolve route-specific rate limit."""
        for route_prefix, limit in self.route_limits.items():
            if path.startswith(route_prefix):
                return limit
        return self.default_limit

    def is_allowed(self, client_id: str, limit: int | None = None) -> tuple[bool, int]:
        """Check if request is permitted under sliding 60-second window.

        Returns (allowed, retry_after_seconds).
        """
        max_reqs = limit if limit is not None else self.default_limit
        now = time.time()
        window_start = now - 60.0
        with self._lock:
            if client_id not in self._history:
                self._history[client_id] = collections.deque()
            history = self._history[client_id]
            while history and history[0] < window_start:
                history.popleft()

            if len(history) >= max_reqs:
                oldest = history[0]
                retry_after = max(1, int(oldest + 60.0 - now + 1))
                return False, retry_after

            history.append(now)
            return True, 0

    def reset(self) -> None:
        """Clear rate limit history."""
        with self._lock:
            self._history.clear()


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Enforces client rate limits on API endpoints with route-specific strictness."""

    def __init__(self, app: ASGIApp, limiter: RateLimiter | None = None) -> None:
        super().__init__(app)
        self.limiter = limiter or RateLimiter()

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        # Exclude public health checks and OpenAPI docs from rate limiting
        if request.url.path in ("/health", "/docs", "/redoc", "/openapi.json"):
            return await call_next(request)

        client_host = request.client.host if request.client else "127.0.0.1"
        client_key = request.headers.get("X-API-Key")
        key_id = f"key:{client_key}" if client_key else f"ip:{client_host}"

        # Category bucket
        path = request.url.path
        route_limit = self.limiter.get_limit_for_path(path)
        scoped_client_id = f"{key_id}:{path}"

        allowed, retry_after = self.limiter.is_allowed(scoped_client_id, limit=route_limit)
        if not allowed:
            return JSONResponse(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                content={
                    "detail": (
                        f"Rate limit exceeded for endpoint '{path}'. "
                        f"Maximum {route_limit} requests per minute."
                    )
                },
                headers={"Retry-After": str(retry_after)},
            )

        return await call_next(request)

"""HTTP middleware: request ids, access logs, basic security headers, per-IP rate limiting."""

from __future__ import annotations

import logging
import time
import uuid
from collections import deque

from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.types import ASGIApp

from app.core.logging import request_id_var

logger = logging.getLogger("app.http")


def resolve_client_ip(request: Request, *, header: str | None, proxy_hops: int) -> str:
    """The caller's IP, using only information a caller cannot forge.

    * `header`: a single-value header the edge proxy *overwrites* (e.g. Cloudflare's
      `CF-Connecting-IP`), so whatever the caller sent is replaced.
    * `proxy_hops`: number of trusted proxies that each *append* to `X-Forwarded-For`; the
      client is the entry that many positions from the right. Entries further left were
      supplied by the caller and are ignored.
    * otherwise the TCP peer.
    """
    if header and (value := request.headers.get(header, "").strip()):
        return value[:64]
    if proxy_hops > 0:
        hops = [h.strip() for h in request.headers.get("X-Forwarded-For", "").split(",")]
        hops = [h for h in hops if h]
        if len(hops) >= proxy_hops:
            return hops[-proxy_hops][:64]
    return request.client.host if request.client else "unknown"


class RequestContextMiddleware(BaseHTTPMiddleware):
    """Assigns/propagates `X-Request-ID`, resolves the client IP, logs one access line per
    request, adds security headers."""

    def __init__(
        self, app: ASGIApp, *, client_ip_header: str | None = None, trusted_proxy_hops: int = 0
    ) -> None:
        super().__init__(app)
        self.client_ip_header = client_ip_header
        self.trusted_proxy_hops = trusted_proxy_hops

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        incoming = request.headers.get("X-Request-ID", "")
        request_id = (
            incoming
            if 0 < len(incoming) <= 64 and incoming.isprintable()
            else uuid.uuid4().hex[:16]
        )
        token = request_id_var.set(request_id)
        request.state.client_ip = resolve_client_ip(
            request, header=self.client_ip_header, proxy_hops=self.trusted_proxy_hops
        )
        started = time.perf_counter()
        status = 500
        try:
            try:
                response = await call_next(request)
            except Exception:
                # Handled here (not by an app exception handler) so the error response and its
                # log line still carry the request id; the outer server-error layer has lost it.
                logger.exception("unhandled error")
                response = JSONResponse(
                    status_code=500,
                    content={
                        "request_id": request_id,
                        "error": "internal_error",
                        "message": "Something went wrong. Please try again.",
                    },
                )
            status = response.status_code
            response.headers["X-Request-ID"] = request_id
            response.headers["X-Content-Type-Options"] = "nosniff"
            response.headers["Referrer-Policy"] = "no-referrer"
            response.headers["X-Frame-Options"] = "DENY"
            return response
        finally:
            if request.url.path not in ("/health", "/metrics"):
                logger.info(
                    "request",
                    extra={
                        "method": request.method,
                        "path": request.url.path,
                        "status": status,
                        "ms": round((time.perf_counter() - started) * 1000, 1),
                        "client": request.state.client_ip,
                    },
                )
            request_id_var.reset(token)


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Sliding-window limits on the costly endpoints: per client IP, plus a global backstop.

    The per-IP window stops one caller monopolising the service; the global window caps total
    LLM spend even if per-IP limiting is evaded (botnets, misconfigured proxy trust).

    In-process by design (no database / Redis allowed by the brief). With N replicas the
    effective limit is N x the configured value; a shared store would fix that in production.
    """

    _MAX_TRACKED_CLIENTS = 10_000

    def __init__(
        self,
        app: ASGIApp,
        *,
        per_minute: int,
        global_per_minute: int = 0,
        paths: tuple[str, ...] = ("/api/ask",),
    ) -> None:
        super().__init__(app)
        self.per_minute = per_minute
        self.global_per_minute = global_per_minute
        self.paths = paths
        self._hits: dict[str, deque[float]] = {}
        self._global: deque[float] = deque()

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        if request.url.path not in self.paths:
            return await call_next(request)

        now = time.monotonic()
        client = getattr(request.state, "client_ip", None) or (
            request.client.host if request.client else "unknown"
        )
        window = self._hits.setdefault(client, deque())
        _expire(window, now)
        _expire(self._global, now)

        if 0 < self.per_minute <= len(window):
            return _limited(429, "rate_limited", "Too many requests", _retry_after(window, now))
        if 0 < self.global_per_minute <= len(self._global):
            logger.warning("global rate limit reached", extra={"limit": self.global_per_minute})
            return _limited(
                503, "overloaded", "The service is busy", _retry_after(self._global, now)
            )

        window.append(now)
        self._global.append(now)
        if len(self._hits) > self._MAX_TRACKED_CLIENTS:  # bound memory under IP churn
            for ip in [ip for ip, q in self._hits.items() if not q or now - q[-1] > 60]:
                del self._hits[ip]
        return await call_next(request)


def _expire(window: deque[float], now: float) -> None:
    while window and now - window[0] > 60:
        window.popleft()


def _retry_after(window: deque[float], now: float) -> int:
    return int(60 - (now - window[0])) + 1


def _limited(status: int, error: str, message: str, retry_after: int) -> JSONResponse:
    return JSONResponse(
        status_code=status,
        headers={"Retry-After": str(retry_after)},
        content={
            "request_id": request_id_var.get(),
            "error": error,
            "message": f"{message}. Try again in {retry_after}s.",
        },
    )

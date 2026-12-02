"""HTTP endpoints."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from app.agent.prompts import PROMPT_VERSION
from app.api.schemas import AskRequest, AskResponse, CountryView, ErrorResponse, TraceView
from app.core.logging import request_id_var
from app.core.metrics import REQUEST_LATENCY, REQUESTS

logger = logging.getLogger(__name__)
router = APIRouter()

_HTTP_STATUS = {"invalid_input": 422, "error": 503}


@router.post(
    "/api/ask",
    response_model=AskResponse,
    responses={
        422: {"model": AskResponse},
        429: {"model": ErrorResponse},
        503: {"model": AskResponse},
        504: {"model": ErrorResponse},
    },
    summary="Ask a question about one or more countries",
)
async def ask(body: AskRequest, request: Request) -> Response:
    settings = request.app.state.settings
    graph = request.app.state.graph
    started = time.perf_counter()

    try:
        async with asyncio.timeout(settings.request_timeout_s):
            state: dict[str, Any] = await graph.ainvoke({"question": body.question})
    except TimeoutError:
        REQUESTS.labels(status="timeout").inc()
        logger.error("request timed out", extra={"timeout_s": settings.request_timeout_s})
        return JSONResponse(
            status_code=504,
            content=ErrorResponse(
                request_id=request_id_var.get(),
                error="timeout",
                message="The request took too long. Please try again.",
            ).model_dump(),
        )

    elapsed = time.perf_counter() - started
    status = state.get("status", "answered")
    REQUESTS.labels(status=status).inc()
    REQUEST_LATENCY.observe(elapsed)

    intent = state.get("intent")
    payload = AskResponse(
        request_id=request_id_var.get(),
        status=status,
        answer=state.get("answer", ""),
        answer_source=state.get("answer_source", "system"),
        countries=[CountryView.model_validate(r.model_dump()) for r in state.get("results", [])],
        requested_fields=state.get("fields", []),
        unsupported_requests=intent.unsupported_requests if intent else [],
        warnings=state.get("warnings", []),
        trace=[TraceView(**t) for t in state.get("trace", [])],
        latency_ms=round(elapsed * 1000, 1),
    )
    logger.info(
        "question answered",
        extra={"status": status, "answer_source": payload.answer_source, "ms": payload.latency_ms},
    )
    return JSONResponse(
        status_code=_HTTP_STATUS.get(status, 200), content=payload.model_dump(mode="json")
    )


@router.get("/health", summary="Liveness probe")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/ready", summary="Readiness probe (checks REST Countries reachability)")
async def ready(request: Request) -> JSONResponse:
    upstream_ok = await request.app.state.client.ping(
        max_age_s=request.app.state.settings.ready_cache_ttl_s
    )
    return JSONResponse(
        status_code=200 if upstream_ok else 503,
        content={"status": "ready" if upstream_ok else "degraded", "restcountries": upstream_ok},
    )


@router.get("/api/info", summary="Service metadata")
async def info(request: Request) -> dict[str, Any]:
    from app.tools.field_map import SUPPORTED_FIELDS

    settings = request.app.state.settings
    return {
        "service": settings.app_name,
        "version": request.app.version,
        "model": settings.openai_model,
        "prompt_version": PROMPT_VERSION,
        "supported_fields": list(SUPPORTED_FIELDS),
    }


@router.get("/metrics", include_in_schema=False)
async def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

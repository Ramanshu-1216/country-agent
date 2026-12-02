"""Application factory and process entrypoint."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.agent.graph import build_graph
from app.agent.llm import LLMService, build_openai_service
from app.api.middleware import RateLimitMiddleware, RequestContextMiddleware
from app.api.routes import router
from app.core.config import Settings, get_settings
from app.core.logging import configure_logging, request_id_var
from app.tools.rest_countries import RestCountriesClient

logger = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).parent / "static"


def create_app(
    settings: Settings | None = None,
    *,
    llm: LLMService | None = None,
    client: RestCountriesClient | None = None,
) -> FastAPI:
    """Build the app. `llm` / `client` can be injected (tests); otherwise real ones are created."""
    settings = settings or get_settings()
    configure_logging(settings.log_level, settings.log_format)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        rc = client or RestCountriesClient.create(
            base_url=settings.restcountries_base_url,
            api_key=settings.restcountries_api_key.get_secret_value(),
            timeout_s=settings.restcountries_timeout_s,
            max_attempts=settings.restcountries_max_attempts,
            max_concurrency=settings.restcountries_max_concurrency,
            cache_ttl_s=settings.country_cache_ttl_s,
            cache_size=settings.country_cache_size,
            directory_ttl_s=settings.directory_ttl_s,
        )
        app.state.settings = settings
        app.state.client = rc
        app.state.graph = build_graph(
            llm or build_openai_service(settings),
            rc,
            max_question_chars=settings.max_question_chars,
            max_countries=settings.max_countries_per_question,
        )
        logger.info(
            "service started",
            extra={"environment": settings.environment, "model": settings.openai_model},
        )
        try:
            yield
        finally:
            await rc.aclose()
            logger.info("service stopped")

    app = FastAPI(
        title="Country Information Agent",
        version="1.0.0",
        description="LangGraph agent answering questions about countries, grounded in the REST Countries API.",
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url=None,
    )

    # Middleware runs bottom-up: request context must wrap everything, so it is added last.
    app.add_middleware(
        RateLimitMiddleware,
        per_minute=settings.rate_limit_per_minute,
        global_per_minute=settings.global_rate_limit_per_minute,
    )
    if settings.cors_allow_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_allow_origins,
            allow_methods=["GET", "POST"],
            allow_headers=["Content-Type", "X-Request-ID"],
        )
    app.add_middleware(
        RequestContextMiddleware,
        client_ip_header=settings.client_ip_header,
        trusted_proxy_hops=settings.trusted_proxy_hops,
    )

    @app.exception_handler(RequestValidationError)
    async def validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={
                "request_id": request_id_var.get(),
                "error": "invalid_request",
                "message": "; ".join(e.get("msg", "") for e in exc.errors()),
            },
        )

    app.include_router(router)
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    return app


def run() -> None:  # pragma: no cover - console entrypoint
    import uvicorn

    settings = get_settings()
    uvicorn.run(create_app(settings), host="0.0.0.0", port=8000, proxy_headers=False)

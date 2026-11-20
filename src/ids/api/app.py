"""FastAPI application factory for NETRA-IDS.

Adheres strictly to:
- SECURITY.md §3: API security (Auth, RBAC viewer/admin, rate limiting, body size limit,
  CORS explicit allowlist, security headers, generic error messages without stack traces).
- SECURITY.md §4: Model integrity verification at startup against artifacts/manifest.json.
- PROJECT_SPEC §10: predict, explain, report, alerts endpoints.
"""

from __future__ import annotations

import logging
import math
import os
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, Request, status
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from ids.api.auth import is_test_mode, validate_auth_config

# Load environment configuration outside automated test runs
if not is_test_mode():
    load_dotenv()
from ids.api.dependencies import ModelRegistry, get_model_registry, get_replay_worker
from ids.api.middleware import (
    DEFAULT_MAX_BODY_BYTES,
    MaxBodySizeMiddleware,
    RateLimiter,
    RateLimitMiddleware,
    SecurityHeadersMiddleware,
)
from ids.api.routes import alerts, explain, health, predict, replay, report

logger = logging.getLogger("ids.api")


def create_app(
    limiter: RateLimiter | None = None,
    max_body_bytes: int = DEFAULT_MAX_BODY_BYTES,
    model_registry: ModelRegistry | None = None,
    verify_on_startup: bool = True,
    validate_auth_on_startup: bool = True,
) -> FastAPI:
    """Create and configure the NETRA-IDS FastAPI application."""
    if validate_auth_on_startup:
        validate_auth_config()

    active_registry = model_registry or get_model_registry()

    # 1. Immediate model integrity verification (SECURITY.md §4)
    if verify_on_startup:
        logger.info("Executing startup model integrity check against manifest.json...")
        verified_count = len(active_registry.verify_all_models_integrity())
        logger.info(
            "Model integrity check PASSED: %d files verified against manifest.",
            verified_count,
        )

    @asynccontextmanager
    async def app_lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
        # Lifespan verification for ASGI servers (uvicorn)
        if validate_auth_on_startup:
            validate_auth_config()
        active_registry.verify_all_models_integrity()
        yield
        # Graceful shutdown of active traffic replay worker
        try:
            worker = get_replay_worker()
            if worker.is_running:
                worker.stop()
        except Exception as err:
            logger.warning("Error stopping replay worker during shutdown: %s", err)

    enable_docs = os.getenv("NETRA_ENABLE_DOCS", "0") == "1"

    app = FastAPI(
        title="NETRA-IDS API",
        description="Explainable, LLM-Assisted Intrusion Detection System API",
        version="0.1.0",
        docs_url="/docs" if enable_docs else None,
        redoc_url="/redoc" if enable_docs else None,
        openapi_url="/openapi.json" if enable_docs else None,
        lifespan=app_lifespan,
    )

    # 2. Store shared state for testing and administrative introspection
    active_limiter = limiter or RateLimiter(
        requests_per_minute=int(os.getenv("RATE_LIMIT_PER_MINUTE", "120"))
    )
    app.state.limiter = active_limiter
    app.state.model_registry = active_registry

    # 3. Middlewares (execution order is reverse of addition in Starlette)
    # Outer to inner: SecurityHeaders -> MaxBodySize -> RateLimit -> CORS -> Routing
    app.add_middleware(SecurityHeadersMiddleware)
    app.add_middleware(MaxBodySizeMiddleware, max_bytes=max_body_bytes)
    app.add_middleware(RateLimitMiddleware, limiter=active_limiter)

    # 4. CORS Middleware with explicit allowlist (never '*' with credentials)
    allowed_origins_raw = os.getenv(
        "NETRA_CORS_ORIGINS",
        "http://localhost:3000,http://127.0.0.1:3000,http://localhost:5173,http://127.0.0.1:5173",
    )
    allowed_origins = [o.strip() for o in allowed_origins_raw.split(",") if o.strip()]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "X-API-Key", "Authorization", "Accept"],
    )

    # 5. Exception Handlers (SECURITY §3)
    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        def sanitize_val(obj: Any) -> Any:
            if isinstance(obj, float):
                if not math.isfinite(obj):
                    return str(obj)
                return obj
            if isinstance(obj, dict):
                return {str(k): sanitize_val(v) for k, v in obj.items()}
            if isinstance(obj, list | tuple | set):
                return [sanitize_val(v) for v in obj]
            return obj

        raw_errors = jsonable_encoder(exc.errors(), custom_encoder={Exception: str})
        sanitized_errors = sanitize_val(raw_errors)
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={"detail": sanitized_errors},
        )

    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.error(
            f"Unhandled exception on {request.method} {request.url.path}: {exc}",
            exc_info=True,
        )
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={
                "detail": ("An internal server error occurred. Please contact the administrator.")
            },
        )

    # 6. Include Routers
    app.include_router(health.router)
    app.include_router(predict.router)
    app.include_router(explain.router)
    app.include_router(report.router)
    app.include_router(alerts.router)
    app.include_router(replay.router)

    return app


# Application entrypoint for ASGI servers (uvicorn ids.api.app:app)
app = create_app()

"""
FastAPI entrypoint for the eArchitect Geometry Engine v2.

Runs on: http://localhost:8000

API endpoints:
    POST /api/v1/layouts/generate   — generate floor plan layout(s)
    GET  /api/v1/health             — health check
    GET  /api/v1/version            — engine version
    POST /generate-layout           — backward-compatible alias
"""
from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .config import ENGINE_NAME, ENGINE_VERSION, LOG_LEVEL, get_allowed_origins
from .api.routes import v1_router, compat_router
from fastapi.exceptions import RequestValidationError

from .api.errors import EngineError, engine_error_handler, validation_error_handler
from .layout.strategies import concept_pool

# ─────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────

logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# APPLICATION FACTORY
# ─────────────────────────────────────────────

@asynccontextmanager
async def _lifespan(_: FastAPI):
    concept_pool.warm_up()
    yield
    concept_pool.shutdown()


app = FastAPI(
    title=ENGINE_NAME,
    description=(
        "Computational geometry backend for AI-Based Automated Floor Plan Generation. "
        "Plans street-aligned, orthogonal houses (footprint-first) on irregular "
        "plot polygons and audits every layout against architectural rules. "
        "Returns validated geometry, measurements, and quality scores. "
        "NO frontend UI, NO material pricing, NO estimator logic."
    ),
    version=ENGINE_VERSION,
    lifespan=_lifespan,
)

# ─────────────────────────────────────────────
# CORS
# ─────────────────────────────────────────────

# The engine is stateless and uses no cookies, so credentials are never allowed:
# that keeps a wildcard origin (if an operator opts into one) harmless.
origins = get_allowed_origins()
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)

# ─────────────────────────────────────────────
# ERROR HANDLER
# ─────────────────────────────────────────────

app.add_exception_handler(EngineError, engine_error_handler)
app.add_exception_handler(RequestValidationError, validation_error_handler)

# ─────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────

# Root health check (Docker compatibility)
@app.get("/", tags=["health"])
def root():
    return {"status": "ok", "service": ENGINE_NAME, "version": ENGINE_VERSION}


@app.get("/health", tags=["health"])
def health():
    return {"status": "healthy"}


# Register versioned and backward-compatible routers
app.include_router(v1_router)
app.include_router(compat_router)

logger.info("%s v%s started", ENGINE_NAME, ENGINE_VERSION)

# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    # Local development entry point.  Binds to loopback and auto-reloads only when
    # asked to (ENGINE_RELOAD=1); containers run uvicorn directly (see Dockerfile).
    uvicorn.run(
        "app.main:app",
        host=os.getenv("ENGINE_HOST", "127.0.0.1"),
        port=int(os.getenv("ENGINE_PORT", "8000")),
        reload=os.getenv("ENGINE_RELOAD") == "1",
        log_level="info",
    )

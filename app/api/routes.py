"""
API v1 routes for the eArchitect Geometry Engine.

Endpoints:
    POST /api/v1/layouts/generate  — generate floor plan layout(s)
    POST /api/v1/layouts/edit      — change a plan (move a wall, swap rooms, replan the rest)
    GET  /api/v1/health            — health check
    GET  /api/v1/version           — engine version info

Backward compatibility:
    POST /generate-layout          — alias for v1 generate
"""
from __future__ import annotations

import asyncio
import functools
import logging
import uuid
from typing import Callable, Literal, Optional

import anyio
from fastapi import APIRouter, Query
from fastapi.responses import JSONResponse

from ..config import (
    ENGINE_VERSION, ENGINE_BUILD, RULES_VERSION, ENGINE_NAME,
    MAX_CONCURRENT_LAYOUTS, REQUEST_TIMEOUT_S,
)
from ..models.edit_models import EditLayoutRequest
from ..models.input_models import GenerateLayoutRequest
from ..services.edit_service import edit_layout_response
from ..services.layout_service import generate_layout_response
from .errors import EngineError, RequestTimeoutError

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# V1 ROUTER
# ─────────────────────────────────────────────

v1_router = APIRouter(prefix="/api/v1", tags=["v1"])


@v1_router.get("/health", tags=["health"])
def health_v1():
    """Health check endpoint."""
    return {"status": "healthy", "service": ENGINE_NAME}


@v1_router.get("/version", tags=["health"])
def version_v1():
    """Engine version information."""
    return {
        "service": ENGINE_NAME,
        "version": ENGINE_VERSION,
        "engine_build": ENGINE_BUILD,
        "rules_version": RULES_VERSION,
        "api_version": "v1",
    }


_generation_limiter: Optional[anyio.CapacityLimiter] = None


def _get_limiter() -> anyio.CapacityLimiter:
    """Created lazily: a CapacityLimiter needs a running event loop."""
    global _generation_limiter
    if _generation_limiter is None:
        _generation_limiter = anyio.CapacityLimiter(MAX_CONCURRENT_LAYOUTS)
    return _generation_limiter


async def _run_limited(work: Callable[[], dict]):
    """Run CPU-bound planning off the event loop with a wall-clock limit.

    * a capacity limiter bounds how many layouts are computed at once;
    * the request fails with 504 after ``REQUEST_TIMEOUT_S`` instead of hanging;
    * unexpected errors are logged with an id and reported without internals.
    """
    try:
        return await asyncio.wait_for(
            anyio.to_thread.run_sync(work, limiter=_get_limiter()),
            timeout=REQUEST_TIMEOUT_S,
        )
    except asyncio.TimeoutError:
        logger.error("Layout generation exceeded %.0fs", REQUEST_TIMEOUT_S)
        return JSONResponse(
            status_code=504,
            content=RequestTimeoutError(
                f"Layout generation exceeded the {REQUEST_TIMEOUT_S:.0f}s limit; "
                "try a simpler plot or fewer rooms."
            ).to_response(),
        )
    except EngineError as exc:
        return JSONResponse(status_code=exc.status_code, content=exc.to_response())
    except Exception:
        error_id = uuid.uuid4().hex[:12]
        logger.exception("Unhandled error in layout generation (error_id=%s)", error_id)
        return JSONResponse(
            status_code=500,
            content={
                "error_code": "INTERNAL_ERROR",
                "message": "The geometry engine could not process this request.",
                "details": {"error_id": error_id},
            },
        )


@v1_router.post(
    "/layouts/generate",
    tags=["layout"],
    summary="Generate floor plan layouts for an irregular plot",
    description=(
        "Accepts a plot polygon, room requirements, entrance config, "
        "and user preferences.  Returns validated architectural floor-plan geometry "
        "with measurements, quality scores, and candidate ranking.  "
        "Responds 422 LAYOUT_INFEASIBLE when no layout passes the architectural audit."
    ),
)
async def generate_layout_v1(
    request: GenerateLayoutRequest,
    debug: Optional[Literal["full"]] = Query(default=None),
):
    """Generate one or more layout candidates."""
    return await _run_limited(functools.partial(generate_layout_response, request, debug=debug))


@v1_router.post(
    "/layouts/edit",
    tags=["layout"],
    summary="Change a plan: move a wall, swap rooms, or plan the unlocked rooms again",
    description=(
        "Takes the original request plus the rooms of a candidate as they stand now. "
        "A moved wall or a swap is returned with its problems listed when it breaks a rule; "
        "'replan' returns up to three valid alternatives. Nothing is stored. "
        "Responds 422 EDIT_INVALID when the change is impossible and "
        "422 EDIT_NO_ALTERNATIVE when no other arrangement was found."
    ),
)
async def edit_layout_v1(request: EditLayoutRequest):
    return await _run_limited(functools.partial(edit_layout_response, request))


# Singular alias kept for clients that call /layout/generate.
v1_router.add_api_route(
    "/layout/generate", generate_layout_v1, methods=["POST"], include_in_schema=False,
)


# ─────────────────────────────────────────────
# BACKWARD-COMPATIBLE ROUTER
# ─────────────────────────────────────────────

compat_router = APIRouter(tags=["layout-compat"])


@compat_router.post(
    "/generate-layout",
    tags=["layout"],
    summary="Generate floor plan layout (backward-compatible)",
    description="Backward-compatible alias for POST /api/v1/layouts/generate",
)
async def generate_layout_compat(
    request: GenerateLayoutRequest,
    debug: Optional[Literal["full"]] = Query(default=None),
):
    """Backward-compatible endpoint — delegates to v1."""
    return await _run_limited(functools.partial(generate_layout_response, request, debug=debug))

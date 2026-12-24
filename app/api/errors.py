"""
Structured error handling for the eArchitect Geometry Engine.

Defines error codes, error response model, and exception classes.
"""
from __future__ import annotations

from typing import Optional, Dict, Any

from fastapi import Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse


# ─────────────────────────────────────────────
# ERROR CODES
# ─────────────────────────────────────────────

class EngineError(Exception):
    """Base exception for geometry engine errors."""
    def __init__(
        self,
        code: str,
        message: str,
        status_code: int = 422,
        details: Optional[Dict[str, Any]] = None,
    ):
        self.code = code
        self.message = message
        self.status_code = status_code
        self.details = details or {}
        super().__init__(message)

    def to_response(self) -> dict:
        return {
            "error_code": self.code,
            "message": self.message,
            "details": self.details,
        }


class InvalidPlotError(EngineError):
    def __init__(self, message: str, **details):
        super().__init__("INVALID_PLOT", message, 422, details)


class InvalidSetbackError(EngineError):
    def __init__(self, message: str, **details):
        super().__init__("INVALID_SETBACK", message, 422, details)


class NoBuildableAreaError(EngineError):
    def __init__(self, message: str, **details):
        super().__init__("NO_BUILDABLE_AREA", message, 422, details)


class RoomRequirementError(EngineError):
    def __init__(self, message: str, **details):
        super().__init__("ROOM_REQUIREMENT_INVALID", message, 422, details)


class LayoutInfeasibleError(EngineError):
    def __init__(self, message: str, **details):
        super().__init__("LAYOUT_INFEASIBLE", message, 422, details)


class EditInvalidError(EngineError):
    """The change cannot be made at all (the plan stays as it was)."""
    def __init__(self, message: str, **details):
        super().__init__("EDIT_INVALID", message, 422, details)


class EditNoAlternativeError(EngineError):
    def __init__(self, message: str, **details):
        super().__init__("EDIT_NO_ALTERNATIVE", message, 422, details)


class RequestTimeoutError(EngineError):
    def __init__(self, message: str, **details):
        super().__init__("REQUEST_TIMEOUT", message, 504, details)


class GeometryError(EngineError):
    def __init__(self, message: str, **details):
        super().__init__("GEOMETRY_INVALID", message, 500, details)


# ─────────────────────────────────────────────
# FASTAPI ERROR HANDLER
# ─────────────────────────────────────────────

def engine_error_handler(request: Request, exc: EngineError) -> JSONResponse:
    """Convert an EngineError to a structured JSON response.

    Signature matches ``app.add_exception_handler`` (request, exception).
    """
    return JSONResponse(
        status_code=exc.status_code,
        content=exc.to_response(),
    )


MAX_REPORTED_VALIDATION_ERRORS = 20


def validation_error_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    """422 for malformed requests, without echoing the submitted values.

    FastAPI's default body repeats every offending input, which lets a client
    bounce megabytes back and fails outright on NaN/Infinity.  Only the
    location, type and message of each problem are reported.
    """
    errors = [
        {
            "loc": [str(part) for part in err.get("loc", ())],
            "type": err.get("type", "invalid"),
            "message": str(err.get("msg", "Invalid value"))[:200],
        }
        for err in exc.errors()[:MAX_REPORTED_VALIDATION_ERRORS]
    ]
    return JSONResponse(
        status_code=422,
        content={
            "error_code": "INVALID_REQUEST",
            "message": "The request body failed validation.",
            "details": {"errors": errors, "error_count": len(exc.errors())},
        },
    )

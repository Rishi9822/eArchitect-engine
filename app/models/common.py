"""
Shared types used across input and output models.

All geometry uses (x, y) coordinates in metres internally.
"""
from __future__ import annotations

from pydantic import BaseModel, Field


class Coordinate(BaseModel):
    """A 2D point with x, y in metres."""
    x: float
    y: float


# A plot is at most a few kilometres across; anything beyond this is a typo or an attack.
MAX_COORDINATE_M: float = 10_000.0


class Point(BaseModel):
    """Input point — identical to Coordinate but semantically an input vertex."""
    x: float = Field(..., ge=-MAX_COORDINATE_M, le=MAX_COORDINATE_M, allow_inf_nan=False)
    y: float = Field(..., ge=-MAX_COORDINATE_M, le=MAX_COORDINATE_M, allow_inf_nan=False)

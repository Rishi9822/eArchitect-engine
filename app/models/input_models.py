"""
Pydantic input models for the eArchitect Geometry Engine API.

All polygon coordinates in METRES.
Room area requirements accepted in sq-ft (converted internally).
"""
from __future__ import annotations

from typing import Annotated, List, Optional, Literal
from pydantic import BaseModel, Field, StringConstraints, model_validator

from .common import Point

# ── Request size limits (protect the geometry engine from pathological input) ──
MAX_PLOT_VERTICES = 200
MAX_ROOM_ENTRIES = 30
MAX_ROOMS_TOTAL = 40            # sum of ``count`` over all entries
MAX_ROOM_COUNT = 20
MAX_SETBACK_M = 100.0
MAX_ROOM_AREA_SQFT = 100_000.0
MAX_ROOM_DIMENSION_FT = 1_000.0
MAX_ENTRANCE_WIDTH_M = 10.0
MAX_ADJACENCY_ITEMS = 20

RoomTypeName = Annotated[str, StringConstraints(
    strip_whitespace=True, min_length=1, max_length=40, pattern=r"^[A-Za-z][A-Za-z0-9_ \-]*$",
)]
ShortName = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=40)]


# ─────────────────────────────────────────────
# PLOT INPUT
# ─────────────────────────────────────────────

class PlotInput(BaseModel):
    """Plot polygon with orientation and setback."""
    points: List[Point] = Field(..., min_length=3, max_length=MAX_PLOT_VERTICES)
    facing: Literal["north", "south", "east", "west"] = "north"
    road_side: Literal["front", "back", "left", "right"] = "front"
    setback: float = Field(3.0, ge=0.0, le=MAX_SETBACK_M, allow_inf_nan=False, description="Setback distance in metres")

    @model_validator(mode="after")
    def at_least_three_distinct_points(self) -> "PlotInput":
        pts = [(p.x, p.y) for p in self.points]
        if len(set(pts)) < 3:
            raise ValueError("Plot must have at least 3 distinct points")
        return self


# ─────────────────────────────────────────────
# ROOM REQUIREMENT
# ─────────────────────────────────────────────

class RoomRequirement(BaseModel):
    """
    Specification for one room type.

    All area/dimension fields use sq-ft / feet.
    The engine converts to metric internally.
    """
    type: RoomTypeName = Field(..., description="Room type, e.g. bedroom, kitchen, living")
    count: int = Field(..., ge=1, le=MAX_ROOM_COUNT)
    min_area: float = Field(..., gt=0, le=MAX_ROOM_AREA_SQFT, allow_inf_nan=False, description="Minimum area in sq ft")
    min_width: Optional[float] = Field(None, gt=0, le=MAX_ROOM_DIMENSION_FT, allow_inf_nan=False, description="Minimum width in feet")
    min_length: Optional[float] = Field(None, gt=0, le=MAX_ROOM_DIMENSION_FT, allow_inf_nan=False, description="Minimum length in feet")
    preferred_aspect_ratio: Optional[float] = Field(
        None, gt=0, le=20.0, allow_inf_nan=False, description="Preferred max aspect ratio (e.g. 2.0)"
    )
    priority: Optional[int] = Field(
        None, ge=-1000, le=1000, description="Placement priority (lower = higher priority)"
    )
    zone: Optional[Literal["public", "private", "service", "parking"]] = Field(
        None, description="Override zone (public/private/service/parking)"
    )
    adjacency_preferred: Optional[List[ShortName]] = Field(
        None, max_length=MAX_ADJACENCY_ITEMS, description="Room types this room should be near"
    )
    adjacency_avoid: Optional[List[ShortName]] = Field(
        None, max_length=MAX_ADJACENCY_ITEMS, description="Room types this room should avoid"
    )
    exterior_wall_required: Optional[bool] = Field(
        None, description="Whether this room requires an exterior wall"
    )


# ─────────────────────────────────────────────
# ENTRANCE INPUT
# ─────────────────────────────────────────────

class EntranceInput(BaseModel):
    """Main entrance specification."""
    side: Literal["front", "back", "left", "right"] = "front"
    width: float = Field(1.2, gt=0, le=MAX_ENTRANCE_WIDTH_M, allow_inf_nan=False, description="Entrance width in metres")


# ─────────────────────────────────────────────
# PREFERENCES INPUT
# ─────────────────────────────────────────────

class PreferencesInput(BaseModel):
    """User preferences that influence layout generation and scoring."""
    parking: bool = False
    ventilation_priority: bool = False
    natural_light_priority: bool = False
    staircase: bool = Field(
        True, description="Plan a staircase to the roof (also for a ground-floor-only house)",
    )
    vastu: bool = Field(False, description="Prefer plans whose rooms stand in their Vastu directions")
    living_dining: Literal["auto", "combined", "separate"] = Field(
        "auto",
        description=(
            "'combined' plans living and dining as one room; 'auto' does that only when "
            "something asked for would not fit otherwise"
        ),
    )
    spaciousness: Literal["auto", "standard", "generous"] = Field(
        "auto",
        description=(
            "'generous' lets rooms grow so the house uses more of the plot; "
            "'auto' does that when the plot is large for the requested rooms"
        ),
    )


# ─────────────────────────────────────────────
# TOP-LEVEL REQUEST
# ─────────────────────────────────────────────

def check_programme(rooms: List[RoomRequirement], upper_rooms: List[RoomRequirement]) -> None:
    total = sum(r.count for r in (*rooms, *upper_rooms))
    if total > MAX_ROOMS_TOTAL:
        raise ValueError(f"At most {MAX_ROOMS_TOTAL} rooms in total may be requested (got {total})")
    if any(r.type.lower() in ("parking", "staircase") for r in upper_rooms):
        raise ValueError("A first floor cannot have parking, and its staircase is added by the engine")


class GenerateLayoutRequest(BaseModel):
    """
    Top-level request body for POST /api/v1/layouts/generate.
    """
    plot: PlotInput
    rooms: List[RoomRequirement] = Field(..., min_length=1, max_length=MAX_ROOM_ENTRIES)
    upper_rooms: List[RoomRequirement] = Field(
        default_factory=list, max_length=MAX_ROOM_ENTRIES,
        description="Rooms of a first floor; empty for a ground floor only house",
    )
    entrance: EntranceInput = Field(default_factory=EntranceInput)
    preferences: Optional[PreferencesInput] = Field(default_factory=PreferencesInput)
    candidate_count: int = Field(1, ge=1, le=10, description="Number of layout candidates")
    seed: Optional[int] = Field(None, ge=-(2**63), le=2**63 - 1, description="Random seed for deterministic generation")

    @model_validator(mode="after")
    def bounded_programme(self) -> "GenerateLayoutRequest":
        check_programme(self.rooms, self.upper_rooms)
        return self

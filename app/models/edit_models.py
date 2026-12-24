"""
Pydantic input models for changing a plan the engine made before.

The engine keeps nothing between requests: the client sends the original request
together with the rooms of the plan as they stand now.
"""
from __future__ import annotations

from typing import Annotated, List, Literal, Optional, Union

from pydantic import BaseModel, Field, StringConstraints, model_validator

from ..config import VARIANT_ROOM_TYPE

from .common import Point
from .input_models import EntranceInput, MAX_ROOM_ENTRIES, PlotInput, PreferencesInput, RoomRequirement, RoomTypeName

MAX_PLAN_ROOMS = 60
MAX_ROOM_VERTICES = 40
MAX_WALL_MOVE_M = 10.0
MAX_ATTEMPT = 1000

RoomId = Annotated[str, StringConstraints(min_length=1, max_length=80, pattern=r"^[A-Za-z][A-Za-z0-9_ \-]*$")]


class PlanRoom(BaseModel):
    id: RoomId
    type: RoomTypeName
    variant: Optional[Literal["two_wheeler", "living_dining"]] = None
    polygon: List[Point] = Field(..., min_length=3, max_length=MAX_ROOM_VERTICES)

    @model_validator(mode="after")
    def variant_fits_type(self) -> "PlanRoom":
        if self.variant and VARIANT_ROOM_TYPE[self.variant] != self.type.lower():
            raise ValueError("That variant belongs to another kind of room")
        return self


class PlanInput(BaseModel):
    """The rooms of a candidate as returned by the engine (corridors included)."""
    rooms: List[PlanRoom] = Field(..., min_length=2, max_length=MAX_PLAN_ROOMS)
    spaciousness: Literal["standard", "generous", "fill"] = "standard"
    added_rooms: List[RoomId] = Field(default_factory=list, max_length=MAX_PLAN_ROOMS)

    @model_validator(mode="after")
    def unique_ids(self) -> "PlanInput":
        if len({r.id for r in self.rooms}) != len(self.rooms):
            raise ValueError("Every room of the plan needs its own id")
        return self


class MoveWall(BaseModel):
    """Move the wall between two points of a candidate's ``movable_walls`` along its ``normal``."""
    kind: Literal["move_wall"]
    start: Point
    end: Point
    distance: float = Field(..., ge=-MAX_WALL_MOVE_M, le=MAX_WALL_MOVE_M, allow_inf_nan=False)


class SwapRooms(BaseModel):
    kind: Literal["swap_rooms"]
    room_a: RoomId
    room_b: RoomId


class Replan(BaseModel):
    """Arrange all rooms again except the locked ones; another ``attempt`` gives other plans."""
    kind: Literal["replan"]
    locked: List[RoomId] = Field(default_factory=list, max_length=MAX_PLAN_ROOMS)
    attempt: int = Field(0, ge=0, le=MAX_ATTEMPT)


class Check(BaseModel):
    """Change nothing: complete and audit the plan (used to reopen a saved one)."""
    kind: Literal["check"]


Operation = Annotated[Union[MoveWall, SwapRooms, Replan, Check], Field(discriminator="kind")]


class EditLayoutRequest(BaseModel):
    """Request body for POST /api/v1/layouts/edit."""
    plot: PlotInput
    rooms: List[RoomRequirement] = Field(..., min_length=1, max_length=MAX_ROOM_ENTRIES)
    entrance: EntranceInput = Field(default_factory=EntranceInput)
    preferences: Optional[PreferencesInput] = Field(default_factory=PreferencesInput)
    plan: PlanInput
    operation: Operation

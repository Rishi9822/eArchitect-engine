"""
Staircase geometry: the flight that takes you from the ground floor to the roof.

One type of stair is planned, the dog-legged one: two flights side by side with a
half landing at the far end.  You step onto it straight from the passage or the
living room, so the opening is in the wall *opposite* the half landing.  It is the
most compact stair with comfortable steps and the usual one in small houses.

All sizes are clear sizes between wall faces unless a name says otherwise.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

from shapely.affinity import affine_transform
from shapely.geometry import LineString, Polygon, box

from ..config import DEFAULT_FLOOR_HEIGHT_M, EXTERIOR_WALL_THICKNESS, INTERIOR_WALL_THICKNESS

FLIGHT_WIDTH_M = 0.9              # least width of a flight in a house
WELL_WIDTH_M = 0.1                # gap between the two flights
LANDING_DEPTH_M = 0.9
MIN_TREAD_M = 0.25
MAX_TREAD_M = 0.30
MAX_RISER_M = 0.19

STAIR_CLEAR_WIDTH_M = 2 * FLIGHT_WIDTH_M + WELL_WIDTH_M
# The steepest stair allowed: as few risers as the storey height permits, half of them per flight.
MIN_RISERS = 2 * math.ceil(DEFAULT_FLOOR_HEIGHT_M / MAX_RISER_M / 2.0)
COMFORT_RISERS = MIN_RISERS + 2
STAIR_CLEAR_LENGTH_M = LANDING_DEPTH_M + (MIN_RISERS // 2 - 1) * MIN_TREAD_M

# The same measured between wall centre lines, which is how the planners work.
_WALLS_M = 0.5 * (EXTERIOR_WALL_THICKNESS + INTERIOR_WALL_THICKNESS)
STAIR_ROOM_WIDTH_M = round(STAIR_CLEAR_WIDTH_M + _WALLS_M, 3)
STAIR_ROOM_LENGTH_M = round(STAIR_CLEAR_LENGTH_M + _WALLS_M, 3)
MIN_STAIR_OPENING_WALL_M = 1.5    # opening of 0.9 m with 0.3 m of wall on both sides

_FIT_STEP_M = 0.05


@dataclass(frozen=True)
class Flight:
    """A dog-legged stair placed in a room: its outline and how it is stepped."""
    outline: Polygon
    up: Tuple[float, float]       # direction of the first flight (unit vector, away from the opening)
    risers: int
    tread_m: float

    @property
    def riser_m(self) -> float:
        return DEFAULT_FLOOR_HEIGHT_M / self.risers


def _wall_frame(room: Polygon, wall: LineString) -> Tuple[List[float], List[float]]:
    """Transforms into and out of the frame of ``wall``: x along it, y into the room."""
    (ax, ay), (bx, by) = wall.coords[0], wall.coords[-1]
    length = math.hypot(bx - ax, by - ay)
    ux, uy = (bx - ax) / length, (by - ay) / length
    vx, vy = -uy, ux
    c = room.centroid
    if (c.x - ax) * vx + (c.y - ay) * vy < 0.0:
        ux, uy, vx, vy = -ux, -uy, -vx, -vy
        ax, ay = bx, by
    into = [ux, uy, vx, vy, -(ux * ax + uy * ay), -(vx * ax + vy * ay)]
    back = [ux, vx, uy, vy, ax, ay]
    return into, back


def place_flight(
    room: Polygon, wall: LineString, width: float = STAIR_CLEAR_WIDTH_M, length: float = STAIR_CLEAR_LENGTH_M,
) -> Optional[Flight]:
    """The stair entered through ``wall``, or ``None`` when ``room`` is too small for one.

    ``room`` is the clear floor (or, with the ``STAIR_ROOM_*`` sizes, the room
    between wall centre lines).
    """
    if wall.length < 1e-6 or room.is_empty:
        return None
    into, back = _wall_frame(room, wall)
    local = affine_transform(room, into)
    x0, y0, x1, y1 = local.bounds
    inside = local.buffer(2e-3)
    middle = 0.5 * wall.length
    # The foot of the stair stands at the wall the opening is in; a deeper room keeps a small lobby there.
    start = max(y0, 0.0)
    slack = x1 - x0 - width
    if slack < -2e-3 or y1 - start < length - 2e-3:
        return None
    offsets = [x0 + max(0.0, slack) * i / max(1, round(max(0.0, slack) / _FIT_STEP_M)) for i in range(round(max(0.0, slack) / _FIT_STEP_M) + 1)]
    for x in sorted(offsets, key=lambda x: (round(abs(x + 0.5 * width - middle), 6), x)):
        if not inside.covers(box(x, start, x + width, start + length)):
            continue
        # as gentle a stair as the room has depth for
        risers, tread, run = MIN_RISERS, MIN_TREAD_M, length
        for more, wide in ((COMFORT_RISERS, MAX_TREAD_M), (COMFORT_RISERS, 0.275), (COMFORT_RISERS, MIN_TREAD_M), (MIN_RISERS, MAX_TREAD_M)):
            longer = length + (more // 2 - 1) * wide - (MIN_RISERS // 2 - 1) * MIN_TREAD_M
            if inside.covers(box(x, start, x + width, start + longer)):
                risers, tread, run = more, wide, longer
                break
        outline = affine_transform(box(x, start, x + width, start + run), back)
        return Flight(outline, (into[2], into[3]), risers, tread)
    return None


def stair_room_fits(room: Polygon, wall: LineString) -> bool:
    """Would a stair fit a room given between wall centre lines, entered through ``wall``?"""
    return place_flight(room, wall, STAIR_ROOM_WIDTH_M, STAIR_ROOM_LENGTH_M) is not None

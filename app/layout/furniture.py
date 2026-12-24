"""
Furniture: real pieces at real sizes, placed in the finished rooms.

The point is proof.  A room that passes every area rule can still be useless
because the door opens onto the only wall a bed fits on.  So every piece stands
on the clear floor (between wall faces), out of the way of doors, with the space
in front of it that using it takes.  ``layout_audit`` checks the result again.

A piece is a rectangle given by its four corners in a fixed order: the first two
are its back (against the wall; for a stair the edge you step onto), the last two
its front.  Drawings can therefore place a symbol without any rotation angle.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

from .stairs import place_flight

DOOR_CLEAR_DEPTH_M = 0.9          # the leaf swings through this much floor
DOOR_CLEAR_MARGIN_M = 0.05
WALK_WIDTH_M = 0.56               # least width of the way between the doors of a room
WALL_GAP_M = 0.01
STEP_M = 0.1

Size = Tuple[float, float]        # width along the wall, depth into the room


@dataclass(frozen=True)
class Piece:
    """One kind of furniture and how it may stand."""
    type: str
    sizes: Tuple[Size, ...]       # best first; the first that fits is used
    front: float = 0.6            # free floor needed in front of it
    side: float = 0.0             # free floor needed on (at least) one side
    essential: bool = False       # the room is not usable without it
    at: str = "middle"            # preferred place along a wall: middle | corner
    window: float = 0.0           # how bad it is to stand in front of a window
    facing: str = ""              # stands opposite this piece
    tight: bool = False           # its free floor may reach over another piece's


BED_DOUBLE = Piece("bed", ((1.8, 2.0), (1.5, 2.0), (1.35, 1.9), (0.9, 1.9)), front=0.55, side=0.6, essential=True, window=0.6)
BED = Piece("bed", ((1.5, 2.0), (1.35, 1.9), (1.2, 1.9), (0.9, 1.9)), front=0.5, side=0.6, essential=True, window=0.6)
WARDROBE = Piece("wardrobe", ((2.1, 0.6), (1.8, 0.6), (1.5, 0.6), (1.2, 0.6), (0.9, 0.6)), front=0.6, at="corner", window=3.0)
DESK = Piece("desk", ((1.4, 0.6), (1.2, 0.6), (1.0, 0.55)), front=0.75, at="corner")
SOFA = Piece("sofa", ((2.2, 0.9), (1.9, 0.9), (1.5, 0.85)), front=0.9, essential=True, window=0.3)
TV = Piece("tv_unit", ((1.8, 0.4), (1.4, 0.4), (1.1, 0.35)), front=0.6, window=1.0, facing="sofa")
SHELF = Piece("bookshelf", ((1.2, 0.35), (0.9, 0.35)), front=0.5, at="corner", window=3.0)
COUNTER = Piece("kitchen_counter", ((3.6, 0.6), (3.0, 0.6), (2.6, 0.6), (2.2, 0.6), (1.8, 0.6)), front=0.8, at="corner", essential=True)
FRIDGE = Piece("fridge", ((0.7, 0.7), (0.6, 0.65)), front=0.6, at="corner", window=2.0)
WC = Piece("wc", ((0.4, 0.65), (0.36, 0.6)), front=0.5, at="corner", essential=True, tight=True)
BASIN = Piece("basin", ((0.55, 0.45), (0.45, 0.35)), front=0.5, at="corner", essential=True, tight=True)
SHOWER = Piece("shower", ((0.9, 0.9), (0.8, 0.8)), front=0.0, at="corner", tight=True)
WASHER = Piece("washing_machine", ((0.6, 0.6),), front=0.5, at="corner", tight=True)
RACK = Piece("storage_rack", ((1.8, 0.4), (1.2, 0.4), (0.8, 0.35)), front=0.5, at="corner", tight=True)
ALTAR = Piece("altar", ((0.9, 0.45), (0.6, 0.4)), front=0.6)

TABLES: Tuple[Tuple[float, float], ...] = ((1.8, 0.9), (1.5, 0.9), (1.2, 0.8), (0.8, 0.8))
CHAIR_DEPTH_M = 0.6               # chairs in use on the two long sides of the table
CARS: Tuple[Size, ...] = ((1.8, 4.4), (1.7, 4.0))
CAR_SIDE_M = 0.35                 # to open a car door (one side may be against the wall)
BIKE_M: Size = (0.7, 1.9)          # a motorcycle
BIKE_GAP_M = 0.3

ROOM_PIECES: Dict[str, Tuple[Piece, ...]] = {
    "master_bedroom": (BED_DOUBLE, WARDROBE, DESK),
    "bedroom": (BED, WARDROBE, DESK),
    "living": (SOFA, TV),
    "study": (DESK, SHELF),
    "kitchen": (COUNTER, FRIDGE),
    "toilet": (WC, BASIN, SHOWER),
    "bathroom": (WC, BASIN, SHOWER),
    "utility": (WASHER,),
    "store": (RACK,),
    "pooja": (ALTAR,),
}
# What must stand in a room for the plan to be usable (the audit reads this too).
ESSENTIAL: Dict[str, Tuple[str, ...]] = {
    **{room: tuple(p.type for p in pieces if p.essential) for room, pieces in ROOM_PIECES.items()},
    "dining": ("dining_table",),
    "parking": ("car",),
    "staircase": ("stairs",),
}


@dataclass
class _Room:
    id: str
    type: str
    floor: Polygon
    doors: List[Polygon] = field(default_factory=list)          # floor to keep free
    stairs_wall: Optional[LineString] = None
    windows: List[LineString] = field(default_factory=list)
    solid: List[Polygon] = field(default_factory=list)
    free: List[Polygon] = field(default_factory=list)           # floor in front of placed pieces
    items: List[dict] = field(default_factory=list)

    def add(self, kind: str, corners: Sequence[Tuple[float, float]], use: Optional[Polygon] = None, **details) -> None:
        (ax, ay), (bx, by), _, (dx, dy) = corners
        n = sum(1 for item in self.items if item["type"] == kind)
        self.items.append({
            "id": f"{self.id}:{kind}_{n}", "room_id": self.id, "type": kind,
            "polygon": [{"x": round(x, 4), "y": round(y, 4)} for x, y in corners],
            "width_m": round(math.hypot(bx - ax, by - ay), 3),
            "depth_m": round(math.hypot(dx - ax, dy - ay), 3),
            "details": details,
        })
        self.solid.append(Polygon(corners))
        if use is not None:
            self.free.append(use)

    def undo(self) -> None:
        self.items.pop()
        self.solid.pop()


def _opening_line(position: dict, width: float, wall: LineString) -> LineString:
    """The stretch of ``wall`` an opening takes up."""
    at = wall.project(Point(position["x"], position["y"]))
    half = 0.5 * width
    a, b = wall.interpolate(max(0.0, at - half)), wall.interpolate(min(wall.length, at + half))
    return LineString([a, b])


def _boxes(o: np.ndarray, u: np.ndarray, v: np.ndarray, x: np.ndarray, width: float, y0: float, y1: float) -> np.ndarray:
    """Rectangles ``width`` wide along ``u`` starting at each ``x``, from ``y0`` to ``y1`` along ``v``."""
    lo = o + np.outer(x, u)
    a, b = lo + y0 * v, lo + width * u + y0 * v
    c, d = lo + width * u + y1 * v, lo + y1 * v
    return shapely.polygons(np.stack([a, b, c, d], axis=1))


def _edges(floor: Polygon) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray, float]]:
    """(corner, direction, inward normal, length) of every wall face, anticlockwise."""
    pts = np.asarray(orient(floor.simplify(0.005), 1.0).exterior.coords)[:, :2]
    out = []
    for a, b in zip(pts, pts[1:]):
        length = float(np.hypot(*(b - a)))
        if length > 0.3:
            u = (b - a) / length
            out.append((a, u, np.array([-u[1], u[0]]), length))
    return out


def _walkable(room: _Room) -> bool:
    """Can you still walk from every door of the room to every other one?"""
    if len(room.doors) < 2 or not room.solid:
        return True
    half = 0.5 * WALK_WIDTH_M
    # (obstacles are grown instead of shrinking the floor: see polygon_utils._largest_circle)
    blocked = unary_union([*(s.buffer(half - 0.01, join_style=2) for s in room.solid), room.floor.exterior.buffer(half - 0.01)])
    way = room.floor.difference(blocked)
    parts = [way] if isinstance(way, Polygon) else list(getattr(way, "geoms", []))
    return any(all(part.distance(d) < 0.05 for d in room.doors) for part in parts)


def _place(room: _Room, piece: Piece) -> bool:
    """Put the piece at its best place; ``False`` when it fits nowhere."""
    floor = room.floor.buffer(2e-3)
    shapely.prepare(floor)
    keep = unary_union(room.doors) if room.doors else None
    solid = unary_union(room.solid) if room.solid else None
    used = unary_union(room.free) if room.free else None
    windows = unary_union(room.windows) if room.windows else None
    partner = next((i for i in room.items if i["type"] == piece.facing), None) if piece.facing else None
    # A tall piece covers a window only when no size of it fits anywhere else.
    passes = [(size, False) for size in piece.sizes] + [(size, True) for size in piece.sizes]
    for (width, depth), before_window in passes if windows is not None and piece.window >= 2.0 else [(s, True) for s in piece.sizes]:
        options = []
        for o, u, v, length in _edges(room.floor):
            if length < width - 1e-6:
                continue
            slack = length - width
            x = np.linspace(0.0, slack, max(2, int(slack / STEP_M) + 1)) if slack > 1e-3 else np.zeros(1)
            body = _boxes(o, u, v, x, width, WALL_GAP_M, WALL_GAP_M + depth)
            ok = shapely.covers(floor, body)
            front = _boxes(o, u, v, x, width, WALL_GAP_M + depth, WALL_GAP_M + depth + piece.front) if piece.front else None
            if front is not None:
                ok &= shapely.covers(floor, front)
                if solid is not None:
                    ok &= shapely.area(shapely.intersection(front, solid)) < 1e-4
            if keep is not None:
                ok &= shapely.area(shapely.intersection(body, keep)) < 1e-4
            if solid is not None:
                ok &= shapely.area(shapely.intersection(body, solid)) < 1e-4
            if used is not None:
                ok &= shapely.area(shapely.intersection(body, used)) < (0.35 * width * depth if piece.tight else 1e-4)
            if piece.side:
                beside = np.zeros(len(x), dtype=bool)
                for shift in (-piece.side, width):
                    strip = _boxes(o, u, v, x + shift, piece.side, WALL_GAP_M, WALL_GAP_M + depth)
                    free = shapely.covers(floor, strip)
                    if solid is not None:
                        free &= shapely.area(shapely.intersection(strip, solid)) < 1e-4
                    beside |= free
                ok &= beside
            hidden = np.zeros(len(x), dtype=bool)
            if windows is not None and piece.window:
                hidden = shapely.length(shapely.intersection(_boxes(o, u, v, x, width, -0.4, 0.1), windows)) > 0.1
                if not before_window:
                    ok &= ~hidden
            if not ok.any():
                continue
            centre = np.abs(x + 0.5 * width - 0.5 * length)
            cost = 0.25 * centre if piece.at == "middle" else 0.25 * np.minimum(x, slack - x)
            cost = cost + piece.window * hidden
            if partner is not None:
                corners = np.array([[p["x"], p["y"]] for p in partner["polygon"]])
                towards = corners[3] - corners[0]
                towards = towards / np.hypot(*towards)
                middle = o + np.outer(x + 0.5 * width, u)
                offset = middle - corners.mean(axis=0)
                aside = np.abs(offset @ np.array([-towards[1], towards[0]]))
                cost = cost + 0.6 * aside + 2.0 * (1.0 + float(v @ towards)) + 3.0 * ((offset @ towards) < 1.0)
            # longer free walls first, so that the short ones stay for smaller pieces
            cost = cost - 0.02 * length
            for i in np.nonzero(ok)[0]:
                options.append((round(float(cost[i]), 4), len(options), body[i], front[i] if front is not None else None))
        for _, _, body_box, front_box in sorted(options, key=lambda item: item[:2])[:12]:
            room.add(piece.type, list(body_box.exterior.coords)[:4], front_box)
            if _walkable(room):
                return True
            room.undo()
            if front_box is not None:
                room.free.pop()
    return False


def _place_free(room: _Room, kind: str, sizes: Iterable[Tuple[float, float]], around: float, step: float = 0.2) -> bool:
    """A table in the middle of a room, parallel to a wall, with chairs along both long sides."""
    floor = room.floor.buffer(2e-3)
    shapely.prepare(floor)
    centre = np.array(room.floor.representative_point().coords[0] if not room.floor.contains(room.floor.centroid) else room.floor.centroid.coords[0])
    taken = unary_union([*room.solid, *room.doors]) if room.solid or room.doors else None
    directions = sorted(_edges(room.floor), key=lambda e: -e[3])[:2]
    reach = np.arange(-8, 9) * step
    gx, gy = (g.ravel() for g in np.meshgrid(reach, reach))
    order = np.argsort(np.round(np.hypot(gx, gy), 6), kind="stable")
    gx, gy = gx[order], gy[order]
    for width, depth in sizes:
        for _, u, v, _ in directions:
            origin = centre - 0.5 * width * u - 0.5 * depth * v
            lo = origin + np.outer(gx, u) + np.outer(gy, v)

            def rect(y0: float, y1: float) -> np.ndarray:
                return shapely.polygons(np.stack([lo + y0 * v, lo + width * u + y0 * v, lo + width * u + y1 * v, lo + y1 * v], axis=1))

            whole = rect(-around, depth + around)
            ok = shapely.covers(floor, whole)
            if taken is not None:
                ok &= shapely.area(shapely.intersection(whole, taken)) < 1e-4
            for i in np.nonzero(ok)[0][:8]:
                room.add(kind, list(rect(0.0, depth)[i].exterior.coords)[:4], seats=2 * max(1, int(width / 0.6)))
                if _walkable(room):
                    return True
                room.undo()
    return False


def _place_car(room: _Room, road_door: Optional[LineString]) -> bool:
    """The car on the axis of the bay, nose away from the road."""
    floor = room.floor.buffer(2e-3)
    for width, length in CARS:
        for o, u, v, wall in sorted(_edges(room.floor), key=lambda e: e[3]):
            if road_door is not None and abs(float(u @ _direction(road_door))) < 0.9:
                continue            # it drives in through the shutter
            for shift in (0.5 * (wall - width), wall - width - 0.1, 0.1):
                depth_room = max((room.floor.exterior.distance(Point(*o)), *[float((np.array(c) - o) @ v) for c in room.floor.exterior.coords]))
                y = max(0.1, 0.5 * (depth_room - length))
                box_ = _boxes(o, u, v, np.array([shift]), width, y, y + length)[0]
                door_side = _boxes(o, u, v, np.array([shift - CAR_SIDE_M, shift + width]), CAR_SIDE_M, y + 0.3 * length, y + 0.7 * length)
                if floor.covers(box_) and any(floor.covers(s) for s in door_side):
                    room.add("car", list(box_.exterior.coords)[:4])
                    return True
    return False


def _place_bikes(room: _Room, road_door: Optional[LineString]) -> None:
    """Up to two motorcycles side by side, nose away from the road, clear of the doors."""
    floor = room.floor.buffer(2e-3)
    width, length = BIKE_M
    for o, u, v, wall in sorted(_edges(room.floor), key=lambda e: e[3]):
        if road_door is not None and abs(float(u @ _direction(road_door))) < 0.9:
            continue            # they come in through the gate
        depth = max(float((np.array(c) - o) @ v) for c in room.floor.exterior.coords)
        x = 0.05
        while x + width <= wall - 0.05 + 1e-9 and len(room.items) < 2:
            for y in (depth - length - 0.05, 0.5 * (depth - length), 0.05):      # as far from the road as it goes
                box_ = _boxes(o, u, v, np.array([x]), width, y, y + length)[0]
                if y >= 0.0 and floor.covers(box_) and not any(box_.intersection(door).area > 1e-4 for door in room.doors):
                    room.add("bike", list(box_.exterior.coords)[:4])
                    x += width + BIKE_GAP_M - 0.1
                    break
            x += 0.1
        if room.items:
            return


def _direction(line: LineString) -> np.ndarray:
    a, b = np.asarray(line.coords)[0], np.asarray(line.coords)[-1]
    return (b - a) / max(1e-9, float(np.hypot(*(b - a))))


def furnish(
    floors: Dict[str, Polygon],
    room_types: Dict[str, str],
    walls: Sequence[dict],
    doors: Sequence[dict],
    windows: Sequence[dict],
    entrances: Sequence[dict],
    two_wheeler_spaces: Sequence[str] = (),
) -> Tuple[List[dict], List[dict]]:
    """Furnish every room.

    ``floors`` are the clear floors (between wall faces).  Returns the pieces and
    the essential ones that found no place: ``{"room_id", "room_type", "type"}``.
    """
    lines = {w["id"]: LineString([(w["start"]["x"], w["start"]["y"]), (w["end"]["x"], w["end"]["y"])]) for w in walls}
    rooms = {
        rid: _Room(rid, room_types.get(rid, "").lower(), floor)
        for rid, floor in floors.items() if floor is not None and not floor.is_empty
    }
    shutters: Dict[str, LineString] = {}
    openings = [(d, [d.get("from_room"), d.get("to_room")]) for d in doors]
    openings += [(e, [e.get("room_id"), e.get("from_room")]) for e in entrances]
    for opening, ids in openings:
        wall = lines.get(opening.get("wall_id"))
        if wall is None:
            continue
        line = _opening_line(opening["position"], float(opening["width"]) + 2 * DOOR_CLEAR_MARGIN_M, wall)
        for rid in ids:
            room = rooms.get(rid)
            if room is None:
                continue
            if opening.get("type") == "opening" and room.type == "staircase":
                room.stairs_wall = line
            elif opening.get("type") == "shutter":
                shutters[rid] = line
            else:
                reach = DOOR_CLEAR_DEPTH_M + 0.5 * 0.2286        # measured from the wall's centre line
                clear = line.buffer(reach, cap_style=2).intersection(room.floor)
                if isinstance(clear, Polygon) and not clear.is_empty:
                    room.doors.append(clear)
    for window in windows:
        room, wall = rooms.get(window.get("room_id")), lines.get(window.get("wall_id"))
        if room is not None and wall is not None:
            room.windows.append(_opening_line(window["position"], float(window["width"]), wall))

    has_dining = any(r.type == "dining" for r in rooms.values())
    items: List[dict] = []
    missing: List[dict] = []
    for rid in sorted(rooms):
        room = rooms[rid]
        if room.type == "parking" and rid in two_wheeler_spaces:
            _place_bikes(room, shutters.get(rid))
        elif room.type == "parking":
            _place_car(room, shutters.get(rid))
        elif room.type == "staircase":
            _place_stairs(room)
        elif room.type == "dining":
            _place_free(room, "dining_table", TABLES, CHAIR_DEPTH_M)
        for piece in ROOM_PIECES.get(room.type, ()):
            _place(room, piece)
        if room.type == "living" and not has_dining:
            _place_free(room, "dining_table", TABLES[1:], CHAIR_DEPTH_M)
        placed = {item["type"] for item in room.items}
        needed = ("bike",) if rid in two_wheeler_spaces else ESSENTIAL.get(room.type, ())
        missing += [{"room_id": rid, "room_type": room.type, "type": kind} for kind in needed if kind not in placed]
        items += room.items
    return items, missing


def _place_stairs(room: _Room) -> bool:
    if room.stairs_wall is None:
        return False
    flight = place_flight(room.floor, room.stairs_wall)
    if flight is None:
        return False
    # corners in the common order: the edge you step onto first
    up = np.array(flight.up)
    along = np.array([up[1], -up[0]])
    pts = np.asarray(flight.outline.exterior.coords)[:4, :2]
    ordered = sorted(pts, key=lambda p: (round(float(p @ up), 3), float(p @ along)))
    corners = [ordered[0], ordered[1], ordered[3], ordered[2]]
    room.add("stairs", [(float(x), float(y)) for x, y in corners], risers=flight.risers, tread_m=flight.tread_m, riser_m=round(flight.riser_m, 3))
    return True

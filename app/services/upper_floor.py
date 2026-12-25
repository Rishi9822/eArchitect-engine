"""
A first floor over a finished ground floor.

It stands inside the outline of the ground floor, around the same staircase (the car
bay and a verandah are built over, as is usual).  The stair is reached from the same side on both floors (a dog-legged
stair comes back to the side it started from), and land the rooms do not need stays
open as a terrace.  The floor is drawn and audited by the same steps as the ground
floor; the caller passes those in.
"""
from __future__ import annotations

import logging
import math
from dataclasses import dataclass, replace
from typing import Callable, Dict, List, Mapping, Optional, Sequence

import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

from ..config import DOOR_WALL_CLEARANCE_M, ROOM_PROGRAM_SPECS, SPACIOUSNESS_FACTORS
from ..layout.bsp import BSPNode, RoomSpec, build_room_specs
from ..layout.doors import _find_shared_wall
from ..layout.edit import EditError, EditablePlan, read_plan
from ..layout.frame import to_uv, to_xy
from ..layout.strategies.architect import PASSAGE_ID, _Program
from ..layout.strategies.infill import LANDINGS, Job, Wall, plan_infill

logger = logging.getLogger(__name__)

UPPER_PREFIX = "f1_"
# Asked for upstairs, but left out when not everything fits.
OPTIONAL_UPSTAIRS = frozenset({"study", "store", "utility", "pooja", "foyer", "verandah"})
LANDING_AREA_M2 = 6.0
STAIR_AREA_M2 = 7.5
WALL_SHARE = 1.08                 # land a floor needs beyond the smallest size of its rooms
MIN_TERRACE_M2 = 1.0
MIN_USABLE_TERRACE_M2 = 4.0       # a terrace this large gets a door onto it
TERRACE_DOOR_M = 0.9
# rooms a terrace is entered from, the best first; never a toilet, the stair or a store
TERRACE_HOSTS = ("passage", "corridor", "living", "foyer", "study", "dining", "bedroom", "master_bedroom")
SEARCH_EFFORT = 0.5
SEED = 31_337
MIN_OPENING_M = 0.75

Process = Callable[[dict, List[RoomSpec], Polygon, str], Optional[dict]]


@dataclass(frozen=True)
class UpperRequest:
    specs: List[RoomSpec]
    min_ground_area_m2: float      # area the ground floor must cover to carry this floor


def upper_request(requirements: List[dict]) -> UpperRequest:
    """``requirements`` as ``expand_requirements`` gives them; their ids are kept apart."""
    renamed = [{**r, "id": f"{UPPER_PREFIX}{r['id']}"} for r in requirements]
    specs = build_room_specs(renamed, {"staircase": False, "parking": False})
    needed = sum(
        max(s.min_area_sqm, ROOM_PROGRAM_SPECS.get(s.type, {}).get("min", 0.0))
        for s in specs if s.type not in OPTIONAL_UPSTAIRS
    )
    return UpperRequest(specs, needed * WALL_SHARE + LANDING_AREA_M2 + STAIR_AREA_M2)


def floor_outline(cells: Mapping[str, Polygon]) -> Optional[Polygon]:
    """The outline of the rooms of a floor, or ``None`` when it is not one simple shape."""
    if not cells:
        return None
    house = unary_union([shapely.set_precision(p, 1e-6) for p in cells.values()])
    if isinstance(house, Polygon) and house.interiors and all(Polygon(r).area < 1e-3 for r in house.interiors):
        house = Polygon(house.exterior)
    if not isinstance(house, Polygon) or house.interiors:
        return None
    return house.simplify(1e-6)


def stair_entry_wall(stair: Polygon, at: Point) -> Optional[Wall]:
    """The wall of the stair room that holds the point ``at`` (all in one frame)."""
    pts = list(stair.exterior.coords)
    edges = [((ax, ay), (bx, by)) for (ax, ay), (bx, by) in zip(pts, pts[1:])]
    (ax, ay), (bx, by) = min(edges, key=lambda e: LineString(e).distance(at))
    if abs(ay - by) < 1e-3:
        return Wall(True, ay, min(ax, bx), max(ax, bx))
    if abs(ax - bx) < 1e-3:
        return Wall(False, ax, min(ay, by), max(ay, by))
    return None


def terraces(ground: Polygon, upper: Polygon) -> List[Polygon]:
    """The parts of the ground floor's roof that no room stands on."""
    open_roof = ground.difference(upper.buffer(1e-4, join_style="mitre"))
    parts = getattr(open_roof, "geoms", [open_roof])
    return [orient(p, 1.0) for p in parts if isinstance(p, Polygon) and p.area >= MIN_TERRACE_M2]


def terrace_doors(
    rooms: Mapping[str, Polygon], types: Mapping[str, str], open_roof: Sequence[Polygon], first_number: int,
) -> List[dict]:
    """A door onto every usable terrace that a suitable room has a long enough wall on."""
    needed = TERRACE_DOOR_M + 2 * DOOR_WALL_CLEARANCE_M
    doors: List[dict] = []
    for terrace in open_roof:
        if terrace.area < MIN_USABLE_TERRACE_M2:
            continue
        options = []
        for rid, poly in rooms.items():
            if types[rid] not in TERRACE_HOSTS:
                continue
            wall = _find_shared_wall(poly, terrace)
            if wall is not None and wall.length >= needed:
                options.append((TERRACE_HOSTS.index(types[rid]), -round(wall.length, 3), rid, wall))
        if not options:
            continue
        _, _, rid, wall = min(options, key=lambda o: o[:3])
        middle = wall.interpolate(0.5, normalized=True)
        doors.append({
            "id": f"D{first_number + len(doors):03d}", "type": "terrace", "width": TERRACE_DOOR_M,
            "position": {"x": round(middle.x, 4), "y": round(middle.y, 4)},
            "wall_id": None, "from_room": rid, "to_room": None,
        })
    return doors


def _shared_stretch(room: Polygon, wall: Wall) -> Optional[tuple]:
    """(from, to) along ``wall`` that is also a wall of ``room``."""
    best = None
    pts = list(room.exterior.coords)
    own, other = (1, 0) if wall.along_u else (0, 1)
    for a, b in zip(pts, pts[1:]):
        if abs(a[own] - wall.level) < 2e-3 and abs(b[own] - wall.level) < 2e-3:
            lo, hi = max(wall.lo, min(a[other], b[other])), min(wall.hi, max(a[other], b[other]))
            if hi > lo and (best is None or hi - lo > best[1] - best[0]):
                best = (lo, hi)
    return best


def _arrival(
    cells: Mapping[str, Polygon], types: Mapping[str, str], stair_id: str, wall: Wall, door: dict, at: Point,
) -> Optional[dict]:
    """Which room the stair is entered from upstairs, and where its opening is (in the frame)."""
    options = []
    for rid, poly in cells.items():
        if types[rid] not in LANDINGS:
            continue
        stretch = _shared_stretch(poly, wall)
        if stretch is not None:
            options.append((types[rid] == "passage", stretch[1] - stretch[0], rid, stretch))
    if not options:
        return None
    _, length, landing, (lo, hi) = max(options)
    width = min(float(door["width"]), length - 2 * DOOR_WALL_CLEARANCE_M)
    if width < MIN_OPENING_M:
        return None
    wanted = at.x if wall.along_u else at.y
    middle = min(max(wanted, lo + DOOR_WALL_CLEARANCE_M + width / 2), hi - DOOR_WALL_CLEARANCE_M - width / 2)
    point = Point(middle, wall.level) if wall.along_u else Point(wall.level, middle)
    return {"stair_id": stair_id, "landing_id": landing, "width": round(width, 3), "point": point}


class GroundFloor:
    """What a floor above needs to know about a finished ground floor."""

    def __init__(self, plan: EditablePlan, stair_id: str, outline: Polygon, wall: Wall, door: dict, door_at: Point):
        self.plan, self.stair_id, self.outline = plan, stair_id, outline
        self.wall, self.door, self.door_at = wall, door, door_at

    @property
    def outline_xy(self) -> Polygon:
        return orient(to_xy(self.outline, *self.plan.frame), 1.0)

    @classmethod
    def read(cls, candidate: dict, buildable: Polygon, access: str) -> Optional["GroundFloor"]:
        """From a finished candidate; ``None`` when it cannot carry a floor."""
        rooms = candidate.get("rooms", [])
        types = {r["id"]: r["type"].lower() for r in rooms}
        stair_id = next((rid for rid, t in types.items() if t == "staircase"), None)
        if stair_id is None:
            return None
        door = next((
            d for d in candidate.get("doors", [])
            if d.get("type") == "opening" and stair_id in (d.get("from_room"), d.get("to_room"))
        ), None)
        if door is None:
            return None
        specs = {r["id"]: RoomSpec(id=r["id"], type=types[r["id"]], zone=r["zone"], min_area_sqm=0.0) for r in rooms}
        try:
            plan = read_plan(
                {r["id"]: Polygon([(p["x"], p["y"]) for p in r["polygon"]]) for r in rooms}, specs, buildable, access,
            )
        except EditError:
            return None
        outline = floor_outline(plan.cells)
        door_at = to_uv(Point(door["position"]["x"], door["position"]["y"]), *plan.frame)
        wall = stair_entry_wall(plan.cells[stair_id], door_at)
        if outline is None or wall is None:
            return None
        return cls(plan, stair_id, outline, wall, door, door_at)


def arrival_for(ground: GroundFloor, cells: Mapping[str, Polygon], types: Mapping[str, str], keep_common: bool) -> Optional[dict]:
    """The ``arrival`` entry of a floor whose rooms are ``cells`` (in the ground floor's frame)."""
    found = _arrival(cells, types, ground.stair_id, ground.wall, ground.door, ground.door_at)
    if found is None:
        return None
    point = to_xy(found.pop("point"), *ground.plan.frame)
    return {**found, "position": {"x": round(point.x, 4), "y": round(point.y, 4)}, "keep_common_toilet": keep_common}


def keeps_common_toilet(types: Sequence[str]) -> bool:
    """Upstairs every bedroom may have its own toilet, when there are enough of them."""
    bedrooms = sum(t in ("bedroom", "master_bedroom") for t in types)
    toilets = sum(t in ("toilet", "bathroom") for t in types)
    return not bedrooms or toilets < bedrooms


def planner_result(
    ground: GroundFloor, cells: Mapping[str, Polygon], specs: Mapping[str, RoomSpec], variation: str,
    omitted: Sequence[str] = (), added: Sequence[str] = (),
) -> Optional[dict]:
    """The rooms of a floor above (in the ground floor's frame) in the form the planners return."""
    types = {rid: specs[rid].type for rid in cells}
    arrival = arrival_for(ground, cells, types, keeps_common_toilet(list(types.values())))
    footprint = floor_outline(cells)
    if arrival is None or footprint is None:
        return None
    frame = ground.plan.frame
    leaves = {rid: BSPNode(polygon=orient(to_xy(p, *frame), 1.0), room=specs[rid]) for rid, p in cells.items()}
    zones: Dict[str, List[Polygon]] = {}
    for rid, leaf in leaves.items():
        zones.setdefault(specs[rid].zone, []).append(leaf.polygon)
    return {
        "strategy": "upper_floor",
        "variation": variation,
        "spaciousness": "fill",
        "zone_polygons": {zone: unary_union(parts) for zone, parts in zones.items()},
        "room_leaves": leaves,
        "dead_polygons": [],
        "unplaced_rooms": [],
        "omitted_optional_rooms": list(omitted),
        "added_rooms": sorted(added),
        "footprint_polygon": orient(to_xy(footprint, *frame), 1.0),
        "level": 1,
        "arrival": arrival,
    }


def _passage_spec() -> RoomSpec:
    return RoomSpec(id=f"{UPPER_PREFIX}passage", type="passage", zone="public", min_area_sqm=1.2)


def _without_master(specs: Sequence[RoomSpec]) -> Optional[List[RoomSpec]]:
    """With one toilet for several bedrooms, none of them can be a master suite."""
    toilets = sum(s.type in ("toilet", "bathroom") for s in specs)
    bedrooms = sum(s.type in ("bedroom", "master_bedroom") for s in specs)
    if toilets >= bedrooms or toilets > 1 or not any(s.type == "master_bedroom" for s in specs):
        return None
    return [replace(s, type="bedroom") if s.type == "master_bedroom" else s for s in specs]


def plan_upper_floor(
    ground: GroundFloor, wanted_rooms: Sequence[RoomSpec], process: Process, entrance_width: float,
    vastu: bool, deadline: float = math.inf,
) -> Optional[dict]:
    """A finished, valid first floor over ``ground``, or ``None``."""
    stair = RoomSpec(
        id=ground.stair_id, type="staircase", zone="private", min_area_sqm=ROOM_PROGRAM_SPECS["staircase"]["min"],
    )
    programmes = [list(wanted_rooms)]
    if (plain := _without_master(wanted_rooms)) is not None:
        programmes = [plain]
    for rooms in programmes:
        prog = _Program.from_specs([*rooms, stair])
        prog.needs_entrance = False
        prog.common_toilet = keeps_common_toilet([s.type for s in rooms])
        prog.entrance_width = entrance_width
        if vastu:
            prog.vastu_axes = (ground.plan.frame[1], ground.plan.frame[2])
        job = Job(
            outline=ground.outline,
            specs={**{s.id: s for s in rooms}, stair.id: stair},
            rooms=[s.id for s in rooms],
            fixed={stair.id: ground.plan.cells[stair.id]},
            open_ground=True,
            stair_entry=ground.wall,
            optional=[s.id for s in rooms if s.type in OPTIONAL_UPSTAIRS],
            align=list(ground.plan.cells.values()),
        )
        for option in plan_infill(job, prog, SPACIOUSNESS_FACTORS["fill"], SEED, SEARCH_EFFORT, deadline, wanted=3):
            cells = dict(option.cells)
            specs = {s.id: s for s in rooms}
            specs[stair.id] = stair
            if PASSAGE_ID in cells:
                passage = _passage_spec()
                cells[passage.id] = cells.pop(PASSAGE_ID)
                specs[passage.id] = passage
            added = [rid for rid in cells if rid not in specs]
            for rid in added:                        # a small space the planner made of an odd corner
                kind = rid.split("_corner_")[0]
                specs[rid] = RoomSpec(id=rid, type=kind, zone="service", min_area_sqm=ROOM_PROGRAM_SPECS[kind]["min"])
            raw = planner_result(ground, cells, specs, "first_floor", option.left_out, added)
            if raw is None:
                continue
            floor = process(raw, [*rooms, stair], ground.outline_xy, "first_floor")
            if floor is not None:
                return floor
    return None

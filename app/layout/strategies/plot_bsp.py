"""
Plot-filling BSP planner: the house takes the shape of the plot.

The buildable polygon itself is the root of a binary space partition.  Straight
cuts, parallel and perpendicular to the road, divide it into rooms:

* every cut is placed by *area*, so each room gets its share of the plot however
  irregular the outline is;
* rooms away from the boundary are plain rectangles, rooms at the boundary take
  over the plot's slanted wall;
* a corner too sharp or too odd to live in is cut off its room and becomes a
  useful side space (store, utility, sit-out);
* only when the plot is larger than the whole programme at its biggest allowed
  size is the rear left open, as one garden.

The order of the cuts comes from the same room arrangements the rectangular
planner uses (public rooms at the road, passage, bedrooms behind), which is what
makes doors, daylight and privacy work.
"""
from __future__ import annotations

import heapq
import logging
import math
import random
from dataclasses import dataclass, field, replace
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import shapely
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

from ...config import (
    DOOR_PARTNERS,
    BAY_CLEAR_SIZE_M,
    PARKING_FIXED_LENGTH_M,
    PARKING_FIXED_WIDTH_M,
    ROOM_PROGRAM_SPECS,
    SIZE_CEILING_SQM,
    SPACIOUSNESS_FACTORS,
    ENLARGEABLE_ROOM_TYPES,
    TWO_WHEELER,
    VARIANT_PROGRAM_SPECS,
)
from ...geometry.normalization import ensure_valid
from ...geometry.polygon_utils import aspect_ratio, contains_circle, min_dimension
from ..adjacency_rules import evaluate_adjacency
from ..bsp import BSPNode, RoomSpec
from ..frame import Frame, road_frame, to_uv, to_xy
from ..stairs import MIN_STAIR_OPENING_WALL_M, STAIR_ROOM_LENGTH_M, STAIR_ROOM_WIDTH_M
from ..vastu import vastu_score
from .architect import (
    ENTRANCE_CLEARANCE_M,
    ENTRANCE_INSET_M,
    HABITABLE,
    MAX_WINDOW_HEIGHT_M,
    MAX_WINDOW_WALL_SHARE,
    MIN_DOOR_WALL_M,
    MIN_ENTRANCE_FRONTAGE_M,
    MIN_GLAZING_RATIO,
    MIN_TOILET_DOOR_WALL_M,
    MIN_WINDOW_M,
    OPENING_CLEARANCE_M,
    PASSAGE_ID,
    PASSAGE_WIDTH_M,
    SPINE_WIDTH_M,
    BEDROOMS,
    TOILETS,
    Leaf,
    Node,
    PlanningError,
    Split,
    _allocate,
    _cols_arrangements,
    _largest_polygon,
    _leaves,
    _passage_leaf,
    _Program,
    _Row,
    _spine_arrangements,
    _spine_column,
    _spine_units,
    _unit_area,
)

logger = logging.getLogger(__name__)

Point = Tuple[float, float]

SNAP = 3                          # cuts sit on whole millimetres
CARVE_ROUNDS = 3                  # areas of fixed-width strips are only known after a cut
MAX_CORNER_FIXES = 4              # side spaces cut off odd corners, per plan
MAX_REPAIRS = 5                   # rounds of giving a too small room a bigger share
MAX_STORE_AREA_M2 = 6.5           # side spaces stay small: the area belongs to the rooms
MAX_BEHIND_BAY_M2 = 9.5           # ...but the one behind a car bay is as wide as the bay
MAX_PASSAGE_AREA_M2 = 24.9        # audit: 25
MIN_OUTSIDE_WALL_M = 1.85         # habitable rooms (audit: 1.8)
MAX_SITOUT_AREA_M2 = 14.0
GARDEN_SITOUT_ID = "verandah_by_garden"
MIN_GARDEN_DEPTH_M = 1.5
ROWS_DEPTHS_M = (12.4, 11.2)      # depth of a house of two rows of rooms
MIN_TIP_M = 3.0                   # an end of the plot narrower than this holds no room
MIN_TIP_AREA_M2 = 0.8
MAX_BAY_AREA_M2 = 31.8            # audit: 32
# A car bay may have any outline as long as a car drives straight in from the road.
BAY_CLEAR_WIDTH_M, BAY_CLEAR_LENGTH_M = BAY_CLEAR_SIZE_M[""]
TWO_WHEELER_BAY_M = (1.8, 2.6)    # width and depth the arrangements start a two-wheeler space with
BAND_DEPTHS_M = (5.55, 6.4)       # front row exactly as deep as the car bay in it needs
MAX_DEEP_ARRANGEMENTS = 6
MAX_DEEP_FRONTAGE_M = 12.0        # the "deep" arrangement is for narrow plots only
HOUSE_PROPORTIONS = (1.4, 1.0, 0.75)      # width : depth of a house much smaller than its plot
MIN_SHALLOW_HOUSE_M = 7.6         # ...unless the plot leaves no choice
MIN_CORE_WIDTH_M = 6.5
MIN_ROWS_DEPTH_M = 9.0            # two rows of rooms and a passage do not fit a shallower house
TWO_ROW_DEPTHS_M = (10.4, 9.4, 11.6)      # ...and are comfortable in these
BAY_LENGTHS_M = (PARKING_FIXED_LENGTH_M, 6.4)    # house set back this far behind a car bay in front of it
MIN_ROOM_ANGLE_DEG = 60.5         # habitable rooms and kitchens (audit: 60)
MIN_SIDE_ANGLE_DEG = 30.5         # store, utility, toilet (audit: 30)
MIN_ANY_ANGLE_DEG = 20.5          # passage, sit-out, car bay
MAX_ROOM_OBLIQUE_WALLS = 2        # slanted walls a living space may take over from the plot
MIN_RECTANGULARITY = 0.62         # share of its bounding rectangle a habitable room must fill
SIZE_BIASES = (1.0, 0.85, 1.18, 0.72)     # public rooms relative to private ones
MAX_CARVES = 1800                 # search effort: counted, not timed, so results are repeatable
GIVE_UP_CARVES = 1000             # nothing found by then: a first plan nearly always turns up much earlier
KEEP_PLANS = 16
ENOUGH_CARVES = 600               # ...but look at least this long for something better
# How an attempt changes the turn of its arrangement (see _search)
LAND_COST, BIAS_COST, MIX_COST = 0.25, 0.3, 0.6      # per step down the lists of open land, size biases and mixes
SUCCESS_COST = -0.1
FAILURE_COST = 0.15
HOPELESS_COST = 1.0
_HOPELESS = ("carve", "region", "too-small", "bay-place", "shape:area:parking", "shape:corner:parking", "shape:narrow:parking", "bay-road")
VASTU_WEIGHT = 1.5                # when asked for: worth more than a neater room, less than a missing rule
OPEN_LAND_WEIGHT = 2.0            # filling the plot is the point of this planner
MIN_WALL_PIECE_M = 0.06           # no wall stubs shorter than this

_MIN_CLEAR: Dict[str, float] = {
    "living": 3.0, "dining": 2.4, "kitchen": 2.05, "bedroom": 2.45, "master_bedroom": 2.8, "study": 2.4,
    "toilet": 1.22, "bathroom": 1.22, "store": 0.95, "utility": 1.22, "verandah": 1.0, "pooja": 1.12, "foyer": 1.45,
    "staircase": STAIR_ROOM_WIDTH_M,
}
_MAX_LENGTH_TO_WIDTH = 2.44        # habitable rooms (audit: 2.5)
# The side space a room gives up when its corner is unusable.
_SIDE_SPACE = {
    "living": "verandah", "dining": "utility", "kitchen": "utility", "bedroom": "store",
    "master_bedroom": "store", "study": "store", "parking": "verandah", "foyer": "verandah",
    "staircase": "store",
}


# ─────────────────────────────────────────────
# CUTTING A POLYGON BY AREA
# ─────────────────────────────────────────────

class _Shape:
    """A small polygon as plain points: thousands of cuts per plan are far too many for shapely objects."""

    __slots__ = ("pts", "convex", "area", "bounds")

    def __init__(self, pts: Sequence[Point]):
        self.pts = list(pts)
        n = len(self.pts)
        twice = turn_left = turn_right = 0.0
        for i, (x1, y1) in enumerate(self.pts):
            x0, y0 = self.pts[i - 1]
            x2, y2 = self.pts[(i + 1) % n]
            twice += x0 * y1 - x1 * y0
            cross = (x1 - x0) * (y2 - y1) - (y1 - y0) * (x2 - x1)
            turn_left = max(turn_left, cross)
            turn_right = min(turn_right, cross)
        self.convex = turn_left < 1e-9 or turn_right > -1e-9
        if twice < 0.0:
            self.pts.reverse()
        self.area = 0.5 * abs(twice)
        xs, ys = [q[0] for q in self.pts], [q[1] for q in self.pts]
        self.bounds = (min(xs), min(ys), max(xs), max(ys))

    @classmethod
    def of(cls, poly: Polygon) -> "_Shape":
        return cls([(q[0], q[1]) for q in poly.exterior.coords[:-1]])

    def centroid(self) -> Point:
        twice = cx = cy = 0.0
        ox, oy = self.pts[0]
        for (x0, y0), (x1, y1) in zip(self.pts, self.pts[1:] + self.pts[:1]):
            cross = (x0 - ox) * (y1 - oy) - (x1 - ox) * (y0 - oy)
            twice += cross
            cx += (x0 + x1 - 2.0 * ox) * cross
            cy += (y0 + y1 - 2.0 * oy) * cross
        return (ox + cx / (3.0 * twice), oy + cy / (3.0 * twice)) if abs(twice) > 1e-12 else (ox, oy)

    def polygon(self) -> Polygon:
        return Polygon(self.pts)

    def _half(self, pts: List[Point], i: int, cut: float, sign: float) -> List[Point]:
        out: List[Point] = []
        for k, b in enumerate(pts):
            a = pts[k - 1]
            da, db = sign * (cut - a[i]), sign * (cut - b[i])
            if (da > 0.0 > db) or (da < 0.0 < db):
                t = da / (da - db)
                other = a[1 - i] + t * (b[1 - i] - a[1 - i])
                out.append((cut, other) if i == 0 else (other, cut))
            if db >= 0.0:
                out.append(b)
        return out

    def _simple_strip(self, i: int, a: float, b: float) -> Optional[List[Point]]:
        """Strip of a non-convex outline where each cut line crosses it exactly twice."""
        pts = self.pts
        for cut, sign, needed in ((a, -1.0, a > self.bounds[i]), (b, 1.0, b < self.bounds[i + 2])):
            if not needed:
                continue
            sides = [q[i] - cut for q in pts]
            if any(abs(d) < 1e-9 for d in sides) or sum((d > 0.0) != (sides[k - 1] > 0.0) for k, d in enumerate(sides)) != 2:
                return None           # touches a corner or may fall apart: leave it to shapely
            pts = self._half(pts, i, cut, sign)
        return pts

    def strip(self, axis: str, a: float, b: float) -> Optional["_Shape"]:
        """The part between two cuts, or ``None`` when it is empty or falls apart."""
        i = 0 if axis == "u" else 1
        if self.convex:
            pts = self.pts
            if a > self.bounds[i]:
                pts = self._half(pts, i, a, -1.0)
            if b < self.bounds[i + 2]:
                pts = self._half(pts, i, b, 1.0)
            pts = [q for k, q in enumerate(pts) if abs(q[0] - pts[k - 1][0]) + abs(q[1] - pts[k - 1][1]) > 1e-7]
            if len(pts) < 3:
                return None
        elif (quick := self._simple_strip(i, a, b)) is not None:
            pts = quick
        else:
            x0, y0, x1, y1 = self.bounds
            box = (a, y0 - 1.0, b, y1 + 1.0) if i == 0 else (x0 - 1.0, a, x1 + 1.0, b)
            part = shapely.clip_by_rect(self.polygon(), *box)
            if not isinstance(part, Polygon) or part.is_empty or part.interiors or not part.is_valid:
                return None
            pts = [(q[0], q[1]) for q in part.exterior.coords[:-1]]
        shape = _Shape(pts)
        return shape if shape.area > 1e-3 else None


class _Profile:
    """Cumulative area of a polygon along one axis, and its inverse."""

    def __init__(self, poly: _Shape, axis: str):
        i = 0 if axis == "u" else 1
        pts = [(c[i], c[1 - i]) for c in poly.pts]
        pts.append(pts[0])
        levels = sorted({round(p[0], 9) for p in pts})
        self.lo, self.hi = levels[0], levels[-1]
        self.slabs: List[Tuple[float, float, float, float, float]] = []   # x0, x1, width at x0, width at x1, area before
        total = 0.0
        for x0, x1 in zip(levels, levels[1:]):
            if x1 - x0 < 1e-9:
                continue
            crossing = []
            for (ax, ay), (bx, by) in zip(pts, pts[1:]):
                if min(ax, bx) <= x0 + 1e-9 and max(ax, bx) >= x1 - 1e-9 and abs(bx - ax) > 1e-9:
                    k = (by - ay) / (bx - ax)
                    crossing.append((ay + k * (x0 - ax), ay + k * (x1 - ax)))
            crossing.sort(key=lambda c: c[0] + c[1])
            w0 = sum(b[0] - a[0] for a, b in zip(crossing[::2], crossing[1::2]))
            w1 = sum(b[1] - a[1] for a, b in zip(crossing[::2], crossing[1::2]))
            self.slabs.append((x0, x1, w0, w1, total))
            total += 0.5 * (w0 + w1) * (x1 - x0)
        self.area = total

    def area_to(self, x: float) -> float:
        if x <= self.lo:
            return 0.0
        for x0, x1, w0, w1, before in self.slabs:
            if x <= x1:
                t = x - x0
                return before + w0 * t + 0.5 * (w1 - w0) / (x1 - x0) * t * t
        return self.area

    def position_of(self, area: float) -> float:
        if area <= 0.0:
            return self.lo
        for x0, x1, w0, w1, before in self.slabs:
            need = area - before
            if need <= 0.5 * (w0 + w1) * (x1 - x0) + 1e-12:
                k = 0.5 * (w1 - w0) / (x1 - x0)
                disc = max(0.0, w0 * w0 + 4.0 * k * need)
                root = w0 + disc ** 0.5            # stable form of the quadratic root
                return x0 + (2.0 * need / root if root > 1e-12 else 0.0)
        return self.hi


def _demand(node: Node, areas: Dict[str, float]) -> float:
    if isinstance(node, Leaf):
        return areas.get(node.spec.id, 0.0)
    return sum(_demand(child, areas) for child in node.children)


def _carve(node: Node, poly: _Shape, areas: Dict[str, float], levels: Dict[str, List[float]], out: Dict[str, _Shape]) -> bool:
    """Cut ``poly`` among the tree's rooms in proportion to ``areas``."""
    if isinstance(node, Leaf):
        out[node.spec.id] = poly
        return True
    axis = node.axis
    profile = _Profile(poly, axis)
    fixed = [child.fixed.get(axis) for child in node.children]
    demand = [_demand(child, areas) * k for child, k in zip(node.children, node.scale or [1.0] * len(node.children))]
    if sum(f for f in fixed if f is not None) >= profile.hi - profile.lo:
        return False

    def walk(scale: float) -> List[float]:
        x, cuts = profile.lo, []
        for size, want in zip(fixed, demand):
            x = x + size if size is not None else profile.position_of(profile.area_to(x) + scale * want)
            cuts.append(x)
        return cuts

    flexible = sum(d for f, d in zip(fixed, demand) if f is None)
    if flexible <= 0.0:
        return False
    if any(f is not None for f in fixed):
        # the scale at which the last child ends exactly at the far side
        low, high = 0.0, 1.3 * profile.area / flexible
        for _ in range(16):
            mid = 0.5 * (low + high)
            if walk(mid)[-1] >= profile.hi - (1e-7 if fixed[-1] is None else 0.0):
                high = mid
            else:
                low = mid
        cuts = walk(high)[:-1]
    else:
        cuts = walk(profile.area / flexible)[:-1]
    bounds = [profile.lo]
    own = 0 if axis == "u" else 1
    for i, cut in enumerate(cuts):
        cut = round(cut, SNAP)
        near = min(levels[axis], key=lambda v: abs(v - cut), default=None)
        # a cut close to a corner of the plot moves onto it: cleaner rooms
        if near is not None:
            free = fixed[i] is None and (i + 1 >= len(fixed) or fixed[i + 1] is None)
            # fixed-width strips give way by a few centimetres only
            if abs(near - cut) < (max(levels["snap"][0], MIN_WALL_PIECE_M) if free else MIN_WALL_PIECE_M):
                cut = near
        # nor may a cut leave a stub beside a corner of the piece it divides
        corner = min((q[own] for q in poly.pts), key=lambda v: abs(v - cut))
        if abs(corner - cut) < MIN_WALL_PIECE_M and profile.lo + 0.3 < corner < profile.hi - 0.3:
            cut = corner
        bounds.append(cut)       # not rounded again: a corner is hit exactly or a hairline wall remains
    bounds.append(profile.hi)
    for child, a, b in zip(node.children, bounds, bounds[1:]):
        if b - a < 0.3:
            return False
        first, last = a == bounds[0], b == bounds[-1]
        part = poly.strip(axis, a - 1.0 if first else a, b + 1.0 if last else b)
        if part is None or not _carve(child, part, areas, levels, out):
            return False
    return True


# ─────────────────────────────────────────────
# WALLS OF A CUT PLAN
# ─────────────────────────────────────────────

@dataclass
class _Cell:
    """A room polygon with its walls sorted by direction."""
    spec: RoomSpec
    poly: _Shape
    along_u: List[Tuple[float, float, float, bool]] = field(default_factory=list)   # v, u0, u1, faces the road
    along_v: List[Tuple[float, float, float]] = field(default_factory=list)         # u, v0, v1
    slanted: List[float] = field(default_factory=list)
    angles: List[float] = field(default_factory=list)

    @classmethod
    def of(cls, spec: RoomSpec, poly: _Shape) -> "_Cell":
        pts = poly.pts
        pts = [p for i, p in enumerate(pts) if math.dist(p, pts[i - 1]) > 1e-6]
        # drop points in the middle of a straight wall
        pts = [
            p for i, p in enumerate(pts)
            if abs((p[0] - pts[i - 1][0]) * (pts[(i + 1) % len(pts)][1] - p[1])
                   - (p[1] - pts[i - 1][1]) * (pts[(i + 1) % len(pts)][0] - p[0])) > 1e-7
        ]
        cell = cls(spec, poly)
        n = len(pts)
        for i in range(n):
            (ax, ay), (bx, by) = pts[i], pts[(i + 1) % n]
            if abs(by - ay) < 1e-5:
                cell.along_u.append((ay, min(ax, bx), max(ax, bx), bx > ax))
            elif abs(bx - ax) < 1e-5:
                cell.along_v.append((ax, min(ay, by), max(ay, by)))
            else:
                cell.slanted.append(math.hypot(bx - ax, by - ay))
            px, py = pts[i - 1]
            turn = math.atan2(by - ay, bx - ax) - math.atan2(ay - py, ax - px)
            cell.angles.append((180.0 - math.degrees(turn)) % 360.0)
        return cell


def _overlap(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return min(a[1], b[1]) - max(a[0], b[0])


def _wall_between(a: _Cell, b: _Cell) -> float:
    """Longest straight wall two rooms share."""
    best = 0.0
    for v, lo, hi, _ in a.along_u:
        for w, lo2, hi2, _ in b.along_u:
            if abs(v - w) < 1e-5:
                best = max(best, _overlap((lo, hi), (lo2, hi2)))
    for u, lo, hi in a.along_v:
        for w, lo2, hi2 in b.along_v:
            if abs(u - w) < 1e-5:
                best = max(best, _overlap((lo, hi), (lo2, hi2)))
    return best


def _outside_walls(cell: _Cell, others: Sequence[_Cell]) -> List[Tuple[bool, float]]:
    """(faces the road, length) of every stretch of outside wall."""
    out = [(False, length) for length in cell.slanted]

    def free(lo: float, hi: float, covers: List[Tuple[float, float]], road: bool) -> None:
        pos = lo
        for a, b in sorted(covers):
            if a > pos + 1e-5:
                out.append((road, a - pos))
            pos = max(pos, b)
        if hi > pos + 1e-5:
            out.append((road, hi - pos))

    for v, lo, hi, road in cell.along_u:
        free(lo, hi, [(a, b) for o in others for w, a, b, _ in o.along_u if abs(v - w) < 1e-5 and _overlap((lo, hi), (a, b)) > 1e-5], road)
    for u, lo, hi in cell.along_v:
        free(lo, hi, [(a, b) for o in others for w, a, b in o.along_v if abs(u - w) < 1e-5 and _overlap((lo, hi), (a, b)) > 1e-5], False)
    return out


# ─────────────────────────────────────────────
# ROOM ARRANGEMENTS (CUT ORDER)
# ─────────────────────────────────────────────

@dataclass(frozen=True)
class _Fix:
    """Cut a side space off a room: along ``axis``, before or after it."""
    room_id: str
    axis: str
    before: bool


class _Sizer:
    """Area limits per room at the largest allowed size factor."""

    def __init__(self, factor: float, attached: Sequence[str] = (), bays: Sequence[str] = ()):
        self.factor = factor
        self.attached = frozenset(attached)
        self.behind_bay = frozenset(f"store_by_{rid}" for rid in bays)

    def leaf(self, spec: RoomSpec) -> Leaf:
        program = VARIANT_PROGRAM_SPECS.get(spec.variant) or ROOM_PROGRAM_SPECS.get(spec.type, {"min": spec.min_area_sqm, "preferred_min": spec.min_area_sqm, "preferred_max": spec.min_area_sqm * 1.3, "max": spec.min_area_sqm * 1.6})
        factor = self.factor if spec.type in ENLARGEABLE_ROOM_TYPES and not spec.variant else 1.0
        if spec.type == "parking":
            if spec.variant == TWO_WHEELER:
                width, length = TWO_WHEELER_BAY_M
                return Leaf(spec, lo=program["min"] + 0.1, pref=width * length, hi=program["max"] - 0.1, fixed={"u": width, "v": length})
            return Leaf(spec, lo=15.2, pref=18.0, hi=MAX_BAY_AREA_M2, fixed={"u": PARKING_FIXED_WIDTH_M, "v": PARKING_FIXED_LENGTH_M})
        if spec.type in TOILETS:
            return Leaf(spec, lo=3.5, pref=3.9, hi=5.9)
        hi = program["max"] * factor - 0.05
        if spec.id == GARDEN_SITOUT_ID:
            hi = MAX_SITOUT_AREA_M2
        if "_by_" in spec.id and spec.type in ("store", "utility"):
            hi = MAX_STORE_AREA_M2 if spec.id not in self.behind_bay else MAX_BEHIND_BAY_M2
        lo = min(max(spec.min_area_sqm, program["min"]), hi)
        pref = 0.5 * (program["preferred_min"] + program["preferred_max"])
        pref = min(max(min(pref, SIZE_CEILING_SQM.get(spec.type, pref)), lo), hi)
        return Leaf(spec, lo=lo, pref=pref, hi=hi)


def _side_spec(kind: str, owner: str, corner: bool = False) -> RoomSpec:
    program = ROOM_PROGRAM_SPECS[kind]
    return RoomSpec(
        id=f"{kind}_{'corner' if corner else 'by'}_{owner}", type=kind, zone="public" if kind == "verandah" else "service",
        min_area_sqm=program["min"], max_area_sqm=program["max"] * 1.6,
        min_width_m=0.9, min_length_m=0.9, preferred_aspect_ratio=1.5, max_aspect_ratio=4.0, priority=5,
    )


@dataclass(frozen=True)
class _Style:
    """One way of ordering the cuts."""
    template: str                # rows | cols | spine | deep
    mirror: bool
    hub: bool
    stack: bool
    arrangement: int = 0
    bay: str = "row"             # car bay: "row" among the front rooms | "side" yard | "front" of the house
    band: float = 0.0            # fixed depth of the front row that holds the bay
    deep_bay: bool = False       # something useful behind the car bay
    padded: bool = False         # a store shares the bay of a lone toilet
    extras: bool = False         # utility beside the kitchen
    sitout: bool = False         # a garden sit-out completes a bedroom row that is too short
    wings: bool = False          # toilets at both ends of the bedroom row, bedrooms between them
    turned: bool = False         # bedroom row in the opposite order to the front row
    stairs: str = "row"          # staircase: "row" with the bedrooms | "front" after the kitchen | "bay" behind the car bay


def _without_stairs(prog: _Program) -> _Program:
    """The programme with the staircase taken out of the bedroom rows (it stands elsewhere)."""
    return replace(prog, priv_extra=[s for s in prog.priv_extra if s.type != "staircase"])


def _resize(node: Node, sizer: _Sizer) -> Node:
    """Same tree with this planner's area limits."""
    if isinstance(node, Leaf):
        return node if node.kind == "passage" else replace(sizer.leaf(node.spec), fixed=dict(node.fixed))
    return Split(node.axis, [_resize(c, sizer) for c in node.children], fixed=dict(node.fixed), scale=node.scale)


def _public_columns(prog: _Program, style: _Style, sizer: _Sizer) -> List[Node]:
    beside_living, beside_kitchen = prog._service_extras()
    kitchen = [sizer.leaf(s) for s in prog.kitchen]
    if style.extras and prog.kitchen and not any(s.type == "utility" for s in beside_kitchen):
        beside_kitchen = [_side_spec("utility", prog.kitchen[0].id), *beside_kitchen]
    out: List[Node] = [sizer.leaf(s) for s in (*prog.foyer, *beside_living, *prog.living)]
    if style.hub and prog.dining and kitchen:
        out.append(Split("v", [sizer.leaf(prog.dining[0]), kitchen[0]]))
        out += [sizer.leaf(s) for s in prog.dining[1:]] + kitchen[1:]
        out += [sizer.leaf(s) for s in beside_kitchen]
    else:
        out += [sizer.leaf(s) for s in prog.dining]
        if kitchen and beside_kitchen and len(beside_kitchen) <= 2:
            # small service rooms stand behind the kitchen instead of taking a full-depth strip
            behind = [sizer.leaf(s) for s in beside_kitchen]
            out += kitchen[:-1]
            out.append(Split("v", [kitchen[-1], behind[0] if len(behind) == 1 else Split("u", behind)]))
        else:
            out += kitchen + [sizer.leaf(s) for s in beside_kitchen]
    if style.stairs == "front":
        out += [sizer.leaf(s) for s in prog.stairs]
    return out


def _bay_column(prog: _Program, style: _Style, sizer: _Sizer) -> List[Node]:
    if not prog.parking or style.bay != "row":
        return []
    bay = sizer.leaf(prog.parking[0])
    if not style.deep_bay:
        return [replace(bay, fixed={"u": bay.fixed["u"]})]
    behind = sizer.leaf(prog.stairs[0] if style.stairs == "bay" else _side_spec("store", prog.parking[0].id))
    return [Split("v", [replace(bay, fixed={"v": bay.fixed["v"]}), behind], fixed={"u": bay.fixed["u"]})]


def _winged(cells: List[List[RoomSpec]]) -> Optional[List[List[RoomSpec]]]:
    """Reorder a bedroom row so that it starts and ends with toilets.

    On a plot that narrows towards the rear the ends of the row are pointed:
    fine for a toilet, useless for a bedroom.
    """
    groups: List[List[List[RoomSpec]]] = []        # a bedroom with the toilets behind it, or any other cell
    for cell in cells:
        if cell[0].type in TOILETS and groups and groups[-1][0][0].type in BEDROOMS and len(groups[-1]) == 1:
            groups[-1].append(cell)
        else:
            groups.append([cell])
    last = next((g for g in groups if len(g) == 2), None)
    first = next((g for g in groups if g is not last and g[-1][0].type in TOILETS), None)
    if last is None or first is None:
        return None
    middle = [cell for g in groups if g is not last and g is not first for cell in g]
    return [*reversed(first), *middle, *last]


def _private_row(prog: _Program, style: _Style, sizer: _Sizer) -> List[Node]:
    attached = set(prog.attachments())
    out: List[Node] = []
    cells = prog.private_cells(style.stack)
    if style.stairs == "row" and len(prog.stairs) == 1 and len(cells) > 1:
        # Between two bedrooms, where it also keeps them apart; the pointed ends are for toilets.
        # With one bedroom: opposite the living room, so that the bedroom reaches the small
        # rooms behind the stair and behind the toilet.
        stairs = next(c for c in cells if c[0].type == "staircase")
        cells = [c for c in cells if c is not stairs]
        cells.insert(next((i for i in range(2, len(cells)) if cells[i][0].type in BEDROOMS), 0), stairs)
    if style.wings:
        cells = _winged(cells) or cells
    for cell in cells:
        leaves: List[Node] = [sizer.leaf(s) for s in cell]
        if len(cell) == 1 and cell[0].type in TOILETS and style.padded:
            store = sizer.leaf(_side_spec("store", cell[0].id))
            # attached toilet at the outside wall, common toilet at the passage
            leaves = [store, leaves[0]] if cell[0].id in attached else [leaves[0], store]
        elif cell[0].type == "staircase" and style.padded:
            leaves.append(sizer.leaf(_side_spec("store", cell[0].id)))      # a deep row leaves room behind the stair
        out.append(leaves[0] if len(leaves) == 1 else Split("v", leaves))
    if style.sitout and out:
        out.append(sizer.leaf(_side_spec("verandah", "garden")))
    return out


def _tree(prog: _Program, style: _Style, sizer: _Sizer) -> Optional[Node]:
    public = _public_columns(prog, style, sizer)
    bay = _bay_column(prog, style, sizer)
    if style.stairs != "row":
        prog = _without_stairs(prog)
    if not public:
        return None
    flip = (lambda nodes: list(reversed(nodes))) if style.mirror else list
    band = {"v": style.band} if style.band else {}

    if style.template == "rows":
        private = _private_row(prog, style, sizer)
        front = Split("u", flip([*bay, *public]), fixed=band)
        if not private:
            return front
        if style.turned:
            private.reverse()
        return Split("v", [front, _passage_leaf("v", PASSAGE_WIDTH_M), Split("u", flip(private)) if len(private) > 1 else private[0]])

    if style.template == "spine":
        options = _spine_arrangements(prog, style.stack)
        if style.arrangement >= len(options):
            return None
        left, right = options[style.arrangement]
        hall = Split("u", [
            _resize(_spine_column(left, 1.0, passage_on_right=True), sizer),
            _passage_leaf("u", SPINE_WIDTH_M),
            _resize(_spine_column(right, 1.0, passage_on_right=False), sizer),
        ])
        return Split("v", [Split("u", flip([*bay, *public]), fixed=band), hall])

    if style.template == "deep":
        # narrow plot: living room and car bay across the front, everything else on both
        # sides of a hall behind the living room (dining and kitchen on its far side)
        options = _deep_arrangements(prog, style.stack)
        n_front = len(prog.foyer) + len(prog._service_extras()[0]) + len(prog.living)
        if style.arrangement >= len(options) or not prog.living or not public[n_front:]:
            return None
        with_public, other = options[style.arrangement]
        near = Split("v", [*public[n_front:], *([_resize(_spine_column(with_public, 1.0, passage_on_right=style.mirror), sizer)] if with_public else [])])
        far = _resize(_spine_column(other, 1.0, passage_on_right=not style.mirror), sizer)
        front = [*bay, *public[:n_front]]
        hall = Split("u", flip([far, _passage_leaf("u", SPINE_WIDTH_M), near]))
        return Split("v", [Split("u", flip(front), fixed=band) if len(front) > 1 else replace(front[0], fixed=band), hall])

    # cols: public column | passage | private column, the car bay beside the living room
    options = _cols_arrangements(prog, style.stack)
    beside_living, _ = prog._service_extras()
    n_front = len(prog.foyer) + len(beside_living) + len(prog.living)
    living, rest = public[:n_front], public[n_front:]
    head = Split("u", flip([*bay, *living]), fixed=band) if len(bay) + len(living) > 1 else living[0]
    column: List[Node] = [head, *rest]
    if style.arrangement == 0:
        private: List[Node] = []
        for cell in prog.private_cells(style.stack):
            leaves = [sizer.leaf(s) for s in cell]
            private.append(leaves[0] if len(leaves) == 1 else Split("u", list(reversed(leaves)) if style.mirror else leaves))
    elif style.arrangement <= len(options):
        units, moved = options[style.arrangement - 1]
        private = [_resize(_spine_column(units, 1.0, passage_on_right=style.mirror), sizer)]
        column.append(_resize(_spine_column([moved], 1.0, passage_on_right=not style.mirror), sizer))
    else:
        return None
    if not private:
        return None
    return Split("u", flip([Split("v", column), _passage_leaf("u", PASSAGE_WIDTH_M), Split("v", private) if len(private) > 1 else private[0]]))


def _deep_arrangements(prog: _Program, stack: bool) -> List[Tuple[List[List[_Row]], List[List[_Row]]]]:
    """(units behind dining and kitchen, units on the other side of the hall), best balanced first."""
    public_area = sum(s.min_area_sqm for s in (*prog.dining, *prog.kitchen))
    scored = []
    for narrow in (False, True):
        units = _spine_units(prog, stack, narrow)
        if not units or len(units) > 10 or (narrow and units == _spine_units(prog, stack)):
            continue
        for mask in range((1 << len(units)) - 1):
            near = [u for i, u in enumerate(units) if (mask >> i) & 1]
            far = [u for i, u in enumerate(units) if not (mask >> i) & 1]
            if any(sum(1 for u in column if u[0][0] == "side") > 1 for column in (near, far)):
                continue
            diff = abs(public_area + sum(map(_unit_area, near)) - sum(map(_unit_area, far)))
            scored.append((round(diff, 3), narrow, mask, near, far))
    scored.sort(key=lambda item: item[:3])
    return [(near, far) for *_, near, far in scored[:MAX_DEEP_ARRANGEMENTS]]


def _with_fixes(node: Node, fixes: Dict[str, _Fix], sizer: _Sizer) -> Node:
    if isinstance(node, Leaf):
        fix = fixes.get(node.spec.id)
        if fix is None:
            return node
        side = sizer.leaf(_side_spec(_SIDE_SPACE[node.spec.type], node.spec.id, corner=True))
        # The pair stands where the room stood: a fixed size belongs to the room when
        # the side space is beside it along that axis, else to the pair.
        own = {a: s for a, s in node.fixed.items() if a == fix.axis}
        pair = {a: s for a, s in node.fixed.items() if a != fix.axis}
        room = replace(node, fixed=own)
        return Split(fix.axis, [side, room] if fix.before else [room, side], fixed=pair)
    return Split(node.axis, [_with_fixes(c, fixes, sizer) for c in node.children], fixed=dict(node.fixed), scale=node.scale)


def _bay_options(prog: _Program, template: str) -> List[Tuple[str, float, bool]]:
    """(place of the car bay, fixed depth of its row, side space behind it)."""
    if not prog.parking:
        return [("row", 0.0, False)]
    short, long = BAND_DEPTHS_M
    if template == "deep":
        return [("row", long, False), ("row", short, False), ("front", 0.0, False)]
    return [("side", 0.0, False), ("row", 0.0, False), ("front", 0.0, False), ("row", short, False), ("row", 0.0, True), ("row", long, False)]


def _with_stair_places(
    prog: _Program, template: str, bays: List[Tuple[str, float, bool]],
) -> List[Tuple[float, str, float, bool, str]]:
    """Every car-bay option with the places for the staircase that go with it, and how unusual each is."""
    if not prog.stairs:
        return [(0.4 * i, *bay, "row") for i, bay in enumerate(bays)]
    # At the end of the front row the stair is reached from the passage behind it, so
    # that needs a passage along the whole row.
    places = ("row", "front") if template in ("rows", "cols") else ("row",)
    return [
        (0.4 * i + 0.2 * j, place, band, deep, stairs)
        for i, (place, band, deep) in enumerate(bays)
        for j, stairs in enumerate(("bay",) if deep else places)
    ]


def _cut_groups(node: Node, out: Optional[Dict[str, Split]] = None) -> Dict[str, Split]:
    """The split each room is cut out of."""
    out = {} if out is None else out
    if isinstance(node, Split):
        for child in node.children:
            if isinstance(child, Leaf):
                out[child.spec.id] = node
            else:
                _cut_groups(child, out)
    return out


def _styles(prog: _Program, template: str, mirror: bool, hub: bool) -> Iterator[Tuple[float, _Style]]:
    """Every way of ordering the cuts, with how unusual it is (0 = try it first)."""
    can_stack = bool(prog.attachments()) and len(prog.toilets) > len(prog.attachments())
    bays = _with_stair_places(prog, template, _bay_options(prog, template))
    for s, stack in enumerate((True, False) if can_stack else (False,)):
        if template == "spine":
            arrangements = range(len(_spine_arrangements(prog, stack)))
        elif template == "cols":
            arrangements = range(1 + len(_cols_arrangements(prog, stack)))
        elif template == "deep":
            arrangements = range(len(_deep_arrangements(prog, stack)))
        else:
            arrangements = range(1)
        for arrangement in arrangements:
            for padded in ((True, False) if template == "rows" else (False,)):
                for extras in (False, True):
                    for bay_cost, bay, band, deep_bay, stairs in bays:
                        cost = 0.8 * s + 0.6 * arrangement + bay_cost + (0.0 if padded or template != "rows" else 0.4) + (1.0 if extras else 0.0)
                        style = _Style(template, mirror, hub, stack, arrangement, bay, band, deep_bay, padded, extras, stairs=stairs)
                        yield cost, style
                        if template == "rows" and not deep_bay and len(prog.beds) <= 2:
                            yield cost + 0.3, replace(style, sitout=True)
                        if template == "rows" and not deep_bay and _winged(prog.private_cells(stack)):
                            yield cost + 0.3, replace(style, wings=True)
                        if template == "rows" and (len(prog.beds) == 1 or prog.vastu_axes):
                            # (longer rows have enough other orders: there it only serves Vastu, and must
                            # not use up the search for a plan that fits at all)
                            yield cost + (0.3 if len(prog.beds) == 1 else 1.3), replace(style, turned=True)


# ─────────────────────────────────────────────
# JUDGING A CUT PLAN
# ─────────────────────────────────────────────

@dataclass
class _Plan:
    cells: Dict[str, _Cell]
    score: float
    open_land: float = 0.0


def _least_width(cell: _Cell) -> float:
    """Clear width a room needs: an absolute minimum, and enough for its length."""
    kind = cell.spec.type
    u0, v0, u1, v1 = cell.poly.bounds
    if kind == "staircase":
        return STAIR_ROOM_WIDTH_M
    longest = _MAX_LENGTH_TO_WIDTH if kind in HABITABLE else 2.9 if kind in ("kitchen", "foyer") else 3.4
    if kind == "parking":
        return 1.0
    return max(_MIN_CLEAR.get(kind, 1.0), max(u1 - u0, v1 - v0) / longest)


def bay_size(spec: RoomSpec) -> Tuple[float, float]:
    """Clear width and depth the vehicle of a parking space needs."""
    return BAY_CLEAR_SIZE_M[spec.variant if spec.type == "parking" else ""]


def clear_way_in(cell: _Cell) -> float:
    """Width of the straight strip of a parking space, one vehicle deep, that opens onto the road."""
    width, length = bay_size(cell.spec)
    u0, v0, u1, v1 = cell.poly.bounds
    if v1 - v0 < length:
        return min(width - 0.05, (v1 - v0) / length * (u1 - u0))
    front = cell.poly.strip("v", v0 - 1.0, v0 + length)
    if front is None:
        return 0.0
    road = max((hi - lo for v, lo, hi, faces in cell.along_u if faces and abs(v - v0) < 1e-5), default=0.0)
    return min(road, _clear_edge(front, "right") - _clear_edge(front, "left"))


def _shape_problem(cell: _Cell, leaf_range: Tuple[float, float]) -> Optional[str]:
    """Why a room's outline is unusable (``None`` when it is fine)."""
    kind, area = cell.spec.type, cell.poly.area
    u0, v0, u1, v1 = cell.poly.bounds
    living_space = kind in HABITABLE or kind in ("kitchen", "foyer")
    needed = MIN_ROOM_ANGLE_DEG if living_space else MIN_SIDE_ANGLE_DEG if kind in TOILETS or kind in ("store", "utility", "staircase") else MIN_ANY_ANGLE_DEG
    if min(cell.angles) < needed:
        return "corner"
    pts = cell.poly.pts
    if any(1e-6 < math.dist(p, pts[i - 1]) < MIN_WALL_PIECE_M for i, p in enumerate(pts)):
        return "stub"
    if kind == "passage":
        return "area" if area > MAX_PASSAGE_AREA_M2 else None
    if min(u1 - u0, v1 - v0) < _least_width(cell):
        return "narrow"
    if kind == "parking":
        if area > (VARIANT_PROGRAM_SPECS[TWO_WHEELER]["max"] if cell.spec.variant == TWO_WHEELER else MAX_BAY_AREA_M2):
            return "area"
        return None if clear_way_in(cell) >= bay_size(cell.spec)[0] else "corner"
    if living_space:
        if area < MIN_RECTANGULARITY * (u1 - u0) * (v1 - v0) or len(cell.slanted) > MAX_ROOM_OBLIQUE_WALLS:
            return "corner"
    if kind == "staircase" and max(u1 - u0, v1 - v0) < STAIR_ROOM_LENGTH_M:
        return "area"
    if area < leaf_range[0] * (1.0 if kind in TOILETS else 0.97) or area > leaf_range[1] + 0.04:
        return "area"
    return None


def _corner_fix(cell: _Cell) -> Optional[_Fix]:
    """The cut that takes the odd corner off a room: on the side where the outline is slanted."""
    if cell.spec.type not in _SIDE_SPACE:
        return None
    u0, v0, u1, v1 = cell.poly.bounds
    missing = {}      # area lost to the slant on each side of the bounding rectangle
    third_u, third_v = (u1 - u0) / 3.0, (v1 - v0) / 3.0
    for key, box in {
        ("u", True): (u0, v0, u0 + third_u, v1), ("u", False): (u1 - third_u, v0, u1, v1),
        ("v", False): (u0, v1 - third_v, u1, v1),
    }.items():
        full = (box[2] - box[0]) * (box[3] - box[1])
        index = 0 if key[0] == "u" else 1
        part = cell.poly.strip(key[0], box[index], box[index + 2])
        missing[key] = 1.0 - (part.area if part else 0.0) / full
    if cell.spec.type == "parking":
        missing.pop(("v", False))
    (axis, before), lost = max(missing.items(), key=lambda kv: kv[1])
    return _Fix(cell.spec.id, axis, before) if lost > 0.02 else None


def _rule_problem(cells: Dict[str, _Cell], prog: _Program) -> Optional[str]:
    """Doors, daylight and privacy: the same house rules as the rectangular planner."""
    def wall(a: str, b: str) -> float:
        return _wall_between(cells[a], cells[b]) if a in cells and b in cells else 0.0

    def door(a: str, b: str) -> bool:
        return wall(a, b) >= MIN_DOOR_WALL_M + 0.005

    outside: Dict[str, List[Tuple[bool, float]]] = {}
    for rid, cell in cells.items():
        kind = cell.spec.type
        if kind in HABITABLE or kind in TOILETS or kind in ("kitchen", "foyer", "parking", "verandah"):
            outside[rid] = _outside_walls(cell, [c for other, c in cells.items() if other != rid])

    hosts = (prog.foyer or prog.living) if prog.needs_entrance else []      # none on a floor above
    if hosts and not any(road and length >= prog.entrance_frontage for h in hosts for road, length in outside[h.id]):
        return "entrance"
    for rid, walls in outside.items():
        kind, area = cells[rid].spec.type, cells[rid].poly.area
        if kind in HABITABLE:
            door_at = -1
            if hosts and rid == hosts[0].id:
                road = [i for i, (front, _) in enumerate(walls) if front]
                door_at = max(road, key=lambda i: walls[i][1]) if road else -1
            glass = 0.0
            for i, (_, length) in enumerate(walls):
                room_for = length - 2 * OPENING_CLEARANCE_M
                if i == door_at:
                    room_for -= prog.entrance_width + OPENING_CLEARANCE_M + ENTRANCE_INSET_M
                width = min(room_for, MAX_WINDOW_WALL_SHARE * length)
                glass += width * MAX_WINDOW_HEIGHT_M if width >= MIN_WINDOW_M else 0.0
            if glass < MIN_GLAZING_RATIO * area or sum(length for _, length in walls) < MIN_OUTSIDE_WALL_M:
                return f"daylight:{kind}"
        elif kind == "kitchen" and max((length for _, length in walls), default=0.0) < 1.5:
            return "daylight:kitchen"
        elif kind in TOILETS and max((length for _, length in walls), default=0.0) < 1.25 and wall(rid, PASSAGE_ID) < 0.5:
            return "toilet-vent"
        elif kind == "parking" and not any(road and length >= 2.5 for road, length in walls):
            return "bay-road"
        elif kind == "verandah" and max((length for _, length in walls), default=0.0) < 1.0:
            return "verandah-inside"        # a sit-out has to look out of the house

    passage = PASSAGE_ID in cells
    public = [s.id for s in (*prog.living, *prog.foyer)]
    if passage:
        if prog.living and not door(prog.living[0].id, PASSAGE_ID):
            return "living-passage"
        if any(not door(b.id, PASSAGE_ID) for b in prog.beds):
            return "bedroom-passage"
        if any(not door(s.id, PASSAGE_ID) and not any(door(s.id, p) for p in public) for s in prog.study):
            return "study-access"
    attached = prog.attachments()
    for toilet in prog.toilets:
        partners = [attached[toilet.id]] if toilet.id in attached else [PASSAGE_ID, *public]
        if max(wall(toilet.id, p) for p in partners) < MIN_TOILET_DOOR_WALL_M:
            return "toilet-access"
    if prog.kitchen:
        partners = [prog.dining[0].id] if prog.dining else [*public, PASSAGE_ID]
        if not any(door(prog.kitchen[0].id, p) for p in partners):
            return "kitchen-access"
    if prog.dining and not any(door(prog.dining[0].id, p) for p in (*public, PASSAGE_ID)):
        return "dining-access"
    if prog.foyer and prog.living and not door(prog.foyer[0].id, prog.living[0].id):
        return "foyer-living"
    for stair in prog.stairs:
        if not any(p in cells and _stair_fits(cells[stair.id], cells[p]) for p in (PASSAGE_ID, *public)):
            return "stairs"
    # every small room needs a door to something you may walk through
    through = {"living", "dining", "kitchen", "passage", "foyer", "bedroom", "master_bedroom"}
    for rid, cell in cells.items():
        if cell.spec.type in ("store", "utility", "verandah", "pooja") and not any(
            other.spec.type in DOOR_PARTNERS.get(cell.spec.type, through) and _wall_between(cell, other) >= MIN_DOOR_WALL_M + 0.005
            for oid, other in cells.items() if oid != rid
        ):
            return f"access:{cell.spec.type}"
    return None


def _stair_fits(stair: _Cell, host: _Cell) -> bool:
    """A flight fits the room when you step onto it from ``host`` (see ``layout.stairs``)."""
    for axis, own, other in (("v", stair.along_u, host.along_u), ("u", stair.along_v, host.along_v)):
        i = 0 if axis == "u" else 1
        for level, lo, hi, *_ in own:
            for level2, lo2, hi2, *_ in other:
                if abs(level - level2) > 1e-5 or _overlap((lo, hi), (lo2, hi2)) < MIN_STAIR_OPENING_WALL_M:
                    continue
                inward = 1.0 if 0.5 * (stair.poly.bounds[i] + stair.poly.bounds[i + 2]) > level else -1.0
                far = level + inward * STAIR_ROOM_LENGTH_M
                if not stair.poly.bounds[i] - 1e-6 <= far <= stair.poly.bounds[i + 2] + 1e-6:
                    continue
                slab = stair.poly.strip(axis, min(level, far) - 1e-7, max(level, far) + 1e-7)
                if slab is None:
                    continue
                if axis == "u":         # _clear_edge looks along u: turn the slab
                    slab = _Shape([(y, x) for x, y in slab.pts])
                if _clear_edge(slab, "right") - _clear_edge(slab, "left") >= STAIR_ROOM_WIDTH_M - 1e-6:
                    return True
    return False


def _score(cells: Dict[str, _Cell], leaves: Dict[str, Leaf], prog: _Program) -> float:
    """Lower is better: odd outlines, long rooms, poor adjacency, much passage."""
    total = 0.0
    for rid, cell in cells.items():
        u0, v0, u1, v1 = cell.poly.bounds
        ratio = max(u1 - u0, v1 - v0) / max(1e-6, min(u1 - u0, v1 - v0))
        if cell.spec.type in HABITABLE or cell.spec.type == "kitchen":
            fill = cell.poly.area / ((u1 - u0) * (v1 - v0))
            total += 2.5 * (1.0 - fill) + 0.35 * max(0.0, ratio - 1.3) ** 2
            total += 0.25 * abs(cell.poly.area - leaves[rid].pref) / leaves[rid].pref
        elif cell.spec.type in ("store", "utility", "verandah") and ("_by_" in rid or "_corner_" in rid):
            total += 0.12 * cell.poly.area
    total /= max(1, len(cells))
    footprint = sum(c.poly.area for c in cells.values())
    passage = cells[PASSAGE_ID].poly.area if PASSAGE_ID in cells else 0.0
    adjacency = evaluate_adjacency({rid: c.spec.type for rid, c in cells.items()}, lambda a, b: _wall_between(cells[a], cells[b]))[0]
    score = total + 1.5 * passage / footprint + 1.2 * (1.0 - adjacency)
    if prog.parking and prog.living:
        bay = cells.get(prog.parking[0].id)
        if bay and _wall_between(bay, cells[prog.living[0].id]) < MIN_DOOR_WALL_M:
            score += 1.5            # arriving by car should lead into the living room: worth more than filling the plot
    if prog.vastu_axes:
        score += VASTU_WEIGHT * (1.0 - _vastu(cells, prog.vastu_axes))
    return score


def _vastu(cells: Dict[str, _Cell], axes: Tuple[Point, Point]) -> float:
    (ux, uy), (vx, vy) = axes
    corners = [(u * ux + v * vx, u * uy + v * vy) for cell in cells.values() for u, v in cell.poly.pts]
    house = (min(x for x, _ in corners), min(y for _, y in corners), max(x for x, _ in corners), max(y for _, y in corners))
    middles = []
    for cell in cells.values():
        u, v = cell.poly.centroid()
        middles.append((cell.spec.type, (u * ux + v * vx, u * uy + v * vy)))
    return vastu_score(middles, house)


def _passes_exact(plan: _Plan) -> bool:
    """The costlier shape measures the audit uses, for the finalists only."""
    for cell in plan.cells.values():
        kind = cell.spec.type
        if kind in ("passage", "parking"):
            continue
        clear, poly = _MIN_CLEAR.get(kind, 1.0), cell.poly.polygon()
        if min_dimension(poly) < clear:
            return False
        if kind in HABITABLE:
            if not contains_circle(poly, clear) or aspect_ratio(poly) > 2.48:
                return False
        elif aspect_ratio(poly) > (2.95 if kind in ("kitchen", "foyer") else 3.45):
            return False
    return True


# ─────────────────────────────────────────────
# SEARCH
# ─────────────────────────────────────────────

@dataclass(frozen=True)
class _Land:
    """Where the land the programme cannot fill is left open."""
    side: str = ""               # "" rear only | "left" | "right": also a yard along that side
    deeper: float = 1.0          # house depth relative to the shallowest one that holds the programme
    front: float = 0.0           # house stands this far behind the road (car bay in front of it)
    depth: float = 0.0           # house at most this deep, garden behind it
    tips: bool = False           # pointed ends of the plot, too narrow for any room, stay garden
    core: bool = False           # house only where the plot is deep enough for it (the stem of a T)


REAR_ONLY = _Land()
SIDE_YARDS = tuple(_Land(side, deeper) for deeper in (1.3, 1.7, 2.3) for side in ("left", "right"))


def _without_tips(plot: _Shape) -> _Shape:
    """The plot without its pointed ends: the parts less than ``MIN_TIP_M`` deep or wide."""
    out = plot
    for axis in ("u", "v"):
        profile = _Profile(out, axis)
        lo, hi = profile.lo, profile.hi
        for x0, x1, w0, w1, _ in profile.slabs:              # from the near end inwards
            if min(w0, w1) >= MIN_TIP_M or w1 <= w0:
                break
            lo = x1 if w1 < MIN_TIP_M else x0 + (MIN_TIP_M - w0) / (w1 - w0) * (x1 - x0)
        for x0, x1, w0, w1, _ in reversed(profile.slabs):    # and from the far end
            if min(w0, w1) >= MIN_TIP_M or w0 <= w1:
                break
            hi = x0 if w0 < MIN_TIP_M else x1 - (MIN_TIP_M - w1) / (w0 - w1) * (x1 - x0)
        if axis == "v":
            lo = profile.lo          # the road side always belongs to the house
        if (lo > profile.lo or hi < profile.hi) and hi - lo > 3.0:
            part = out.strip(axis, lo if lo > profile.lo else lo - 1.0, hi if hi < profile.hi else hi + 1.0)
            out = part if part is not None else out
    return out


def _core(plot: _Shape) -> Optional[Tuple[float, float]]:
    """The widest stretch along the road where the plot is deep enough for two rows of rooms.

    ``None`` when that is (nearly) everywhere or nowhere.
    """
    profile = _Profile(plot, "u")
    best: Optional[Tuple[float, float]] = None
    start: Optional[float] = None
    for x0, x1, d0, d1, _ in profile.slabs:
        if min(d0, d1) >= MIN_ROWS_DEPTH_M:
            start = x0 if start is None else start
            if best is None or x1 - start > best[1] - best[0]:
                best = (start, x1)
        else:
            start = None
    if best is None or best[1] - best[0] < MIN_CORE_WIDTH_M or profile.hi - profile.lo - (best[1] - best[0]) < 1.0:
        return None
    return best


def _lands(plot: _Shape, style: _Style, roomy: bool, capacity: float) -> List[_Land]:
    """The ways to leave land open that make sense for a style."""
    lands = _open_sides(plot, style, roomy, capacity)
    if style.template == "rows" and plot.bounds[3] - plot.bounds[1] > ROWS_DEPTHS_M[0] + MIN_GARDEN_DEPTH_M:
        # Two rows of rooms and a passage make a house of a certain depth; where the plot runs
        # on behind it (a peak, a long tail) deeper bedrooms would only be too narrow.
        behind = lands[0].front
        lands[1:1] = [replace(lands[0], depth=behind + d) for d in ROWS_DEPTHS_M]
    if roomy and style.template == "rows" and _core(plot) is not None:
        fronts = BAY_LENGTHS_M[:1] if style.bay == "front" else (0.0,)
        near = ("right" if style.mirror else "left") if style.bay == "side" else ""
        lands[1:1] = [_Land(near, 1.0, f, core=True) for f in fronts]
    if _without_tips(plot).area > plot.area - MIN_TIP_AREA_M2:
        return lands
    out: List[_Land] = []
    for land in lands:
        out += [land, replace(land, tips=True)] if len(out) < 6 else [land]
    return out


def _front_lines(plot: _Shape) -> List[float]:
    """How far behind the road a house with the car bay in front of it may start."""
    v0 = plot.bounds[1]
    corners = sorted({round(y - v0, SNAP) for _, y in plot.pts if 5.1 <= y - v0 <= 7.4})
    return [*corners, *BAY_LENGTHS_M]


def _open_sides(plot: _Shape, style: _Style, roomy: bool, capacity: float) -> List[_Land]:
    # On a plot far bigger than the house, multiples of the shallowest house are all too
    # shallow: aim at normal house proportions instead.
    proportions: List[float] = []
    if plot.area > 2.5 * capacity:
        profile = _Profile(plot, "v")
        shallow = profile.position_of(capacity) - profile.lo
        proportions = [
            round(depth / shallow, 3) for depth in ((capacity / ratio) ** 0.5 for ratio in HOUSE_PROPORTIONS) if depth > 1.1 * shallow
        ]
    deep: List[_Land] = []
    if style.template == "rows" and style.bay != "side" and roomy:
        # A small programme across the whole width of a wide plot makes a house too shallow for
        # two rows of rooms: give it the depth it needs and leave open land beside it.
        profile = _Profile(plot, "v")
        for front in _front_lines(plot)[:2] if style.bay == "front" else [0.0]:
            start = profile.lo + front
            shallow = profile.position_of(capacity + profile.area_to(start)) - start
            if not 0.5 < shallow < MIN_ROWS_DEPTH_M:
                continue
            room = profile.hi - start
            depths = [d for d in TWO_ROW_DEPTHS_M if d <= room + 0.5] or ([room] if room >= MIN_SHALLOW_HOUSE_M else [])
            deep += [_Land(side, round(depth / shallow, 3), front) for depth in depths for side in ("left", "right")]
    if style.bay == "side":
        near = "right" if style.mirror else "left"        # the yard is on the living room's side
        return [_Land(near, deeper) for deeper in (*proportions, 1.0, 1.35, 1.8, 2.4)]
    if style.bay == "front":
        fronts = _front_lines(plot)
        return deep + [_Land("", 1.0, f) for f in fronts] + (
            [_Land(side, deeper, f) for f in fronts[:2] for deeper in (1.35, 1.9) for side in ("left", "right")] if roomy else []
        )
    well_shaped = [_Land(side, deeper) for deeper in proportions for side in ("left", "right")]
    return [*well_shaped, *deep, REAR_ONLY, *SIDE_YARDS] if roomy else [REAR_ONLY]


def _house_region(plot: _Shape, capacity: float, land: _Land, yard: float) -> Optional[_Shape]:
    """The whole plot, or the part of it the programme can fill.

    ``yard`` is the least width of the side yard (a car bay stands in it).
    """
    house: Optional[_Shape] = _without_tips(plot) if land.tips else plot
    if land.core:
        stretch = _core(plot)
        house = house.strip("u", *stretch) if stretch is not None and house is not None else None
        if house is None:
            return None
    if land.front:
        house = house.strip("v", round(plot.bounds[1] + land.front, SNAP), plot.bounds[3] + 1.0)
    if house is not None and yard:
        # the yard is measured where the car stands: along the first metres behind the road
        front = plot.strip("v", plot.bounds[1] - 1.0, plot.bounds[1] + PARKING_FIXED_LENGTH_M)
        if front is None:
            return None
        edge = _clear_edge(front, land.side)
        if land.side == "right":
            house = house.strip("u", house.bounds[0] - 1.0, round(edge - yard, SNAP))
        else:
            house = house.strip("u", round(edge + yard, SNAP), house.bounds[2] + 1.0)
    if house is not None and land.depth and house.bounds[3] - plot.bounds[1] > land.depth + 0.5:
        house = house.strip("v", house.bounds[1] - 1.0, round(plot.bounds[1] + land.depth, SNAP))
    if house is None or house.area <= capacity:
        return house
    profile = _Profile(house, "v")
    cut = profile.position_of(capacity)
    if land.side:
        cut = min(profile.hi, profile.lo + (cut - profile.lo) * land.deeper)
    if profile.hi - cut < MIN_GARDEN_DEPTH_M:
        cut = profile.hi if land.side else profile.hi - MIN_GARDEN_DEPTH_M
    if cut < profile.hi:
        house = house.strip("v", profile.lo - 1.0, round(cut, SNAP))
    if house is not None and land.side and house.area > capacity:
        across = _Profile(house, "u")
        if land.side == "right":
            house = house.strip("u", across.lo - 1.0, round(across.position_of(capacity), SNAP))
        else:
            house = house.strip("u", round(across.position_of(across.area - capacity), SNAP), across.hi + 1.0)
    return house


def _clear_edge(shape: _Shape, side: str) -> float:
    """How far a rectangle over the whole depth of ``shape`` can reach to that side."""
    middle = 0.5 * (shape.bounds[1] + shape.bounds[3])
    pts = shape.pts
    reach: List[float] = []
    for level in (shape.bounds[1] + 1e-6, middle, shape.bounds[3] - 1e-6, *(y + d for _, y in pts for d in (-1e-6, 1e-6))):
        if not shape.bounds[1] < level < shape.bounds[3]:
            continue
        xs = [a[0] + (level - a[1]) / (b[1] - a[1]) * (b[0] - a[0]) for a, b in zip(pts, pts[1:] + pts[:1]) if (a[1] - level) * (b[1] - level) < 0]
        if xs:
            reach.append(max(xs) if side == "right" else min(xs))
    return (min(reach) if side == "right" else max(reach)) if reach else shape.bounds[2 if side == "right" else 0]


def _place_bay(plot: _Shape, house: _Shape, living: Optional[_Shape], style: _Style, land: _Land) -> Optional[_Shape]:
    """Car bay on the road, in the side yard or in front of the house."""
    road = plot.bounds[1]
    options: List[Tuple[float, float, float, float]] = []
    if style.bay == "side":
        u = house.bounds[2] if land.side == "right" else house.bounds[0] - PARKING_FIXED_WIDTH_M
        options.append((u, road, u + PARKING_FIXED_WIDTH_M, road + PARKING_FIXED_LENGTH_M))
    elif living is not None:
        depth = house.bounds[1] - road
        # rounded down: the bay must stay under its largest allowed area
        width = min(PARKING_FIXED_WIDTH_M, math.floor(1000.0 * MAX_BAY_AREA_M2 / depth - 1.0) / 1000.0)
        a, _, b, _ = living.bounds
        outer, inner = (b - width, a) if style.mirror else (a, b - width)
        shift = width - MIN_DOOR_WALL_M - 0.05     # may stand partly beside the living room
        front = plot.strip("v", road - 1.0, road + depth)
        for u in (outer, inner, outer + (shift if style.mirror else -shift), inner - (shift if style.mirror else -shift)):
            options.append((u, road, u + width, road + depth))
        # slid along until it stands on the plot, as long as a door to the living room remains
        for u in (outer, inner) if front is not None else ():
            u = min(max(u, _clear_edge(front, "left") + 0.001), _clear_edge(front, "right") - width - 0.001)
            if min(b, u + width) - max(a, u) >= MIN_DOOR_WALL_M + 0.03:
                options.append((u, road, u + width, road + depth))
    for u0, v0, u1, v1 in options:
        u0, u1 = round(u0, SNAP), round(u1, SNAP)
        rect = _Shape([(u0, v0), (u1, v0), (u1, v1), (u0, v1)])
        # (across first: a notch in the road side would split a slice along the road)
        inside = plot.strip("u", u0, u1)
        inside = inside.strip("v", v0 - 1.0, v1) if inside is not None else None
        # all of it on the plot: then its front edge is the plot's road edge
        if inside is not None and inside.area >= rect.area - 0.02:
            return rect
    return None


def _try_style(
    plot: _Shape, prog: _Program, style: _Style, sizer: _Sizer, bias: float, snap: float, fill: float, land: _Land,
    reasons: Dict[str, int], work: List[int],
) -> Optional[_Plan]:
    base = _tree(prog, style, sizer)
    if base is None:
        return None
    private_ids = {s.id for s in (*prog.beds, *prog.study, *prog.priv_extra)}
    fixes: Dict[str, _Fix] = {}
    boost: Dict[str, float] = {}
    repairs = 0
    passage_area: Optional[float] = None
    for _ in range(MAX_CORNER_FIXES + MAX_REPAIRS + 1):
        tree = _with_fixes(base, fixes, sizer)
        leaves = {leaf.spec.id: leaf for leaf in _leaves(tree)}
        groups = _cut_groups(tree)
        rooms = [leaf for leaf in leaves.values() if leaf.kind == "room" and leaf.spec.type != "parking"]
        bay_area = sum(leaf.pref for leaf in leaves.values() if leaf.spec.type == "parking")
        rounds = CARVE_ROUNDS if passage_area is None else 1      # known well enough after the first tries
        if passage_area is None:
            passage_area = 11.0 if PASSAGE_ID in leaves else 0.0
        areas: Dict[str, float] = {}
        cells: Dict[str, _Shape] = {}
        for _round in range(rounds):
            work[0] += 1
            most = sum(leaf.hi for leaf in rooms) * fill + passage_area + bay_area
            house = _house_region(plot, most, land, PARKING_FIXED_WIDTH_M if style.bay == "side" else 0.0)
            if house is None:
                reasons["region"] = reasons.get("region", 0) + 1
                return None
            shared = _allocate(rooms, house.area - passage_area - bay_area)
            if shared is None:
                reasons["too-small"] = reasons.get("too-small", 0) + 1
                return None
            if bias != 1.0:
                for leaf in rooms:
                    k = 1.0 if leaf.spec.type in TOILETS else (1.0 / bias if leaf.spec.id in private_ids else bias)
                    shared[leaf.spec.id] = min(leaf.hi, max(leaf.lo, shared[leaf.spec.id] * k))
            for rid, k in boost.items():
                if rid in shared:
                    shared[rid] *= k
            areas = {**shared, PASSAGE_ID: passage_area, **{s.id: bay_area for s in prog.parking}}
            corners = house.pts
            levels = {"u": sorted({c[0] for c in corners}), "v": sorted({c[1] for c in corners}), "snap": [snap]}
            cells = {}
            if not _carve(tree, house, areas, levels, cells):
                reasons["carve"] = reasons.get("carve", 0) + 1
                return None
            if PASSAGE_ID in cells:
                passage_area = cells[PASSAGE_ID].area
            bay_area = sum(cells[s.id].area for s in prog.parking if s.id in cells)
        built = {rid: _Cell.of(leaves[rid].spec, poly) for rid, poly in cells.items()}
        bay_shape: Optional[_Shape] = None
        if prog.parking and style.bay != "row":
            spec = prog.parking[0]
            bay_shape = _place_bay(plot, house, cells.get(prog.living[0].id) if prog.living else None, style, land)
            if bay_shape is None:
                reasons["bay-place"] = reasons.get("bay-place", 0) + 1
                return None
            built[spec.id] = _Cell.of(spec, bay_shape)
            leaves[spec.id] = sizer.leaf(spec)

        fix = None
        grown: Dict[str, float] = {}
        for rid, cell in built.items():
            problem = _shape_problem(cell, (leaves[rid].lo, leaves[rid].hi))
            if problem is None:
                continue
            if problem == "corner" and rid not in fixes and len(fixes) < MAX_CORNER_FIXES:
                fix = _corner_fix(cell)
            if problem == "corner" and fix is None and rid in fixes:
                # the side space is still too small to take the whole odd corner
                side = f"{_SIDE_SPACE[cell.spec.type]}_corner_{rid}"
                if side in leaves and boost.get(side, 1.0) < 6.0 and built[side].poly.area * 1.4 <= leaves[side].hi:
                    grown[side] = boost.get(side, 1.0) * 1.4
                    continue
            if problem in ("narrow", "area", "stub") and cell.spec.type not in ("parking", "passage"):
                # wrong size: change this room's share of the plot and cut again
                u0, v0, u1, v1 = cell.poly.bounds
                targets = [rid]
                if problem == "narrow":
                    k = 1.03 * _least_width(cell) / min(u1 - u0, v1 - v0)
                    group = groups.get(rid)
                    thin = "u" if u1 - u0 < v1 - v0 else "v"
                    if group is not None and group.axis != thin:
                        # the whole row (or column) is too shallow: a bigger share for this
                        # room alone would only make it longer
                        if group.fixed.get(thin) is None:
                            targets = [leaf.spec.id for leaf in _leaves(group) if leaf.kind == "room" and leaf.spec.type != "parking"]
                        else:
                            k = 1.0 / k
                elif problem == "stub":
                    k = 1.05            # any other size moves the cut away from the corner it just misses
                elif cell.poly.area > leaves[rid].hi:
                    k = leaves[rid].hi * 0.98 / cell.poly.area
                else:
                    k = leaves[rid].lo * 1.02 / cell.poly.area
                if all(0.4 < boost.get(t, 1.0) * k < 2.2 for t in targets):
                    for t in targets:
                        total = boost.get(t, 1.0) * k
                        grown[t] = max(total, grown.get(t, 0.0)) if k > 1.0 else grown.get(t, total)
                    continue
            if fix is None:
                key = f"shape:{problem}:{cell.spec.type}"
                reasons[key] = reasons.get(key, 0) + 1
                return None
            break
        if fix is not None:
            fixes[fix.room_id] = fix
            continue
        if grown:
            boost.update(grown)
            repairs += 1
            if repairs > MAX_REPAIRS:
                key = "unrepairable:" + ",".join(sorted({built[r].spec.type for r in grown}))
                reasons[key] = reasons.get(key, 0) + 1
                return None
            continue
        problem = _rule_problem(built, prog)
        if problem is not None:
            reasons[problem] = reasons.get(problem, 0) + 1
            return None
        score = _score(built, leaves, prog)
        open_share = 1.0 - (house.area + (bay_shape.area if bay_shape else 0.0)) / plot.area
        return _Plan(built, score + OPEN_LAND_WEIGHT * open_share, open_share)
    return None


def _search(plot: _Shape, prog: _Program, template: str, mirror: bool, hub: bool, factor: float, effort: float = 1.0) -> Optional[_Plan]:
    sizer = _Sizer(factor, tuple(prog.attachments()), [s.id for s in prog.parking])
    plans: List[_Plan] = []
    reasons: Dict[str, int] = {}
    work = [0]
    most = sum(leaf.hi for leaf in _leaves(_tree(prog, next(_styles(prog, template, mirror, hub))[1], sizer) or Split("u", [])))
    roomy = plot.area > most
    # How much of the programme's largest size to use, and how eagerly cuts move onto plot corners.
    # Smaller sizes only matter where they leave land open; the larger the plot, the earlier they are tried.
    spare = plot.area / most
    smaller = 1.0 if spare > 2.5 else 2.0 if spare > 1.6 else 5.0
    if len(prog.beds) == 1 and roomy:
        smaller = 0.5           # few rooms: at their largest they are too long for their rows
    mixes = [(0.0, 0.0, 0.97), (2.5, 0.9, 0.97)] + [
        (cost, 0.0, fill) for cost, fill in ((smaller, 0.85), (min(2.0 * smaller, 7.5), 0.72)) if plot.area > 0.9 * most * fill
    ]
    # Each arrangement has its own list of open land and size mixes, the most promising first.
    # The arrangement whose turn it is has the lowest cost so far: failing on something no change of
    # sizes will cure moves it back a lot, a near miss only a little, a plan moves it forward.
    queue = []
    for i, (cost, style) in enumerate(_styles(prog, template, mirror, hub)):
        options = sorted(
            (LAND_COST * j + BIAS_COST * k + MIX_COST * extra, j, k, m, land, bias, snap, fill)
            for j, land in enumerate(_lands(plot, style, roomy, most))
            for k, bias in enumerate(SIZE_BIASES)
            for m, (extra, snap, fill) in enumerate(mixes)
        )
        queue.append((cost + options[0][0], i, 0, cost, style, options))
    heapq.heapify(queue)
    while queue:
        if work[0] >= MAX_CARVES * effort or (not plans and work[0] >= GIVE_UP_CARVES) or (len(plans) >= KEEP_PLANS and work[0] >= ENOUGH_CARVES * effort):
            break
        _, i, turn, cost, style, options = heapq.heappop(queue)
        *_, land, bias, snap, fill = options[turn]
        before = dict(reasons)
        plan = _try_style(plot, prog, style, sizer, bias, snap, fill, land, reasons, work)
        if plan is not None and not _passes_exact(plan):
            plan = None
            reasons["proportions"] = reasons.get("proportions", 0) + 1
        if plan is not None:
            plans.append(plan)
            cost += SUCCESS_COST
        else:
            why = next((r for r, n in reasons.items() if before.get(r) != n), "")
            cost += HOPELESS_COST if why.startswith(_HOPELESS) else FAILURE_COST
        if turn + 1 < len(options):
            heapq.heappush(queue, (cost + options[turn + 1][0], i, turn + 1, cost, style, options))
    plans.sort(key=lambda p: p.score)
    best = plans[0] if plans else None
    if best is None:
        logger.info("Plot BSP %s: no plan; %s", template, dict(sorted(reasons.items(), key=lambda kv: -kv[1])[:8]))
    return best


# ─────────────────────────────────────────────
# PUBLIC ENTRY POINT
# ─────────────────────────────────────────────

def generate(
    inner_polygon: Polygon,
    specs: List[RoomSpec],
    rng: random.Random,
    facing: str = "north",
    variation: str = "fill_rows",
    road_side: str = "front",
    entrance_width: float = 1.2,
    spaciousness: str = "fill",
    with_bay: bool = True,
    effort: float = 1.0,
    vastu: bool = False,
) -> Dict:
    """Divide the whole buildable polygon into rooms (see module docstring).

    ``with_bay=False`` leaves out a requested car bay: for plots where no
    arrangement at all has room for one.

    ``effort`` scales the amount of searching (retries use less).
    ``vastu`` prefers plans whose rooms stand in their Vastu directions.

    Deterministic; ``rng`` is accepted for interface parity.  Returns the
    BSP-compatible result dict used by the rest of the pipeline.
    """
    del rng
    template = "deep" if "deep" in variation else "spine" if "spine" in variation else "cols" if "cols" in variation else "rows"
    mirror, hub = variation.endswith("_mirror"), "hub" in variation
    origin, u_hat, v_hat = road_frame(inner_polygon, facing=facing, road_side=road_side)
    plot = _largest_polygon(to_uv(inner_polygon, origin, u_hat, v_hat))
    if plot is None or plot.is_empty:
        raise PlanningError("plot polygon is empty")
    shape = _Shape([(round(x, 6), round(y, 6)) for x, y in plot.exterior.coords[:-1]])

    factor = SPACIOUSNESS_FACTORS.get(spaciousness, 1.0)
    chosen = [s for s in specs if with_bay or s.type != "parking"]
    omitted = [s for s in specs if s not in chosen]
    prog = _Program.from_specs(chosen)
    prog.vastu_axes = (u_hat, v_hat) if vastu else None
    prog.entrance_width = entrance_width
    prog.entrance_frontage = max(MIN_ENTRANCE_FRONTAGE_M, entrance_width + ENTRANCE_CLEARANCE_M)
    if template == "spine" and len(prog.beds) < 2:
        raise PlanningError("the spine template needs two bedrooms")
    if template == "rows" and hub and not (prog.dining and prog.kitchen):
        raise PlanningError("without a dining room this is the plain rows arrangement")
    if template == "deep" and shape.bounds[2] - shape.bounds[0] > MAX_DEEP_FRONTAGE_M:
        raise PlanningError("the deep template is for narrow plots")
    plan = _search(shape, prog, template, mirror, hub, factor, effort)
    if plan is None:
        raise PlanningError(f"no valid plot-filling {template} plan for this plot")

    return as_result(plan, specs, (origin, u_hat, v_hat), variation, spaciousness, [s.id for s in omitted])


def as_result(plan: _Plan, specs: Sequence[RoomSpec], frame: Frame, variation: str, spaciousness: str, omitted: Sequence[str] = ()) -> Dict:
    """The plan in the form all planners return, back in the coordinates of the plot."""
    origin, u_hat, v_hat = frame
    room_leaves: Dict[str, BSPNode] = {}
    zone_parts: Dict[str, List[Polygon]] = {}
    for rid, cell in plan.cells.items():
        poly = orient(to_xy(cell.poly.polygon(), origin, u_hat, v_hat), 1.0)
        room_leaves[rid] = BSPNode(polygon=poly, room=cell.spec)
        zone_parts.setdefault(cell.spec.zone, []).append(poly)
    footprint_uv = unary_union([shapely.set_precision(c.poly.polygon(), 1e-6) for c in plan.cells.values()])
    if not isinstance(footprint_uv, Polygon) or footprint_uv.interiors:
        raise PlanningError("could not assemble a connected footprint")
    requested = {s.id for s in specs}
    return {
        "strategy": "plot_bsp",
        "variation": variation,
        "spaciousness": spaciousness,
        "zone_polygons": {z: ensure_valid(unary_union(parts)) for z, parts in zone_parts.items()},
        "room_leaves": room_leaves,
        "dead_polygons": [],
        "unplaced_rooms": [s for s in specs if s.id not in room_leaves],
        "omitted_optional_rooms": list(omitted),
        "added_rooms": sorted(rid for rid in room_leaves if rid not in requested and rid != PASSAGE_ID),
        "corridors": [],
        "corridor_polygons": [],
        "footprint_polygon": orient(to_xy(footprint_uv.simplify(1e-6), origin, u_hat, v_hat), 1.0),
        "parking_handled_internally": True,
    }

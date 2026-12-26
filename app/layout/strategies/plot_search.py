"""
Plot-filling BSP by improvement: for plots and programmes the fixed arrangements cannot do.

``plot_bsp`` tries a list of known arrangements and drops a plan at the first broken rule.
On a really uneven plot, or with many extra rooms, hardly any arrangement works as it is.
Here the same kind of plan (straight cuts dividing the whole plot) is *improved* instead:

* every plan gets a number that says how far it is from a sound one (each broken house rule
  counts by how badly it is broken) and how good it is otherwise;
* small changes are tried on the cuts: a room grows or shrinks, two rooms change places, a
  room moves beside another one, a cut turns, an odd corner becomes a store or garden;
* changes for the better are kept, and at first some for the worse, so that the search does
  not get stuck (simulated annealing).

Land the rooms cannot use is part of the cuts as well: pieces of garden, which may lie where
the plot is awkward (a tip, a notch, a wing) and give the rooms beside them daylight.

The effort is counted, not timed, and the random numbers have a fixed seed: the same request
gives the same plans.  Only when the computer is so slow that the request would run into its
time limit (``deadline``) the search ends early with what it has.
"""
from __future__ import annotations

import logging
import math
import random
import time
from collections import defaultdict
from dataclasses import dataclass, field, replace
from itertools import accumulate
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Set, Tuple, Union

import shapely
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

from ...config import DOOR_PARTNERS, SIZE_CEILING_SQM, SPACIOUSNESS_FACTORS, TWO_WHEELER
from ..adjacency_rules import evaluate_adjacency
from ..bsp import RoomSpec
from ..ground import MIN_VISIBLE_CHANGE, ground_by_use, visible_change
from ..entrance import _road_side_boundary, _shared_road_length
from ..frame import road_frame, to_uv, to_xy
from ..stairs import STAIR_ROOM_LENGTH_M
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
    _largest_polygon,
    _Program,
)
from .plot_bsp import (
    MAX_PASSAGE_AREA_M2,
    MAX_ROOM_OBLIQUE_WALLS,
    MIN_ANY_ANGLE_DEG,
    MIN_OUTSIDE_WALL_M,
    MIN_RECTANGULARITY,
    MIN_ROOM_ANGLE_DEG,
    MIN_SIDE_ANGLE_DEG,
    MIN_WALL_PIECE_M,
    SNAP,
    VASTU_WEIGHT,
    _Cell,
    _least_width,
    _passes_exact,
    _Plan,
    _Profile,
    _Shape,
    _side_spec,
    _SIDE_SPACE,
    _Sizer,
    _stair_fits,
    _Style,
    _styles,
    _tree,
    _vastu,
    _wall_between,
    as_result,
    bay_size,
    clear_way_in,
)

logger = logging.getLogger(__name__)

Tree = Union[str, list]           # a room id, or [axis, part, part, ...]
# (axis, level, beyond): the passage runs along the edge of a notch, just before or just beyond ``level``
Hall = Tuple[str, float, bool]

GARDEN = "garden_"
PARTS = "P"           # root of a tree that divides several separate pieces of land (see ``infill``)
MAX_GARDENS = 4
MAX_ADDED_ROOMS = 3
SMALL_ROOMS = frozenset({"store", "utility", "pooja", "verandah", "foyer"})
# A broken rule always costs at least this much more than any nicety is worth.
RULE_WEIGHT = 4.0
HALL_AT_NOTCH = 0.5               # share of the first plans on a notched plot with the passage along the notch
STEP = 0.3                        # the least a broken rule counts
OPEN_LAND_COST = 2.2
ADJACENCY_COST = 1.7
EDGE_COST = 0.25                  # a jagged house has long outside walls
BAY_AWAY_COST = 1.3               # car bay that does not lead into the living room: nearly a broken rule
OVERSIZE_COST = 1.0               # per times a living, dining or kitchen is over its usual most

SEED = 20240
MIN_OPTIONS = 3                   # different plans; with fewer the search runs a second time
ENOUGH_PLANS = 10                 # to choose from, when there is no time for more: some fail the audit
MAX_PLANS = 8                     # handed on to be drawn and audited
MAX_COST_ABOVE_BEST = 1.2
# What it costs to leave a room out when not everything fits: more than any nicety, so that
# it only happens when the search finds no plan with all rooms.
LEFT_OUT_COST: Dict[str, float] = {
    "verandah": 2.0, "store": 2.0, "utility": 2.2, "foyer": 2.2, "pooja": 2.6, "study": 3.0, "staircase": 3.5, "parking": 6.0,
}
# (effort, rooms that must stay although they could be left out, share of the others that the
# first plans already do without).  A new try starts only when the ones before found no plan:
# the extras go first, then the stair to the roof, and the car bay last of all.
ATTEMPTS: Tuple[Tuple[float, frozenset, float], ...] = (
    (1.0, frozenset(LEFT_OUT_COST), 0.0),
    (1.0, frozenset(LEFT_OUT_COST), 0.0),
    (1.0, frozenset({"staircase", "parking"}), 0.4),
    (0.6, frozenset({"parking"}), 0.4),
    (0.6, frozenset(), 0.3),
)
# For a second look with another kind of room (a smaller parking space, living and dining as
# one): every room first, then without extras or stair.  The parking stays in.
RESCUE_ATTEMPTS = (ATTEMPTS[0], ATTEMPTS[3])
MAX_SIDE_ROOM_M2 = {"store": 7.5, "utility": 8.0, "foyer": 9.0, "staircase": 11.0, "verandah": 16.0}
MIN_CLEAR_PASSAGE_M = 0.95        # nowhere may an L-shaped passage or room be thinner
MIN_CLEAR_NOOK_M = 0.9
START_TRIES = 160                 # arrangements looked at once
ROUNDS: Tuple[Tuple[int, int], ...] = ((9, 220), (4, 500), (3, 800))   # (plans kept, changes tried on each)


# ─────────────────────────────────────────────
# TREES
# ─────────────────────────────────────────────

def _copy(tree: Tree) -> Tree:
    return tree if isinstance(tree, str) else [tree[0], *map(_copy, tree[1:])]


def _tidy(tree: Tree) -> Optional[Tree]:
    """No empty groups, no groups of one, no group inside another of the same direction."""
    if isinstance(tree, str):
        return tree
    parts: list = []
    for part in map(_tidy, tree[1:]):
        if part is None:
            continue
        if not isinstance(part, str) and part[0] == tree[0]:
            parts += part[1:]
        else:
            parts.append(part)
    if not parts:
        return None
    return parts[0] if len(parts) == 1 else [tree[0], *parts]


def _places(tree: Tree, out: Optional[List[Tuple[list, int]]] = None) -> List[Tuple[list, int]]:
    """(group, position) of every room."""
    out = [] if out is None else out
    if not isinstance(tree, str):
        for i in range(1, len(tree)):
            if isinstance(tree[i], str):
                out.append((tree, i))
            else:
                _places(tree[i], out)
    return out


def _groups(tree: Tree, out: Optional[List[list]] = None) -> List[list]:
    out = [] if out is None else out
    if not isinstance(tree, str):
        if tree[0] != PARTS:                  # the separate pieces of land are not a cut
            out.append(tree)
        for part in tree[1:]:
            _groups(part, out)
    return out


def _from_nodes(node: Node) -> Tree:
    return node.spec.id if isinstance(node, Leaf) else [node.axis, *map(_from_nodes, node.children)]


# ─────────────────────────────────────────────
# CUTTING
# ─────────────────────────────────────────────

def _pieces(poly: _Shape, axis: str, a: float, b: float) -> List[_Shape]:
    """The strip between two cuts: one piece, or several side by side where a notch splits it."""
    part = poly.strip(axis, a, b)
    if part is not None or poly.convex:
        return [part] if part is not None else []
    x0, y0, x1, y1 = poly.bounds
    box = (a, y0 - 1.0, b, y1 + 1.0) if axis == "u" else (x0 - 1.0, a, x1 + 1.0, b)
    clipped = shapely.clip_by_rect(poly.polygon(), *box)
    parts = [g for g in getattr(clipped, "geoms", [clipped]) if isinstance(g, Polygon) and g.area > 1e-3 and g.is_valid and not g.interiors]
    own = 1 if axis == "u" else 0
    return sorted((_Shape.of(g) for g in parts), key=lambda s: s.bounds[own])


def _spread(tree: Tree, pieces: Sequence[_Shape], areas: Dict[str, float]) -> List[Tuple[Tree, _Shape]]:
    """Which rooms go to which piece of a strip that a notch splits.

    The rooms of a row are dealt out from one end to the other, by size, so that both wings of a
    U-shaped plot are used.  A single room takes the largest piece.
    """
    largest = max(pieces, key=lambda s: s.area)
    if isinstance(tree, str) or largest.area > 0.9 * sum(s.area for s in pieces):
        return [(tree, largest)]
    total = sum(_sum(p, areas) for p in tree[1:]) or 1.0
    land = sum(s.area for s in pieces)
    ends = list(accumulate(s.area / land for s in pieces))
    runs: List[list] = [[] for _ in pieces]
    done = 0.0
    for part in tree[1:]:
        want = _sum(part, areas) / total
        middle = done + 0.5 * want
        done += want
        runs[next((i for i, end in enumerate(ends) if middle < end), len(pieces) - 1)].append(part)
    return [(run[0] if len(run) == 1 else [tree[0], *run], piece) for run, piece in zip(runs, pieces) if run]


def _cut(tree: Tree, poly: _Shape, areas: Dict[str, float], width: float, levels: Dict[str, List[float]], snap: float, out: Dict[str, _Shape], hall: Optional[Hall] = None) -> float:
    """Divide ``poly``; returns the summed target areas. Rooms without any land are left out of ``out``."""
    if isinstance(tree, str):
        out[tree] = poly
        return 0.0
    axis, parts = tree[0], tree[1:]
    profile = _Profile(poly, axis)
    want = [_sum(p, areas) for p in parts]
    strip = next((i for i, p in enumerate(parts) if p == PASSAGE_ID), None)
    flexible = sum(w for i, w in enumerate(want) if i != strip) or 1.0
    cuts: List[float] = []
    if strip is None:
        done = 0.0
        for w in want[:-1]:
            done += w
            cuts.append(profile.position_of(profile.area * done / flexible))
    else:
        before = sum(want[:strip]) / flexible
        taken = 0.0
        at = profile.lo
        for _ in range(3):
            at = profile.position_of(before * (profile.area - taken)) if strip else profile.lo
            at = min(at, profile.hi - width)
            if hall is not None and hall[0] == axis:
                edge = hall[1] if hall[2] else hall[1] - width
                if profile.lo + 1.0 < edge < profile.hi - width - 1.0:
                    at = edge
            taken = profile.area_to(at + width) - profile.area_to(at)
        start, rest = profile.area_to(at), profile.area_to(at + width)
        done = 0.0
        for w in want[:strip][:-1]:
            done += w
            cuts.append(profile.position_of(start * done / (before * flexible)))
        if strip:
            cuts.append(at)
        if strip < len(parts) - 1:
            cuts.append(at + width)
            done, behind = 0.0, sum(want[strip + 1:]) or 1.0
            for w in want[strip + 1:-1]:
                done += w
                cuts.append(profile.position_of(rest + (profile.area - rest) * done / behind))
    own = 0 if axis == "u" else 1
    bounds = [profile.lo - 1.0]
    for i, cut in enumerate(cuts):
        cut = round(cut, SNAP)
        near = min(levels[axis], key=lambda v: abs(v - cut), default=None)
        free = strip is None or i not in (strip - 1, strip)
        if near is not None and abs(near - cut) < (max(snap, MIN_WALL_PIECE_M) if free else MIN_WALL_PIECE_M):
            cut = near
        corner = min((q[own] for q in poly.pts), key=lambda v: abs(v - cut))
        if abs(corner - cut) < MIN_WALL_PIECE_M:
            cut = corner
        bounds.append(max(cut, bounds[-1]))          # moved onto a corner, a cut must not pass the one before
    bounds.append(profile.hi + 1.0)
    for part, a, b in zip(parts, bounds, bounds[1:]):
        if min(b, profile.hi) - max(a, profile.lo) < 0.05:
            continue
        pieces = _pieces(poly, axis, a, b)
        for rooms, shape in _spread(part, pieces, areas) if len(pieces) > 1 else [(part, p) for p in pieces]:
            _cut(rooms, shape, areas, width, levels, snap, out, hall)
    return flexible


def _sum(tree: Tree, areas: Dict[str, float]) -> float:
    return areas.get(tree, 0.0) if isinstance(tree, str) else sum(_sum(p, areas) for p in tree[1:])


# ─────────────────────────────────────────────
# WALLS
# ─────────────────────────────────────────────

class _Walls:
    """Which rooms share how much straight wall, and what looks outside, found in one sweep."""

    def __init__(self, cells: Dict[str, _Cell]):
        self.shared: Dict[Tuple[str, str], float] = {}
        self.outside: Dict[str, List[Tuple[bool, float]]] = {rid: [(False, s) for s in c.slanted] for rid, c in cells.items()}
        self.road_at: Dict[str, List[Tuple[float, float, float]]] = defaultdict(list)     # stretches facing the road
        for along_u in (True, False):
            lines: Dict[int, Tuple[list, list]] = {}
            for rid, cell in cells.items():
                if along_u:
                    for v, lo, hi, faces_road in cell.along_u:
                        lines.setdefault(round(v * 2e4), ([], []))[0 if faces_road else 1].append((lo, hi, rid, v))
                else:
                    u0, u1 = cell.poly.bounds[0], cell.poly.bounds[2]
                    for u, lo, hi in cell.along_v:
                        first = _starts_at(cell, u, lo, hi, u0, u1)
                        lines.setdefault(round(u * 2e4), ([], []))[0 if first else 1].append((lo, hi, rid, u))
            for near, far in lines.values():
                self._sweep(near, far, along_u)

    def _sweep(self, near: list, far: list, along_u: bool) -> None:
        for own, others, road in ((near, far, along_u), (far, near, False)):
            for lo, hi, rid, level in own:
                pos = lo
                for a, b, other, _ in sorted(others):
                    overlap = min(hi, b) - max(lo, a)
                    if overlap <= 1e-5 or other == rid:
                        continue
                    key = (rid, other)
                    if overlap > self.shared.get(key, 0.0):
                        self.shared[key] = self.shared[(other, rid)] = overlap
                    if a > pos + 1e-5:
                        self._free(rid, road, pos, a, level)
                    pos = max(pos, b)
                if hi > pos + 1e-5:
                    self._free(rid, road, pos, hi, level)

    def _free(self, rid: str, road: bool, a: float, b: float, level: float) -> None:
        self.outside[rid].append((road, b - a))
        if road:
            self.road_at[rid].append((a, b, level))

    def between(self, a: str, b: str) -> float:
        return self.shared.get((a, b), 0.0)


def _starts_at(cell: _Cell, u: float, lo: float, hi: float, u0: float, u1: float) -> bool:
    """Whether the room lies on the far side of this wall (u grows into the room)."""
    if abs(u - u0) < 1e-6:
        return True
    if abs(u - u1) < 1e-6:
        return False
    pts = cell.poly.pts             # anticlockwise: a wall running down has the room at its larger u
    for i, q in enumerate(pts):
        p = pts[i - 1]
        if abs(p[0] - u) < 1e-5 and abs(q[0] - u) < 1e-5 and min(p[1], q[1]) <= lo + 1e-5 and max(p[1], q[1]) >= hi - 1e-5:
            return q[1] < p[1]
    return True


# ─────────────────────────────────────────────
# HOW GOOD IS A PLAN
# ─────────────────────────────────────────────

@dataclass
class _Verdict:
    broken: float = 0.0                                  # 0 = every house rule is kept
    faults: List[Tuple[str, str, float]] = field(default_factory=list)    # (room, what, how much)
    niceness: float = 0.0                                # lower is better

    def add(self, rid: str, what: str, amount: float = 0.0) -> None:
        cost = STEP + min(1.2, max(0.0, amount))
        self.broken += cost
        self.faults.append((rid, what, cost))

    @property
    def cost(self) -> float:
        return RULE_WEIGHT * self.broken + self.niceness


def _judge_shape(cell: _Cell, leaf: Leaf, verdict: _Verdict) -> None:
    kind, area, rid = cell.spec.type, cell.poly.area, cell.spec.id
    u0, v0, u1, v1 = cell.poly.bounds
    du, dv = u1 - u0, v1 - v0
    living_space = kind in HABITABLE or kind in ("kitchen", "foyer")
    needed = MIN_ROOM_ANGLE_DEG if living_space else MIN_SIDE_ANGLE_DEG if kind in TOILETS or kind in ("store", "utility", "staircase") else MIN_ANY_ANGLE_DEG
    sharpest = min(cell.angles)
    if sharpest < needed:
        verdict.add(rid, "corner", (needed - sharpest) / 60.0)
    pts = cell.poly.pts
    if any(1e-6 < math.dist(p, pts[i - 1]) < MIN_WALL_PIECE_M for i, p in enumerate(pts)):
        verdict.add(rid, "stub")
    if not cell.poly.convex and _thinnest(cell.poly) < (MIN_CLEAR_PASSAGE_M if kind == "passage" else MIN_CLEAR_NOOK_M):
        verdict.add(rid, "corner", 0.3)
    if kind == "passage":
        if area > MAX_PASSAGE_AREA_M2:
            verdict.add(rid, "large", area / MAX_PASSAGE_AREA_M2 - 1.0)
        return
    if kind == "parking":
        width, length = bay_size(cell.spec)
        if dv < length:
            verdict.add(rid, "narrow", 0.2 + 2.0 * (1.0 - dv / length) + max(0.0, 1.0 - du / width))
        elif (clear := clear_way_in(cell)) < width:
            verdict.add(rid, "narrow", 0.3 + (width - max(0.0, clear)) / 3.0)
    else:
        width = _least_width(cell)
        if min(du, dv) < width:
            verdict.add(rid, "narrow", 2.0 * (width - min(du, dv)) / width)
        if living_space:
            fill = area / (du * dv)
            if fill < MIN_RECTANGULARITY:
                verdict.add(rid, "corner", MIN_RECTANGULARITY - fill)
            if len(cell.slanted) > MAX_ROOM_OBLIQUE_WALLS:
                verdict.add(rid, "corner", 0.2)
    if kind == "staircase" and max(du, dv) < STAIR_ROOM_LENGTH_M:
        verdict.add(rid, "small", STAIR_ROOM_LENGTH_M / max(du, dv) - 1.0)
    least = leaf.lo * (1.0 if kind in TOILETS else 0.97)
    if area < least:
        verdict.add(rid, "small", 1.5 * (least - area) / least)
    elif area > leaf.hi + 0.04:
        verdict.add(rid, "large", 1.5 * (area - leaf.hi) / leaf.hi)


def _thinnest(poly: _Shape) -> float:
    """Least width of the straight parts of an L-shaped outline (a pointed end does not count)."""
    out = math.inf
    for axis in ("u", "v"):
        for x0, x1, w0, w1, _ in _Profile(poly, axis).slabs:
            if x1 - x0 > 0.05 and abs(w1 - w0) < 0.5 * (x1 - x0):
                out = min(out, max(w0, w1))
    return out


def _judge_rules(cells: Dict[str, _Cell], walls: _Walls, prog: _Program, road: float, verdict: _Verdict) -> None:
    """The house rules of ``plot_bsp._rule_problem``, counted instead of pass or fail."""
    def lacking(rid: str, others: Sequence[str], needed: float) -> float:
        return max(0.0, 1.0 - max((walls.between(rid, o) for o in others), default=0.0) / needed)

    door = MIN_DOOR_WALL_M + 0.005
    hosts = [s.id for s in (prog.foyer or prog.living)] if prog.needs_entrance else []
    front = max((length for h in hosts for faces, length in walls.outside.get(h, []) if faces), default=0.0)
    if hosts and front < prog.entrance_frontage:
        verdict.add(hosts[0], "entrance", 0.4 + 0.6 * (1.0 - front / prog.entrance_frontage))
    for rid, cell in cells.items():
        kind, outside = cell.spec.type, walls.outside[rid]
        longest = max((length for _, length in outside), default=0.0)
        if kind in HABITABLE:
            door_at = -1
            if hosts and rid == hosts[0]:
                facing = [i for i, (faces, _) in enumerate(outside) if faces]
                door_at = max(facing, key=lambda i: outside[i][1]) if facing else -1
            glass = 0.0
            for i, (_, length) in enumerate(outside):
                room_for = length - 2 * OPENING_CLEARANCE_M
                if i == door_at:
                    room_for -= prog.entrance_width + OPENING_CLEARANCE_M + ENTRANCE_INSET_M
                width = min(room_for, MAX_WINDOW_WALL_SHARE * length)
                glass += width * MAX_WINDOW_HEIGHT_M if width >= MIN_WINDOW_M else 0.0
            need = MIN_GLAZING_RATIO * cell.poly.area
            if glass < need or sum(length for _, length in outside) < MIN_OUTSIDE_WALL_M:
                verdict.add(rid, "daylight", 0.7 * max(0.0, 1.0 - glass / need))
        elif kind == "kitchen" and longest < 1.5:
            verdict.add(rid, "daylight", 0.7 * (1.0 - longest / 1.5))
        elif kind in TOILETS and longest < 1.25 and walls.between(rid, PASSAGE_ID) < 0.5:
            verdict.add(rid, "daylight", 0.3)
        elif kind == "parking" and not any(abs(level - _road_level(cell, road)) < 0.02 and b - a >= min(2.5, bay_size(cell.spec)[0]) for a, b, level in walls.road_at[rid]):
            verdict.add(rid, "road", 0.8)
        elif kind == "verandah" and longest < 1.0:
            verdict.add(rid, "daylight", 0.4)

    public = [s.id for s in (*prog.living, *prog.foyer)]
    if PASSAGE_ID in cells:
        for spec in (*prog.living[:1], *prog.beds):
            if (short := lacking(spec.id, [PASSAGE_ID], door)) > 0.0:
                verdict.add(spec.id, "access", short)
        for spec in prog.study:
            if (short := lacking(spec.id, [PASSAGE_ID, *public], door)) > 0.0:
                verdict.add(spec.id, "access", short)
    attached = prog.attachments()
    for toilet in prog.toilets:
        if toilet.id in attached:
            partners = [attached[toilet.id]]
        elif PASSAGE_ID in cells and len(prog.beds) >= 2:
            partners = [PASSAGE_ID]             # the bedrooms share it: not across the living room
        else:
            partners = [PASSAGE_ID, *public]
        if (short := lacking(toilet.id, partners, MIN_TOILET_DOOR_WALL_M)) > 0.0:
            verdict.add(toilet.id, "access", short)
    if prog.kitchen:
        partners = [prog.dining[0].id] if prog.dining else [*public, PASSAGE_ID]
        if (short := lacking(prog.kitchen[0].id, partners, door)) > 0.0:
            verdict.add(prog.kitchen[0].id, "access", short)
    if prog.dining and (short := lacking(prog.dining[0].id, [*public, PASSAGE_ID], door)) > 0.0:
        verdict.add(prog.dining[0].id, "access", short)
    if prog.foyer and prog.living and (short := lacking(prog.foyer[0].id, [prog.living[0].id], door)) > 0.0:
        verdict.add(prog.foyer[0].id, "access", short)
    for stair in prog.stairs:
        if stair.id in cells and not any(p in cells and _stair_fits(cells[stair.id], cells[p]) for p in (PASSAGE_ID, *public)):
            verdict.add(stair.id, "access", 0.5 * lacking(stair.id, [PASSAGE_ID, *public], door) + 0.2)
    if prog.min_footprint_m2:                       # room enough for the floor above
        sizes = [(c.poly.area, rid) for rid, c in cells.items() if c.spec.type != "parking"]
        built = sum(c.poly.area for c in cells.values())
        if sizes and (short := 1.0 - built / prog.min_footprint_m2) > 0.0:
            verdict.add(max(sizes)[1], "small", short)
    through = {"living", "dining", "kitchen", "passage", "foyer", "bedroom", "master_bedroom"}
    for rid, cell in cells.items():
        if cell.spec.type in ("store", "utility", "verandah", "pooja"):
            partners = [o for o, c in cells.items() if o != rid and c.spec.type in DOOR_PARTNERS.get(cell.spec.type, through)]
            if (short := lacking(rid, partners, door)) > 0.0:
                verdict.add(rid, "access", short)
    if prog.parking and prog.living:
        bay, living = prog.parking[0].id, prog.living[0].id
        if (short := lacking(bay, [living], MIN_DOOR_WALL_M + 0.03)) > 0.0:
            verdict.niceness += BAY_AWAY_COST * (1.0 + short)


def _road_level(cell: _Cell, road: float) -> float:
    return min(road, cell.poly.bounds[1]) if cell.poly.bounds[1] < road + 0.02 else road


def _judge_quality(
    cells: Dict[str, _Cell], walls: _Walls, leaves: Dict[str, Leaf], prog: _Program, land: float, verdict: _Verdict, land_cost: float = OPEN_LAND_COST,
) -> None:
    total = 0.0
    for rid, cell in cells.items():
        u0, v0, u1, v1 = cell.poly.bounds
        kind = cell.spec.type
        if kind in HABITABLE or kind == "kitchen":
            ratio = max(u1 - u0, v1 - v0) / max(1e-6, min(u1 - u0, v1 - v0))
            total += 2.5 * (1.0 - cell.poly.area / ((u1 - u0) * (v1 - v0))) + 0.35 * max(0.0, ratio - 1.3) ** 2
            total += 0.2 * abs(cell.poly.area - leaves[rid].pref) / leaves[rid].pref
        elif "_corner_" in rid:
            total += 0.4
        elif kind == "parking":                                  # room for one car (or two bikes), not more
            total += 0.12 * max(0.0, cell.poly.area - (7.0 if cell.spec.variant == TWO_WHEELER else 20.0))
    footprint = sum(c.poly.area for c in cells.values())
    passage = cells[PASSAGE_ID].poly.area if PASSAGE_ID in cells else 0.0
    around = sum(length for lengths in walls.outside.values() for _, length in lengths)
    living = max((c.poly.area for c in cells.values() if c.spec.type == "living"), default=0.0)
    bedroom = max((c.poly.area for c in cells.values() if c.spec.type in BEDROOMS), default=0.0)
    if living and bedroom > 0.85 * living:
        verdict.niceness += 0.6 * (bedroom / living - 0.85)      # the living room is the largest room of a home
    study = max((c.poly.area for c in cells.values() if c.spec.type == "study"), default=0.0)
    smallest = min((c.poly.area for c in cells.values() if c.spec.type in BEDROOMS), default=0.0)
    if study and smallest and study > 0.9 * smallest:
        verdict.niceness += 0.6 * (study / smallest - 0.9)        # a study is smaller than a bedroom
    for cell in cells.values():                                   # open land rather than a hall-sized room
        ceiling = SIZE_CEILING_SQM.get(cell.spec.type) if not cell.spec.variant else None
        if ceiling:
            ceiling = max(ceiling, 1.1 * cell.spec.min_area_sqm)  # the user asked for more
            verdict.niceness += OVERSIZE_COST * max(0.0, cell.poly.area / ceiling - 1.0)
    adjacency = evaluate_adjacency({rid: c.spec.type for rid, c in cells.items()}, walls.between)[0]
    verdict.niceness += (
        total / max(1, len(cells)) + 1.5 * passage / footprint + ADJACENCY_COST * (1.0 - adjacency)
        + land_cost * max(0.0, 1.0 - footprint / land) + EDGE_COST * max(0.0, around / math.sqrt(footprint) - 4.0)
    )
    if prog.vastu_axes:
        verdict.niceness += VASTU_WEIGHT * (1.0 - _vastu(cells, prog.vastu_axes))


# ─────────────────────────────────────────────
# SEARCH
# ─────────────────────────────────────────────

@dataclass
class _State:
    tree: Tree
    areas: Dict[str, float]                    # wanted, m2 (pieces of garden included)
    width: float = PASSAGE_WIDTH_M
    snap: float = 0.0
    added: Dict[str, RoomSpec] = field(default_factory=dict)
    origin: str = ""
    left_out: frozenset = frozenset()          # requested rooms this plan does without
    hall: Optional[Hall] = None

    def copy(self) -> "_State":
        return _State(_copy(self.tree), dict(self.areas), self.width, self.snap, dict(self.added), self.origin, self.left_out, self.hall)


def _halls(plot: _Shape) -> List[Hall]:
    """Where a passage can run along the edge of a notch, in one piece.  A little beside it, the
    strip between passage and notch would be too thin for any room."""
    out: List[Hall] = []
    for i, (x, y) in enumerate(plot.pts):                    # counter-clockwise: a right turn is a notch
        (x0, y0), (x1, y1) = plot.pts[i - 1], plot.pts[(i + 1) % len(plot.pts)]
        if (x - x0) * (y1 - y) - (y - y0) * (x1 - x) < -1e-6:
            for axis, level in (("u", x), ("v", y)):
                for beyond in (False, True):
                    start = level if beyond else level - PASSAGE_WIDTH_M
                    if (axis, level, beyond) not in out and plot.strip(axis, start, start + PASSAGE_WIDTH_M) is not None:
                        out.append((axis, level, beyond))
    return out


def _hall_for(tree: Tree, halls: Sequence[Hall], rng: random.Random) -> Optional[Hall]:
    """One of ``halls`` in the direction in which the passage of this plan runs."""
    axis = next((g[0] for g, i in _places(tree) if g[i] == PASSAGE_ID), None)
    fitting = [hall for hall in halls if hall[0] == axis]
    return rng.choice(fitting) if fitting else None


def _levels(plot: _Shape) -> Dict[str, List[float]]:
    return {"u": sorted({p[0] for p in plot.pts}), "v": sorted({p[1] for p in plot.pts})}


@dataclass
class _Found:
    state: _State
    verdict: _Verdict
    cells: Dict[str, _Cell]


class _Search:
    """One search.

    ``optional``: ids of rooms that may be left out (none: every plan has all rooms);
    ``without``: the share of them the first plans already do without.
    """

    land_cost = OPEN_LAND_COST                 # what unused land counts against a plan

    def __init__(
        self, plot: _Shape, prog: _Program, specs: Sequence[RoomSpec], factor: float, seed: int,
        faces_road: Optional[Callable[[Polygon, Polygon], bool]] = None, optional: Sequence[str] = (), without: float = 0.0, deadline: float = math.inf,
    ):
        self.faces_road = faces_road
        self.fixed: Dict[str, _Cell] = {}          # rooms that stand where they are
        self.open_area = self.land = plot.area     # what the cuts divide; the whole land
        self.optional = list(optional)
        self.without = without
        self.deadline = deadline
        self.programs: Dict[frozenset, _Program] = {frozenset(): prog}
        self.plot = plot
        self.prog = prog
        self.sizer = _Sizer(factor, tuple(prog.attachments()), [s.id for s in prog.parking])
        self.specs = {s.id: s for s in specs}
        self.leaves: Dict[str, Leaf] = {s.id: self._small(self.sizer.leaf(s)) for s in specs}
        self.levels = _levels(plot)
        self.halls = _halls(plot)
        self.rng = random.Random(seed)
        self.work = 0
        self.passage = RoomSpec(id=PASSAGE_ID, type="passage", zone="public", min_area_sqm=1.2)
        self.leaves[PASSAGE_ID] = Leaf(self.passage, kind="passage")

    # ── from a tree to a judged plan ──

    @staticmethod
    def _small(leaf: Leaf) -> Leaf:
        """Side rooms stay small: the land belongs to the rooms people live in."""
        most = MAX_SIDE_ROOM_M2.get(leaf.spec.type)
        return leaf if most is None or leaf.hi <= most else replace(leaf, hi=max(leaf.lo * 1.1, most), pref=min(leaf.pref, most))

    def _leaf(self, state: _State, rid: str) -> Leaf:
        if rid not in self.leaves:
            self.leaves[rid] = self._small(self.sizer.leaf(state.added[rid]))
        return self.leaves[rid]

    def _program(self, left_out: frozenset) -> _Program:
        if left_out not in self.programs:
            self.programs[left_out] = replace(self.prog, **{
                name: [s for s in getattr(self.prog, name) if s.id not in left_out]
                for name in ("study", "foyer", "parking", "pub_extra", "priv_extra")
            })
        return self.programs[left_out]

    def judge(self, state: _State, limit: float = math.inf) -> Optional[_Found]:
        """The plan a state stands for, or ``None`` as soon as it is known to cost more than ``limit``."""
        self.work += 1
        prog = self._program(state.left_out)
        gardens = [rid for rid in state.areas if rid.startswith(GARDEN)]
        rooms = sum(a for rid, a in state.areas.items() if not rid.startswith(GARDEN))
        if gardens:                                   # open land takes what the rooms leave
            passage = 12.0 if PASSAGE_ID in self.leaves else 0.0
            spare = max(1.5 * len(gardens), self.open_area - rooms - passage)
            scale = spare / sum(state.areas[g] for g in gardens)
            for g in gardens:
                state.areas[g] *= scale
        shapes = self._shapes(state)
        cells = {rid: _Cell.of(self._leaf(state, rid).spec, shape) for rid, shape in shapes.items() if not rid.startswith(GARDEN) and shape.area > 0.3}
        verdict = self._verdict()
        for rid in state.areas:
            if rid not in cells and not rid.startswith(GARDEN):
                verdict.add(rid, "small", 1.2)
        if not cells:
            return _Found(state, verdict, cells)
        for rid, cell in cells.items():
            _judge_shape(cell, self.leaves[rid], verdict)
        if verdict.cost > limit:
            return None
        cells.update(self.fixed)                  # their shape is given; their neighbours are judged
        walls = self.walls = _Walls(cells)
        _judge_rules(cells, walls, prog, self.plot.bounds[1], verdict)
        self._extra_rules(cells, verdict)
        if verdict.cost > limit:
            return None
        _judge_quality(cells, walls, self.leaves, prog, self.land, verdict, self.land_cost)
        verdict.niceness += sum(LEFT_OUT_COST[self.specs[rid].type] for rid in state.left_out)
        return _Found(state, verdict, cells)

    def _shapes(self, state: _State) -> Dict[str, _Shape]:
        """The outline of every room and garden that the tree of ``state`` stands for."""
        shapes: Dict[str, _Shape] = {}
        _cut(state.tree, self.plot, state.areas, state.width, self.levels, state.snap, shapes, state.hall)
        return shapes

    def _verdict(self) -> _Verdict:
        return _Verdict()

    def _extra_rules(self, cells: Dict[str, _Cell], verdict: _Verdict) -> None:
        """Rules of a particular job, on top of the house rules."""

    # ── first plans ──

    def starts(self) -> Iterator[_State]:
        """Known arrangements as starting points, the small rooms tucked in beside others."""
        small = [s for s in self.specs.values() if s.type in SMALL_ROOMS]
        ids = {s.id for s in small}
        bare = replace(self.prog, pub_extra=[], priv_extra=list(self.prog.stairs), foyer=[])
        seen: Set[str] = set()
        options = []
        for template in ("rows", "cols", "spine", "deep"):
            if template == "spine" and len(bare.beds) < 2:
                continue
            for hub in (False, True):
                if hub and not (bare.dining and bare.kitchen):
                    continue
                for mirror in (False, True):
                    for cost, style in _styles(bare, template, mirror, hub):
                        if style.bay != "row" or style.band or style.extras or style.padded or style.sitout or style.deep_bay:
                            continue
                        node = _tree(bare, style, self.sizer)
                        if node is None:
                            continue
                        tree = _tidy(_from_nodes(node))
                        key = repr(tree)
                        if key not in seen:
                            seen.add(key)
                            options.append((cost, len(options), template, tree))
        options.sort(key=lambda o: o[:2])
        most = sum(leaf.hi for rid, leaf in self.leaves.items() if rid != PASSAGE_ID) + 14.0
        roomy = self.plot.area > 0.9 * most
        for turn in range(START_TRIES):
            cost, _, template, tree = options[turn % len(options)]
            tree = _copy(tree)
            for spec in small:
                if spec.id in ids:
                    tree = self._tucked_in(tree, spec)
            areas = {rid: self._first_size(leaf, roomy) for rid, leaf in self.leaves.items() if rid != PASSAGE_ID and rid in self.specs}
            state = _State(tree, areas, SPINE_WIDTH_M if template in ("spine", "deep") else PASSAGE_WIDTH_M, self.rng.choice((0.0, 0.0, 0.9)), {}, template)
            if self.halls and self.rng.random() < HALL_AT_NOTCH:
                state.hall = _hall_for(tree, self.halls, self.rng)
            for rid in self.optional:             # they may come back later, if there is room after all
                if self.rng.random() < self.without:
                    self._leave_out(state, rid)
            if roomy or self.rng.random() < 0.4:
                state = self._with_garden(state)
            yield state

    def _first_size(self, leaf: Leaf, roomy: bool) -> float:
        top = leaf.hi if roomy else leaf.pref
        return leaf.lo + (top - leaf.lo) * self.rng.uniform(0.45, 0.95)

    def _tucked_in(self, tree: Tree, spec: RoomSpec) -> Tree:
        beside = {
            "store": ("kitchen", "staircase", "toilet", "dining"), "utility": ("kitchen", "dining", "staircase"),
            "pooja": ("living", "dining", "staircase", "passage"), "verandah": ("living", "dining", "master_bedroom", "bedroom"),
            "foyer": ("living",),
        }[spec.type]
        places = [(g, i) for g, i in _places(tree) if g[i] in self.specs and self.specs[g[i]].type in beside]
        if not places:
            return [self.rng.choice("uv"), tree, spec.id] if isinstance(tree, str) else [tree[0], *tree[1:], spec.id]
        group, i = self.rng.choice(places)
        axis = self.rng.choice("uv")
        group[i] = [axis, spec.id, group[i]] if self.rng.random() < 0.5 else [axis, group[i], spec.id]
        return _tidy(tree)

    def _with_garden(self, state: _State) -> _State:
        taken = [int(rid[len(GARDEN):]) for rid in state.areas if rid.startswith(GARDEN)]
        rid = f"{GARDEN}{max(taken, default=-1) + 1}"
        state.areas[rid] = max(4.0, 0.12 * self.plot.area)
        way = self.rng.random()
        if way < 0.45:
            state.tree = ["v", state.tree, rid]                      # behind the house
        elif way < 0.75:
            state.tree = ["u", state.tree, rid] if self.rng.random() < 0.5 else ["u", rid, state.tree]
        else:
            places = _places(state.tree)
            group, i = self.rng.choice(places)
            if group[i] != PASSAGE_ID:
                axis = self.rng.choice("uv")
                group[i] = [axis, group[i], rid] if axis == "v" or self.rng.random() < 0.5 else [axis, rid, group[i]]
            else:
                state.tree = ["v", state.tree, rid]
        state.tree = _tidy(state.tree)
        return state

    # ── one change ──

    def changed(self, found: _Found) -> Optional[_State]:
        rng = self.rng
        state = found.state.copy()
        faults = found.verdict.faults
        if self.optional and rng.random() < (0.10 if faults else 0.05):
            return self._left_out_or_back(state, faults)
        fault = rng.choices(faults, [f[2] for f in faults])[0] if faults and rng.random() < 0.75 else None
        if fault is not None and fault[0] in state.areas:
            rid, what, _ = fault
            roll = rng.random()
            if what == "small" and roll < 0.6:
                state.areas[rid] *= rng.uniform(1.03, 1.5)
                return state
            if what == "large" and roll < 0.75:
                if roll < 0.45:
                    state.areas[rid] *= rng.uniform(0.6, 0.97)
                    return state
                if sum(r.startswith(GARDEN) for r in state.areas) < MAX_GARDENS:
                    return self._with_garden(state)
            if what in ("narrow", "daylight", "road") and roll < 0.35:
                return self._deeper(state, found, rid)
            if what == "corner" and roll < 0.6:
                return self._corner_cut_off(state, found, rid)
            if roll < 0.8:
                return self._moved(state, rid) if rng.random() < 0.6 else self._swapped(state, rid)
        if self.halls and rng.random() < 0.02:
            state.hall = None if state.hall else _hall_for(state.tree, self.halls, rng)
            return state
        roll = rng.random()
        if roll < 0.34:
            rid = rng.choice(list(state.areas))
            state.areas[rid] *= math.exp(rng.gauss(0.0, 0.22))
            return state
        if roll < 0.52:
            return self._swapped(state)
        if roll < 0.72:
            return self._moved(state)
        if roll < 0.82:
            return self._reordered(state)
        if roll < 0.90:
            return self._turned(state)
        if roll < 0.95:
            return self._without_added(state)
        if roll < 0.98:
            if sum(r.startswith(GARDEN) for r in state.areas) < MAX_GARDENS and self.plot.area > sum(state.areas.values()) * 0.8:
                return self._with_garden(state)
            return None
        state.snap = 0.0 if state.snap else 0.9
        return state

    def _left_out_or_back(self, state: _State, faults: List[Tuple[str, str, float]]) -> _State:
        missing = sorted(state.left_out)
        if missing and self.rng.random() < 0.6:
            rid = self.rng.choice(missing)
            state.left_out = state.left_out - {rid}
            state.areas[rid] = self.leaves[rid].lo * 1.15
            state.tree = self._beside_any(state.tree, rid)
            return state
        here = [rid for rid in self.optional if rid not in state.left_out]
        if here:
            blamed = [f[0] for f in faults if f[0] in here]
            self._leave_out(state, self.rng.choice(blamed or here))
        return state

    def _leave_out(self, state: _State, rid: str) -> None:
        self._take_out(state, rid)
        state.areas.pop(rid)
        state.left_out = state.left_out | {rid}

    def _beside_any(self, tree: Tree, rid: str) -> Tree:
        places = [(g, i) for g, i in _places(tree) if g[i] != PASSAGE_ID]
        if not places:
            return [self.rng.choice("uv"), tree, rid]
        group, i = self.rng.choice(places)
        pair = [group[i], rid] if self.rng.random() < 0.5 else [rid, group[i]]
        group[i] = [self.rng.choice("uv"), *pair]
        return _tidy(tree)

    def _deeper(self, state: _State, found: _Found, rid: str) -> _State:
        """Give the whole row (or column) of a thin room more land, not the room alone."""
        cell = found.cells.get(rid)
        group = next((g for g, i in _places(state.tree) if g[i] == rid), None)
        k = self.rng.uniform(1.04, 1.4)
        if cell is None or group is None:
            return state
        u0, v0, u1, v1 = cell.poly.bounds
        thin = "u" if u1 - u0 < v1 - v0 else "v"
        if found.verdict.faults and cell.spec.type == "parking":
            thin = "v" if v1 - v0 < bay_size(cell.spec)[1] else "u"
        members = [rid] if group[0] == thin else [g[i] for g, i in _places(group)]
        for member in members:
            if member in state.areas:
                state.areas[member] *= k
        return state

    def _corner_cut_off(self, state: _State, found: _Found, rid: str) -> Optional[_State]:
        """The odd corner of a room becomes a small side space or a piece of garden."""
        cell = found.cells.get(rid)
        if cell is None or rid == PASSAGE_ID:
            return self._moved(state, rid) if rid != PASSAGE_ID else self._reordered(state)
        axis, before = self.rng.choice((("u", True), ("u", False), ("v", False)))
        gardens = sum(r.startswith(GARDEN) for r in state.areas)
        side: Optional[str] = None
        if self.rng.random() < 0.5 and gardens < MAX_GARDENS:
            side = f"{GARDEN}{max((int(r[len(GARDEN):]) for r in state.areas if r.startswith(GARDEN)), default=-1) + 1}"
            state.areas[side] = 2.5
        elif self.rng.random() < 0.55:
            # a small room that was asked for anyway takes the corner
            small = [r for r in state.areas if r in self.specs and self.specs[r].type in ("store", "utility", "verandah") and r != rid]
            if small:
                side = self.rng.choice(small)
                self._take_out(state, side)
        if side is None:
            kind = _SIDE_SPACE.get(cell.spec.type)
            if kind is None or len(state.added) >= MAX_ADDED_ROOMS or f"{kind}_corner_{rid}" in state.areas:
                return self._moved(state, rid)
            spec = _side_spec(kind, rid, corner=True)
            side = spec.id
            state.added[side] = spec
            state.areas[side] = self._leaf(state, side).lo * 1.3
        for group, i in _places(state.tree):
            if group[i] == rid:
                group[i] = [axis, side, rid] if before else [axis, rid, side]
                break
        state.tree = _tidy(state.tree)
        return state

    def _take_out(self, state: _State, rid: str) -> None:
        for group, i in _places(state.tree):
            if group[i] == rid:
                del group[i]
                break
        state.tree = _tidy(state.tree)

    def _movable(self, state: _State) -> List[str]:
        return [r for r in state.areas if r != PASSAGE_ID]

    def _swapped(self, state: _State, rid: Optional[str] = None) -> _State:
        rooms = self._movable(state)
        a = rid if rid in rooms else self.rng.choice(rooms)
        b = self.rng.choice([r for r in rooms if r != a])
        where = {g[i]: (g, i) for g, i in _places(state.tree) if g[i] in (a, b)}
        (ga, ia), (gb, ib) = where[a], where[b]
        ga[ia], gb[ib] = b, a
        return state

    def _moved(self, state: _State, rid: Optional[str] = None) -> _State:
        """A room moves beside another one, or into a gap of a row."""
        rooms = self._movable(state)
        a = rid if rid in rooms else self.rng.choice(rooms)
        self._take_out(state, a)
        places = _places(state.tree)
        if not places:
            state.tree = [self.rng.choice("uv"), a, state.tree]
            return state
        if self.rng.random() < 0.4:
            group = self.rng.choice(_groups(state.tree))
            group.insert(self.rng.randint(1, len(group)), a)
        else:
            group, i = self.rng.choice([(g, i) for g, i in places if g[i] != PASSAGE_ID])
            pair = [group[i], a] if self.rng.random() < 0.5 else [a, group[i]]
            group[i] = ["v" if group[0] == "u" else "u", *pair]
        state.tree = _tidy(state.tree)
        return state

    def _reordered(self, state: _State) -> _State:
        group = self.rng.choice(_groups(state.tree))
        if self.rng.random() < 0.4:
            group[1:] = reversed(group[1:])
        else:
            i, j = self.rng.sample(range(1, len(group)), 2)
            group[i], group[j] = group[j], group[i]
        return state

    def _turned(self, state: _State) -> _State:
        group = self.rng.choice(_groups(state.tree))
        if PASSAGE_ID not in group:
            group[0] = "v" if group[0] == "u" else "u"
            state.tree = _tidy(state.tree)
        return state

    def _without_added(self, state: _State) -> Optional[_State]:
        extra = [*state.added, *(r for r in state.areas if r.startswith(GARDEN))]
        if not extra:
            return None
        rid = self.rng.choice(extra)
        self._take_out(state, rid)
        state.areas.pop(rid)
        state.added.pop(rid, None)
        return state

    # ── improvement ──

    def improve(self, start: _Found, steps: int, warmth: float, keep: List[_Found]) -> _Found:
        """Simulated annealing from ``start``; sound plans on the way are added to ``keep``."""
        now = best = start
        for step in range(steps):
            if step % 50 == 0 and len(keep) >= ENOUGH_PLANS and self.late():
                break
            state = self.changed(now)
            if state is None or isinstance(state.tree, str):
                continue
            heat = warmth * (1.0 - step / steps) ** 2 + 0.01
            # what this change may cost, drawn beforehand so that a hopeless plan need not be judged to the end
            limit = now.verdict.cost - heat * math.log(1.0 - self.rng.random())
            other = self.judge(state, limit)
            if other is not None and other.verdict.cost <= limit:
                now = other
                if other.verdict.cost < best.verdict.cost - 1e-9:
                    if other.verdict.broken == 0.0:
                        problem = self._final_problem(other)
                        if problem is not None:
                            # the finer measures of the audit: count it as a broken rule from here on
                            other.verdict.add(problem, "proportions")
                            continue
                        keep.append(other)
                    best = other
        return best

    def _final_problem(self, found: _Found) -> Optional[str]:
        """The costlier checks, for plans that keep every rule: a room to blame, or ``None``."""
        for rid, cell in found.cells.items():
            if rid not in self.fixed and not _passes_exact(_Plan({rid: cell}, 0.0)):
                return rid
        house = unary_union([shapely.set_precision(c.poly.polygon(), 1e-6) for c in found.cells.values()])
        if not isinstance(house, Polygon) or house.interiors:
            return next(iter(found.cells))
        prog = self._program(found.state.left_out)
        hosts = [s.id for s in (prog.foyer or prog.living)]
        if self.faces_road is not None and hosts and not self.faces_road(house, found.cells[hosts[0]].poly.polygon()):
            return hosts[0]
        return None

    def on(self, plot: _Shape, plans: Sequence[_Found]) -> List[_Found]:
        """The plans cut again on the exact ``plot``; those that no longer work there are dropped."""
        coarse = self.plot, self.levels, self.open_area, self.land
        self.plot, self.levels = plot, _levels(plot)
        self.open_area = self.land = plot.area
        try:
            again = [self.judge(found.state.copy()) for found in plans]
            return [f for f in again if f is not None and f.verdict.broken == 0.0 and self._final_problem(f) is None]
        finally:
            self.plot, self.levels, self.open_area, self.land = coarse

    def late(self) -> bool:
        return time.perf_counter() > self.deadline

    def run(self, effort: float = 1.0) -> List[_Found]:
        pool = sorted((self.judge(s) for s in self.starts()), key=lambda f: f.verdict.cost)
        keep: List[_Found] = []
        for i, (count, steps) in enumerate(ROUNDS):
            pool = [self.improve(found, int(steps * effort), (2.5, 1.2, 0.5)[i], keep) for found in _different(pool, count)]
            pool.sort(key=lambda f: f.verdict.cost)
            if keep and self.late():
                logger.warning("Plot search: stopped early, the time limit is near")
                break
        self.unsolved = pool[0].verdict.faults
        return sorted(keep, key=lambda f: f.verdict.cost)


def _different(pool: Sequence[_Found], count: int) -> List[_Found]:
    """The best plans, at most half of them from the same kind of arrangement."""
    out: List[_Found] = []
    per_kind: Dict[str, int] = defaultdict(int)
    for found in pool:
        kind = found.state.origin + ("_notch" if found.state.hall else "")
        if per_kind[kind] < max(1, (count + 1) // 2):
            per_kind[kind] += 1
            out.append(found)
        if len(out) == count:
            return out
    out += [f for f in pool if f not in out][: count - len(out)]
    return out


def _options(found: Sequence[_Found], wanted: int) -> List[_Found]:
    """The best plans that look different from each other, none much worse than the first."""
    out: List[_Found] = []
    shown: List[Dict[str, Polygon]] = []
    ordered = sorted(found, key=lambda f: f.verdict.cost)
    for plan in ordered:
        if len(out) >= wanted or plan.verdict.cost > ordered[0].verdict.cost + MAX_COST_ABOVE_BEST:
            break
        use = ground_by_use((c.spec.type, c.poly.polygon()) for c in plan.cells.values())
        if all(visible_change(use, seen) >= MIN_VISIBLE_CHANGE for seen in shown):
            out.append(plan)
            shown.append(use)
    return out


@dataclass
class _Site:
    """The plot and programme of a job, ready to be searched."""

    frame: tuple                      # road frame of the plot: origin, along the road, into the plot
    prog: _Program
    exact: _Shape                     # the plot in that frame
    coarse: _Shape                    # the same on whole centimetres, which the search works on
    faces_road: Callable[[Polygon, Polygon], bool]
    arrives_well: Callable[["_Found"], bool]

    @classmethod
    def of(
        cls, inner_polygon: Polygon, specs: Sequence[RoomSpec], facing: str, road_side: str,
        entrance_width: float, vastu: bool, min_footprint_m2: float,
    ) -> Optional["_Site"]:
        """``None`` when there is no land or no room to enter the house by."""
        frame = road_frame(inner_polygon, facing=facing, road_side=road_side)
        plot = _largest_polygon(to_uv(inner_polygon, *frame))
        if plot is None or plot.is_empty:
            return None
        prog = _Program.from_specs(specs)
        if not prog.living and not prog.foyer:
            return None
        prog.vastu_axes = (frame[1], frame[2]) if vastu else None
        prog.entrance_width = entrance_width
        prog.entrance_frontage = max(MIN_ENTRANCE_FRONTAGE_M, entrance_width + ENTRANCE_CLEARANCE_M)
        prog.min_footprint_m2 = min_footprint_m2
        exact = _Shape([(round(x, 6), round(y, 6)) for x, y in plot.exterior.coords[:-1]])
        # The search runs on whole centimetres: rounding noise (from turning the plot, say) would
        # otherwise lead it to another plan.  The plans it finds are cut again on the exact plot.
        coarse = _Shape([(round(x, 2), round(y, 2)) for x, y in plot.exterior.coords[:-1]])

        def faces_road(house: Polygon, room: Polygon) -> bool:
            """The entrance is placed on the real plot, where a side wall may count as the front."""
            road = _road_side_boundary(to_xy(house, *frame), road_side, facing)
            return road is not None and _shared_road_length(to_xy(room, *frame), road) >= prog.entrance_frontage

        def arrives_well(plan: _Found) -> bool:
            """You step out of the car into the living room."""
            cells = plan.cells
            bay, living = (next((c for c in cells.values() if c.spec.type == kind), None) for kind in ("parking", "living"))
            return bay is None or living is None or _wall_between(bay, living) >= MIN_DOOR_WALL_M

        return cls(frame, prog, exact, coarse, faces_road, arrives_well)


# ─────────────────────────────────────────────
# PUBLIC ENTRY POINT
# ─────────────────────────────────────────────

def generate(
    inner_polygon: Polygon,
    specs: List[RoomSpec],
    facing: str = "north",
    road_side: str = "front",
    entrance_width: float = 1.2,
    spaciousness: str = "fill",
    vastu: bool = False,
    wanted: int = MAX_PLANS,
    effort: float = 1.0,
    deadline: float = math.inf,
    attempts: Sequence[Tuple[float, frozenset, float]] = ATTEMPTS,
    keep: frozenset = frozenset(),
    min_footprint_m2: float = 0.0,
) -> List[Dict]:
    """Up to ``wanted`` plans that look different, best first; empty when none is sound.

    Every plan follows the plot and holds all rooms in ``specs``; when nothing with all of them
    is found, the ones left out are named in ``omitted_optional_rooms``.  ``deadline`` is a
    ``time.perf_counter`` value.  Kinds of rooms in ``keep`` are never left out, and the rooms
    cover at least ``min_footprint_m2`` together (a house that carries a floor above).
    """
    site = _Site.of(inner_polygon, specs, facing, road_side, entrance_width, vastu, min_footprint_m2)
    if site is None:
        return []
    frame, prog, exact, coarse, faces_road, arrives_well = (
        site.frame, site.prog, site.exact, site.coarse, site.faces_road, site.arrives_well,
    )

    found: List[_Found] = []
    before: Optional[List[str]] = None
    for attempt, (share, must_stay, without) in enumerate(attempts):
        optional = [s.id for s in specs if s.type in LEFT_OUT_COST and s.type not in must_stay | keep]
        if found and optional:
            break
        if attempt > 2 and optional == before:
            continue                      # nothing more to leave out than in the try before
        if attempt and time.perf_counter() > deadline:
            if found:
                break
            if attempt < len(attempts) - 1:
                continue                  # no time for more: straight to the try most likely to succeed
        before = optional
        search = _Search(coarse, prog, specs, SPACIOUSNESS_FACTORS.get(spaciousness, 1.0), SEED + attempt, faces_road, optional, without, deadline)
        found += search.on(exact, search.run(effort * share))
        good = [f for f in found if arrives_well(f)]
        if good and (attempt or len(_options(good, MIN_OPTIONS)) == MIN_OPTIONS):
            break                         # a single good plan is worth one more try: people want to choose
        logger.info("Plot search: no good plan in try %d; left over: %s", attempt + 1, search.unsolved)
    if not found:
        return []
    types = {s.id: s.type for s in specs}
    loss = [sum(LEFT_OUT_COST[types[rid]] for rid in f.state.left_out) for f in found]
    found = [f for f, lost in zip(found, loss) if lost < min(loss) + 1e-9]
    found = sorted([f for f in found if arrives_well(f)] or found, key=lambda f: f.verdict.cost)
    logger.info("Plot search: %d plans from %d tries, best %.2f", len(found), search.work, found[0].verdict.cost)
    out: List[Dict] = []
    names: Dict[str, int] = defaultdict(int)
    for plan in _options(found, wanted):
        origin = plan.state.origin
        names[origin] += 1
        try:
            out.append(as_result(
                _Plan(plan.cells, plan.verdict.cost), specs, frame, f"free_{origin}_{names[origin]}", spaciousness, sorted(plan.state.left_out),
            ))
        except PlanningError:
            continue
    return out

"""
Footprint-first architectural planner.

A human architect does not pour rooms into every corner of an irregular plot.
They choose a clean, street-aligned building footprint that fits the plot,
tile it with well-proportioned rooms, connect them with a passage, and leave
the awkward leftover land as garden / yard.  This module does the same:

1. Work in the road-aligned (u, v) frame (see ``layout.frame``).
2. Describe the house as one or two rectangular *blocks* (public zone and
   private zone, or a single block with a central passage) built from a
   slicing tree of rooms.
3. For many (width, depth) choices, distribute the block area over the rooms
   inside their programme limits, place them, and reject any sizing that
   breaks a room-shape, daylight, entrance or circulation rule.
4. Slide the surviving blocks into the plot (front edge flush with the road
   side, centred as far as the plot allows) and keep the best fit.

Rooms are therefore always rectangular and orthogonal, the footprint is an
exact tiling (no gaps, no overlaps) and the same code handles rectangles,
trapezoids, pentagons and concave plots: only the free space changes.
"""
from __future__ import annotations

import logging
import math
import random
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union

from shapely.geometry import MultiPolygon, Polygon, box
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

from ...config import (
    PARKING_FIXED_LENGTH_M,
    PARKING_FIXED_WIDTH_M,
    ROOM_PROGRAM_SPECS,
    VARIANT_PROGRAM_SPECS,
)
from ...geometry.normalization import ensure_valid
from ..adjacency_rules import evaluate_adjacency
from ..bsp import BSPNode, RoomSpec
from ..frame import horizontal_intervals, road_frame, to_uv, to_xy
from ..stairs import MIN_STAIR_OPENING_WALL_M, STAIR_ROOM_LENGTH_M, STAIR_ROOM_WIDTH_M

logger = logging.getLogger(__name__)

Rect = Tuple[float, float, float, float]  # (u0, v0, u1, v1)

# ─────────────────────────────────────────────
# TUNABLES (architectural rules of thumb)
# ─────────────────────────────────────────────

PASSAGE_WIDTH_M = 1.1
PASSAGE_ID = "passage_spine"
SNAP_DECIMALS = 3
SIZE_STEP_M = 0.05
WIDTH_GRID_STEP_M = 0.5
POSITION_STEP_M = 0.25
FRONT_SCAN_STEP_M = 0.2
FRONT_SCAN_MAX_STEPS = 20
FAR_SCAN_STEP_M = 0.5
MIN_BLOCK_OVERLAP_M = 2.5          # stacked blocks must share a wall this long
MIN_DOOR_WALL_M = 1.5              # 0.9 m door + 2 x 0.3 m clearance
MIN_TOILET_DOOR_WALL_M = 1.36             # 0.75 m door + 2 x 0.3 m, plus rounding margin
TOILET_MAX_AREA_M2 = 4.0           # audit limit for a common toilet
ROOM_AREA_TOLERANCE_M2 = 0.04      # just inside the audit's 0.05
MIN_ENTRANCE_FRONTAGE_M = 1.9
ENTRANCE_CLEARANCE_M = 0.7         # door-to-corner clearance, both ends together
TOP_SIZES_PER_BLOCK = 40
MAX_COMBINATIONS = 150
PLANS_TO_COMPARE = 4
# Car bay vs entrance room: score per metre between them, the gap that counts as
# "next to" it, and the extra cost of a bay in front of the house.
PARKING_GAP_WEIGHT = 0.6
PARKING_ADJACENT_M = 0.3
FRONT_PARKING_PENALTY = 1.0
# Score per unit of missing architectural adjacency (see config.ADJACENCY_RELATIONS).
ADJACENCY_PLAN_WEIGHT = 2.0
# Daylight: glazed area a living room needs, and what one outside wall can offer
# (see layout/windows.py: windows up to 2.1 m high and 60% of the wall, 0.3 m clearances).
MIN_GLAZING_RATIO = 0.125          # audit asks 0.12
MAX_WINDOW_HEIGHT_M = 2.1
MAX_WINDOW_WALL_SHARE = 0.6
OPENING_CLEARANCE_M = 0.3
MIN_WINDOW_M = 0.6
ENTRANCE_INSET_M = 0.2             # the front door stands this much further in from the corner
MAX_PASSAGE_LENGTH_M = 26.0
MAX_BLOCK_DEPTH_M = 30.0
MIN_BLOCK_DEPTH_M = 3.0
POSITIONS_PER_STEP = 8
SEARCH_BUDGET_S = 2.0
# The search is limited by the work it does, not by the clock, so the same request
# always gives the same plan.  One unit is about a microsecond on a 2024 laptop;
# the clock only stops a search that runs CLOCK_SAFETY_FACTOR times over.
WORK_PER_SECOND = 1_000_000
WORK_EVALUATE = 130
WORK_PLACE = 6
WORK_CHECK = 250
CLOCK_SAFETY_FACTOR = 4.0
FRONT_SET_BACK_M = 6.0             # first try houses that stand near the road
SPINE_WIDTH_M = 1.6                # hall between the two bedroom columns
MIN_SPINE_BLOCK_WIDTH_M = 7.6
MIN_BEDROOMS_FOR_SPINE = 3
MAX_SPINE_ARRANGEMENTS = 3
MAX_COLS_ARRANGEMENTS = 3          # per way of grouping the private rooms
SPINE_COLUMN_BIASES = (1.0, 0.8, 1.25)   # relative width given to the left column

HABITABLE = frozenset({"living", "dining", "bedroom", "master_bedroom", "study"})
TOILETS = frozenset({"toilet", "bathroom"})
BEDROOMS = frozenset({"bedroom", "master_bedroom"})

# Minimum clear dimension (m) and maximum aspect ratio per room type.
_MIN_DIM: Dict[str, float] = {
    "living": 3.05, "dining": 2.5, "bedroom": 2.5, "master_bedroom": 2.8,
    "study": 2.5, "kitchen": 2.05, "toilet": 1.25, "bathroom": 1.25,
    "foyer": 1.9, "lobby": 1.9, "passage": 1.0, "parking": 2.5, "pooja": 1.15,
    "utility": 1.25, "store": 0.95, "verandah": 1.05,
    "staircase": STAIR_ROOM_WIDTH_M,
}
_MAX_AR: Dict[str, float] = {
    "living": 2.45, "dining": 2.45, "bedroom": 2.45, "master_bedroom": 2.45,
    "study": 2.45, "kitchen": 3.0, "toilet": 3.4, "bathroom": 3.4,
    "foyer": 3.0, "lobby": 3.0, "passage": 25.0, "parking": 3.0, "pooja": 2.5,
    "utility": 3.4, "store": 3.4, "verandah": 8.0,
    "staircase": 3.0,
}
# Minimum length (m) of exterior wall each room type needs for light / air.
_MIN_EXTERIOR: Dict[str, float] = {
    "living": 4.0, "dining": 2.4, "bedroom": 2.4, "master_bedroom": 2.4,
    "study": 2.4, "kitchen": 1.6, "toilet": 1.25, "bathroom": 1.25,
}
_DEFAULT_MIN_DIM = 1.0
_DEFAULT_MAX_AR = 4.0


class PlanningError(RuntimeError):
    """Raised when no architecturally valid plan fits the plot."""


# ─────────────────────────────────────────────
# SLICING TREE
# ─────────────────────────────────────────────

@dataclass
class Leaf:
    spec: RoomSpec
    lo: float = 0.0
    pref: float = 0.0
    hi: float = 0.0
    kind: str = "room"                       # "room" | "passage"
    fixed: Dict[str, float] = field(default_factory=dict)


@dataclass
class Split:
    axis: str                                # "u": children side by side, "v": front to rear
    children: List["Node"]
    fixed: Dict[str, float] = field(default_factory=dict)
    scale: Optional[List[float]] = None      # per-child multiplier on the area weight


Node = Union[Leaf, Split]


def _leaves(node: Node) -> List[Leaf]:
    if isinstance(node, Leaf):
        return [node]
    return [leaf for child in node.children for leaf in _leaves(child)]


def _weight(node: Node, areas: Dict[str, float]) -> float:
    if isinstance(node, Leaf):
        return areas.get(node.spec.id, 0.0) if node.kind == "room" else 0.0
    return sum(_weight(child, areas) for child in node.children)


def _place(node: Node, rect: Rect, areas: Dict[str, float], out: Dict[str, Rect]) -> None:
    """Split ``rect`` among the tree's rooms in proportion to their areas."""
    if isinstance(node, Leaf):
        out[node.spec.id] = rect
        return

    u0, v0, u1, v1 = rect
    a0, a1 = (u0, u1) if node.axis == "u" else (v0, v1)
    fixed = [child.fixed.get(node.axis) for child in node.children]
    scale = node.scale or [1.0] * len(node.children)
    weights = [
        0.0 if size is not None else _weight(child, areas) * k
        for child, size, k in zip(node.children, fixed, scale)
    ]
    total_weight = sum(weights)
    flex_len = (a1 - a0) - sum(size for size in fixed if size is not None)
    if flex_len < -1e-9 or (total_weight <= 0.0 and any(size is None for size in fixed)):
        raise PlanningError("slicing tree does not fit its rectangle")

    bounds = [a0]
    pos = a0
    for size, weight in zip(fixed, weights):
        pos += size if size is not None else flex_len * weight / total_weight
        bounds.append(round(pos, SNAP_DECIMALS))
    bounds[-1] = a1

    for i, child in enumerate(node.children):
        if node.axis == "u":
            sub = (bounds[i], v0, bounds[i + 1], v1)
        else:
            sub = (u0, bounds[i], u1, bounds[i + 1])
        _place(child, sub, areas, out)


# ─────────────────────────────────────────────
# PROGRAMME
# ─────────────────────────────────────────────

def _passage_spec() -> RoomSpec:
    return RoomSpec(
        id=PASSAGE_ID, type="passage", zone="public",
        min_area_sqm=1.2, max_area_sqm=25.0,
        min_width_m=1.0, min_length_m=1.0,
        preferred_aspect_ratio=10.0, max_aspect_ratio=25.0, priority=5,
    )


def _area_bounds(spec: RoomSpec, comfort: float) -> Tuple[float, float, float]:
    """(lo, pref, hi) in m2 for ``spec`` within the programme limits."""
    program = VARIANT_PROGRAM_SPECS.get(spec.variant) or ROOM_PROGRAM_SPECS.get(spec.type)
    finite_max = math.isfinite(spec.max_area_sqm)
    if program:
        factor = 1.0 if spec.variant else getattr(spec, "size_factor", 1.0)
        lo = max(spec.min_area_sqm, program["min"])
        ceiling = program["max"] * factor
        hi = min(spec.max_area_sqm, ceiling) if finite_max else ceiling
        pref = 0.5 * (program["preferred_min"] + program["preferred_max"]) * factor
    else:
        lo = spec.min_area_sqm
        hi = spec.max_area_sqm if finite_max else lo * 1.6
        pref = lo * 1.15
    if spec.type in TOILETS:
        # 4.0 m2 is the ceiling for a common toilet in the audit; stay under it
        # even when the request asks for more
        lo = min(max(lo, 3.5), 4.0)
        hi = max(min(hi, 4.0), lo)
        pref = hi  # widest toilet: keeps >= 1.35 m of wall for its door
    hi = max(hi, lo)
    pref = min(max(pref, lo), hi)
    if spec.type not in TOILETS:
        pref = lo + comfort * (pref - lo)
    return lo, pref, hi


def _leaf_for(spec: RoomSpec, comfort: float) -> Leaf:
    lo, pref, hi = _area_bounds(spec, comfort)
    return Leaf(spec=spec, lo=lo, pref=pref, hi=hi)


def _passage_leaf(axis: str, width: float = PASSAGE_WIDTH_M) -> Leaf:
    return Leaf(spec=_passage_spec(), kind="passage", fixed={axis: width})


@dataclass
class _Program:
    living: List[RoomSpec] = field(default_factory=list)
    dining: List[RoomSpec] = field(default_factory=list)
    kitchen: List[RoomSpec] = field(default_factory=list)
    beds: List[RoomSpec] = field(default_factory=list)
    toilets: List[RoomSpec] = field(default_factory=list)
    study: List[RoomSpec] = field(default_factory=list)
    foyer: List[RoomSpec] = field(default_factory=list)
    parking: List[RoomSpec] = field(default_factory=list)
    pub_extra: List[RoomSpec] = field(default_factory=list)
    priv_extra: List[RoomSpec] = field(default_factory=list)
    entrance_frontage: float = MIN_ENTRANCE_FRONTAGE_M   # road-side wall the entrance room must show
    entrance_width: float = 1.2
    # False for a floor above the ground: it is reached by the stair, not from the road
    needs_entrance: bool = True
    # False where every toilet may belong to a bedroom (a floor above: guests use the ground floor)
    common_toilet: bool = True
    # least area the house covers, when it has to carry a floor above
    min_footprint_m2: float = 0.0
    # the kitchen must share a door-wide wall with the dining room; only the spine
    # layout with the living room between dining and kitchen gives that up
    strict_kitchen: bool = True
    # the car bay shares a door-wide wall with the living room (drive in, step into the living room)
    bay_on_living: bool = False
    # compass directions of the plan's own u and v axes when Vastu counts (plot-filling planner)
    vastu_axes: Optional[Tuple[Tuple[float, float], Tuple[float, float]]] = None

    @classmethod
    def from_specs(cls, specs: Sequence[RoomSpec]) -> "_Program":
        prog = cls()
        for spec in sorted(specs, key=lambda s: (s.priority, s.id)):
            t = spec.type.lower()
            if t == "living":
                prog.living.append(spec)
            elif t == "dining":
                prog.dining.append(spec)
            elif t == "kitchen":
                prog.kitchen.append(spec)
            elif t in BEDROOMS:
                prog.beds.append(spec)
            elif t in TOILETS:
                prog.toilets.append(spec)
            elif t == "study":
                prog.study.append(spec)
            elif t in ("foyer", "lobby"):
                prog.foyer.append(spec)
            elif t == "parking":
                prog.parking.append(spec)
            elif spec.zone == "private" or t == "staircase":      # off the passage, like the bedrooms
                prog.priv_extra.append(spec)
            else:
                prog.pub_extra.append(spec)
        # master bedroom first so it gets the first attached toilet
        prog.beds.sort(key=lambda s: (s.type != "master_bedroom",))
        return prog

    @property
    def stairs(self) -> List[RoomSpec]:
        return [s for s in self.priv_extra if s.type == "staircase"]

    def attachments(self) -> Dict[str, str]:
        """toilet id -> bedroom id for toilets attached to a bedroom.

        At least one toilet always stays common (reachable from the passage).
        """
        spare = 1 if self.common_toilet or len(self.toilets) < len(self.beds) else 0
        n_attached = max(0, min(len(self.beds), len(self.toilets) - spare))
        return {self.toilets[i].id: self.beds[i].id for i in range(n_attached)}

    def _service_extras(self) -> Tuple[List[RoomSpec], List[RoomSpec]]:
        """(rooms that belong beside the living room, rooms that belong beside the kitchen)."""
        beside_living = [s for s in self.pub_extra if s.type in ("pooja", "verandah")]
        beside_kitchen = [s for s in self.pub_extra if s not in beside_living]
        return beside_living, beside_kitchen

    def public_sequence(self, hub: bool = False) -> List[RoomSpec]:
        """Public rooms in plan order, so that neighbours in the list are neighbours in the plan.

        Default: foyer, pooja/verandah, living, dining, kitchen, utility/store:
        the dining room mediates between living room and kitchen, and the
        kitchen's helpers sit beside it.  ``hub`` keeps the same neighbours but
        stacks dining and kitchen in one column beside the living room (see
        ``_public_nodes``).
        """
        beside_living, beside_kitchen = self._service_extras()
        return [*self.foyer, *beside_living, *self.living, *self.dining, *self.kitchen, *beside_kitchen]

    def private_cells(self, stack: bool) -> List[List[RoomSpec]]:
        """Private-zone cells in plan order.

        A cell is one room, or two toilets stacked as a "wet core" (common
        toilet on the passage side, attached toilet behind it) which lets a
        deep bedroom row keep toilets at a usable width.
        """
        attach = self.attachments()
        toilet_by_id = {t.id: t for t in self.toilets}
        toilet_of_bed = {bed: tid for tid, bed in attach.items()}
        common = [t for t in self.toilets if t.id not in attach]
        pairs = dict(zip(attach, common)) if stack else {}
        used_common = {c.id for c in pairs.values()}

        cells: List[List[RoomSpec]] = []
        for bed in self.beds:
            cells.append([bed])
            tid = toilet_of_bed.get(bed.id)
            if tid is not None:
                cells.append([pairs[tid], toilet_by_id[tid]] if tid in pairs else [toilet_by_id[tid]])
        cells.extend([c] for c in common if c.id not in used_common)
        cells.extend([s] for s in (*self.study, *self.priv_extra))
        return cells

    def private_sequence(self) -> List[RoomSpec]:
        return [spec for cell in self.private_cells(False) for spec in cell]

    def placed_ids(self) -> List[str]:
        return [s.id for s in (
            *self.public_sequence(), *self.private_sequence(), *self.parking,
        )]


# ─────────────────────────────────────────────
# SPINE LAYOUT (bigger programmes)
# ─────────────────────────────────────────────
#
# A single row of private rooms cannot hold a 3 BHK on a plot with a 12 m
# frontage.  Architects solve that with a central hall between two columns of
# rooms: every bedroom opens onto the hall and has an outside wall.

_Row = Tuple[str, List[RoomSpec]]       # ("single" | "pair" | "side", specs)


def _spine_units(prog: _Program, stack: bool, narrow: bool = False) -> Optional[List[List[_Row]]]:
    """Private rooms grouped into column units, or ``None`` if not buildable.

    A bedroom with an attached toilet is a unit: either a bedroom row followed
    by a side-by-side toilet pair (common toilet on the hall), or - for a lone
    attached toilet - one row with the toilet on the outer wall.  A ``narrow``
    column cannot hold that row: there the toilet lies across the column,
    behind its bedroom.
    """
    units: List[List[_Row]] = []
    lone_common: List[RoomSpec] = []
    cells = prog.private_cells(stack)
    i = 0
    while i < len(cells):
        cell = cells[i]
        head = cell[0]
        if head.type in BEDROOMS:
            nxt = cells[i + 1] if i + 1 < len(cells) else None
            attached = nxt is not None and nxt[0].type in TOILETS and any(
                t.id in prog.attachments() and prog.attachments()[t.id] == head.id for t in nxt
            )
            if attached and len(nxt) == 2:
                units.append([("single", [head]), ("pair", list(nxt))])
                i += 2
            elif attached:
                units.append(
                    [("single", [head]), ("single", [nxt[0]])] if narrow else [("side", [head, nxt[0]])]
                )
                i += 2
            else:
                units.append([("single", [head])])
                i += 1
        elif head.type in TOILETS:
            lone_common.append(head)
            i += 1
        else:
            units.append([("single", [head])])
            i += 1
    while len(lone_common) >= 2:
        units.append([("pair", [lone_common.pop(0), lone_common.pop(0)])])
    if lone_common:
        return None     # a single stray toilet would be a sliver
    return units


def _unit_area(unit: List[_Row]) -> float:
    return sum(s.min_area_sqm for _, specs in unit for s in specs)


def _spine_arrangements(prog: _Program, stack: bool) -> List[Tuple[List[List[_Row]], List[List[_Row]]]]:
    """Balanced ways to split the units over the left and right column."""
    wide = _split_units(_spine_units(prog, stack))
    if not any(u[0][0] == "side" for left, right in wide for u in (*left, *right)):
        return wide
    return wide + _split_units(_spine_units(prog, stack, narrow=True))


def _split_units(units: Optional[List[List[_Row]]]) -> List[Tuple[List[List[_Row]], List[List[_Row]]]]:
    if not units or len(units) < 2 or len(units) > 10:
        return []
    scored = []
    for mask in range(1 << (len(units) - 1)):          # unit 0 always on the left
        left = [u for i, u in enumerate(units) if i == 0 or not (mask >> (i - 1)) & 1]
        right = [u for i, u in enumerate(units) if i > 0 and (mask >> (i - 1)) & 1]
        if not right:
            continue
        if any(sum(1 for u in col if u[0][0] == "side") > 1 for col in (left, right)):
            continue            # a "side" bedroom only has daylight at the end of its column
        diff = abs(sum(map(_unit_area, left)) - sum(map(_unit_area, right)))
        scored.append((diff, mask, left, right))
    scored.sort(key=lambda item: (item[0], item[1]))
    return [(left, right) for _, _, left, right in scored[:MAX_SPINE_ARRANGEMENTS]]


def _cols_arrangements(prog: _Program, stack: bool) -> List[Tuple[List[List[_Row]], List[_Row]]]:
    """(private column, bedroom unit behind the kitchen) options for the "cols" template.

    With every bedroom in one column that column is far longer than the public
    one, and a long house with a long passage results.  Moving a bedroom to the
    rear of the public column gives rooms on both sides of a short passage.
    """
    public_area = sum(s.min_area_sqm for s in prog.public_sequence())
    out: List[Tuple[List[List[_Row]], List[_Row]]] = []
    for narrow in (False, True):
        units = _spine_units(prog, stack, narrow)
        if not units or (narrow and units == _spine_units(prog, stack)):
            continue
        scored = []
        for i, moved in enumerate(units):
            rest = [u for j, u in enumerate(units) if j != i]
            if moved[0][1][0].type not in BEDROOMS or not rest or sum(u[0][0] == "side" for u in rest) > 1:
                continue
            diff = abs(sum(map(_unit_area, rest)) - public_area - _unit_area(moved))
            scored.append((diff, i, rest, moved))
        scored.sort(key=lambda item: (item[0], item[1]))
        out.extend((rest, moved) for _, _, rest, moved in scored[:MAX_COLS_ARRANGEMENTS])
    return out


def _spine_column(units: List[List[_Row]], comfort: float, passage_on_right: bool) -> Node:
    ordered = sorted(units, key=lambda u: u[0][0] == "side")       # "side" bedrooms last
    nodes: List[Node] = []
    for unit in ordered:
        for kind, specs in unit:
            leaves = [_leaf_for(spec, comfort) for spec in specs]
            if kind == "single":
                nodes.append(leaves[0])
            else:
                # pair: [common, attached]; side: [bedroom, toilet].  The first
                # room belongs next to the hall.
                nodes.append(Split("u", list(reversed(leaves)) if passage_on_right else leaves))
    return nodes[0] if len(nodes) == 1 else Split("v", nodes)


# ─────────────────────────────────────────────
# BLOCKS
# ─────────────────────────────────────────────

@dataclass
class _Block:
    name: str
    tree: Node
    passage_area: Callable[[float, float], float]
    depth_for: Callable[[float, float], float]     # (width, room_area) -> depth
    min_width: float = 3.0
    common_toilets: frozenset = frozenset()     # toilets that open onto the passage: they need a door-wide frontage
    sizings: Optional[List[Tuple[float, float, float, Dict[str, Rect]]]] = None    # every sizing that works, best first

    @property
    def rooms(self) -> List[Leaf]:
        return [leaf for leaf in _leaves(self.tree) if leaf.kind == "room"]


def _cell_node(cell: Sequence[RoomSpec], comfort: float, stack_axis: str, reverse: bool) -> Node:
    leaves = [_leaf_for(spec, comfort) for spec in cell]
    if len(leaves) == 1:
        return leaves[0]
    return Split(stack_axis, list(reversed(leaves)) if reverse else leaves)


def _public_nodes(prog: _Program, comfort: float, hub: bool, living_in_middle: bool = False) -> List[Node]:
    """Slicing-tree nodes of the public rooms, left to right.

    With ``hub`` the dining room and the kitchen are stacked in one column beside
    the living room (kitchen behind the dining room): the living room still opens
    to the dining room, the kitchen to the dining room, and the plan gets a
    different, deeper shape.
    """
    if living_in_middle and prog.living and prog.dining and prog.kitchen:
        # dining | living | kitchen: the living room spans the hall of a spine plan
        beside_living, beside_kitchen = prog._service_extras()
        return [_leaf_for(sp, comfort) for sp in (
            *prog.foyer, *beside_living, *prog.dining, *prog.living, *prog.kitchen, *beside_kitchen,
        )]
    if hub and prog.living and prog.dining and prog.kitchen:
        beside_living, beside_kitchen = prog._service_extras()
        column = Split("v", [_leaf_for(prog.dining[0], comfort), _leaf_for(prog.kitchen[0], comfort)])
        rest = [*prog.dining[1:], *prog.kitchen[1:]]
        return [
            *(_leaf_for(sp, comfort) for sp in (*prog.foyer, *beside_living, *prog.living)),
            column,
            *(_leaf_for(sp, comfort) for sp in (*rest, *beside_kitchen)),
        ]
    return [_leaf_for(sp, comfort) for sp in prog.public_sequence()]


def _build_blocks_raw(
    prog: _Program, template: str, mirror: bool, comfort: float, stack: bool, hub: bool = False,
    arrangement: int = 0,
) -> List[_Block]:
    n_spine = len(_spine_arrangements(prog, stack)) * len(SPINE_COLUMN_BIASES) if template == "spine" else 0
    living_in_middle = template == "spine" and arrangement >= n_spine > 0
    if living_in_middle:
        arrangement -= n_spine
    prog.strict_kitchen = not living_in_middle
    pub_leaves: List[Node] = _public_nodes(
        prog, comfort, hub and template in ("rows", "spine"), living_in_middle,
    )
    cells = prog.private_cells(stack)

    if template == "spine":
        options = _spine_arrangements(prog, stack)
        if not pub_leaves or arrangement >= len(options) * len(SPINE_COLUMN_BIASES):
            return []
        left, right = options[arrangement // len(SPINE_COLUMN_BIASES)]
        bias = SPINE_COLUMN_BIASES[arrangement % len(SPINE_COLUMN_BIASES)]
        if mirror:
            left, right = right, left
        spine_tree = Split("u", [
            _spine_column(left, comfort, passage_on_right=True),
            _passage_leaf("u", SPINE_WIDTH_M),
            _spine_column(right, comfort, passage_on_right=False),
        ], scale=[bias, 1.0, 1.0])
        return [
            _Block("public", Split("u", pub_leaves), passage_area=lambda w, d: 0.0,
                   depth_for=lambda w, area: area / w),
            _Block("private", spine_tree, passage_area=lambda w, d: SPINE_WIDTH_M * d,
                   depth_for=lambda w, area: area / max(w - SPINE_WIDTH_M, 1e-6),
                   min_width=MIN_SPINE_BLOCK_WIDTH_M),
        ]

    if template == "strip":
        # Narrow plots: one column of rooms along a full-depth side passage.
        # Toilets sit as a side-by-side "wet core" row between the bedrooms they
        # serve (attached toilet outermost, common toilet on the passage side).
        if any(len(cell) == 1 and cell[0].type in TOILETS for cell in cells):
            return []   # a lone toilet would be a sliver across the whole column
        column: List[Node] = list(pub_leaves)
        column += [_cell_node(c, comfort, "u", reverse=not mirror) for c in cells]
        if not column:
            return []
        passage = _passage_leaf("u")
        tree = Split("u", [passage, Split("v", column)] if mirror else [Split("v", column), passage])
        return [_Block(
            "house", tree,
            passage_area=lambda w, d: PASSAGE_WIDTH_M * d,
            depth_for=lambda w, area: area / max(w - PASSAGE_WIDTH_M, 1e-6),
            min_width=4.2,
        )]

    if template == "cols" and pub_leaves and cells:
        # toilets pair side by side; common toilet next to the passage
        if arrangement == 0:
            priv_nodes = [_cell_node(c, comfort, "u", reverse=mirror) for c in cells]
        else:
            rest, moved = _cols_arrangements(prog, stack)[arrangement - 1]
            priv_nodes = [_spine_column(rest, comfort, passage_on_right=mirror)]
            pub_leaves = [*pub_leaves, _spine_column([moved], comfort, passage_on_right=not mirror)]
        left, right = (priv_nodes, pub_leaves) if mirror else (pub_leaves, priv_nodes)
        tree = Split("u", [Split("v", left), _passage_leaf("u"), Split("v", right)])
        return [_Block(
            "house", tree,
            passage_area=lambda w, d: PASSAGE_WIDTH_M * d,
            depth_for=lambda w, area: area / max(w - PASSAGE_WIDTH_M, 1e-6),
            min_width=6.0,
        )]

    priv_nodes = [_cell_node(c, comfort, "v", reverse=False) for c in cells]
    if mirror:
        pub_leaves = list(reversed(pub_leaves))
        priv_nodes = list(reversed(priv_nodes))

    blocks: List[_Block] = []
    if pub_leaves:
        blocks.append(_Block(
            "public", Split("u", pub_leaves),
            passage_area=lambda w, d: 0.0,
            depth_for=lambda w, area: area / w,
        ))
    if priv_nodes:
        tree = Split("v", [_passage_leaf("v"), Split("u", priv_nodes)])
        blocks.append(_Block(
            "private", tree,
            passage_area=lambda w, d: PASSAGE_WIDTH_M * w,
            depth_for=lambda w, area: PASSAGE_WIDTH_M + area / w,
        ))
    return blocks


# ─────────────────────────────────────────────
# SIZING
# ─────────────────────────────────────────────


def _build_blocks(
    prog: _Program, template: str, mirror: bool, comfort: float, stack: bool, hub: bool = False,
    arrangement: int = 0,
) -> List[_Block]:
    blocks = _build_blocks_raw(prog, template, mirror, comfort, stack, hub, arrangement)
    attached = set(prog.attachments())
    common = frozenset(t.id for t in prog.toilets if t.id not in attached)
    for block in blocks:
        block.common_toilets = common
    return blocks

def _allocate(rooms: Sequence[Leaf], total: float) -> Optional[Dict[str, float]]:
    """Share ``total`` m2 over ``rooms`` within [lo, hi], preferring ``pref``."""
    areas = {leaf.spec.id: leaf.lo for leaf in rooms}
    remaining = total - sum(areas.values())
    if remaining < -1e-6:
        return None
    for stage in ("pref", "hi"):
        room_caps = [max(0.0, getattr(leaf, stage) - areas[leaf.spec.id]) for leaf in rooms]
        cap_total = sum(room_caps)
        if cap_total <= 1e-12:
            continue
        fraction = min(1.0, remaining / cap_total)
        for leaf, cap in zip(rooms, room_caps):
            areas[leaf.spec.id] += cap * fraction
        remaining -= cap_total * fraction
        if remaining <= 1e-9:
            return areas
    return areas if remaining <= 1e-6 else None


def _room_penalty(leaf: Leaf, width: float, height: float, area: float) -> Optional[float]:
    """Shape penalty of one room (lower is better); ``None`` if unacceptable."""
    t = leaf.spec.type
    short, long_ = min(width, height), max(width, height)
    if short < _MIN_DIM.get(t, _DEFAULT_MIN_DIM) - 1e-9:
        return None
    ratio = long_ / short
    if ratio > _MAX_AR.get(t, _DEFAULT_MAX_AR) + 1e-9:
        return None
    pref = max(leaf.pref, 1e-6)
    return 0.5 * (ratio - 1.25) ** 2 + 2.0 * ((area - pref) / pref) ** 2


REPAIR_ROUNDS = 5


def _evaluate_block(
    block: _Block, width: float, depth: float,
) -> Optional[Tuple[float, Dict[str, Rect], Dict[str, float]]]:
    total = width * depth - block.passage_area(width, depth)
    areas = _allocate(block.rooms, total)
    if areas is None:
        return None
    weights = dict(areas)
    leaves = _leaves(block.tree)
    room_leaves = {leaf.spec.id: leaf for leaf in leaves if leaf.kind == "room"}

    for attempt in range(REPAIR_ROUNDS):
        rects: Dict[str, Rect] = {}
        try:
            _place(block.tree, (0.0, 0.0, round(width, SNAP_DECIMALS), round(depth, SNAP_DECIMALS)), weights, rects)
        except PlanningError:
            return None

        penalty = 0.0
        too_narrow: Dict[str, float] = {}
        for leaf in leaves:
            r = rects[leaf.spec.id]
            w, h = r[2] - r[0], r[3] - r[1]
            if leaf.kind == "passage":
                if max(w, h) > MAX_PASSAGE_LENGTH_M:
                    return None
                continue
            if leaf.spec.id in block.common_toilets and block.min_width < MIN_SPINE_BLOCK_WIDTH_M:
                # a common toilet opens onto the passage: it needs a door-wide wall there
                for other in leaves:
                    if other.kind != "passage":
                        continue
                    touch = _shared_length(r, rects[other.spec.id])
                    if 1e-6 < touch < MIN_TOILET_DOOR_WALL_M + 0.01:
                        too_narrow[leaf.spec.id] = (MIN_TOILET_DOOR_WALL_M + 0.01) / touch
            p = _room_penalty(leaf, w, h, w * h)
            if p is None:
                short = min(w, h)
                need = _MIN_DIM.get(leaf.spec.type, _DEFAULT_MIN_DIM)
                if short < need - 1e-9:
                    too_narrow[leaf.spec.id] = need / max(short, 1e-6)
                else:
                    return None      # too elongated: more area would not help
            else:
                penalty += p
        if not too_narrow:
            break
        # A room just under its minimum width: give it a bigger share of the block
        # (the others shrink) and place again.
        for rid, factor in too_narrow.items():
            if room_leaves[rid].spec.type in TOILETS:
                weights[rid] *= factor * 1.01      # small rooms: no overshoot, the audit caps their area
            else:
                weights[rid] *= factor * factor * 1.02
    else:
        return None

    # Re-weighting, and columns of a fixed relative width, move areas away from the
    # allocated ones: every room must still be within its allowed (audited) range.
    for rid, leaf in room_leaves.items():
        r = rects[rid]
        area = (r[2] - r[0]) * (r[3] - r[1])
        ceiling = TOILET_MAX_AREA_M2 if leaf.spec.type in TOILETS else leaf.hi
        floor = max(leaf.lo * 0.97, ROOM_PROGRAM_SPECS.get(leaf.spec.type, {}).get("min", 0.0) - ROOM_AREA_TOLERANCE_M2)
        if area < floor or area > ceiling + ROOM_AREA_TOLERANCE_M2:
            return None
    if attempt > 0:
        areas = {rid: (rects[rid][2] - rects[rid][0]) * (rects[rid][3] - rects[rid][1]) for rid in room_leaves}

    n_rooms = max(1, len(room_leaves))
    penalty = penalty / n_rooms + 0.3 * abs(math.log(width / depth))
    return penalty, rects, areas


def _all_sizings(
    block: _Block, max_width: float, max_depth: float,
) -> List[Tuple[float, float, float, Dict[str, Rect]]]:
    """Every (penalty, width, depth, rects) of ``block`` whose rooms are well shaped, best first."""
    rooms = block.rooms
    lo = sum(r.lo for r in rooms)
    pref = sum(r.pref for r in rooms)
    hi = sum(r.hi for r in rooms)
    totals = [lo + t * (pref - lo) for t in (0.0, 0.25, 0.5, 0.75, 1.0)]
    totals += [pref + t * (hi - pref) for t in (0.25, 0.5)]

    w_min = max(block.min_width, 3.0)
    n_steps = max(0, int((min(18.0, max_width) - w_min) / WIDTH_GRID_STEP_M) + 1)
    seen = set()
    scored: List[Tuple[float, float, float, Dict[str, Rect]]] = []
    for i in range(n_steps):
        width = w_min + i * WIDTH_GRID_STEP_M
        for total in totals:
            depth = round(block.depth_for(width, total) / SIZE_STEP_M) * SIZE_STEP_M
            if depth < 3.0 or depth > min(MAX_BLOCK_DEPTH_M, max_depth):
                continue
            key = (round(width, 3), round(depth, 3))
            if key in seen:
                continue
            seen.add(key)
            result = _evaluate_block(block, width, depth)
            if result is not None:
                scored.append((result[0], width, depth, result[1]))
    scored.sort(key=lambda item: (item[0], item[1], item[2]))
    return scored


def _candidate_sizes(
    block: _Block, max_width: float = 18.0, max_depth: float = 20.0,
    fits: Optional[Callable[[float, float], bool]] = None,
) -> List[Tuple[float, float, float, Dict[str, Rect]]]:
    """Best (penalty, width, depth, rects) options that the plot can hold.

    ``fits`` drops sizes the plot cannot hold *before* the list is truncated,
    so on an irregular plot the options that do fit are not crowded out by
    better-looking ones that do not.
    """
    if block.sizings is None:       # a block belongs to one plot: its size limits never change
        block.sizings = _all_sizings(block, max_width, max_depth)
    scored = block.sizings
    check = (lambda item: True) if fits is None else (lambda item: fits(item[1], item[2]))
    # Keep the shallowest options as well as the best-looking ones: on a shallow
    # plot only those can be stacked into the available depth.  The (costly)
    # fit test runs lazily, only until enough options have passed.
    n_shallow = TOP_SIZES_PER_BLOCK // 4
    best: List[Tuple[float, float, float, Dict[str, Rect]]] = []
    rest: List[Tuple[float, float, float, Dict[str, Rect]]] = []
    for item in scored:
        if len(best) < TOP_SIZES_PER_BLOCK - n_shallow and check(item):
            best.append(item)
        else:
            rest.append(item)
    shallow: List[Tuple[float, float, float, Dict[str, Rect]]] = []
    by_width: Dict[float, Tuple[float, float, float, Dict[str, Rect]]] = {}
    for item in sorted(rest, key=lambda it: (it[2], it[0])):
        # the widest houses are the shallowest, but leave no room for a car
        # beside them: keep the shallowest option of every other width too
        if item[1] in by_width:
            if len(shallow) < n_shallow and check(item):
                shallow.append(item)
        elif check(item):
            by_width[item[1]] = item
    return best + shallow + list(by_width.values())


# ─────────────────────────────────────────────
# FITTING INTO THE PLOT
# ─────────────────────────────────────────────

def _snap_rect(r: Rect) -> Rect:
    # written out: this runs up to a million times per request
    return (round(r[0], SNAP_DECIMALS), round(r[1], SNAP_DECIMALS), round(r[2], SNAP_DECIMALS), round(r[3], SNAP_DECIMALS))


def _intersect_intervals(
    a: List[Tuple[float, float]], b: List[Tuple[float, float]],
) -> List[Tuple[float, float]]:
    out = []
    for a0, a1 in a:
        for b0, b1 in b:
            lo, hi = max(a0, b0), min(a1, b1)
            if hi - lo > 1e-6:
                out.append((lo, hi))
    return out


def _rects_overlap(a: Rect, b: Rect) -> bool:
    return min(a[2], b[2]) - max(a[0], b[0]) > 1e-6 and min(a[3], b[3]) - max(a[1], b[1]) > 1e-6


class _Fitter:
    """Positions rectangles inside the plot polygon (in the u-v frame).

    The plot never changes, so everything derived from it (free spans per depth
    band, positions, placements) is cached: the search asks the same questions
    for hundreds of block sizes and for each side of the car bay.
    """

    def __init__(self, poly: Polygon):
        self.poly = poly
        self.v_min = poly.bounds[1]
        self.u_center = poly.centroid.x
        self._cache: Dict[float, List[Tuple[float, float]]] = {}
        self._fits: Dict[Tuple[float, float, Optional[float]], bool] = {}
        self._vertex_vs = sorted({c[1] for c in poly.exterior.coords})
        self.work = 0                  # effort spent so far, see WORK_PER_SECOND
        self.blocks: Dict[Tuple[bool, int], Tuple[List["_Block"], bool]] = {}   # block layouts, see _search
        self._bands: Dict[Tuple[float, float], List[Tuple[float, float]]] = {}
        self._positions: Dict[Tuple[float, float, float], List[float]] = {}
        self._fit_results: Dict[Tuple[Tuple[Tuple[float, float], ...], Optional[str]], Optional[Tuple[List[Rect], Optional[Rect]]]] = {}
        # house placements of the block sizes being tried now, by porch depth
        self._placement_sizes: Optional[Tuple[Tuple[float, float], ...]] = None
        self._placements: Dict[float, Tuple[List[Tuple[float, List[Rect]]], Iterator[Tuple[float, List[Rect]]]]] = {}

    def _intervals(self, v: float) -> List[Tuple[float, float]]:
        key = round(v, 4)
        if key not in self._cache:
            self._cache[key] = horizontal_intervals(self.poly, v)
        return self._cache[key]

    def covers(self, rect: Rect) -> bool:
        """Exact containment test via horizontal cross-sections.

        Plot edges are straight, so a rectangle lies inside the plot iff it
        lies inside the cross-section at its two ends and on both sides of
        every plot vertex level in between.
        """
        u0, v0, u1, v1 = rect
        for a, b in self._band(v0, v1):
            if a <= u0 + 2e-3 and b >= u1 - 2e-3:
                return True
        return False

    def _band(self, v0: float, v1: float) -> List[Tuple[float, float]]:
        """Spans of u that are inside the plot over the whole depth band v0..v1."""
        key = (v0, v1)
        spans = self._bands.get(key)
        if spans is None:
            eps = 2.0 * 10.0 ** -SNAP_DECIMALS   # rects are mm-snapped; probe just inside them
            levels = [v0 + eps, v1 - eps]
            for v in self._vertex_vs:
                if v0 + eps < v < v1 - eps:
                    levels.extend((v - eps, v + eps))
            spans = self._intervals(levels[0])
            for v in levels[1:]:
                if not spans:
                    break
                spans = _intersect_intervals(spans, self._intervals(v))
            self._bands[key] = spans
        return spans

    def on_road(self, rect: Rect) -> bool:
        """True when the rectangle's road-side (low-v) edge lies on the plot boundary,
        i.e. the street is right in front of it and a car can drive in."""
        u0, v0, u1, _ = rect
        probe = v0 - 0.02
        open_len = sum(
            max(0.0, min(b, u1) - max(a, u0)) for a, b in self._intervals(probe)
        )
        return open_len <= 0.05 * (u1 - u0)

    def fits_somewhere(self, width: float, depth: float, set_back: Optional[float] = None) -> bool:
        """Necessary condition: a width x depth rectangle fits inside the plot.

        ``set_back`` limits how far behind the road line the rectangle may start.
        """
        key = (round(width, 3), round(depth, 3), set_back)
        if key not in self._fits:
            v_max = self.poly.bounds[3] - depth
            if set_back is not None:
                v_max = min(v_max, self.v_min + set_back)
            found = False
            v = self.v_min
            while v <= v_max + 1e-9 and not found:
                for u in self.u_positions(v, v + depth, width)[:3]:
                    if self.covers(_snap_rect((u, v, u + width, v + depth))):
                        found = True
                        break
                v += 0.25
            self._fits[key] = found
        return self._fits[key]

    def u_positions(self, v0: float, v1: float, width: float) -> List[float]:
        """Left edges for a ``width`` wide rectangle over v0..v1, most central first."""
        key = (v0, v1, width)
        if key not in self._positions:
            self._positions[key] = self._find_u_positions(v0, v1, width)
        return self._positions[key]

    def _find_u_positions(self, v0: float, v1: float, width: float) -> List[float]:
        samples = {v0 + 1e-3, v1 - 1e-3, 0.5 * (v0 + v1)}
        samples.update(v for v in self._vertex_vs if v0 + 1e-3 < v < v1 - 1e-3)
        spans: Optional[List[Tuple[float, float]]] = None
        for v in sorted(samples):
            cur = self._intervals(v)
            spans = cur if spans is None else _intersect_intervals(spans, cur)
            if not spans:
                return []
        out: List[float] = []
        for lo, hi in spans or []:
            if hi - lo < width - 1e-6:
                continue
            last = hi - width
            u = lo
            while u < last:
                out.append(round(u, SNAP_DECIMALS))
                u += POSITION_STEP_M
            out.append(round(last, SNAP_DECIMALS))
        out = sorted(set(out), key=lambda u: abs(u + width / 2.0 - self.u_center))
        if len(out) > POSITIONS_PER_STEP:
            out = out[: POSITIONS_PER_STEP - 2] + [min(out), max(out)]
        return out

    def _parking_rect(self, first: Rect, mode: str, front_v: float) -> Rect:
        pw, pl = PARKING_FIXED_WIDTH_M, PARKING_FIXED_LENGTH_M
        u0, v0, u1, _ = first
        # A side bay sits on the road line even when the house is set back from
        # it, as long as the two still share a wall long enough for a door.
        if v0 - self.v_min <= pl - MIN_DOOR_WALL_M:
            v0 = self.v_min
        if mode == "left":
            return _snap_rect((u0 - pw, v0, u0, v0 + pl))
        if mode == "right":
            return _snap_rect((u1, v0, u1 + pw, v0 + pl))
        if mode == "front_left":
            return _snap_rect((u0, front_v, u0 + pw, front_v + pl))
        return _snap_rect((u1 - pw, front_v, u1, front_v + pl))

    def fit(
        self, sizes: Sequence[Tuple[float, float]], park_mode: Optional[str],
    ) -> Optional[Tuple[List[Rect], Optional[Rect]]]:
        """Return placed block rectangles (+ parking rectangle) or ``None``."""
        key = (tuple(sizes), park_mode)
        if key not in self._fit_results:
            self._fit_results[key] = self._find_fit(key[0], park_mode)
        return self._fit_results[key]

    def _find_fit(
        self, sizes: Tuple[Tuple[float, float], ...], park_mode: Optional[str],
    ) -> Optional[Tuple[List[Rect], Optional[Rect]]]:
        porch = PARKING_FIXED_LENGTH_M if park_mode and park_mode.startswith("front") else 0.0
        for front_v, placed in self._house_placements(sizes, porch):
            if not park_mode:
                return placed, None
            park = self._parking_rect(placed[0], park_mode, front_v)
            if self.covers(park) and self.on_road(park) and not any(_rects_overlap(park, r) for r in placed):
                return placed, park
        return None

    def _house_placements(
        self, sizes: Tuple[Tuple[float, float], ...], porch: float,
    ) -> Iterator[Tuple[float, List[Rect]]]:
        """Placements of the house blocks, best first; found once and shared by the car-bay modes."""
        if self._placement_sizes != sizes:
            self._placement_sizes, self._placements = sizes, {}
        if porch not in self._placements:
            self._placements[porch] = ([], self._find_placements(sizes, porch))
        known, source = self._placements[porch]
        i = 0
        while True:
            if i == len(known):
                following = next(source, None)
                if following is None:
                    return
                known.append(following)
            yield known[i]
            i += 1

    def _depths_hold(self, v: float, sizes: Tuple[Tuple[float, float], ...]) -> bool:
        """Cheap necessary test: at every block's depth the plot is wide enough for it."""
        for width, depth in sizes:
            v0, v1 = round(v, SNAP_DECIMALS), round(v + depth, SNAP_DECIMALS)
            if not any(b - a >= width - 5e-3 for a, b in self._band(v0, v1)):
                return False
            v = v1
        return True

    def _find_placements(
        self, sizes: Tuple[Tuple[float, float], ...], porch: float,
    ) -> Iterator[Tuple[float, List[Rect]]]:
        w0, d0 = sizes[0]
        v_limit = self.poly.bounds[3] - sum(d for _, d in sizes) - porch
        scan = [self.v_min + i * FRONT_SCAN_STEP_M for i in range(FRONT_SCAN_MAX_STEPS + 1)]
        far = scan[-1] + FAR_SCAN_STEP_M     # plots whose usable part starts well behind the road line
        while far <= v_limit + 1e-9:
            scan.append(far)
            far += FAR_SCAN_STEP_M
        # also try sitting the house on each plot corner level (e.g. the inner edge of a notch)
        scan = sorted(set(scan) | {round(v, SNAP_DECIMALS) for v in self._vertex_vs if self.v_min <= v <= v_limit + 1e-9})
        for front_v in scan:
            house_v = front_v + porch
            self.work += WORK_PLACE
            if not self._depths_hold(house_v, sizes):
                continue
            for u0 in self.u_positions(house_v, house_v + d0, w0):
                self.work += WORK_PLACE * len(sizes)
                first = _snap_rect((u0, house_v, u0 + w0, house_v + d0))
                if not self.covers(first):
                    continue
                placed = [first]
                for width, depth in sizes[1:]:
                    prev = placed[-1]
                    v = prev[3]
                    choice: Optional[Rect] = None
                    aligned = [prev[0], prev[2] - width, 0.5 * (prev[0] + prev[2] - width)]
                    for u in aligned + self.u_positions(v, v + depth, width):
                        cand = _snap_rect((u, v, u + width, v + depth))
                        overlap = min(prev[2], cand[2]) - max(prev[0], cand[0])
                        if overlap >= MIN_BLOCK_OVERLAP_M - 1e-6 and self.covers(cand):
                            choice = cand
                            break
                    if choice is None:
                        break
                    placed.append(choice)
                else:
                    yield front_v, placed


# ─────────────────────────────────────────────
# PLAN CHECKS
# ─────────────────────────────────────────────

def _shared_length(a: Rect, b: Rect) -> float:
    """Length of the wall two rectangles share (0 if they only touch at a point)."""
    tol = 1e-6
    if abs(a[2] - b[0]) < tol or abs(b[2] - a[0]) < tol:
        return max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    if abs(a[3] - b[1]) < tol or abs(b[3] - a[1]) < tol:
        return max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    return 0.0


def _stair_fits_rect(stair: Optional[Rect], host: Optional[Rect]) -> bool:
    """A stair fits the rectangle when you step onto it from ``host``."""
    if stair is None or host is None or _shared_length(stair, host) < MIN_STAIR_OPENING_WALL_M:
        return False
    across, deep = stair[3] - stair[1], stair[2] - stair[0]
    if abs(stair[3] - host[1]) < 1e-6 or abs(host[3] - stair[1]) < 1e-6:
        across, deep = deep, across
    return across >= STAIR_ROOM_WIDTH_M - 1e-6 and deep >= STAIR_ROOM_LENGTH_M - 1e-6


class _Budget:
    """Work allowance of one search (see ``WORK_PER_SECOND``)."""

    def __init__(self, fitter: _Fitter, seconds: float):
        self.fitter = fitter
        self.limit = fitter.work + seconds * WORK_PER_SECOND
        self.clock = time.perf_counter() + CLOCK_SAFETY_FACTOR * seconds

    def spent(self) -> bool:
        return self.fitter.work >= self.limit or time.perf_counter() > self.clock

    def share(self, parts_left: int) -> "_Budget":
        """Allowance for the next of ``parts_left`` alternatives: twice its even share,
        so that one hopeless alternative cannot starve the others."""
        part = _Budget(self.fitter, 0.0)
        left = max(0.0, self.limit - self.fitter.work)
        part.limit = self.fitter.work + min(left, 2.0 * left / max(1, parts_left))
        part.clock = self.clock
        return part


@dataclass
class _Plan:
    rooms: Dict[str, Tuple[Rect, RoomSpec]]
    parking: Optional[Tuple[Rect, RoomSpec]]
    score: float

    def all_rects(self) -> Dict[str, Tuple[Rect, RoomSpec]]:
        out = dict(self.rooms)
        if self.parking is not None:
            out[self.parking[1].id] = self.parking
        return out


def _outside_segments(r: Rect, others: Sequence[Rect]) -> List[Tuple[bool, float]]:
    """(is road side, length) of every stretch of wall of ``r`` that no other room covers."""
    u0, v0, u1, v1 = r
    out: List[Tuple[bool, float]] = []
    for side in ("front", "rear", "left", "right"):
        if side in ("front", "rear"):
            level, far, lo, hi, a, b = (v0, 3, u0, u1, 0, 2) if side == "front" else (v1, 1, u0, u1, 0, 2)
        else:
            level, far, lo, hi, a, b = (u0, 2, v0, v1, 1, 3) if side == "left" else (u1, 0, v0, v1, 1, 3)
        covered = sorted((o[a], o[b]) for o in others if abs(o[far] - level) < 1e-6 and o[b] > lo and o[a] < hi)
        pos = lo
        for start, end in covered:
            if start > pos + 1e-6:
                out.append((side == "front", start - pos))
            pos = max(pos, end)
        if hi > pos + 1e-6:
            out.append((side == "front", hi - pos))
    return out


def _window_area(r: Rect, others: Sequence[Rect], entrance_width: float) -> float:
    """Largest window area ``r`` can get; ``entrance_width`` > 0 when it holds the front door."""
    segments = _outside_segments(r, others)
    door_at = -1
    if entrance_width > 0.0:
        fronts = [i for i, (front, _) in enumerate(segments) if front]
        door_at = max(fronts, key=lambda i: segments[i][1]) if fronts else -1
    total = 0.0
    for i, (_, length) in enumerate(segments):
        free = length - 2 * OPENING_CLEARANCE_M
        if i == door_at:
            free -= entrance_width + OPENING_CLEARANCE_M + ENTRANCE_INSET_M
        width = min(free, MAX_WINDOW_WALL_SHARE * length)
        if width >= MIN_WINDOW_M:
            total += width * MAX_WINDOW_HEIGHT_M
    return total


def _plan_problem(
    plan_rects: Dict[str, Tuple[Rect, RoomSpec]], prog: _Program,
) -> Tuple[Optional[Polygon], Optional[str]]:
    """Validate a placed plan against the daylight / entrance / circulation
    rules.  Returns ``(footprint, None)`` when valid, else ``(None, reason)``."""
    all_rects = [rect for rect, _ in plan_rects.values()]

    # Rooms never overlap, so a room's outside wall is its perimeter minus the
    # walls it shares: no polygon work until every cheap rule has passed.
    def outside_wall(r: Rect) -> float:
        shared = sum(_shared_length(r, other) for other in all_rects if other is not r)
        return 2.0 * (r[2] - r[0] + r[3] - r[1]) - shared

    def outside_front(r: Rect) -> float:
        in_front = (o for o in all_rects if abs(o[3] - r[1]) < 1e-6)
        return (r[2] - r[0]) - sum(max(0.0, min(r[2], o[2]) - max(r[0], o[0])) for o in in_front)

    def rect_of(spec_id: str) -> Optional[Rect]:
        item = plan_rects.get(spec_id)
        return item[0] if item else None

    def wall(a_id: str, b_id: str) -> float:
        a, b = rect_of(a_id), rect_of(b_id)
        return _shared_length(a, b) if a and b else 0.0

    has_passage = PASSAGE_ID in plan_rects
    entrance_ok = not (prog.living or prog.foyer)
    for rect, spec in plan_rects.values():
        need = _MIN_EXTERIOR.get(spec.type, 0.0)
        if need:
            if outside_wall(rect) < need - 1e-6:
                # an interior toilet next to the passage is ventilated by exhaust
                vented = spec.type in TOILETS and has_passage and wall(spec.id, PASSAGE_ID) >= 0.5
                if not vented:
                    return None, f"daylight:{spec.type}"
        if spec.type in ("living", "foyer", "lobby") and outside_front(rect) >= prog.entrance_frontage - 1e-6:
            entrance_ok = True
    if not entrance_ok:
        return None, "entrance"
    for living in prog.living:
        r = rect_of(living.id)
        if r is None:
            continue
        others = [o for o in all_rects if o is not r]
        door = 0.0 if prog.foyer else prog.entrance_width
        if _window_area(r, others, door) < MIN_GLAZING_RATIO * (r[2] - r[0]) * (r[3] - r[1]):
            return None, "windows:living"

    if has_passage:
        if prog.living and not any(wall(s.id, PASSAGE_ID) >= MIN_DOOR_WALL_M for s in prog.living):
            return None, "living-passage"
        for bed in prog.beds:
            if wall(bed.id, PASSAGE_ID) < MIN_DOOR_WALL_M:
                return None, "bedroom-passage"

    attach = prog.attachments()
    public_ids = [s.id for s in (*prog.living, *prog.foyer)]
    common_ok = not prog.toilets
    for toilet in prog.toilets:
        if toilet.id in attach:
            if wall(toilet.id, attach[toilet.id]) < MIN_TOILET_DOOR_WALL_M:
                return None, "toilet-bedroom"
        elif (has_passage and wall(toilet.id, PASSAGE_ID) >= MIN_TOILET_DOOR_WALL_M) or any(
            wall(toilet.id, pid) >= MIN_TOILET_DOOR_WALL_M for pid in public_ids
        ):
            common_ok = True
        else:
            return None, "common-toilet"
    if not common_ok:
        return None, "no-common-toilet"

    if prog.dining and prog.living:
        d, lv = prog.dining[0].id, prog.living[0].id
        if wall(d, lv) < MIN_DOOR_WALL_M and not (has_passage and wall(d, PASSAGE_ID) >= MIN_DOOR_WALL_M):
            return None, "dining-living"
    if prog.kitchen:
        k = prog.kitchen[0].id
        if prog.dining:
            # food is served in the dining room: the kitchen must open onto it
            if prog.strict_kitchen and wall(k, prog.dining[0].id) < MIN_DOOR_WALL_M:
                return None, "kitchen-dining"
            if not prog.strict_kitchen and not any(
                wall(k, pid) >= MIN_DOOR_WALL_M for pid in (*(s.id for s in (*prog.dining, *prog.living)), *([PASSAGE_ID] if has_passage else []))
            ):
                return None, "kitchen-access"
        else:
            partners = [s.id for s in prog.living] + ([PASSAGE_ID] if has_passage else [])
            if not any(wall(k, pid) >= MIN_DOOR_WALL_M for pid in partners):
                return None, "kitchen-access"
    if prog.foyer and prog.living and wall(prog.foyer[0].id, prog.living[0].id) < MIN_DOOR_WALL_M:
        return None, "foyer-living"
    if prog.bay_on_living and prog.parking and prog.living:
        if wall(prog.parking[0].id, prog.living[0].id) < MIN_DOOR_WALL_M:
            return None, "parking-living"
    for stair in prog.stairs:
        if not any(_stair_fits_rect(rect_of(stair.id), rect_of(pid)) for pid in (PASSAGE_ID, *public_ids)):
            return None, "stairs"
    footprint = unary_union([box(*rect) for rect in all_rects])
    if not isinstance(footprint, Polygon) or footprint.is_empty or footprint.interiors:
        return None, "footprint-not-simple"
    return footprint, None


def _check_plan(plan_rects: Dict[str, Tuple[Rect, RoomSpec]], prog: _Program) -> Optional[Polygon]:
    """Footprint if the plan is valid, else ``None``."""
    return _plan_problem(plan_rects, prog)[0]


# ─────────────────────────────────────────────
# SEARCH
# ─────────────────────────────────────────────

def _parse_variation(variation: Optional[str]) -> Tuple[str, bool, float, bool]:
    name = variation or "rows_public_front"
    template = (
        "strip" if name.startswith("strip") else "cols" if name.startswith("cols")
        else "spine" if name.startswith("spine") else "rows"
    )
    mirror = name.endswith("_mirror")
    hub = "hub" in name or template == "spine"
    comfort = 0.6 if mirror else 1.0
    return template, mirror, comfort, hub


def _rect_gap(a: Rect, b: Rect) -> float:
    """Distance between two rectangles (0 when they touch or overlap)."""
    dx = max(a[0] - b[2], b[0] - a[2], 0.0)
    dy = max(a[1] - b[3], b[1] - a[3], 0.0)
    return math.hypot(dx, dy)


def _plan_adjacency(rects: Dict[str, Tuple[Rect, RoomSpec]]) -> float:
    """Architectural adjacency quality (0..1) of a placed plan, ignoring doors."""
    types = {rid: spec.type for rid, (_, spec) in rects.items()}
    return evaluate_adjacency(
        types, lambda a, b: _shared_length(rects[a][0], rects[b][0]),
    )[0]


def _parking_gap(park: Rect, rooms: Dict[str, Tuple[Rect, RoomSpec]], prog: _Program) -> float:
    """Distance from the car bay to the nearest entrance room (living / foyer)."""
    gaps = [
        _rect_gap(park, rooms[s.id][0])
        for s in (*prog.living, *prog.foyer) if s.id in rooms
    ]
    return min(gaps) if gaps else 0.0


def _ordered_park_modes(
    prog: _Program, modes: List[Optional[str]], width: float, rel: Dict[str, Rect],
) -> List[Optional[str]]:
    """Car-bay sides, the one beside the entrance room first.

    The bay sits on the left or right of the first block; it can only touch the
    living room (or foyer) when that room is at the matching end of the block.
    """
    if modes == [None]:
        return modes
    ends = {"left": False, "right": False}
    for spec in (*prog.foyer, *prog.living):
        r = rel.get(spec.id)
        if r is not None:
            ends["left"] = ends["left"] or r[0] <= 1e-6
            ends["right"] = ends["right"] or r[2] >= width - 1e-6
    preferred = [m for m in modes if m is not None and ends.get(m.replace("front_", ""), False)]
    return preferred + [m for m in modes if m not in preferred]


def _search_blocks(
    fitter: _Fitter, prog: _Program, blocks: List[_Block], budget: _Budget,
    front_set_back: Optional[float] = None,
) -> List[_Plan]:
    """Try the best block sizings of one block layout; return the valid plans."""
    poly_uv = fitter.poly
    u_lo, v_lo, u_hi, v_hi = poly_uv.bounds
    max_width, max_height = u_hi - u_lo, v_hi - v_lo
    # stacked blocks share the plot depth: leave every other block its minimum
    depth_cap = max_height - MIN_BLOCK_DEPTH_M * (len(blocks) - 1)
    fitter.work += WORK_EVALUATE * sum(150 for block in blocks if block.sizings is None)
    size_options = [
        _candidate_sizes(
            block, max_width, depth_cap,
            lambda w, d, first=(i == 0): fitter.fits_somewhere(w, d, front_set_back if first else None),
        )
        for i, block in enumerate(blocks)
    ]
    if any(not opts for opts in size_options):
        return []

    combos: List[Tuple[float, List[Tuple[float, float, Dict[str, Rect]]]]] = [(0.0, [])]
    for opts in size_options:
        combos = [
            (pen + o[0], chosen + [(o[1], o[2], o[3])])
            for pen, chosen in combos for o in opts
        ]
    # cheap necessary condition: stacked blocks must fit the plot's depth
    combos = [c for c in combos if sum(d for _, d, _ in c[1]) <= max_height + 1e-6]
    combos.sort(key=lambda item: item[0])

    park_modes: List[Optional[str]] = (
        ["left", "right", "front_left", "front_right"] if prog.parking else [None]
    )
    park_spec = prog.parking[0] if prog.parking else None
    specs_by_id = {s.id: s for s in (*prog.public_sequence(), *prog.private_sequence())}
    specs_by_id[PASSAGE_ID] = _passage_spec()
    plans: List[_Plan] = []

    evaluated = 0
    for penalty, chosen in combos:
        if budget.spent() or evaluated >= MAX_COMBINATIONS:
            break
        sizes = [(w, d) for w, d, _ in chosen]
        best: Optional[_Plan] = None
        fitted_any = False
        for mode in _ordered_park_modes(prog, park_modes, sizes[0][0], chosen[0][2]):
            fitted = fitter.fit(sizes, mode)
            if fitted is None:
                continue
            fitted_any = True
            placed, park_rect = fitted
            rooms: Dict[str, Tuple[Rect, RoomSpec]] = {}
            for block, (_, _, rel), origin in zip(blocks, chosen, placed):
                for leaf in _leaves(block.tree):
                    r = rel[leaf.spec.id]
                    absolute = _snap_rect((origin[0] + r[0], origin[1] + r[1], origin[0] + r[2], origin[1] + r[3]))
                    rooms[leaf.spec.id] = (absolute, specs_by_id[leaf.spec.id])
            all_rects = dict(rooms)
            if park_rect is not None and park_spec is not None:
                all_rects[park_spec.id] = (park_rect, park_spec)
            fitter.work += WORK_CHECK
            footprint = _check_plan(all_rects, prog)
            if footprint is None:
                continue
            offset = abs(footprint.centroid.x - fitter.u_center) / max(1.0, u_hi - u_lo)
            outline = 1.0 - footprint.area / max(footprint.convex_hull.area, 1e-9)
            score = penalty + 0.4 * offset + 3.0 * outline
            score += ADJACENCY_PLAN_WEIGHT * (1.0 - _plan_adjacency(all_rects))
            if park_rect is not None and park_spec is not None:
                # the car bay belongs next to the entrance room
                score += PARKING_GAP_WEIGHT * _parking_gap(park_rect, rooms, prog)
                score += FRONT_PARKING_PENALTY if mode.startswith("front") else 0.0
            plan = _Plan(
                rooms=rooms,
                parking=(park_rect, park_spec) if park_rect is not None and park_spec is not None else None,
                score=score,
            )
            if best is None or plan.score < best.score:
                best = plan
            if park_rect is None or (not mode.startswith("front") and _parking_gap(park_rect, rooms, prog) <= PARKING_ADJACENT_M):
                break       # nothing beats a bay that touches the living room
        if fitted_any:
            evaluated += 1      # only combinations that fit the plot count against the limit
        if best is not None:
            plans.append(best)
        if len(plans) >= PLANS_TO_COMPARE:
            break
    return plans


def _search(
    fitter: _Fitter, prog: _Program, template: str, mirror: bool, comfort: float, hub: bool = False,
    budget_s: float = SEARCH_BUDGET_S,
) -> Optional[_Plan]:
    """Best plan over flat and stacked (wet-core) private layouts."""
    if template == "spine" and len(prog.beds) < MIN_BEDROOMS_FOR_SPINE:
        return None     # smaller houses are planned with rows / columns; the hall would only waste the budget
    budget = _Budget(fitter, budget_s)
    layouts: List[Tuple[bool, int]] = []
    for stack in (False, True):
        if stack and not (prog.attachments() and len(prog.toilets) > len(prog.attachments())):
            continue  # nothing to stack
        # spine: every arrangement twice - dining/kitchen column first, then living in the middle
        n_arrangements = (
            2 * len(_spine_arrangements(prog, stack)) * len(SPINE_COLUMN_BIASES) if template == "spine"
            else 1 + len(_cols_arrangements(prog, stack)) if template == "cols" else 1
        )
        layouts.extend((stack, arrangement) for arrangement in range(n_arrangements))

    plans: List[_Plan] = []
    for i, key in enumerate(layouts):
        if budget.spent():
            break
        if key not in fitter.blocks:
            built = _build_blocks(prog, template, mirror, comfort, key[0], hub, key[1])
            fitter.blocks[key] = (built, prog.strict_kitchen)
        blocks, prog.strict_kitchen = fitter.blocks[key]
        if not blocks:
            continue
        part = budget.share(len(layouts) - i)
        found = _search_blocks(fitter, prog, blocks, part, FRONT_SET_BACK_M)
        if not found:       # irregular plot: the usable land may start further back
            found = _search_blocks(fitter, prog, blocks, part)
        plans.extend(found)
    return min(plans, key=lambda p: p.score) if plans else None


# ─────────────────────────────────────────────
# PUBLIC ENTRY POINT
# ─────────────────────────────────────────────

def _largest_polygon(geom) -> Optional[Polygon]:
    if isinstance(geom, Polygon):
        return geom
    if isinstance(geom, MultiPolygon) and not geom.is_empty:
        return max(geom.geoms, key=lambda g: g.area)
    return None


def generate(
    inner_polygon: Polygon,
    specs: List[RoomSpec],
    rng: random.Random,
    facing: str = "north",
    variation: str = "rows_public_front",
    road_side: str = "front",
    entrance_width: float = 1.2,
    time_budget_s: float = 2 * SEARCH_BUDGET_S,
) -> Dict:
    """
    Plan a street-aligned, orthogonal house inside ``inner_polygon``.

    Returns the BSP-compatible result dict used by the rest of the pipeline.
    The plan is deterministic; ``rng`` is accepted for interface parity.
    ``time_budget_s`` is converted to a fixed amount of work (see
    ``WORK_PER_SECOND``), so a busy machine takes longer but plans the same house.
    """
    del rng  # the planner is deterministic
    template, mirror, comfort, hub = _parse_variation(variation)
    origin, u_hat, v_hat = road_frame(inner_polygon, facing=facing, road_side=road_side)
    poly_uv = _largest_polygon(to_uv(inner_polygon, origin, u_hat, v_hat))
    if poly_uv is None or poly_uv.is_empty:
        raise PlanningError("plot polygon is empty")

    fitter = _Fitter(poly_uv)       # shared by the searches below, so they reuse its caches
    prog = _Program.from_specs(specs)
    prog.entrance_frontage = max(MIN_ENTRANCE_FRONTAGE_M, entrance_width + ENTRANCE_CLEARANCE_M)
    prog.entrance_width = entrance_width
    # Parking is the hardest thing to fit; give it half the budget, keep the rest
    # for the fallback without it.
    plan: Optional[_Plan] = None
    if prog.parking and prog.living:
        # Best: the car bay opens straight into the living room.  If the plot
        # cannot give that, a bay elsewhere on the road is still better than none.
        prog.bay_on_living = True
        plan = _search(fitter, prog, template, mirror, comfort, hub, 0.3 * time_budget_s)
        prog.bay_on_living = False
        if plan is None:
            plan = _search(fitter, prog, template, mirror, comfort, hub, 0.25 * time_budget_s)
    else:
        plan = _search(fitter, prog, template, mirror, comfort, hub, 0.5 * time_budget_s if prog.parking else time_budget_s)
    omitted_parking: List[RoomSpec] = []
    if plan is None and prog.parking:
        # Parking is an optional extra: a house without a car bay is better than
        # no house.  The omission is reported so callers can warn the user.
        omitted_parking = list(prog.parking)
        prog = _Program.from_specs([s for s in specs if s not in omitted_parking])
        prog.entrance_frontage = max(MIN_ENTRANCE_FRONTAGE_M, entrance_width + ENTRANCE_CLEARANCE_M)
        prog.entrance_width = entrance_width
        plan = _search(fitter, prog, template, mirror, comfort, hub, 0.45 * time_budget_s)
    if plan is None:
        raise PlanningError(f"no valid {template} plan fits this plot")

    room_leaves: Dict[str, BSPNode] = {}
    zone_parts: Dict[str, List[Polygon]] = {}
    for rid, (rect, spec) in plan.all_rects().items():
        poly_xy = orient(to_xy(box(*rect), origin, u_hat, v_hat), 1.0)
        room_leaves[rid] = BSPNode(polygon=poly_xy, room=spec)
        zone_parts.setdefault(spec.zone, []).append(poly_xy)

    # Union in the road frame, where shared walls coincide exactly; rotating the
    # rooms back introduces ~1e-15 seams that can split a union in two.
    footprint_uv = unary_union([box(*rect) for rect, _ in plan.all_rects().values()])
    if not isinstance(footprint_uv, Polygon) or footprint_uv.is_empty:
        raise PlanningError("could not assemble a connected footprint")
    footprint = orient(to_xy(footprint_uv, origin, u_hat, v_hat), 1.0)

    placed = set(room_leaves) - {PASSAGE_ID}
    return {
        "strategy": "architect",
        "variation": variation,
        "zone_polygons": {z: ensure_valid(unary_union(parts)) for z, parts in zone_parts.items()},
        "room_leaves": room_leaves,
        "dead_polygons": [],
        "unplaced_rooms": [s for s in specs if s.id not in placed],
        "omitted_optional_rooms": [s.id for s in omitted_parking],
        "corridors": [],
        "corridor_polygons": [],
        "footprint_polygon": footprint,
        "parking_handled_internally": True,
    }

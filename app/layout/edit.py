"""
Changing a finished plan: move a wall, swap two rooms, or plan the unlocked rooms again.

Everything happens in the planner's road-aligned (u, v) frame, where all walls
except the plot's own slanted ones run along u or v.  The rooms always tile the
house: what one room gives up, its neighbours get.  Nothing here judges the
result; the caller runs it through the same pipeline and audit as a new plan.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Sequence, Set, Tuple, Union

import shapely
from shapely.geometry import LineString, Polygon, box
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

from .bsp import RoomSpec
from .frame import Frame, road_frame, to_uv, to_xy
from .strategies.architect import Leaf, Split, _allocate, _largest_polygon, _leaves, _Program
from .strategies.plot_bsp import (
    bay_size,
    _carve, _Cell, _least_width, _rule_problem, _score, _shape_problem, _Shape, _Sizer, clear_way_in,
)

Interval = Tuple[float, float]
Tree = Union[str, Tuple[str, tuple]]       # a room id, or (axis, parts in order)

SAME_LEVEL_M = 5e-4                # answers carry four decimals: walls this close are one wall
MIN_WALL_M = 0.6                   # shorter walls get no handle
MIN_ROOM_M2 = 0.8
OVERLAP_M2 = 0.02
HANDLE_STEP_M = 0.05
MAX_TRIES = 1400                   # arrangements tried by "plan the rest again": counted, not timed
MAX_REPAIRS = 4
PASSAGES = ("passage", "corridor")


class EditError(ValueError):
    """The change is impossible; the message is meant for the user."""


@dataclass
class EditablePlan:
    """The rooms of a plan in the road-aligned frame."""
    cells: Dict[str, Polygon]
    specs: Dict[str, RoomSpec]
    plot: Polygon                  # the buildable part of the plot
    frame: Frame

    def kind(self, rid: str) -> str:
        return self.specs[rid].type

    def with_cells(self, cells: Dict[str, Polygon]) -> "EditablePlan":
        return replace(self, cells=cells).checked()

    def checked(self) -> "EditablePlan":
        """The plan with exactly matching walls, or ``EditError`` when it is no house."""
        cells = _aligned(self.cells, self.plot)
        for rid, poly in cells.items():
            if not isinstance(poly, Polygon) or not poly.is_valid or poly.interiors or poly.area < MIN_ROOM_M2:
                raise EditError(f"There would be no usable room left for '{rid}'.")
            if poly.difference(self.plot.buffer(0.01)).area > OVERLAP_M2:
                raise EditError(f"'{rid}' would stand outside the buildable part of the plot.")
        ids = list(cells)
        tree = shapely.STRtree([cells[i] for i in ids])
        for a, b in zip(*tree.query([cells[i] for i in ids], predicate="intersects")):
            if a < b and cells[ids[a]].intersection(cells[ids[b]]).area > OVERLAP_M2:
                raise EditError(f"'{ids[a]}' and '{ids[b]}' overlap.")
        plan = replace(self, cells=cells)
        plan.footprint_uv()
        return plan

    def footprint_uv(self) -> Polygon:
        house = unary_union([shapely.set_precision(c, 1e-6) for c in self.cells.values()])
        if isinstance(house, Polygon) and house.interiors and all(Polygon(r).area < 1e-3 for r in house.interiors):
            house = Polygon(house.exterior)
        if not isinstance(house, Polygon) or house.interiors:
            raise EditError("The rooms would no longer form one connected house.")
        return house.simplify(1e-6)

    def rooms_xy(self) -> Dict[str, Polygon]:
        return {rid: orient(to_xy(poly, *self.frame), 1.0) for rid, poly in self.cells.items()}

    def footprint_xy(self) -> Polygon:
        return orient(to_xy(self.footprint_uv(), *self.frame), 1.0)


def read_plan(rooms: Dict[str, Polygon], specs: Dict[str, RoomSpec], buildable: Polygon, access: str) -> EditablePlan:
    frame = road_frame(buildable, facing=access, road_side="front")
    plot = _largest_polygon(to_uv(buildable, *frame))
    if plot is None or plot.is_empty:
        raise EditError("The plot leaves nothing to build on.")
    return EditablePlan({rid: to_uv(poly, *frame) for rid, poly in rooms.items()}, specs, plot, frame).checked()


def _aligned(cells: Dict[str, Polygon], plot: Polygon) -> Dict[str, Polygon]:
    """Move corners that differ by a rounding error onto the same u and v."""
    def levels(i: int) -> Dict[float, float]:
        own = sorted({c[i] for poly in cells.values() if isinstance(poly, Polygon) for c in poly.exterior.coords})
        anchors = sorted({round(c[i], 6) for c in plot.exterior.coords})
        out: Dict[float, float] = {}
        group: List[float] = []
        for value in [*own, math.inf]:
            if group and value - group[-1] > SAME_LEVEL_M:
                middle = 0.5 * (group[0] + group[-1])
                anchor = min(anchors, key=lambda a: abs(a - middle))
                target = anchor if abs(anchor - middle) <= 2 * SAME_LEVEL_M else round(middle, 5)
                out.update({g: target for g in group})
                group = []
            group.append(value)
        return out

    us, vs = levels(0), levels(1)
    out: Dict[str, Polygon] = {}
    for rid, poly in cells.items():
        if not isinstance(poly, Polygon):
            raise EditError(f"There would be no usable room left for '{rid}'.")
        pts: List[Tuple[float, float]] = []
        for x, y in poly.exterior.coords[:-1]:
            p = (us[x], vs[y])
            if not pts or math.dist(p, pts[-1]) > 1e-9:
                pts.append(p)
        if len(pts) > 1 and math.dist(pts[0], pts[-1]) <= 1e-9:
            pts.pop()
        out[rid] = orient(Polygon(_without_middles(pts)), 1.0) if len(pts) >= 3 else Polygon()
    return out


def _without_middles(pts: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """Drop corners in the middle of a straight wall."""
    n = len(pts)
    kept = [
        p for i, p in enumerate(pts)
        if abs((p[0] - pts[i - 1][0]) * (pts[(i + 1) % n][1] - p[1]) - (p[1] - pts[i - 1][1]) * (pts[(i + 1) % n][0] - p[0])) > 1e-7
    ]
    return kept if len(kept) >= 3 else pts


# ─────────────────────────────────────────────
# WALLS THAT CAN BE MOVED
# ─────────────────────────────────────────────

@dataclass(frozen=True)
class _Edge:
    room: str
    lo: float
    hi: float
    inside_is_high: bool           # the room lies on the side of larger coordinates


@dataclass(frozen=True)
class _Chain:
    """A straight wall from end to end, with every room along it."""
    axis: int                      # it moves along u (0) or v (1)
    level: float
    low: Tuple[_Edge, ...]         # rooms on the side of smaller coordinates
    high: Tuple[_Edge, ...]

    @property
    def extent(self) -> Interval:
        edges = self.low + self.high
        return min(e.lo for e in edges), max(e.hi for e in edges)


def _chains(plan: EditablePlan) -> List[_Chain]:
    by_level: Dict[Tuple[int, float], List[_Edge]] = {}
    for rid, poly in plan.cells.items():
        pts = orient(poly, 1.0).exterior.coords
        for (ax, ay), (bx, by) in zip(pts, pts[1:]):
            if abs(ay - by) < 1e-7:
                by_level.setdefault((1, round(ay, 5)), []).append(_Edge(rid, min(ax, bx), max(ax, bx), bx > ax))
            elif abs(ax - bx) < 1e-7:
                by_level.setdefault((0, round(ax, 5)), []).append(_Edge(rid, min(ay, by), max(ay, by), by < ay))
    out: List[_Chain] = []
    for (axis, level), edges in sorted(by_level.items()):
        rest = sorted(edges, key=lambda e: (e.lo, e.hi, e.room))
        while rest:
            group = [rest.pop(0)]
            grown = True
            while grown:                 # everything that shares a stretch of the wall moves together
                near = [e for e in rest if any(
                    e.inside_is_high != g.inside_is_high and min(e.hi, g.hi) - max(e.lo, g.lo) > 1e-3 for g in group
                )]
                grown = bool(near)
                group += near
                rest = [e for e in rest if e not in near]
            out.append(_Chain(
                axis, level,
                tuple(e for e in group if not e.inside_is_high), tuple(e for e in group if e.inside_is_high),
            ))
    return out


def _long_sides(plan: EditablePlan, edges: Sequence[_Edge]) -> Set[str]:
    """Passages that run along this wall (at its end wall a passage only gets longer or shorter)."""
    out = set()
    for e in edges:
        if plan.kind(e.room) in PASSAGES:
            u0, v0, u1, v1 = plan.cells[e.room].bounds
            if e.hi - e.lo > min(u1 - u0, v1 - v0) + 0.3:
                out.add(e.room)
    return out


def _other_side(plan: EditablePlan, chain: _Chain, chains: Sequence[_Chain]) -> Optional[_Chain]:
    """The opposite wall of the passage this wall belongs to: both move, the passage keeps its width."""
    for edges, sign in ((chain.high, 1.0), (chain.low, -1.0)):
        passage = _long_sides(plan, edges)
        if not passage:
            continue
        options = [
            c for c in chains
            if c.axis == chain.axis and (c.level - chain.level) * sign > 0.3
            and any(e.room in passage for e in (c.low if sign > 0 else c.high))
        ]
        return min(options, key=lambda c: abs(c.level - chain.level), default=None)
    return None


def _slab(axis: int, a: float, b: float, lo: float, hi: float) -> Polygon:
    a, b = min(a, b), max(a, b)
    return box(a, lo, b, hi) if axis == 0 else box(lo, a, hi, b)


def _shifted(plan: EditablePlan, chain: _Chain, distance: float) -> Dict[str, Polygon]:
    """The rooms after moving one wall; the side it moves away from grows."""
    growing, shrinking = (chain.low, chain.high) if distance > 0.0 else (chain.high, chain.low)
    cells = dict(plan.cells)
    target = chain.level + distance
    land = unary_union([cells[e.room] for e in shrinking]) if shrinking else plan.plot
    house = unary_union(list(cells.values()))
    far = 1e4
    gains: List[Polygon] = []
    for edge in growing:
        lo, hi = edge.lo, edge.hi
        if shrinking:
            # at the ends the plot may widen beyond the wall: that corner goes along
            if abs(lo - min(e.lo for e in growing)) < 1e-3 and abs(lo - min(e.lo for e in shrinking)) < 1e-3:
                lo = -far
            if abs(hi - max(e.hi for e in growing)) < 1e-3 and abs(hi - max(e.hi for e in shrinking)) < 1e-3:
                hi = far
        piece = land.intersection(_slab(chain.axis, chain.level, target, lo, hi))
        if shrinking:                     # the wall stays straight where open land lies behind part of it
            open_land = plan.plot.difference(house).intersection(_slab(chain.axis, chain.level, target, edge.lo, edge.hi))
            piece = shapely.set_precision(piece.union(open_land), 1e-6)
        if not shrinking and (piece.area < 0.98 * abs(distance) * (hi - lo) or piece.intersection(house).area > 1e-3):
            raise EditError("The wall would leave the buildable part of the plot, or run into another room.")
        gains.append(piece)
        cells[edge.room] = _solid(cells[edge.room].union(piece), edge.room)
    if growing:
        taken = unary_union(gains + [_slab(chain.axis, chain.level, target, e.lo, e.hi) for e in shrinking])
    else:
        taken = _slab(chain.axis, chain.level, target, -far, far)       # an outside wall moves inwards
    for edge in shrinking:
        cells[edge.room] = _solid(cells[edge.room].difference(taken), edge.room)
    return cells


def _solid(shape, rid: str) -> Polygon:
    """One polygon out of a union or difference; hairline leftovers do not count."""
    shape = shapely.set_precision(shape, 1e-6)
    parts = [shape] if isinstance(shape, Polygon) else [g for g in getattr(shape, "geoms", []) if isinstance(g, Polygon)]
    parts = [p for p in parts if p.area > 1e-3]
    if len(parts) != 1:
        raise EditError(f"'{rid}' would be cut in pieces or disappear.")
    return parts[0]


def move_wall(plan: EditablePlan, start: Tuple[float, float], end: Tuple[float, float], distance: float) -> EditablePlan:
    """Move the wall through ``start``-``end`` (x, y) by ``distance`` metres.

    Positive distances go away from the road for walls along it, and along the
    road for walls across it (see ``movable_walls``, which reports the direction).
    """
    line = to_uv_line(plan, start, end)
    (au, av), (bu, bv) = line
    if min(abs(au - bu), abs(av - bv)) > 0.02:
        raise EditError("Slanted walls follow the edge of the plot and cannot be moved.")
    axis = 1 if abs(av - bv) <= abs(au - bu) else 0
    level = 0.5 * (av + bv) if axis == 1 else 0.5 * (au + bu)
    middle = 0.5 * (au + bu) if axis == 1 else 0.5 * (av + bv)
    chains = _chains(plan)
    near = [c for c in chains if c.axis == axis and abs(c.level - level) < 0.05 and c.extent[0] - 1e-3 <= middle <= c.extent[1] + 1e-3]
    if not near:
        raise EditError("There is no wall at this place.")
    chain = min(near, key=lambda c: abs(c.level - level))
    partner = _other_side(plan, chain, chains)
    moves = [chain] if partner is None else sorted((chain, partner), key=lambda c: -c.level * math.copysign(1.0, distance))
    for wall in moves:                    # the leading wall of a passage goes first
        current = next((c for c in _chains(plan) if c.axis == axis and abs(c.level - wall.level) < 1e-4
                        and {e.room for e in c.low + c.high} & {e.room for e in wall.low + wall.high}
                        and abs(c.extent[0] - wall.extent[0]) < 0.5), None)
        if current is None:
            raise EditError("This wall cannot be moved.")
        plan = plan.with_cells(_shifted(plan, current, distance))
    return plan


def to_uv_line(plan: EditablePlan, start: Tuple[float, float], end: Tuple[float, float]) -> List[Tuple[float, float]]:
    return list(to_uv(LineString([start, end]), *plan.frame).coords)


def swap_rooms(plan: EditablePlan, a: str, b: str, sizer: _Sizer) -> EditablePlan:
    """Two rooms change places.

    Each room keeps its own size if the walls around them can shift to allow it;
    otherwise the rooms simply take over each other's outline.
    """
    if a == b or a not in plan.cells or b not in plan.cells:
        raise EditError("Choose two different rooms of this plan.")
    if plan.kind(a) in PASSAGES or plan.kind(b) in PASSAGES:
        raise EditError("The passage cannot change places with a room.")
    try:
        fixed = _standing(plan, set())
        if not {a, b} & fixed:
            start, regions = _parts(plan, fixed)
            touched = [i for i, block in enumerate(start) if {a, b} & set(_ids(block))]
            blocks = tuple(_renamed(start[i], {a: b, b: a}) for i in touched)
            leaves = {rid: sizer.leaf(plan.specs[rid]) for rid in plan.cells}
            now = {rid: poly.area for rid, poly in plan.cells.items()}
            built = _divided(blocks, [regions[i] for i in touched], leaves, plan.specs, now)
            if built is not None:
                return plan.with_cells({**plan.cells, **{rid: cell.poly.polygon() for rid, cell in built.items()}})
    except EditError:
        pass
    return plan.with_cells({**plan.cells, a: plan.cells[b], b: plan.cells[a]})


def movable_walls(plan: EditablePlan, sizer: _Sizer) -> List[dict]:
    """Every wall that can be moved, the direction of a positive move, and how far
    it can go before a room gets too small, too large or leaves the plot."""
    _, u_hat, v_hat = plan.frame
    chains = _chains(plan)
    out: List[dict] = []
    for chain in chains:
        lo, hi = chain.extent
        if hi - lo < MIN_WALL_M or all(plan.kind(e.room) in PASSAGES for e in chain.low + chain.high):
            continue
        low, high = chain.low, chain.high
        partner = _other_side(plan, chain, chains)
        if partner is not None:           # both walls of the passage move: look past it
            passage = _long_sides(plan, chain.low + chain.high)
            low = tuple(e for e in chain.low + partner.low if e.room not in passage)
            high = tuple(e for e in chain.high + partner.high if e.room not in passage)
        limits = []
        for giving, taking, sign in ((high, low, 1.0), (low, high, -1.0)):
            reach = [_can_give(plan, e, chain.axis, sizer) for e in giving] + [_can_take(plan, e, sizer) for e in taking]
            if not giving:
                reach.append(_land_beyond(plan, chain, sign))
            limits.append(max(0.0, math.floor(min(reach, default=0.0) / HANDLE_STEP_M + 1e-6) * HANDLE_STEP_M))
        if max(limits) < HANDLE_STEP_M:
            continue
        ends = [(chain.level, lo), (chain.level, hi)] if chain.axis == 0 else [(lo, chain.level), (hi, chain.level)]
        (ax, ay), (bx, by) = to_xy(LineString(ends), *plan.frame).coords
        normal = u_hat if chain.axis == 0 else v_hat
        out.append({
            "start": {"x": round(ax, 4), "y": round(ay, 4)}, "end": {"x": round(bx, 4), "y": round(by, 4)},
            "normal": {"x": round(normal[0], 6), "y": round(normal[1], 6)},
            "min": -round(limits[1], 2), "max": round(limits[0], 2),
            "rooms": sorted({e.room for e in chain.low + chain.high}),
        })
    return out


def _can_give(plan: EditablePlan, edge: _Edge, axis: int, sizer: _Sizer) -> float:
    cell = _Cell.of(plan.specs[edge.room], _Shape.of(plan.cells[edge.room]))
    bounds = cell.poly.bounds
    size = bounds[axis + 2] - bounds[axis]
    if cell.spec.type == "parking":
        width, length = bay_size(cell.spec)
        return clear_way_in(cell) - width if axis == 0 else size - length
    return min(size - _least_width(cell), (cell.poly.area - sizer.leaf(cell.spec).lo) / (edge.hi - edge.lo))


def _can_take(plan: EditablePlan, edge: _Edge, sizer: _Sizer) -> float:
    return (sizer.leaf(plan.specs[edge.room]).hi - plan.cells[edge.room].area) / (edge.hi - edge.lo)


def _land_beyond(plan: EditablePlan, chain: _Chain, sign: float) -> float:
    """How far an outside wall can move before it leaves the buildable land."""
    edges = chain.low + chain.high
    others = unary_union([p for rid, p in plan.cells.items()])
    free = plan.plot.buffer(1e-4).difference(others.buffer(-1e-4))
    best = 0.0
    for step in range(1, 81):
        distance = step * HANDLE_STEP_M
        slabs = [_slab(chain.axis, chain.level, chain.level + sign * distance, e.lo + 1e-3, e.hi - 1e-3) for e in edges]
        if not all(s.difference(free).area < 1e-3 for s in slabs):
            break
        best = distance
    return best


# ─────────────────────────────────────────────
# PLANNING THE UNLOCKED ROOMS AGAIN
# ─────────────────────────────────────────────

def _cut_tree(cells: Dict[str, Polygon]) -> Tree:
    """The straight cuts that divide the house into these rooms, found again from the drawing."""
    if len(cells) == 1:
        return next(iter(cells))
    for i, axis in ((1, "v"), (0, "u")):
        spans = {rid: (poly.bounds[i], poly.bounds[i + 2]) for rid, poly in cells.items()}
        groups: List[List[str]] = []
        end = -math.inf
        for rid in sorted(spans, key=lambda r: (spans[r], r)):
            if spans[rid][0] >= end - 1e-4 or not groups:
                groups.append([])
            groups[-1].append(rid)
            end = max(end, spans[rid][1])
        if len(groups) > 1:
            return axis, tuple(_cut_tree({rid: cells[rid] for rid in group}) for group in groups)
    raise EditError("The rooms of this plan interlock; it cannot be planned again in parts.")


def _ids(tree: Tree) -> List[str]:
    return [tree] if isinstance(tree, str) else [rid for part in tree[1] for rid in _ids(part)]


def _free_blocks(tree: Tree, fixed: Set[str]) -> List[Tree]:
    """The largest groups of neighbouring rooms without a fixed one among them."""
    if not fixed & set(_ids(tree)):
        return [tree]
    if isinstance(tree, str):
        return []
    out: List[Tree] = []
    run: List[Tree] = []
    for part in [*tree[1], None]:
        if part is not None and not fixed & set(_ids(part)):
            run.append(part)
            continue
        if run:
            out.append(run[0] if len(run) == 1 else (tree[0], tuple(run)))
            run = []
        if part is not None:
            out += _free_blocks(part, fixed)
    return out


def _paths(tree: Tree, at: Tuple[int, ...] = ()) -> List[Tuple[int, ...]]:
    """Where the groups of a tree are."""
    if isinstance(tree, str):
        return []
    return [at] + [p for i, part in enumerate(tree[1]) for p in _paths(part, (*at, i))]


def _get(tree: Tree, at: Tuple[int, ...]) -> Tree:
    for i in at:
        tree = tree[1][i]
    return tree


def _put(tree: Tree, at: Tuple[int, ...], new: Tree) -> Tree:
    if not at:
        return new
    axis, parts = tree
    return axis, (*parts[: at[0]], _put(parts[at[0]], at[1:], new), *parts[at[0] + 1:])


def _renamed(tree: Tree, names: Dict[str, str]) -> Tree:
    return names.get(tree, tree) if isinstance(tree, str) else (tree[0], tuple(_renamed(p, names) for p in tree[1]))


def _tidy(tree: Tree) -> Tree:
    """No groups of one, no group directly inside another one of the same direction."""
    if isinstance(tree, str):
        return tree
    parts: List[Tree] = []
    for part in map(_tidy, tree[1]):
        if not isinstance(part, str) and part[0] == tree[0]:
            parts += part[1]
        else:
            parts.append(part)
    return parts[0] if len(parts) == 1 else (tree[0], tuple(parts))


def _changed(blocks: Tuple[Tree, ...], rng: random.Random) -> Tuple[Tree, ...]:
    """One small change to the arrangement."""
    out = list(blocks)
    move = rng.random()
    everyone = [rid for block in blocks for rid in _ids(block)]
    if move < 0.45 and len(everyone) > 1:                           # two rooms change places
        a, b = rng.sample(everyone, 2)
        return tuple(_renamed(block, {a: b, b: a}) for block in blocks)
    if move < 0.55 and len(blocks) > 1:                             # a room moves to another part of the house
        source, goal = rng.sample(range(len(blocks)), 2)
        ids = _ids(blocks[source])
        if len(ids) > 1:
            rid = rng.choice(ids)
            out[source] = _tidy(_dropped(blocks[source], rid))
            goal_tree = blocks[goal] if not isinstance(blocks[goal], str) else ("u", (blocks[goal],))
            parts = list(goal_tree[1])
            parts.insert(rng.randint(0, len(parts)), rid)
            out[goal] = (goal_tree[0], tuple(parts))
        return tuple(out)
    k = rng.randrange(len(blocks))
    places = _paths(blocks[k])
    if not places:
        return blocks
    at = rng.choice(places)
    axis, parts = _get(blocks[k], at)
    if move < 0.70:                                                 # another order
        parts = tuple(reversed(parts)) if rng.random() < 0.5 else tuple(rng.sample(parts, len(parts)))
        new: Tree = (axis, parts)
    elif move < 0.88 and len(parts) > 2:                            # two neighbours share one strip
        i = rng.randrange(len(parts) - 1)
        new = (axis, (*parts[:i], ("v" if axis == "u" else "u", (parts[i], parts[i + 1])), *parts[i + 2:]))
    else:                                                           # the other direction
        new = ("v" if axis == "u" else "u", parts)
    out[k] = _tidy(_put(blocks[k], at, new))
    return tuple(out)


def _dropped(tree: Tree, rid: str) -> Tree:
    if isinstance(tree, str):
        return tree
    return tree[0], tuple(_dropped(p, rid) for p in tree[1] if p != rid)


def _standing(plan: EditablePlan, locked: Set[str]) -> Set[str]:
    """Rooms that are not moved: the locked ones, the passage and the car bay."""
    return {rid for rid in plan.cells if rid in locked or plan.kind(rid) in PASSAGES or plan.kind(rid) == "parking"}


def _parts(plan: EditablePlan, fixed: Set[str]) -> Tuple[Tuple[Tree, ...], List[_Shape]]:
    """The parts of the house between the fixed rooms: how each is divided, and its outline."""
    try:
        tree = _cut_tree(plan.cells)
    except EditError:                       # a car bay in front of the house is no part of the cuts
        tree = _cut_tree({rid: p for rid, p in plan.cells.items() if plan.kind(rid) != "parking"})
    blocks = tuple(_free_blocks(tree, fixed))
    return blocks, [_Shape.of(_region(plan, _ids(block))) for block in blocks]


def replan(
    plan: EditablePlan, prog: _Program, sizer: _Sizer, locked: Set[str], attempt: int = 0, wanted: int = 12,
) -> List[EditablePlan]:
    """Other arrangements of the unlocked rooms, best first.

    Locked rooms, the passage and the car bay stay exactly where they are; every
    other part of the house is divided again among the rooms that stood there.
    Deterministic: the same ``attempt`` gives the same answer.
    """
    fixed = _standing(plan, locked)
    free = [rid for rid in plan.cells if rid not in fixed]
    if len(free) < 2:
        raise EditError("Unlock at least two rooms: there is nothing to rearrange.")
    start, regions = _parts(plan, fixed)
    leaves = {rid: sizer.leaf(plan.specs[rid]) for rid in plan.cells}
    standing = {rid: _Cell.of(plan.specs[rid], _Shape.of(plan.cells[rid])) for rid in fixed}
    now = _picture({rid: _Cell.of(plan.specs[rid], _Shape.of(p)) for rid, p in plan.cells.items()})

    rng = random.Random(7919 * attempt + 17)
    seen: Set[Tuple[Tree, ...]] = set()
    pool: List[Tuple[Tree, ...]] = [start]
    found: Dict[frozenset, Tuple[float, Dict[str, _Cell]]] = {}
    for _ in range(MAX_TRIES):
        blocks = rng.choice(pool[-6:]) if rng.random() < 0.6 else start
        for _step in range(rng.choice((1, 1, 2, 2, 3, 4))):
            blocks = _changed(blocks, rng)
        if blocks in seen:
            continue
        seen.add(blocks)
        built = _divided(blocks, regions, leaves, plan.specs)
        if built is None:
            continue
        cells = {**standing, **built}
        if _rule_problem(cells, prog) is not None:
            continue
        picture = _picture(cells)
        if len(picture - now) < 2:
            continue                        # looks the same as what the user already has
        score = _score(cells, leaves, prog)
        if picture not in found or score < found[picture][0]:
            found[picture] = (score, cells)
        pool.append(blocks)
    out: List[EditablePlan] = []
    chosen: List[frozenset] = []
    for picture, (_, cells) in sorted(found.items(), key=lambda kv: (kv[1][0], sorted(kv[0]))):
        if len(out) >= wanted:
            break
        if any(len(picture - other) < 2 for other in chosen):
            continue
        try:
            out.append(plan.with_cells({**{rid: plan.cells[rid] for rid in fixed}, **{r: cells[r].poly.polygon() for r in cells if r not in fixed}}))
            chosen.append(picture)
        except EditError:
            continue
    return out


def _region(plan: EditablePlan, ids: Sequence[str]) -> Polygon:
    region = unary_union([shapely.set_precision(plan.cells[rid], 1e-6) for rid in ids])
    if not isinstance(region, Polygon) or region.interiors:
        raise EditError("The unlocked rooms are not next to each other in a way that can be planned again.")
    return region.simplify(1e-6)


def _picture(cells: Dict[str, _Cell]) -> frozenset:
    """What stands where, to half a metre: two bedrooms changing places are the same picture."""
    return frozenset((c.spec.type, *(round(2.0 * x) for x in c.poly.centroid())) for c in cells.values())


def _divided(
    blocks: Tuple[Tree, ...], regions: Sequence[_Shape], leaves: Dict[str, Leaf], specs: Dict[str, RoomSpec],
    sizes: Optional[Dict[str, float]] = None,
) -> Optional[Dict[str, _Cell]]:
    """Cut every region among its rooms; ``None`` when a room comes out unusable.

    ``sizes`` are the areas to aim at (default: what suits each room best).
    """
    out: Dict[str, _Cell] = {}
    for block, region in zip(blocks, regions):
        ids = _ids(block)
        shared = _allocate([leaves[rid] for rid in ids], region.area)
        if shared is None:
            return None
        if sizes is not None:
            share = region.area / sum(sizes[rid] for rid in ids)
            shared = {rid: sizes[rid] * share for rid in ids}
        node = _node(block, leaves)
        levels = {"u": sorted({p[0] for p in region.pts}), "v": sorted({p[1] for p in region.pts}), "snap": [0.0]}
        for repair in range(MAX_REPAIRS + 1):
            shapes: Dict[str, _Shape] = {}
            if not _carve(node, region, shared, levels, shapes):
                return None
            built = {rid: _Cell.of(specs[rid], shape) for rid, shape in shapes.items()}
            grown: Dict[str, float] = {}
            for rid, cell in built.items():
                problem = _shape_problem(cell, (leaves[rid].lo, leaves[rid].hi))
                if problem is None:
                    continue
                if problem not in ("narrow", "area", "stub") or repair == MAX_REPAIRS:
                    return None
                u0, v0, u1, v1 = cell.poly.bounds
                if problem == "narrow":
                    grown[rid] = 1.04 * _least_width(cell) / min(u1 - u0, v1 - v0)
                elif problem == "stub":
                    grown[rid] = 1.05
                elif cell.poly.area > leaves[rid].hi:
                    grown[rid] = 0.98 * leaves[rid].hi / cell.poly.area
                else:
                    grown[rid] = 1.02 * leaves[rid].lo / cell.poly.area
            if not grown:
                out.update(built)
                break
            for rid, k in grown.items():
                if not 0.4 < k < 2.0:
                    return None
                shared[rid] *= k
    return out


def _node(tree: Tree, leaves: Dict[str, Leaf]):
    if isinstance(tree, str):
        return replace(leaves[tree], fixed={})
    return Split(tree[0], [_node(part, leaves) for part in tree[1]])

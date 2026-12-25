"""
Planning rooms around parts of a house that are already there.

The plot search (``plot_search``) divides a whole piece of land.  Here some rooms must not
move (locked rooms when a plan is changed, the staircase for a floor above), so only the land
around them is divided: by the same cuts, judged by the same house rules, with the standing
rooms taking part in every check.  The effort is counted and the random numbers have a fixed
seed, so the same job gives the same plans.

Everything is in the plan's (u, v) frame.
"""
from __future__ import annotations

import logging
import math
import random
from dataclasses import dataclass
from typing import Dict, Iterator, List, Mapping, Optional, Sequence, Set, Tuple

import shapely
from shapely.geometry import LineString, Polygon
from shapely.ops import split, unary_union

from ..bsp import RoomSpec
from ..stairs import MIN_STAIR_OPENING_WALL_M
from .architect import PASSAGE_ID, PASSAGE_WIDTH_M, SPINE_WIDTH_M, TOILETS, _Program
from .plot_bsp import _Cell, _Shape
from .plot_search import (
    GARDEN,
    PARTS,
    START_TRIES,
    Tree,
    _cut,
    _groups,
    _halls,
    _judge_rules,
    _options,
    _places,
    _Search,
    _State,
    _tidy,
    _Verdict,
    _Walls,
)

logger = logging.getLogger(__name__)

MAX_PARTS = 4
MIN_PART_M2 = 0.6                     # less land than this left over is a sliver nobody can use
# where a stair is reached from: the lobby of a house
LANDINGS = frozenset({"passage", "corridor", "living", "foyer", "lobby"})


@dataclass(frozen=True)
class Wall:
    """A stretch of wall: ``along_u`` walls lie at v = ``level`` and run from ``lo`` to ``hi`` in u."""
    along_u: bool
    level: float
    lo: float
    hi: float

    def shared_with(self, cell: _Cell) -> float:
        """How much of this stretch ``cell`` has as its own wall."""
        walls = ((v, a, b) for v, a, b, _ in cell.along_u) if self.along_u else iter(cell.along_v)
        return max((min(self.hi, b) - max(self.lo, a) for level, a, b in walls if abs(level - self.level) < 1e-3), default=0.0)


@dataclass(frozen=True)
class Job:
    """What is to be planned.

    ``outline`` is the whole land of this job (a simple polygon).  ``fixed`` rooms stay as they
    are; ``rooms`` are placed around them.  ``specs`` describes both.  A fixed passage must be
    listed under ``PASSAGE_ID``.
    """
    outline: Polygon
    specs: Mapping[str, RoomSpec]
    rooms: Sequence[str]
    fixed: Mapping[str, Polygon]
    open_ground: bool = False                 # land may stay unbuilt: a terrace
    needs_entrance: bool = False
    stair_entry: Optional[Wall] = None        # the wall the stair is entered through
    optional: Sequence[str] = ()              # may be left out when not everything fits
    reference: Optional[Mapping[str, Polygon]] = None     # the plan as it was: what was fine then stays fine
    align: Sequence[Polygon] = ()             # walls elsewhere that new walls should line up with


@dataclass(frozen=True)
class Infilled:
    cells: Dict[str, Polygon]                 # every room, fixed ones included
    left_out: Tuple[str, ...]
    cost: float


class _Excusing(_Verdict):
    """A verdict that does not count what was already true of the rooms that stand."""

    def __init__(self, excused: Set[Tuple[str, str]]):
        super().__init__()
        self.excused = excused

    def add(self, rid: str, what: str, amount: float = 0.0) -> None:
        if (rid, what) not in self.excused:
            super().add(rid, what, amount)


def land_around(outline: Polygon, taken: Sequence[Polygon]) -> Optional[List[Polygon]]:
    """``outline`` without the ``taken`` rooms, as pieces without holes; ``None`` when unusable."""
    rest = shapely.set_precision(outline, 1e-6)
    if taken:
        rest = rest.difference(unary_union([shapely.set_precision(p, 1e-6) for p in taken]))
    pending = [g for g in getattr(rest, "geoms", [rest]) if isinstance(g, Polygon) and g.area > MIN_PART_M2]
    pieces: List[Polygon] = []
    while pending:
        piece = pending.pop()
        if len(pending) + len(pieces) >= MAX_PARTS:
            return None
        if not piece.interiors:
            pieces.append(piece.simplify(1e-6))
            continue
        # a room stands in the middle: cut the land along its near edge, so that no hole is left
        hole = Polygon(piece.interiors[0])
        x0, y0, x1, _ = piece.bounds
        level = hole.bounds[1]
        halves = split(piece, LineString([(x0 - 1.0, level), (x1 + 1.0, level)]))
        cut = [g for g in halves.geoms if isinstance(g, Polygon) and g.area > MIN_PART_M2]
        if len(cut) < 2 and not any(not g.interiors for g in cut):
            return None
        pending += cut
    return sorted(pieces, key=lambda p: (round(p.bounds[1], 3), round(p.bounds[0], 3)))


class _Infill(_Search):

    def __init__(self, job: Job, prog: _Program, parts: Sequence[Polygon], factor: float, seed: int, deadline: float):
        outline = _Shape([(q[0], q[1]) for q in job.outline.exterior.coords[:-1]])
        super().__init__(outline, prog, [job.specs[r] for r in job.rooms], factor, seed, None, job.optional, 0.0, deadline)
        self.job = job
        self.fixed = {rid: _Cell.of(job.specs[rid], _Shape.of(poly)) for rid, poly in job.fixed.items()}
        for rid, cell in self.fixed.items():
            self.specs[rid] = cell.spec
            if rid != PASSAGE_ID:
                self.leaves[rid] = self.sizer.leaf(cell.spec)
        self.parts = [_Shape.of(p) for p in parts]
        self.open_area = sum(p.area for p in self.parts)
        self.land = job.outline.area
        for poly in (*job.fixed.values(), *job.align):
            for x, y in poly.exterior.coords:
                self.levels["u"].append(x)
                self.levels["v"].append(y)
        self.levels = {axis: sorted(set(values)) for axis, values in self.levels.items()}
        self.halls = [hall for part in self.parts for hall in _halls(part)]
        self.excused: Set[Tuple[str, str]] = set()
        if job.reference:
            self.excused = self._already_true(job.reference)

    def _already_true(self, reference: Mapping[str, Polygon]) -> Set[Tuple[str, str]]:
        cells = {rid: _Cell.of(self.job.specs[rid], _Shape.of(p)) for rid, p in reference.items() if rid in self.job.specs}
        verdict = _Verdict()
        _judge_rules(cells, _Walls(cells), self.prog, self.plot.bounds[1], verdict)
        return {(rid, what) for rid, what, _ in verdict.faults if rid in self.fixed}

    # ── hooks of the search ──

    def _verdict(self) -> _Verdict:
        return _Excusing(self.excused)

    def _shapes(self, state: _State) -> Dict[str, _Shape]:
        shapes: Dict[str, _Shape] = {}
        trees = [state.tree] if len(self.parts) == 1 else state.tree[1:]
        for tree, part in zip(trees, self.parts):
            _cut(tree, part, state.areas, state.width, self.levels, state.snap, shapes, state.hall)
        return shapes

    def _extra_rules(self, cells: Dict[str, _Cell], verdict: _Verdict) -> None:
        entry = self.job.stair_entry
        if entry is None:
            return
        best = max((entry.shared_with(c) for c in cells.values() if c.spec.type in LANDINGS), default=0.0)
        needed = min(MIN_STAIR_OPENING_WALL_M, entry.hi - entry.lo)
        if best < needed - 1e-3:
            verdict.add(PASSAGE_ID, "access", 1.0 - best / needed)

    # ── first plans ──

    def starts(self) -> Iterator[_State]:
        rooms = list(self.job.rooms)
        attached = {t: b for t, b in self.prog.attachments().items() if t in rooms and b in rooms}
        kinds = {rid: self.specs[rid] for rid in rooms}
        most = sum(self.leaves[rid].hi for rid in rooms) + 14.0
        roomy = self.open_area > 0.9 * most
        for _ in range(START_TRIES):
            items: Dict[str, Tree] = {
                bed: [self.rng.choice("uv"), bed, toilet] for toilet, bed in attached.items()
            }
            for rid in rooms:
                if rid not in attached and rid not in items:
                    items[rid] = rid
            public = [t for rid, t in items.items() if kinds[rid].zone in ("public", "service") and kinds[rid].type not in TOILETS]
            private = [t for t in items.values() if t not in public]
            self.rng.shuffle(public)
            self.rng.shuffle(private)
            passage = PASSAGE_ID not in self.fixed and self.rng.random() < 0.85
            template = self.rng.choice(("rows", "cols", "spine", "free"))
            if len(self.parts) == 1:
                tree = self._arrangement(template, public, private, passage)
            else:
                tree = self._spread_over_parts([*public, *private], passage)
            areas = {rid: self._first_size(self.leaves[rid], roomy) for rid in rooms}
            state = _State(
                tree, areas, SPINE_WIDTH_M if template == "spine" else PASSAGE_WIDTH_M,
                self.rng.choice((0.0, 0.0, 0.9)), {}, template,
            )
            if self.halls and self.rng.random() < 0.5:
                state.hall = self.rng.choice(self.halls)
            if self.job.open_ground and (roomy or self.rng.random() < 0.3):
                state = self._with_garden(state)
            yield state

    def _arrangement(self, template: str, public: List[Tree], private: List[Tree], passage: bool) -> Tree:
        rng = self.rng
        hall: List[Tree] = [PASSAGE_ID] if passage else []
        if template == "free" or not public or not private:
            return self._random_cuts([*public, *private, *hall])
        if template == "spine" and len(private) >= 2:
            half = len(private) // 2
            tree: Tree = ["v", ["u", *public], ["u", ["v", *private[:half]], *hall, ["v", *private[half:]]]]
        else:
            axis, other = ("u", "v") if template == "cols" else ("v", "u")
            sides: List[Tree] = [[other, *public], [other, *private]]
            if rng.random() < 0.5:
                sides.reverse()
            tree = [axis, sides[0], *hall, sides[1]]
        return _tidy(tree)

    def _random_cuts(self, items: List[Tree]) -> Tree:
        items = list(items)
        self.rng.shuffle(items)
        while len(items) > 1:
            i = self.rng.randrange(len(items) - 1)
            items[i:i + 2] = [[self.rng.choice("uv"), items[i], items[i + 1]]]
        return _tidy(items[0])

    def _size_of(self, tree: Tree) -> float:
        return self.leaves[tree].pref if isinstance(tree, str) else sum(self._size_of(t) for t in tree[1:])

    def _spread_over_parts(self, items: List[Tree], passage: bool) -> Tree:
        groups: List[List[Tree]] = [[] for _ in self.parts]
        free = [p.area for p in self.parts]
        order = list(items)
        self.rng.shuffle(order)
        order.sort(key=self._size_of, reverse=True)
        for item in order:
            best = max(range(len(free)), key=lambda i: free[i] + self.rng.uniform(0.0, 4.0))
            groups[best].append(item)
            free[best] -= self._size_of(item)
        if passage:
            entry = self.job.stair_entry
            index = max(range(len(free)), key=lambda i: self.parts[i].area)
            if entry is not None:
                near = [i for i, p in enumerate(self.parts) if p.polygon().distance(_line(entry)) < 0.05]
                index = self.rng.choice(near) if near else index
            groups[index].append(PASSAGE_ID)
        for i, group in enumerate(groups):
            if not group:                        # a piece of land no room went to stays open
                garden = f"{GARDEN}{i}"
                group.append(garden)
        return [PARTS, *(self._random_cuts(group) for group in groups)]

    def judge(self, state: _State, limit: float = math.inf):
        for rid in _leaf_ids(state.tree):
            if rid.startswith(GARDEN) and rid not in state.areas:
                state.areas[rid] = 3.0
        return super().judge(state, limit)

    # ── changes that keep the pieces of land apart ──

    def _with_garden(self, state: _State) -> _State:
        if not self.job.open_ground:
            return state
        if isinstance(state.tree, str) or state.tree[0] != PARTS:
            return super()._with_garden(state)
        taken = [int(rid[len(GARDEN):]) for rid in state.areas if rid.startswith(GARDEN)]
        rid = f"{GARDEN}{max(taken, default=-1) + 1}"
        state.areas[rid] = max(3.0, 0.08 * self.open_area)
        i = self.rng.randrange(1, len(state.tree))
        pair = [state.tree[i], rid] if self.rng.random() < 0.5 else [rid, state.tree[i]]
        state.tree[i] = _tidy([self.rng.choice("uv"), *pair])
        return state

    def _take_out(self, state: _State, rid: str) -> None:
        if not isinstance(state.tree, str) and state.tree[0] == PARTS and rid in state.tree[1:]:
            # the only room of a piece of land: open land takes its place
            taken = [int(r[len(GARDEN):]) for r in state.areas if r.startswith(GARDEN)]
            garden = f"{GARDEN}{max(taken, default=-1) + 1}"
            state.areas[garden] = 3.0
            state.tree[state.tree.index(rid)] = garden
            return
        super()._take_out(state, rid)

    def _corner_cut_off(self, state: _State, found, rid: str):
        return super()._corner_cut_off(state, found, rid) if self.job.open_ground else self._moved(state, rid)

    def _moved(self, state: _State, rid: Optional[str] = None) -> _State:
        if not _groups(state.tree) or len(self._movable(state)) < 2:
            return state
        return super()._moved(state, rid)

    def _swapped(self, state: _State, rid: Optional[str] = None) -> _State:
        return super()._swapped(state, rid) if len(self._movable(state)) > 1 else state

    def _reordered(self, state: _State) -> _State:
        return super()._reordered(state) if _groups(state.tree) else state

    def _turned(self, state: _State) -> _State:
        return super()._turned(state) if _groups(state.tree) else state


def _leaf_ids(tree: Tree) -> List[str]:
    return [tree] if isinstance(tree, str) else [g[i] for g, i in _places(tree)]


def _line(wall: Wall) -> LineString:
    ends = [(wall.lo, wall.level), (wall.hi, wall.level)] if wall.along_u else [(wall.level, wall.lo), (wall.level, wall.hi)]
    return LineString(ends)


def plan_infill(
    job: Job, prog: _Program, factor: float, seed: int, effort: float = 0.5, deadline: float = math.inf, wanted: int = 3,
) -> List[Infilled]:
    """Up to ``wanted`` different sound ways to plan ``job``, best first; empty when none is found."""
    if not job.rooms or job.outline.is_empty or job.outline.interiors:
        return []
    parts = land_around(job.outline, list(job.fixed.values()))
    if not parts:
        return []
    needed = sum(job.specs[r].min_area_sqm for r in job.rooms if r not in job.optional)
    if needed > sum(p.area for p in parts) * 1.02:
        return []
    search = _Infill(job, prog, parts, factor, seed, deadline)
    try:
        found = search.run(effort)
    except (ValueError, ZeroDivisionError, IndexError) as exc:       # odd slivers of land
        logger.warning("Infill search failed: %s", type(exc).__name__)
        return []
    if not found:
        logger.info("Infill: no sound plan; left over: %s", search.unsolved)
    return [
        Infilled(
            {rid: cell.poly.polygon() for rid, cell in plan.cells.items()},
            tuple(sorted(plan.state.left_out)), plan.verdict.cost,
        )
        for plan in _options(found, wanted)
    ]

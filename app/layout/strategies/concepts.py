"""Design concepts: the same rooms on the same plot, planned around a different idea.

The plot search left to itself keeps the house against the road and the open land behind it,
and its best plans are close relatives.  A concept is one more requirement on that search, so
that the person choosing gets houses that are really different:

``front``   a lawn in front of the house, beside the car,
``court``   a private garden court: the house shuts it off from the road and flanks it,
``side``    a garden along one side of the house,
``back``    a private garden behind the house,
``wing``    the bedrooms together on one side of the house instead of behind the living room.

Everything else is the plot search: the house still follows the plot, every house rule holds
and the finished plan goes through the same audit.  The essential adjacencies of the plan the
concept is an alternative to are rules here, not merely preferences: the extra requirement
would otherwise be bought with the door between living and dining.  No room is left out for a concept; when
the plot cannot carry it, there is simply no such option.

A concept is an extra, so unlike the plot search itself it stops at its ``deadline`` whether
it has found a plan or not.
"""
from __future__ import annotations

import logging
import math
from typing import AbstractSet, Dict, Iterator, List, Optional, Sequence, Tuple

from shapely.geometry import Polygon

from ...config import SPACIOUSNESS_FACTORS
from ..adjacency_rules import canonical_type, evaluate_adjacency
from ..bsp import RoomSpec
from .architect import BEDROOMS, PASSAGE_ID, PlanningError
from .plot_bsp import _Plan, as_result
from .plot_search import (
    GARDEN,
    SEED,
    _Cell,
    _different,
    _Found,
    _groups,
    _options,
    _places,
    _Search,
    _Shape,
    _Site,
    _State,
    _tidy,
    _Verdict,
)

logger = logging.getLogger(__name__)

GARDEN_CONCEPTS = ("front", "court", "side", "back")
CONCEPTS = (*GARDEN_CONCEPTS, "wing")

# What a garden needs to be worth the name: least share of the buildable land, within limits (m2).
_GARDEN_SHARE, _GARDEN_LEAST_M2, _GARDEN_MOST_M2 = 0.07, 9.0, 22.0
# (least extent along the road, least extent into the plot) of a garden in each place, m.
_GARDEN_SIZE: Dict[str, Tuple[float, float]] = {"front": (2.5, 1.8), "court": (2.2, 2.2), "side": (2.0, 4.0), "back": (2.5, 1.8)}
_TOUCH_M = 0.2                    # a garden this close to a room lies against it
_GARDEN_LAND_COST = 0.6           # the open land is the point of these plans, not a waste
_ELSEWHERE_COST = 1.2             # per share of the open land that lies somewhere else than the concept says
_SEED_OFFSET = 101                # each concept searches its own way
_LEAST_STARTS = 8                 # first plans looked at even when there is no time left
# Share of the plot search's work spent on a concept.  The front garden is the hardest to find and
# gets more; the others find plans as good with less (measured on uneven plots).
_EFFORT, _EFFORT_BY_CONCEPT = 0.5, {"front": 0.7}


def garden_need_m2(land_m2: float) -> float:
    return min(_GARDEN_MOST_M2, max(_GARDEN_LEAST_M2, _GARDEN_SHARE * land_m2))


def _along(a0: float, a1: float, b0: float, b1: float) -> float:
    return min(a1, b1) - max(a0, b0)


def _garden_shortfall(concept: str, shape: _Shape, rooms: Sequence[Tuple[float, float, float, float]], need: float) -> Tuple[float, bool]:
    """How far one piece of open land is from the garden of ``concept``, 0 when it is that garden.

    The flag says that more area would help.
    """
    u0, v0, u1, v1 = shape.bounds
    behind = [r for r in rooms if _along(r[0], r[2], u0, u1) >= 1.0 and r[1] >= v1 - _TOUCH_M]
    before = [r for r in rooms if _along(r[0], r[2], u0, u1) >= 1.0 and r[3] <= v0 + _TOUCH_M]
    against_behind = any(r[1] <= v1 + _TOUCH_M for r in behind)
    against_before = any(r[3] >= v0 - _TOUCH_M for r in before)
    beside = any(
        _along(r[1], r[3], v0, v1) >= 1.5 and (abs(r[2] - u0) <= _TOUCH_M or abs(r[0] - u1) <= _TOUCH_M)
        for r in rooms
    )
    least_u, least_v = _GARDEN_SIZE[concept]
    small = max(0.0, 1.0 - shape.area / need) + max(0.0, 1.0 - (u1 - u0) / least_u) + max(0.0, 1.0 - (v1 - v0) / least_v)
    if concept == "front":           # open to the road, with the house behind most of its width
        covered = sum(_along(r[0], r[2], u0, u1) for r in behind if r[1] <= v1 + _TOUCH_M)
        wrong = (0.6 if before else 0.0) + 0.8 * max(0.0, 1.0 - covered / (0.6 * (u1 - u0)))
    elif concept == "back":
        wrong = (0.6 if behind else 0.0) + (0.0 if against_before else 0.6)
    elif concept == "side":
        wrong = (0.0 if beside else 0.6) + (0.3 if behind else 0.0) + (0.3 if before else 0.0)
    else:                            # court: the house between it and the road, and beside or beyond it
        wrong = (0.0 if against_before else 0.6) + (0.0 if beside or against_behind else 0.6)
    return small + wrong, small > 0.0


class _ConceptSearch(_Search):
    """The plot search with the requirement of one concept added."""

    def __init__(self, concept: str, *args, keeps: AbstractSet[Tuple[str, str, str]] = frozenset(), **kwargs):
        super().__init__(*args, **kwargs)
        self.concept = concept
        self.keeps = keeps                       # (kind, type, type) of the adjacencies that must hold
        self._gardens: List[Tuple[str, _Shape]] = []
        if concept in GARDEN_CONCEPTS:
            self.land_cost = _GARDEN_LAND_COST

    def _shapes(self, state: _State) -> Dict[str, _Shape]:
        shapes = super()._shapes(state)
        self._gardens = [(rid, shape) for rid, shape in shapes.items() if rid.startswith(GARDEN) and shape.area > 0.3]
        return shapes

    # ── the requirement ──

    def _extra_rules(self, cells: Dict[str, _Cell], verdict: _Verdict) -> None:
        self._essential_adjacencies(cells, verdict)
        if self.concept == "wing":
            self._bedroom_wing(cells, verdict)
            return
        rooms = [cell.poly.bounds for cell in cells.values()]
        need = garden_need_m2(self.land)
        judged = [(*_garden_shortfall(self.concept, shape, rooms, need), rid, shape.area) for rid, shape in self._gardens]
        amount, small, rid, _ = min(judged, default=(1.5, False, "", 0.0))
        if amount > 1e-9:
            verdict.add(rid or "concept", "small" if small else "concept", amount)
        total = sum(area for *_, area in judged)
        if total:                        # spare land belongs where the concept has its garden
            placed = sum(area for short, _, _, area in judged if short <= 1e-9)
            verdict.niceness += _ELSEWHERE_COST * (1.0 - placed / total)

    def _essential_adjacencies(self, cells: Dict[str, _Cell], verdict: _Verdict) -> None:
        if not self.keeps:
            return
        types = {rid: cell.spec.type for rid, cell in cells.items()}
        for item in evaluate_adjacency(types, self.walls.between)[1]:
            if item["satisfied"] or (item["kind"], *item["pair"]) not in self.keeps:
                continue
            blamed = next((rid for rid, kind in types.items() if canonical_type(kind) == item["pair"][0]), "concept")
            verdict.add(blamed, "access", 0.5)

    def _bedroom_wing(self, cells: Dict[str, _Cell], verdict: _Verdict) -> None:
        """All bedrooms to one side of the living room, none straight behind it."""
        living = next((c for c in cells.values() if c.spec.type == "living"), None)
        beds = [(rid, c.poly.bounds) for rid, c in cells.items() if c.spec.type in BEDROOMS]
        if living is None or not beds:
            return
        u0, _, u1, _ = living.poly.bounds
        middle = 0.5 * (u0 + u1)
        right = sum((b[0] + b[2]) / 2.0 > middle for _, b in beds) * 2 >= len(beds)
        for rid, (b0, _, b1, _) in beds:
            behind = _along(u0, u1, b0, b1) / (b1 - b0)          # share of the bedroom's width in the living room's strip
            wrong_side = ((b0 + b1) / 2.0 > middle) != right
            if behind > 0.34 or wrong_side:
                verdict.add(rid, "wing", behind)

    # ── first plans that already have the idea ──

    def changed(self, found: _Found) -> Optional[_State]:
        return None if self.late() else super().changed(found)

    def starts(self) -> Iterator[_State]:
        for number, state in enumerate(super().starts()):
            if number >= _LEAST_STARTS and self.late():
                return
            if self.concept in GARDEN_CONCEPTS and not any(rid.startswith(GARDEN) for rid in state.areas):
                state = self._with_garden(state)
            yield state

    def _with_garden(self, state: _State) -> _State:
        if self.concept not in GARDEN_CONCEPTS or self.rng.random() < 0.15:
            return super()._with_garden(state)
        taken = [int(rid[len(GARDEN):]) for rid in state.areas if rid.startswith(GARDEN)]
        rid = f"{GARDEN}{max(taken, default=-1) + 1}"
        state.areas[rid] = max(garden_need_m2(self.plot.area) * 1.2, 0.1 * self.plot.area)
        if self.concept == "back":
            state.tree = ["v", state.tree, rid]
        elif self.concept == "side":
            state.tree = ["u", rid, state.tree] if self.rng.random() < 0.5 else ["u", state.tree, rid]
        elif self.concept == "front":
            bays = {s.id for s in self.specs.values() if s.type == "parking"}
            places = [(g, i) for g, i in _places(state.tree) if g[i] != PASSAGE_ID and g[i] not in bays]
            living = [(g, i) for g, i in places if g[i] in self.specs and self.specs[g[i]].type == "living"]
            group, i = self.rng.choice(living if living and self.rng.random() < 0.6 else places)
            group[i] = ["v", rid, group[i]]                        # v grows away from the road: garden first
        else:                                                      # court: a gap in a row of rooms
            rows = [g for g in _groups(state.tree) if g[0] == "u"]
            if rows:
                row = self.rng.choice(rows)
                row.insert(self.rng.randint(1, len(row)), rid)
            else:
                state.tree = ["u", state.tree, rid]
        state.tree = _tidy(state.tree)
        return state


def generate_concept(
    concept: str,
    inner_polygon: Polygon,
    specs: List[RoomSpec],
    facing: str = "north",
    road_side: str = "front",
    entrance_width: float = 1.2,
    spaciousness: str = "fill",
    vastu: bool = False,
    wanted: int = 2,
    effort: Optional[float] = None,
    deadline: float = math.inf,
    min_footprint_m2: float = 0.0,
    keeps: AbstractSet[Tuple[str, str, str]] = frozenset(),
) -> List[Dict]:
    """Up to ``wanted`` plans of ``concept`` that hold every room in ``specs``; empty when there is none.

    ``keeps`` names adjacencies every plan must have, as (kind, room type, room type).
    """
    if concept not in CONCEPTS:
        raise ValueError(f"unknown concept {concept!r}")
    site = _Site.of(inner_polygon, specs, facing, road_side, entrance_width, vastu, min_footprint_m2)
    if site is None:
        return []
    # Gardens need land left over, so rooms keep their usual size instead of growing to fill the plot;
    # not so under a floor above, which needs all the house it was asked to stand on.
    size = "standard" if concept in GARDEN_CONCEPTS and not min_footprint_m2 else spaciousness
    search = _ConceptSearch(
        concept, site.coarse, site.prog, specs, SPACIOUSNESS_FACTORS.get(size, 1.0),
        SEED + _SEED_OFFSET * (1 + CONCEPTS.index(concept)), site.faces_road, deadline=deadline, keeps=keeps,
    )
    found: List[_Found] = search.on(site.exact, search.run(effort or _EFFORT_BY_CONCEPT.get(concept, _EFFORT)))
    good = [plan for plan in found if site.arrives_well(plan)]
    logger.info("Concept %s: %d sound plans", concept, len(good))
    out: List[Dict] = []
    for number, plan in enumerate(_options(_different(sorted(good, key=lambda f: f.verdict.cost), len(good)), wanted), start=1):
        try:
            out.append(as_result(
                _Plan(plan.cells, plan.verdict.cost), specs, site.frame, f"concept_{concept}_{number}", size, sorted(plan.state.left_out),
            ))
        except PlanningError:
            continue
    return out

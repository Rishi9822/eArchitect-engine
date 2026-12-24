"""
More plot-shaped layouts from the ones already found.

The main planner sometimes finds only one or two layouts that fill an irregular plot.
Instead of filling the list with a rectangular house, the rooms of a plan that does
follow the plot are arranged again inside the same outline (``edit.replan``).  Only
arrangements that look different from what is already shown are of any use.
"""
from __future__ import annotations

import logging
from collections import defaultdict
from dataclasses import replace
from typing import Dict, Iterator, List, Sequence

from shapely.geometry import Polygon
from shapely.ops import unary_union

from ..config import SPACIOUSNESS_FACTORS
from .bsp import BSPNode
from .edit import PASSAGES, EditablePlan, EditError, read_plan, replan
from .strategies.architect import ENTRANCE_CLEARANCE_M, MIN_ENTRANCE_FRONTAGE_M, _Program
from .strategies.plot_bsp import _Sizer

logger = logging.getLogger(__name__)

def program_of(plan: EditablePlan, added: Sequence[str], entrance_width: float) -> _Program:
    """The planner's programme for the rooms of an existing plan."""
    prog = _Program.from_specs([s for rid, s in plan.specs.items() if s.type not in PASSAGES and rid not in added])
    prog.entrance_width = entrance_width
    prog.entrance_frontage = max(MIN_ENTRANCE_FRONTAGE_M, entrance_width + ENTRANCE_CLEARANCE_M)
    return prog


def as_planner_result(plan: EditablePlan, strategy: str, variation: str, spaciousness: str, added: List[str]) -> dict:
    """The plan in the form the planners return, ready for walls, doors, audit and score."""
    rooms = plan.rooms_xy()
    zones: Dict[str, List[Polygon]] = defaultdict(list)
    for rid, poly in rooms.items():
        zones[plan.specs[rid].zone].append(poly)
    return {
        "strategy": strategy,
        "variation": variation,
        "spaciousness": spaciousness,
        "zone_polygons": {zone: unary_union(parts) for zone, parts in zones.items()},
        "room_leaves": {rid: BSPNode(polygon=poly, room=plan.specs[rid]) for rid, poly in rooms.items()},
        "dead_polygons": [],
        "unplaced_rooms": [],
        "added_rooms": added,
        "footprint_polygon": plan.footprint_xy(),
    }


def rearranged(raw: dict, buildable: Polygon, access: str, entrance_width: float, vastu: bool) -> Iterator[dict]:
    """Other arrangements of the rooms of a planner result inside the same house, best first."""
    specs = {rid: leaf.room for rid, leaf in raw["room_leaves"].items()}
    added = list(raw.get("added_rooms") or [])
    spaciousness = raw.get("spaciousness", "standard")
    try:
        plan = read_plan({rid: leaf.polygon for rid, leaf in raw["room_leaves"].items()}, specs, buildable, access)
        prog = program_of(plan, added, entrance_width)
        if vastu:
            prog = replace(prog, vastu_axes=(plan.frame[1], plan.frame[2]))
        sizer = _Sizer(SPACIOUSNESS_FACTORS[spaciousness], tuple(prog.attachments()), [s.id for s in prog.parking])
        plans = replan(plan, prog, sizer, set())
    except EditError as exc:
        logger.info("No other arrangement of %s: %s", raw.get("variation"), exc)
        return
    for i, other in enumerate(plans):
        result = as_planner_result(other, raw["strategy"], f"{raw['variation']}_alt{i + 1}", spaciousness, added)
        for left_out in ("unplaced_rooms", "omitted_optional_rooms"):
            result[left_out] = raw.get(left_out, [])
        yield result

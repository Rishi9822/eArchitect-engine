"""
"Plan the rest again", the wider way.

``edit.replan`` keeps the cuts of the house and reshuffles the rooms inside the
parts between the locked ones, which on an uneven plot seldom gives anything
else.  Here only the locked rooms (and the car bay) stand; the land around them
is divided afresh by the plot search (``strategies.infill``), passage included.
"""
from __future__ import annotations

import time
from dataclasses import replace
from typing import List, Optional, Sequence, Set, Tuple

import shapely
from shapely.geometry import Polygon
from shapely.ops import unary_union

from .bsp import RoomSpec
from .edit import PASSAGES, EditablePlan, EditError
from .strategies.architect import PASSAGE_ID, _Program
from .strategies.infill import Infilled, Job, Wall, plan_infill

SEARCH_EFFORT = 0.5
SEED = 101
SEEDS = 3                  # the search is luck-dependent: further starts when the first finds nothing
TRIED = 8                  # arrangements asked of the search; not all survive the audit
GAP_M2 = 0.05              # a house that keeps its shape leaves no more than this open


def renamed(plan: EditablePlan, old: str, new: str) -> EditablePlan:
    """The same plan with the room ``old`` known as ``new``."""
    if old == new or old not in plan.cells:
        return plan
    cells = {new if rid == old else rid: poly for rid, poly in plan.cells.items()}
    specs = {new if rid == old else rid: replace(spec, id=new) if rid == old else spec for rid, spec in plan.specs.items()}
    return replace(plan, cells=cells, specs=specs)


def around_locked(
    plan: EditablePlan, prog: _Program, locked: Set[str], added: Sequence[str], factor: float, attempt: int,
    passage_id: str = PASSAGE_ID, outline=None, open_ground: bool = False, stair_entry: Optional[Wall] = None,
    deadline: float = float("inf"), align: Sequence[Polygon] = (),
) -> List[Tuple[EditablePlan, List[str]]]:
    """Arrangements around the locked rooms, best first, each with its planner-made side spaces.

    ``outline`` is the land to divide (default: the house as it stands).  Unless
    ``open_ground`` it is all built on, so the house keeps its shape.  New walls
    are drawn over those of ``align`` (the floor below) where they can be.
    """
    land = outline if outline is not None else plan.footprint_uv()
    passages = [rid for rid in plan.cells if plan.kind(rid) in PASSAGES]
    main = passages[0] if passages else None
    keep = {rid for rid in plan.cells if rid in locked or plan.kind(rid) == "parking"} | set(passages[1:])
    rooms = [rid for rid in plan.cells if rid not in keep and rid != main]
    if not rooms:
        return []

    def key(rid: str) -> str:            # the search knows the passage by one name
        return PASSAGE_ID if rid == main else rid

    job = Job(
        outline=land,
        specs={key(rid): plan.specs[rid] for rid in [*rooms, *keep]},
        rooms=rooms,
        fixed={key(rid): plan.cells[rid] for rid in keep},
        open_ground=open_ground,
        needs_entrance=prog.needs_entrance,
        stair_entry=stair_entry,
        optional=[rid for rid in rooms if rid in added],
        reference={key(rid): poly for rid, poly in plan.cells.items() if rid not in added},
        align=list(align),
    )

    def sound(option: Infilled) -> Optional[Tuple[EditablePlan, List[str]]]:
        if set(option.left_out) - set(added):
            return None                               # every room asked for stays
        cells = dict(option.cells)
        specs = {rid: spec for rid, spec in plan.specs.items() if rid in cells}
        if PASSAGE_ID in cells:
            name = main or passage_id
            cells[name] = cells.pop(PASSAGE_ID)
            specs[name] = plan.specs[main] if main else RoomSpec(id=name, type="passage", zone="public", min_area_sqm=1.2)
        side_spaces = [rid for rid in cells if rid not in specs]
        for rid in side_spaces:                       # an odd corner made into a small room
            kind = rid.split("_corner_")[0]
            specs[rid] = RoomSpec(id=rid, type=kind, zone="service", min_area_sqm=1.0)
        if not open_ground:
            built = unary_union([shapely.set_precision(p, 1e-6) for p in cells.values()])
            if land.difference(built).area > GAP_M2:
                return None
        try:
            changed = replace(plan, cells=cells, specs=specs).checked()
        except EditError:
            return None
        return changed, sorted({*side_spaces, *(rid for rid in added if rid in cells)})

    out: List[Tuple[EditablePlan, List[str]]] = []
    for start in range(SEEDS):
        seed = SEED + attempt * SEEDS + start
        found = plan_infill(job, prog, factor, seed, SEARCH_EFFORT, deadline, wanted=TRIED)
        out = [arranged for option in found if (arranged := sound(option)) is not None]
        if out or time.perf_counter() > deadline:
            break
    return out

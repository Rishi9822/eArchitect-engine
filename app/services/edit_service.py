"""
Changing a finished plan (POST /api/v1/layouts/edit).

The change itself is geometry (``app.layout.edit``).  The result then goes through
exactly the same steps as a generated plan: walls, doors, windows, furniture,
audit and score.  A moved wall or a swap is returned even when it breaks a rule,
with the problems listed, so the user can see why and undo it; new arrangements
are only returned when they are valid.

A house with a first floor is sent with both floors; the operation names the one
it changes.  Both are checked again: the staircase must not move, and the floor
above must stay over the floor below.
"""
from __future__ import annotations

import logging
import time
import uuid
from dataclasses import replace
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Set, Tuple

from shapely.geometry import Polygon

from ..api.errors import EditInvalidError, EditNoAlternativeError
from ..config import (
    ENGINE_BUILD, ENGINE_VERSION, REQUEST_TIMEOUT_S, ROOM_PROGRAM_SPECS, RULES_VERSION, SPACIOUSNESS_FACTORS,
    VARIANT_PROGRAM_SPECS, ZONE_MAP,
)
from ..layout.alternatives import as_planner_result, program_of
from ..layout.bsp import RoomSpec, build_room_specs
from ..layout.edit import (
    EditablePlan, EditError, OVERLAP_M2, PASSAGES, _picture, move_wall, read_plan, replan, swap_rooms,
)
from ..layout.entrance import access_facing
from ..layout.frame import to_uv
from ..layout.replan_around import around_locked, renamed
from ..layout.strategies.architect import PASSAGE_ID, _Program
from ..layout.strategies.infill import Wall
from ..layout.strategies.plot_bsp import _Cell, _Shape, _Sizer
from ..models.edit_models import EditLayoutRequest, PlanRoom
from ..optimization.ranking import rank_value
from .layout_service import (
    _lacks_essentials, _process_single_candidate, attach_movable_walls, clamp_entrance, describe_upper_floor,
    expand_requirements, lock_stair, prepare_site, site_output,
)
from .upper_floor import UPPER_PREFIX, GroundFloor, keeps_common_toilet, planner_result, upper_request

logger = logging.getLogger(__name__)

MAX_ALTERNATIVES = 3
SEARCH_TIME_LIMIT_S = 0.4 * REQUEST_TIMEOUT_S      # the wider search of "plan the rest again"
STAIR_MOVED_M2 = 0.02

# one way the house could look after the change: (ground floor, first floor, planner-made rooms of the changed floor)
Change = Tuple[EditablePlan, Optional[EditablePlan], List[str]]


def _room_specs(rooms: Sequence[PlanRoom], asked: Sequence[RoomSpec]) -> Dict[str, RoomSpec]:
    """What the user asked for each room of the plan; side spaces get the engine's own limits."""
    wanted = {s.id: s for s in asked}
    specs: Dict[str, RoomSpec] = {}
    for room in rooms:
        kind = room.type.lower()
        limits = ROOM_PROGRAM_SPECS.get(kind, {"min": 1.0, "max": 40.0})
        spec = wanted.get(room.id)
        if spec is None or spec.type != kind:
            spec = RoomSpec(
                id=room.id, type=kind, zone=ZONE_MAP.get(kind, "service"),
                min_area_sqm=limits["min"], max_area_sqm=limits["max"] * SPACIOUSNESS_FACTORS["fill"],
                max_aspect_ratio=30.0 if kind in PASSAGES else 4.0,
                **({} if spec is None else {"priority": spec.priority}),
            )
        if room.variant:
            sizes = VARIANT_PROGRAM_SPECS[room.variant]
            spec = replace(
                spec, variant=room.variant, min_area_sqm=sizes["min"], max_area_sqm=sizes["max"],
                min_width_m=sizes["min_width"], min_length_m=sizes["min_width"], size_factor=1.0,
            )
        specs[room.id] = spec
    return specs


def _stair_of(plan: EditablePlan) -> Optional[str]:
    return next((rid for rid in plan.cells if plan.kind(rid) == "staircase"), None)


def _check_floors(ground: EditablePlan, upper: EditablePlan) -> None:
    """The stair stands where it stood on both floors, and nothing upstairs hangs in the air."""
    below, above = _stair_of(ground), _stair_of(upper)
    if below is None or above != below or ground.cells[below].symmetric_difference(upper.cells[above]).area > STAIR_MOVED_M2:
        raise EditError("The staircase joins the two floors: its walls cannot be moved.")
    roof = ground.footprint_uv().buffer(0.01)
    if any(poly.difference(roof).area > OVERLAP_M2 for poly in upper.cells.values()):
        raise EditError("A room of the first floor would hang past the ground floor. Change the first floor first.")


def _read_upper(request: EditLayoutRequest, ground: EditablePlan) -> EditablePlan:
    asked = []
    if request.upper_rooms:
        asked = upper_request(expand_requirements(request.upper_rooms)).specs
    rooms = request.plan.upper.rooms
    cells = {r.id: to_uv(_polygon(r.id, [(p.x, p.y) for p in r.polygon]), *ground.frame) for r in rooms}
    upper = EditablePlan(cells, _room_specs(rooms, asked), ground.footprint_uv(), ground.frame)
    _check_floors(ground, upper)
    return upper.checked()


def _rearranged(
    plan: EditablePlan, prog: _Program, locked: Set[str], attempt: int, added: List[str], factor: float,
    passage_id: str, outline: Optional[Polygon], open_ground: bool, stair_entry, deadline: float,
    align: Sequence[Polygon] = (),
) -> Iterator[Tuple[EditablePlan, List[str]]]:
    """Other arrangements of the unlocked rooms: first inside the parts as they are, then afresh."""
    if len([r for r in plan.cells if r not in locked and plan.kind(r) not in (*PASSAGES, "parking")]) < 2:
        raise EditError("Unlock at least two rooms: there is nothing to rearrange.")
    # the planners know the passage by one name
    old = next((r for r in plan.cells if plan.kind(r) in PASSAGES), passage_id)
    known = renamed(plan, old, PASSAGE_ID)
    sizer = _Sizer(factor, tuple(prog.attachments()), [s.id for s in prog.parking])
    seen = [_shape_of_plan(plan)]
    failure: Optional[EditError] = None

    def fresh(option: EditablePlan) -> bool:
        picture = _shape_of_plan(option)
        if any(len(picture - other) < 2 for other in seen):
            return False                             # looks like one already offered
        seen.append(picture)
        return True

    try:
        for option in replan(known, prog, sizer, {PASSAGE_ID if r == old else r for r in locked}, attempt):
            option = renamed(option, PASSAGE_ID, old)
            if fresh(option):
                yield option, added
    except EditError as exc:                         # rooms that do not split into parts
        failure = exc
    for option, side_spaces in around_locked(
        plan, prog, locked, added, factor, attempt, passage_id=passage_id, outline=outline,
        open_ground=open_ground, stair_entry=stair_entry, deadline=deadline, align=align,
    ):
        failure = None
        if fresh(option):
            yield option, side_spaces
    if failure is not None:
        raise failure


def _shape_of_plan(plan: EditablePlan) -> frozenset:
    return _picture({rid: _Cell.of(plan.specs[rid], _Shape.of(poly)) for rid, poly in plan.cells.items()})


def edit_layout_response(request: EditLayoutRequest) -> dict:
    started = time.perf_counter()
    plot_polygon, buildable = prepare_site(request.plot)
    entrance, warnings = clamp_entrance(request.entrance)
    spaciousness = request.plan.spaciousness
    preferences = {
        **(request.preferences.model_dump() if request.preferences else {}),
        "spaciousness": spaciousness,
    }
    upstairs = {**preferences, "spaciousness": "fill"}
    added = sorted({r.id for r in request.plan.rooms} & set(request.plan.added_rooms))
    upper_added: List[str] = []
    if request.plan.upper:
        upper_added = sorted({r.id for r in request.plan.upper.rooms} & set(request.plan.upper.added_rooms))
    asked = build_room_specs(expand_requirements(request.rooms), preferences)
    access = access_facing(request.plot.facing, entrance["side"])
    operation = request.operation
    floor = getattr(operation, "floor", 0)

    def finish(raw: dict, specs: Dict[str, RoomSpec], inside: Polygon, prefs: dict, candidate_id: str) -> dict:
        return _process_single_candidate(
            candidate_result=raw,
            specs=[s for s in specs.values() if s.type not in PASSAGES],
            plot_polygon=plot_polygon,
            inner_polygon=inside,
            entrance_config=entrance,
            facing=request.plot.facing,
            road_side=request.plot.road_side,
            preferences=prefs,
            candidate_id=candidate_id,
            extra_warnings=warnings,
            stop_early=False,
        )

    def stair_side() -> Wall:
        """The wall of the stair that the ground floor, as it stands, opens: both floors are entered there."""
        drawn = finish(
            as_planner_result(ground, "edited", operation.kind, spaciousness, added),
            ground.specs, buildable, preferences, "below",
        )
        below = GroundFloor.read(drawn, buildable, access)
        if below is None:
            raise EditError("The staircase would have no way into it, so the first floor could not be reached.")
        return below.wall

    try:
        ground = read_plan(
            {r.id: _polygon(r.id, [(p.x, p.y) for p in r.polygon]) for r in request.plan.rooms},
            _room_specs(request.plan.rooms, asked), buildable, access,
        )
        upper = _read_upper(request, ground) if request.plan.upper else None
        changes = _changes(
            operation, ground, upper, added, upper_added, float(entrance["width"]), preferences,
            started + SEARCH_TIME_LIMIT_S, stair_side,
        )
    except EditError as exc:
        raise EditInvalidError(str(exc))

    edit_id = f"edit_{uuid.uuid4().hex[:12]}"
    candidates: List[dict] = []
    ranks: List[tuple] = []
    try:
        for i, (new_ground, new_upper, side_spaces) in enumerate(changes):
            ground_added = side_spaces if floor == 0 else added
            candidate = finish(
                as_planner_result(new_ground, "edited", operation.kind, spaciousness, ground_added),
                new_ground.specs, buildable, preferences, f"{edit_id}_{i}",
            )
            changed = candidate
            if new_upper is not None:
                try:
                    above, outline = _finish_upper(
                        candidate, new_upper, buildable, access, operation.kind,
                        side_spaces if floor == 1 else upper_added,
                        lambda raw, specs, inside, i=i: finish(raw, specs, inside, upstairs, f"{edit_id}_{i}_f1"),
                    )
                except EditError:
                    if operation.kind == "replan":
                        continue
                    raise
                candidate = {**candidate, "level": 0, "upper_floors": [describe_upper_floor(above, outline, access)]}
                changed = candidate["upper_floors"][0] if floor == 1 else candidate
            if operation.kind == "replan" and (not changed["validation"]["valid"] or _lacks_essentials(changed)):
                continue
            candidates.append(candidate)
            ranks.append(rank_value(changed))
            if len(candidates) >= MAX_ALTERNATIVES:
                break
    except EditError as exc:
        raise EditInvalidError(str(exc))
    if not candidates:
        raise EditNoAlternativeError(
            "No other good arrangement was found with these rooms locked. Unlock another room or try again.",
        )
    if operation.kind == "replan":
        order = sorted(range(len(candidates)), key=lambda i: ranks[i], reverse=True)
        candidates = [candidates[i] for i in order]
    for position, candidate in enumerate(candidates, start=1):
        candidate["rank"] = position
        attach_movable_walls(candidate, buildable, access)
        if upper is not None:
            lock_stair(candidate)
    logger.info("Plan edited: id=%s, operation=%s, floor=%d, plans=%d", edit_id, operation.kind, floor, len(candidates))
    return {
        "layout": {
            "id": edit_id, "version": "1.0", "engine_version": ENGINE_VERSION, "engine_build": ENGINE_BUILD,
            "rules_version": RULES_VERSION, "units": "metric", "spaciousness": spaciousness,
        },
        "operation": operation.kind,
        **site_output(request.plot, plot_polygon, buildable),
        "candidates": candidates,
        "best_candidate_id": candidates[0]["id"],
        "warnings": warnings,
    }


def _changes(
    operation, ground: EditablePlan, upper: Optional[EditablePlan], added: List[str], upper_added: List[str],
    entrance_width: float, preferences: dict, deadline: float, stair_side: Callable[[], Wall],
) -> Iterator[Change] | List[Change]:
    """The houses the operation asks for, best first; ``EditError`` when it is impossible."""
    floor = getattr(operation, "floor", 0)
    plan = upper if floor == 1 else ground
    side_spaces = upper_added if floor == 1 else added

    def both(changed: EditablePlan, new_added: List[str]) -> Change:
        below, above = (ground, changed) if floor == 1 else (changed, upper)
        if above is not None:
            _check_floors(below, above)
        return below, above, new_added

    if operation.kind == "check":
        return [(ground, upper, added)]

    prog = program_of(plan, side_spaces, entrance_width)
    factor = SPACIOUSNESS_FACTORS["fill" if floor == 1 else preferences["spaciousness"]]
    if floor == 1:
        prog.needs_entrance = False
        prog.common_toilet = keeps_common_toilet([plan.kind(r) for r in plan.cells])
    if operation.kind == "move_wall":
        moved = move_wall(plan, (operation.start.x, operation.start.y), (operation.end.x, operation.end.y), operation.distance)
        return [both(moved, side_spaces)]
    if operation.kind == "swap_rooms":
        sizer = _Sizer(factor, tuple(prog.attachments()), [s.id for s in prog.parking])
        return [both(swap_rooms(plan, operation.room_a, operation.room_b, sizer), side_spaces)]

    locked = set(operation.locked)
    if locked - set(plan.cells):
        raise EditError("A locked room is not part of this plan.")
    stair_entry = None
    if upper is not None:
        locked.add(_stair_of(plan))
        # the flight arrives on one side of the stair, so both floors are entered from there
        stair_entry = stair_side()
    if preferences.get("vastu"):
        prog = replace(prog, vastu_axes=(plan.frame[1], plan.frame[2]))
    options = _rearranged(
        plan, prog, locked, operation.attempt, side_spaces, factor,
        passage_id=f"{UPPER_PREFIX}passage" if floor == 1 else PASSAGE_ID,
        outline=ground.footprint_uv() if floor == 1 else None,       # upstairs the whole roof below is there to use
        open_ground=floor == 1, stair_entry=stair_entry, deadline=deadline,
        align=list(ground.cells.values()) if floor == 1 else (),
    )

    def houses() -> Iterator[Change]:
        for changed, new_added in options:
            try:
                yield both(changed, new_added)
            except EditError:
                continue

    return houses()


def _finish_upper(
    ground_candidate: dict, upper: EditablePlan, buildable: Polygon, access: str, variation: str,
    added: List[str], finish,
) -> Tuple[dict, Polygon]:
    """The first floor drawn and audited over the finished ground floor."""
    below = GroundFloor.read(ground_candidate, buildable, access)
    if below is None:
        raise EditError("The staircase would have no way into it, so the first floor could not be reached.")
    raw = planner_result(below, upper.cells, upper.specs, variation, added=added)
    if raw is None:
        raise EditError("The first floor would no longer connect to the staircase.")
    raw["strategy"] = "edited"
    return finish(raw, upper.specs, below.outline_xy), below.outline_xy


def _polygon(room_id: str, points: List[tuple]) -> Polygon:
    poly = Polygon(points)
    if not poly.is_valid or poly.area <= 0.0:
        raise EditError(f"The outline of '{room_id}' is not a valid shape.")
    return poly

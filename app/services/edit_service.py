"""
Changing a finished plan (POST /api/v1/layouts/edit).

The change itself is geometry (``app.layout.edit``).  The result then goes through
exactly the same steps as a generated plan: walls, doors, windows, furniture,
audit and score.  A moved wall or a swap is returned even when it breaks a rule,
with the problems listed, so the user can see why and undo it; new arrangements
are only returned when they are valid.
"""
from __future__ import annotations

import logging
import uuid
from dataclasses import replace
from typing import Dict, List

from shapely.geometry import Polygon

from ..api.errors import EditInvalidError, EditNoAlternativeError
from ..config import (
    ENGINE_BUILD, ENGINE_VERSION, ROOM_PROGRAM_SPECS, RULES_VERSION, SPACIOUSNESS_FACTORS, VARIANT_PROGRAM_SPECS, ZONE_MAP,
)
from ..layout.alternatives import as_planner_result, program_of
from ..layout.bsp import RoomSpec, build_room_specs
from ..layout.edit import EditablePlan, EditError, PASSAGES, move_wall, read_plan, replan, swap_rooms
from ..layout.entrance import access_facing
from ..layout.strategies.plot_bsp import _Sizer
from ..models.edit_models import EditLayoutRequest
from ..optimization.ranking import rank_value
from .layout_service import (
    _lacks_essentials, _process_single_candidate, attach_movable_walls, clamp_entrance, expand_requirements, prepare_site,
    site_output,
)

logger = logging.getLogger(__name__)

MAX_ALTERNATIVES = 3


def _room_specs(request: EditLayoutRequest, preferences: dict) -> Dict[str, RoomSpec]:
    """What the user asked for each room of the plan; side spaces get the engine's own limits."""
    asked = {s.id: s for s in build_room_specs(expand_requirements(request.rooms), preferences)}
    specs: Dict[str, RoomSpec] = {}
    for room in request.plan.rooms:
        kind = room.type.lower()
        limits = ROOM_PROGRAM_SPECS.get(kind, {"min": 1.0, "max": 40.0})
        spec = asked.get(room.id)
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


def edit_layout_response(request: EditLayoutRequest) -> dict:
    plot_polygon, buildable = prepare_site(request.plot)
    entrance, warnings = clamp_entrance(request.entrance)
    spaciousness = request.plan.spaciousness
    preferences = {
        **(request.preferences.model_dump() if request.preferences else {}),
        "spaciousness": spaciousness,
    }
    added = sorted({r.id for r in request.plan.rooms} & set(request.plan.added_rooms))
    specs = _room_specs(request, preferences)
    access = access_facing(request.plot.facing, entrance["side"])
    operation = request.operation

    try:
        plan = read_plan(
            {r.id: _polygon(r.id, [(p.x, p.y) for p in r.polygon]) for r in request.plan.rooms}, specs, buildable, access,
        )
        prog = program_of(plan, added, float(entrance["width"]))
        sizer = _Sizer(SPACIOUSNESS_FACTORS[spaciousness], tuple(prog.attachments()), [s.id for s in prog.parking])
        if operation.kind == "move_wall":
            plans = [move_wall(plan, (operation.start.x, operation.start.y), (operation.end.x, operation.end.y), operation.distance)]
        elif operation.kind == "swap_rooms":
            plans = [swap_rooms(plan, operation.room_a, operation.room_b, sizer)]
        elif operation.kind == "replan":
            unknown = set(operation.locked) - set(plan.cells)
            if unknown:
                raise EditError("A locked room is not part of this plan.")
            if preferences.get("vastu"):
                prog = replace(prog, vastu_axes=(plan.frame[1], plan.frame[2]))
            plans = replan(plan, prog, sizer, set(operation.locked), operation.attempt)
        else:
            plans = [plan]
    except EditError as exc:
        raise EditInvalidError(str(exc))

    edit_id = f"edit_{uuid.uuid4().hex[:12]}"
    candidates: List[dict] = []
    for i, changed in enumerate(plans):
        candidate = _process_single_candidate(
            candidate_result=as_planner_result(changed, "edited", operation.kind, spaciousness, added),
            specs=[s for s in specs.values() if s.type not in PASSAGES],
            plot_polygon=plot_polygon,
            inner_polygon=buildable,
            entrance_config=entrance,
            facing=request.plot.facing,
            road_side=request.plot.road_side,
            preferences=preferences,
            candidate_id=f"{edit_id}_{i}",
            extra_warnings=warnings,
            stop_early=False,
        )
        if operation.kind == "replan" and (not candidate["validation"]["valid"] or _lacks_essentials(candidate)):
            continue
        candidates.append(candidate)
        if len(candidates) >= MAX_ALTERNATIVES:
            break
    if not candidates:
        raise EditNoAlternativeError(
            "No other good arrangement was found with these rooms locked. Unlock another room or try again.",
        )
    if operation.kind == "replan":
        candidates.sort(key=rank_value, reverse=True)
    for position, candidate in enumerate(candidates, start=1):
        candidate["rank"] = position
        attach_movable_walls(candidate, buildable, access)
    logger.info("Plan edited: id=%s, operation=%s, plans=%d", edit_id, operation.kind, len(candidates))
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


def _polygon(room_id: str, points: List[tuple]) -> Polygon:
    poly = Polygon(points)
    if not poly.is_valid or poly.area <= 0.0:
        raise EditError(f"The outline of '{room_id}' is not a valid shape.")
    return poly

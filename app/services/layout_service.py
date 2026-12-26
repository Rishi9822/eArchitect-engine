"""
Layout generation orchestration service.

Full pipeline: validate → generate → architectural elements →
score → optimise → respond.

This is the single entry point that the API routes call.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import time
import uuid
from dataclasses import replace
from collections import defaultdict
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

from shapely.geometry import Polygon

from ..layout_audit import audit_candidate, program_table_for

from ..config import (
    REQUEST_TIMEOUT_S,
    ENGINE_VERSION,
    MAX_MAIN_ENTRANCE_WIDTH_M,
    ENGINE_BUILD,
    RULES_VERSION,
    SQ_FT_TO_SQ_M,
    SQ_M_TO_SQ_FT,
    FT_TO_M,
    ZONE_MAP,
    DEAD_SPACE_MIN_AREA_SQM,
    DOOR_ADJACENCY_FORBIDDEN,
    ROOM_PROGRAM_SPECS,
    VARIANT_PROGRAM_SPECS,
    LIVING_DINING,
    TWO_WHEELER,
    SPACIOUSNESS_FACTORS,
    resolve_spaciousness,
    scaled_program_specs,
    MAX_GROUND_COVERAGE,
    get_room_defaults,
)
from ..models.common import Coordinate
from ..models.input_models import EntranceInput, GenerateLayoutRequest, PlotInput, RoomRequirement
from ..models.output_models import (
    LayoutMetadata,
    PlotOutput,
    BuildableAreaOutput,
    RoomOutput,
    WallSegment,
    DoorOutput,
    WindowOutput,
    EntranceOutput,
    ParkingOutput,
    DeadSpaceOutput,
    CirculationOutput,
    MeasurementsOutput,
    MetricsOutput,
    ScoreBreakdown,
    ValidationItem,
    ValidationOutput,
    CandidateLayout,
    LayoutResponse,
)
from ..geometry.validation import validate_plot_geometry
from ..geometry.normalization import normalize_polygon, poly_to_coord_list
from ..geometry.setback import apply_setback, SetbackError
from ..geometry.polygon_utils import (
    aspect_ratio,
    min_dimension,
    max_dimension,
    polygon_exterior_contact,
    polygons_share_boundary,
    is_polygon_orthogonal,
    min_polygon_internal_angle,
    compute_inscribed_circle_diameter,
)
from ..geometry.measurements import compute_measurements
from ..geometry.carpet_area import compute_layout_carpet_accounting
from ..geometry.wall_outlines import wall_outlines
from ..layout.bsp import (
    RoomSpec,
    build_room_specs,
    generate_bsp_layout,
    classify_dead_space,
)
from ..layout.room_assignment import validate_room_assignment
from ..layout.constraints import (
    check_feasibility,
    check_natural_light_habitable,
    check_min_room_inscribed_circle,
)

from ..layout.entrance import access_facing, generate_entrance
from ..layout.doors import generate_doors, _matches
from ..layout.alternatives import rearranged
from ..layout.design_options import Drawing, describe_design, essentials, select_options
from ..layout.ground import MIN_VISIBLE_CHANGE, ground_by_use, visible_change
from ..layout.edit import EditError, movable_walls, read_plan
from ..layout.furniture import furnish
from ..layout.strategies.architect import _Program
from ..layout.strategies.concept_pool import ConceptSearches
from ..layout.strategies.concepts import CONCEPTS as CONCEPTS_IN_ORDER
from ..layout.strategies.concepts import GARDEN_CONCEPTS, garden_need_m2
from ..layout.strategies.plot_bsp import _Sizer
from ..layout.vastu import vastu_report
from ..layout.windows import generate_windows
from ..layout.parking import generate_parking_entities, generate_parking_shutter_door
from ..layout.circulation import build_adjacency_graph, analyze_circulation
from ..layout.corridor import build_corridor_data
from ..walls.extractor import extract_wall_segments
from ..scoring.scorer import score_layout
from ..optimization.candidates import PLANNING_BUDGET_S, PLOT_STRATEGY, PRIMARY_STRATEGY, generate_candidates
from ..optimization.ranking import rank_candidates, rank_value
from ..optimization.fingerprint import layout_fingerprint
from ..optimization.diversity import topology_signature
from .upper_floor import GroundFloor, UpperRequest, plan_upper_floor, terrace_doors, terraces, upper_request
from ..api.errors import (
    EngineError,
    InvalidPlotError,
    NoBuildableAreaError,
    LayoutInfeasibleError,
)

logger = logging.getLogger(__name__)



def _bay_opens_into_living(candidate: dict) -> bool:
    """True when a door (the front door included) joins the car bay to the living room."""
    types = {r.get("id"): r.get("type") for r in candidate.get("rooms", [])}
    links = [(d.get("from_room"), d.get("to_room")) for d in candidate.get("doors", [])]
    links += [(e.get("from_room"), e.get("room_id")) for e in candidate.get("entrances", [])]
    return any({types.get(a), types.get(b)} == {"parking", "living"} for a, b in links)

def _poly_to_coords(poly) -> List[dict]:
    """Convert polygon exterior to list of {x, y} dicts."""
    if poly is None or poly.is_empty:
        return []
    if not hasattr(poly, "exterior"):
        if hasattr(poly, "geoms"):
            cand_polys = [g for g in poly.geoms if hasattr(g, "exterior") and not g.is_empty]
            if cand_polys:
                poly = max(cand_polys, key=lambda g: g.area)
            else:
                return []
        else:
            return []
    return [
        {"x": round(x, 4), "y": round(y, 4)}
        for x, y in list(poly.exterior.coords)[:-1]
    ]


def _build_room_output(
    room_id: str,
    room_type: str,
    zone: str,
    polygon: Polygon,
    inner_polygon: Polygon,
    has_window: bool = False,
    has_ventilation: bool = True,
    mechanical_ventilation: bool = False,
    ventilation_shaft: bool = False,
    carpet_polygon: Optional[Polygon] = None,
    carpet_area_sqm: Optional[float] = None,
    built_up_area_sqm: Optional[float] = None,
    super_built_up_area_sqm: Optional[float] = None,
    wall_footprint_area_sqm: Optional[float] = None,
    variant: str = "",
) -> dict:
    """Build a room output dict from a polygon."""
    area_sqm = polygon.area
    area_sqft = area_sqm * SQ_M_TO_SQ_FT
    centroid = polygon.centroid
    ext_contact = polygon_exterior_contact(polygon, inner_polygon, min_length=0.3)

    if carpet_polygon is not None and not carpet_polygon.is_empty:
        c_coords = _poly_to_coords(carpet_polygon)
        c_area_sqm = carpet_area_sqm if carpet_area_sqm is not None else carpet_polygon.area
    else:
        c_coords = _poly_to_coords(polygon)
        c_area_sqm = carpet_area_sqm if carpet_area_sqm is not None else area_sqm

    c_area_sqft = c_area_sqm * SQ_M_TO_SQ_FT
    b_area_sqm = built_up_area_sqm if built_up_area_sqm is not None else area_sqm
    b_area_sqft = b_area_sqm * SQ_M_TO_SQ_FT
    sb_area_sqm = super_built_up_area_sqm if super_built_up_area_sqm is not None else b_area_sqm
    sb_area_sqft = sb_area_sqm * SQ_M_TO_SQ_FT
    w_fp_sqm = wall_footprint_area_sqm if wall_footprint_area_sqm is not None else max(0.0, b_area_sqm - c_area_sqm)

    return {
        "id": room_id,
        "type": room_type,
        "variant": variant or None,
        "area_sqft": round(area_sqft, 2),
        "area_sqm": round(area_sqm, 4),
        "polygon": _poly_to_coords(polygon),
        "boundary": _poly_to_coords(polygon),
        "centroid": {"x": round(centroid.x, 4), "y": round(centroid.y, 4)},
        "aspect_ratio": round(aspect_ratio(polygon), 3),
        "zone": zone,
        "min_width_m": round(min_dimension(polygon), 3),
        "min_length_m": round(max_dimension(polygon), 3),
        "has_exterior_wall": ext_contact >= 0.3,
        "has_window": has_window,
        "has_ventilation": has_ventilation,
        "mechanical_ventilation": mechanical_ventilation,
        "ventilation_shaft": ventilation_shaft,
        "carpet_area_sqm": round(c_area_sqm, 4),
        "carpet_area_sqft": round(c_area_sqft, 2),
        "carpet_polygon": c_coords,
        "built_up_area_sqm": round(b_area_sqm, 4),
        "built_up_area_sqft": round(b_area_sqft, 2),
        "super_built_up_area_sqm": round(sb_area_sqm, 4),
        "super_built_up_area_sqft": round(sb_area_sqft, 2),
        "wall_footprint_area_sqm": round(w_fp_sqm, 4),
        "is_orthogonal": is_polygon_orthogonal(polygon),
        "min_internal_angle_deg": round(min_polygon_internal_angle(polygon), 2),
        "inscribed_circle_diameter_m": round(compute_inscribed_circle_diameter(polygon), 3),
    }



def _early_gate_check(
    room_polygons: Dict[str, Polygon],
    room_types: Dict[str, str],
    envelope_poly: Polygon,
    assignment_validation,
    entrance_config: Optional[dict],
    facing: str,
    gate_specs: Optional[Dict[str, Dict[str, float]]] = None,
    variants: Optional[Dict[str, str]] = None,
) -> List[dict]:
    """
    STEP 2G: Fast geometry/program gate right after BSP, BEFORE wall extraction,
    door graph, or window solving. Rejects grossly oversized/undersized rooms,
    non-simple polygons, acute habitable corners, and missing entrance frontage.
    """
    gate_errors: List[dict] = []
    gate_specs = gate_specs or ROOM_PROGRAM_SPECS

    if not assignment_validation.valid:
        for v in assignment_validation.violations:
            gate_errors.append({
                "code": v.constraint,
                "severity": "error",
                "message": v.message,
                "details": {"room_id": v.room_id, "required": v.required, "actual": v.actual},
            })

    hab_light_types = {"living", "dining", "bedroom", "master_bedroom", "study"}
    for rid, poly in room_polygons.items():
        rtype = room_types.get(rid, "").lower()
        if not poly.is_valid or not poly.is_simple:
            gate_errors.append({
                "code": "POLYGON_HYGIENE",
                "severity": "error",
                "message": f"Room '{rid}' invalid or non-simple",
                "details": {"room_id": rid},
            })
            continue

        # Program size check
        spec = VARIANT_PROGRAM_SPECS.get((variants or {}).get(rid, "")) or gate_specs.get(rtype)
        if spec:
            if poly.area > spec["max"] + 0.15 or poly.area < spec["min"] - 0.15:
                gate_errors.append({
                    "code": "ROOM_SIZE",
                    "severity": "error",
                    "message": f"Room '{rid}' ({rtype}) area {poly.area:.1f} m2 outside [{spec['min']}, {spec['max']}]",
                    "details": {"room_id": rid, "area_sqm": round(poly.area, 2)},
                })

        # Min dimension & aspect for habitable rooms
        if rtype in hab_light_types:
            dia = compute_inscribed_circle_diameter(poly)
            mw = min_dimension(poly)
            ar = aspect_ratio(poly)
            if rtype == "living" and min(mw, dia) < 2.95:
                gate_errors.append({
                    "code": "ROOM_DIMENSION_MINIMUM",
                    "severity": "error",
                    "message": f"Living '{rid}' clear width {min(mw, dia):.2f} m < 3.0 m",
                    "details": {"room_id": rid},
                })
            elif dia < 2.35:
                gate_errors.append({
                    "code": "MIN_ROOM_INSCRIBED_CIRCLE",
                    "severity": "error",
                    "message": f"Habitable '{rid}' inscribed dia {dia:.2f} m < 2.4 m",
                    "details": {"room_id": rid},
                })
            if ar > 2.55:
                gate_errors.append({
                    "code": "ROOM_ASPECT_RATIO",
                    "severity": "error",
                    "message": f"Habitable '{rid}' aspect {ar:.2f} > 2.5",
                    "details": {"room_id": rid},
                })

            ext_len = polygon_exterior_contact(poly, envelope_poly, min_length=0.1)
            if ext_len < 1.75:
                gate_errors.append({
                    "code": "LIGHT",
                    "severity": "error",
                    "message": f"Habitable '{rid}' exterior frontage {ext_len:.2f} m < 1.8 m",
                    "details": {"room_id": rid},
                })
        elif rtype == "kitchen":
            ext_len = polygon_exterior_contact(poly, envelope_poly, min_length=0.1)
            if ext_len < 0.75:
                gate_errors.append({
                    "code": "LIGHT",
                    "severity": "error",
                    "message": f"Kitchen '{rid}' lacks exterior wall ({ext_len:.2f} m)",
                    "details": {"room_id": rid},
                })

    # Fast road-side entrance eligibility check (a floor above has no front door)
    if entrance_config is None:
        return gate_errors
    from ..layout.entrance import _road_side_boundary, _shared_road_length
    ent_w = float(entrance_config.get("width", 1.2))
    side = entrance_config.get("side", "front")
    road_b = _road_side_boundary(envelope_poly, side, facing)
    if road_b is None or not any(
        room_types.get(rid, "").lower() in ("foyer", "living", "corridor", "passage")
        and _shared_road_length(poly, road_b) >= ent_w
        for rid, poly in room_polygons.items()
    ):
        gate_errors.append({
            "code": "ENTRANCE_NO_ELIGIBLE_ROOM",
            "severity": "error",
            "message": f"No eligible room touches road side '{side}' with sufficient width",
            "details": {"side": side},
        })

    return gate_errors


def _process_single_candidate(
    candidate_result: Dict,
    specs: List[RoomSpec],
    plot_polygon: Polygon,
    inner_polygon: Polygon,
    entrance_config: dict,
    facing: str,
    road_side: str,
    preferences: dict,
    candidate_id: str,
    extra_warnings: Optional[List[dict]] = None,
    stop_early: bool = True,
) -> dict:
    """
    Process a single BSP/rectilinear result into a complete candidate layout
    with architectural elements, scoring, independent audit, and validation.

    ``stop_early=False`` completes even a plan that fails the first checks (an
    edited plan is shown together with its problems).
    """
    cand_start = time.perf_counter()
    timings: Dict[str, float] = {}
    # The house is organised around the side the user enters from; the car bay
    # belongs on that same side, next to the door.
    access = access_facing(facing, entrance_config.get("side", "front"))
    spaciousness = candidate_result.get("spaciousness") or preferences.get("spaciousness")
    added_rooms = list(candidate_result.get("added_rooms", []))
    # 0 is the ground floor; a floor above is reached by the stair described in "arrival"
    level = int(candidate_result.get("level") or 0)
    arrival = candidate_result.get("arrival")

    zone_polygons = candidate_result["zone_polygons"]
    room_leaves = candidate_result["room_leaves"]
    dead_polygons = candidate_result["dead_polygons"]
    unplaced = candidate_result.get("unplaced_rooms", [])
    strategy = candidate_result.get("strategy", "open_plan")
    variation = candidate_result.get("variation", "default")
    corridors_data = candidate_result.get("corridors", [])
    corridor_polys = candidate_result.get("corridor_polygons", [])
    footprint_poly = candidate_result.get("footprint_polygon")
    envelope_poly = footprint_poly if footprint_poly is not None else inner_polygon

    # ── Build room data ──────────────────────────────────────────
    room_polygons: Dict[str, Polygon] = {}
    room_types: Dict[str, str] = {}
    variants: Dict[str, str] = {}          # rooms that are a variant of their type
    room_polygon_list: List[Polygon] = []

    for room_id, leaf in room_leaves.items():
        if leaf.room is None:
            continue
        room_polygons[room_id] = leaf.polygon
        room_types[room_id] = leaf.room.type
        if leaf.room.variant:
            variants[room_id] = leaf.room.variant
        room_polygon_list.append(leaf.polygon)

    # ── Validate room assignments ────────────────────────────────
    t0 = time.perf_counter()
    omitted_ids = set(candidate_result.get("omitted_optional_rooms", []))
    assignment_validation = validate_room_assignment(
        room_leaves, [sp for sp in specs if sp.id not in omitted_ids], envelope_poly, strict=False,
    )
    timings["validation_ms"] = (time.perf_counter() - t0) * 1000

    # Build validation output
    validation_warnings = list(extra_warnings or [])
    validation_errors = []
    type_of = {sp.id: sp.type for sp in specs}
    for omitted in sorted(omitted_ids):
        kind = type_of.get(omitted, omitted.rsplit("_", 1)[0])
        if kind == "staircase":
            validation_warnings.append(_staircase_omitted_warning())
            continue
        name = "car parking" if kind == "parking" else kind.replace("_", " ")
        validation_warnings.append({
            "code": "OPTIONAL_ROOM_OMITTED",
            "severity": "warning",
            "message": f"The {name} does not fit on this plot together with the other rooms and was left out of this layout.",
            "details": {"room_id": omitted, "room_type": kind},
        })

    for v in assignment_validation.violations:
        validation_errors.append({
            "code": v.constraint,
            "severity": "error",
            "message": v.message,
            "details": {
                "room_id": v.room_id,
                "required": v.required,
                "actual": v.actual,
            },
        })

    for v in assignment_validation.warnings:
        validation_warnings.append({
            "code": v.constraint,
            "severity": "warning",
            "message": v.message,
            "details": {
                "room_id": v.room_id,
                "required": v.required,
                "actual": v.actual,
            },
        })

    # ── STEP 2G: Early Gate BEFORE walls/doors/windows ───────────
    t0 = time.perf_counter()
    early_errors = _early_gate_check(
        room_polygons, room_types, envelope_poly,
        assignment_validation, None if level else entrance_config, facing,
        gate_specs=scaled_program_specs(spaciousness),
        variants=variants,
    )
    timings["early_gate_ms"] = (time.perf_counter() - t0) * 1000

    if early_errors:
        # Merge deduplicated errors and short-circuit expensive architectural stages
        seen_e = {(e["code"], e["message"]) for e in validation_errors}
        for ge in early_errors:
            if (ge["code"], ge["message"]) not in seen_e:
                validation_errors.append(ge)
                seen_e.add((ge["code"], ge["message"]))
    if early_errors and stop_early:
        total_cand_ms = (time.perf_counter() - cand_start) * 1000
        stage_sum = sum(timings.values())
        timings["overhead_ms"] = round(max(0.0, total_cand_ms - stage_sum), 3)
        timings["total_ms"] = round(total_cand_ms, 3)
        return {
            "id": candidate_id,
            "strategy": strategy,
            "variation": variation,
            "is_fallback": candidate_result.get("is_fallback", False),
            "rooms": [],
            "corridors": [],
            "walls": [],
            "doors": [],
            "windows": [],
            "entrances": [],
            "parking": [],
            "dead_spaces": [],
            "circulation": {"connected": False, "reachable_rooms": 0, "total_rooms": len(room_polygons), "dead_ends": 0, "graph_edges": 0, "score": 0.0},
            "circulation_breakdown": {},
            "measurements": {},
            "metrics": {},
            "score": {"overall": 0.0, "constraint_compliance": 0.0},
            "validation": {
                "valid": False,
                "warnings": validation_warnings,
                "errors": validation_errors,
                "constraints_checked": ["EARLY_GEOMETRY_PROGRAM_GATE"],
            },
            "audit": [{"name": "EARLY_GATE", "passed": False, "details": {"failures": early_errors}}],
            "timings": timings,
            "_early_gated": True,
        }

    # ── Dead space polygons preparation ──────────────────────────
    dead_spaces_raw = []
    ds_polys_for_walls: List[Polygon] = []
    ds_ids_for_walls: List[str] = []
    ds_counter = 1
    for poly in dead_polygons:
        if poly.area < DEAD_SPACE_MIN_AREA_SQM:
            continue
        ds_id = f"DS{ds_counter:03d}"
        classification = classify_dead_space(poly)
        dead_spaces_raw.append({
            "id": ds_id,
            "polygon": _poly_to_coords(poly),
            "area_sqft": round(poly.area * SQ_M_TO_SQ_FT, 2),
            "area_sqm": round(poly.area, 4),
            "classification": classification,
        })
        ds_polys_for_walls.append(poly)
        ds_ids_for_walls.append(ds_id)
        ds_counter += 1

    # ── Wall extraction ──────────────────────────────────────────
    t0 = time.perf_counter()
    room_ids_list = list(room_polygons.keys())
    room_polys_list = [room_polygons[rid] for rid in room_ids_list]

    all_polys_for_walls = list(room_polys_list)
    all_ids_for_walls = list(room_ids_list)
    all_polygons_dict = dict(room_polygons)
    all_types_dict = dict(room_types)

    if corridor_polys and corridors_data:
        for corr_data, corr_poly in zip(corridors_data, corridor_polys):
            corr_id = corr_data.get("id", "COR001")
            all_ids_for_walls.append(corr_id)
            all_polys_for_walls.append(corr_poly)
            all_polygons_dict[corr_id] = corr_poly
            all_types_dict[corr_id] = "corridor"

    # Close dead-space boundaries with walls (STEP 1 #2 ENVELOPE_CLOSED)
    for ds_id, ds_poly in zip(ds_ids_for_walls, ds_polys_for_walls):
        all_ids_for_walls.append(ds_id)
        all_polys_for_walls.append(ds_poly)

    walls_raw = extract_wall_segments(
        all_polys_for_walls, all_ids_for_walls,
        plot_polygon, envelope_poly,
    )
    timings["wall_extraction_ms"] = (time.perf_counter() - t0) * 1000

    # Helper to resolve wall_id by proximity
    from shapely.geometry import Point as ShapelyPt, LineString as ShapelyLS
    def _find_wall_id(pos_dict: dict) -> Optional[str]:
        pt = ShapelyPt(pos_dict["x"], pos_dict["y"])
        best_id, min_d = None, float("inf")
        for w in walls_raw:
            try:
                l = ShapelyLS([(w["start"]["x"], w["start"]["y"]), (w["end"]["x"], w["end"]["y"])])
                if l.is_empty or not l.is_valid or l.length < 1e-4:
                    continue
                d = l.distance(pt)
                if d < min_d and d < 0.25:
                    min_d = d
                    best_id = w["id"]
            except Exception:
                continue
        return best_id

    # ── Entrance ─────────────────────────────────────────────────
    t0 = time.perf_counter()
    entrance_data = None if level else generate_entrance(
        envelope_poly, room_polygons, room_types,
        entrance_config, facing,
    )
    if entrance_data:
        entrance_data["wall_id"] = _find_wall_id(entrance_data["position"])
    elif not level:
        validation_errors.append({
            "code": "ENTRANCE_NO_ELIGIBLE_ROOM",
            "severity": "error",
            "message": (
                "No eligible room (foyer, living, corridor, or dining) has sufficient "
                f"road-side wall on side '{entrance_config.get('side', 'front')}' "
                "to host the main entrance."
            ),
            "details": {"side": entrance_config.get("side", "front")},
        })
    timings["entrance_ms"] = (time.perf_counter() - t0) * 1000


    # ── Re-build corridor entities with entrance proximity ────────
    if corridor_polys:
        corridors_data = [
            build_corridor_data(
                c_poly, room_polygons, entrance_data=entrance_data,
                corridor_id=f"corridor_{c_idx}",
            )
            for c_idx, c_poly in enumerate(corridor_polys)
        ]

    # ── Doors ────────────────────────────────────────────────────
    t0 = time.perf_counter()
    entrance_room_id = entrance_data.get("room_id") if entrance_data else None
    if level:
        entrance_room_id = arrival["stair_id"]            # where one arrives on this floor
        doors_raw = generate_doors(
            all_polygons_dict, all_types_dict, arrival["landing_id"], arrival["keep_common_toilet"], front_door=False,
        )
        # The stair is entered where it arrives, and nowhere else.
        doors_raw[:] = [d for d in doors_raw if arrival["stair_id"] not in (d.get("from_room"), d.get("to_room"))]
        doors_raw.append({
            "id": f"D{max([int(d['id'][1:]) for d in doors_raw], default=0) + 1:03d}",
            "type": "opening", "width": arrival["width"], "position": dict(arrival["position"]),
            "wall_id": None, "from_room": arrival["landing_id"], "to_room": arrival["stair_id"],
        })
        # upstairs ``inner_polygon`` is the roof of the floor below
        doors_raw += terrace_doors(
            room_polygons, room_types, terraces(inner_polygon, envelope_poly),
            max(int(d["id"][1:]) for d in doors_raw) + 1,
        )
    else:
        doors_raw = generate_doors(all_polygons_dict, all_types_dict, entrance_room_id)
    porch_id = entrance_data.get("from_room") if entrance_data else None
    if porch_id:
        # The front door is the way from the parking into that room: no second door beside it.
        doors_raw[:] = [d for d in doors_raw if {d.get("from_room"), d.get("to_room")} != {porch_id, entrance_room_id}]
    for d in doors_raw:
        d["wall_id"] = _find_wall_id(d["position"])
    if getattr(doors_raw, "unreachable_rooms", None):
        for ur in doors_raw.unreachable_rooms:
            validation_warnings.append({
                "code": "ROOM_UNREACHABLE",
                "severity": "warning",
                "message": f"Room '{ur}' is unreachable via architecturally valid doors (only forbidden connections available)",
                "details": {"room_id": ur},
            })
    timings["doors_ms"] = (time.perf_counter() - t0) * 1000

    # ── Parking ──────────────────────────────────────────────────
    parking_entities = generate_parking_entities(
        room_polygons, room_types, envelope_poly, access, "front", variants,
    )

    # Exterior shutter doors for parking entities
    for p in parking_entities:
        if p.get("road_access"):
            p_poly = room_polygons.get(p["room_id"])
            if p_poly is not None:
                shutter_door = generate_parking_shutter_door(
                    parking_poly=p_poly,
                    inner_polygon=envelope_poly,
                    road_side="front",
                    facing=access,
                    room_id=p["room_id"],
                    door_id=f"D{max([int(d['id'][1:]) for d in doors_raw if d['id'][1:].isdigit()], default=0) + 1:03d}",
                    variant=variants.get(p["room_id"], ""),
                )
                if shutter_door is not None:
                    shutter_door["wall_id"] = _find_wall_id(shutter_door["position"])
                    doors_raw.append(shutter_door)

    # ── Windows (STEP 2D: wall-aware, >= 0.30m clearance, <= 60% wall, 12% light) ──
    t0 = time.perf_counter()
    existing_openings = []
    if entrance_data and "position" in entrance_data:
        existing_openings.append({
            "id": "ENTRANCE",
            "wall_id": entrance_data.get("wall_id"),
            "position": entrance_data["position"],
            "width": entrance_data.get("width", 1.2),
        })
    for d in doors_raw:
        if d.get("position") and (d.get("type") in ("service", "shutter") or not d.get("to_room")):
            existing_openings.append(d)

    windows_raw = generate_windows(
        room_polygons, room_types, envelope_poly, preferences,
        existing_openings=existing_openings,
        walls=walls_raw,
    )
    for win in windows_raw:
        if not win.get("wall_id"):
            win["wall_id"] = _find_wall_id(win["position"])
    timings["windows_ms"] = (time.perf_counter() - t0) * 1000

    # Track which rooms have windows
    rooms_with_windows = {w["room_id"] for w in windows_raw}

    # ── Circulation ──────────────────────────────────────────────
    t0 = time.perf_counter()
    # Every way between two spaces, the front door out of a parking space included.
    links = [*doors_raw, {"from_room": porch_id, "to_room": entrance_room_id}] if porch_id else doors_raw
    graph = build_adjacency_graph(
        room_polygons, links, entrance_data,
        corridors=corridors_data,
        corridor_polygons=corridor_polys,
    )
    circulation_data = analyze_circulation(
        graph, list(room_polygons.keys()), entrance_room_id,
        room_types=room_types,
        corridors=corridors_data,
    )
    timings["circulation_ms"] = (time.perf_counter() - t0) * 1000

    if not circulation_data.get("connected", True):
        circulation_data["score"] = 0.0
        validation_warnings.append({
            "code": "CIRCULATION_DISCONNECTED",
            "severity": "warning",
            "message": "One or more rooms are unreachable from the entrance via the door graph.",
            "details": {
                "reachable_rooms": circulation_data.get("reachable_rooms", 0),
                "total_rooms": circulation_data.get("total_rooms", 0),
            },
        })

    # ── Carpet & Area Accounting (Priority 6) ────────────────────
    t0 = time.perf_counter()
    carpet_accounting = compute_layout_carpet_accounting(
        room_polygons=room_polygons,
        walls=walls_raw,
        corridors=corridors_data,
        corridor_polygons=corridor_polys,
        dead_spaces=dead_spaces_raw,
        inner_polygon=envelope_poly,
    )
    timings["carpet_accounting_ms"] = (time.perf_counter() - t0) * 1000

    # ── Build room output list ───────────────────────────────────
    rooms_output = []
    for room_id, leaf in room_leaves.items():
        if leaf.room is None:
            continue
        zone = ZONE_MAP.get(leaf.room.type.lower(), "service")
        has_win = room_id in rooms_with_windows
        rtype = leaf.room.type.lower()

        # Determine ventilation characteristics
        has_vent = has_win
        mech_vent = False
        vent_shaft = False

        if not has_win:
            poly = leaf.polygon
            if corridor_polys:
                for cpoly in corridor_polys:
                    if polygons_share_boundary(poly, cpoly, min_length=0.1):
                        mech_vent = True
                        has_vent = True
                        break
            if not mech_vent:
                for other_id, other_leaf in room_leaves.items():
                    if other_id == room_id or other_leaf.room is None:
                        continue
                    other_type = other_leaf.room.type.lower()
                    if other_type in ("shaft", "utility", "parking", "corridor", "passage", "verandah"):
                        if polygons_share_boundary(poly, other_leaf.polygon, min_length=0.1):
                            mech_vent = True
                            has_vent = True
                            if other_type == "shaft":
                                vent_shaft = True
                            break
            if not has_win and not mech_vent:
                if rtype in ("foyer", "lobby", "corridor"):
                    has_vent = True
                else:
                    has_vent = False

        r_carpet_info = carpet_accounting["per_room"].get(room_id, {})
        rooms_output.append(
            _build_room_output(
                room_id, leaf.room.type, zone, leaf.polygon,
                envelope_poly,
                variant=leaf.room.variant,
                has_window=has_win,
                has_ventilation=has_vent,
                mechanical_ventilation=mech_vent,
                ventilation_shaft=vent_shaft,
                carpet_polygon=r_carpet_info.get("carpet_polygon"),
                carpet_area_sqm=r_carpet_info.get("carpet_area_sqm"),
                built_up_area_sqm=r_carpet_info.get("built_up_area_sqm"),
                super_built_up_area_sqm=r_carpet_info.get("super_built_up_area_sqm"),
                wall_footprint_area_sqm=r_carpet_info.get("wall_footprint_area_sqm"),
            )
        )

    entrances_output = []
    if entrance_data:
        entrances_output.append(entrance_data)

    # ── Measurements ─────────────────────────────────────────────
    measurements_data = compute_measurements(
        plot_polygon, envelope_poly, room_polygon_list,
        walls_raw, doors_raw, windows_raw,
        corridor_polygons=corridor_polys,
        carpet_area_sqm=carpet_accounting["total_carpet_area_sqm"],
        super_built_up_area_sqm=carpet_accounting["total_super_built_up_area_sqm"],
        total_wall_footprint_area_sqm=carpet_accounting["total_wall_footprint_area_sqm"],
        entrances=entrances_output,
        site_buildable_polygon=inner_polygon,
    )

    # ── Area Closure & Metrics ───────────────────────────────────
    total_room_area = sum(p.area for p in room_polygon_list)
    total_corridor_area = sum(c.get("area_sqm", 0.0) for c in corridors_data)
    existing_ds_area = sum(d["area_sqm"] for d in dead_spaces_raw)
    closure_gap = envelope_poly.area - (total_room_area + total_corridor_area + existing_ds_area)
    if closure_gap > 0.02:
        dead_spaces_raw.append({
            "id": f"DS{len(dead_spaces_raw) + 1:03d}",
            "area_sqm": round(closure_gap, 4),
            "area_sqft": round(closure_gap * SQ_M_TO_SQ_FT, 2),
            "polygon": [],
            "reason": "unassigned_buildable_gap",
        })

    total_built_up_area = total_room_area + total_corridor_area
    dead_space_area = sum(d["area_sqm"] for d in dead_spaces_raw)

    building_coverage = total_built_up_area / plot_polygon.area if plot_polygon.area > 0 else 0
    buildable_util = total_built_up_area / envelope_poly.area if envelope_poly.area > 0 else 0
    dead_pct = dead_space_area / envelope_poly.area * 100 if envelope_poly.area > 0 else 0
    coverage_ok = building_coverage <= MAX_GROUND_COVERAGE + 1e-4

    measurements_data["coverage_ok"] = coverage_ok
    measurements_data["building_coverage"] = round(building_coverage, 4)

    metrics_data = {
        "building_coverage": round(building_coverage, 4),
        "building_coverage_percentage": round(building_coverage * 100, 2),
        "coverage_ok": coverage_ok,
        "max_ground_coverage": MAX_GROUND_COVERAGE,
        "buildable_utilization": round(buildable_util, 4),
        "buildable_utilization_percentage": round(buildable_util * 100, 2),
        "dead_space_area_sqm": round(dead_space_area, 4),
        "dead_space_area_sqft": round(dead_space_area * SQ_M_TO_SQ_FT, 2),
        "dead_space_percentage": round(dead_pct, 2),
    }

    # ── Validation summary ───────────────────────────────────────
    all_constraints_checked = [
        "ROOM_COMPLETENESS", "ROOM_AREA_MINIMUM", "ROOM_NO_OVERLAP",
        "ROOM_VALID_GEOMETRY", "ROOM_INSIDE_BOUNDARY",
        "ROOM_DIMENSION_MINIMUM", "ROOM_ASPECT_RATIO",
        "NATURAL_LIGHT", "VENTILATION", "PARKING_DIMENSIONS",
        "CIRCULATION_CONNECTED",
        "ENTRANCE_ROOM_TYPE",
        "NO_FORBIDDEN_DOORS",
        "HABITABLE_ROOM_WINDOW",
        "NATURAL_LIGHT_HABITABLE",
        "MIN_ROOM_INSCRIBED_CIRCLE",
        "TOILET_NO_VENTILATION",
        "TOILET_VENTILATION",
        "PARKING_EXTERIOR_ACCESS",
    ]

    # ── Hard Gate 1: Entrance room type ──────────────────────────
    ENTRANCE_FORBIDDEN_TYPES = {"bedroom", "master_bedroom", "toilet", "bathroom", "kitchen", "parking"}
    if entrance_data:
        ent_rtype = room_types.get(entrance_data.get("room_id", ""), "").lower()
        if ent_rtype in ENTRANCE_FORBIDDEN_TYPES:
            validation_errors.append({
                "code": "ENTRANCE_ROOM_TYPE",
                "severity": "error",
                "message": (
                    f"Entrance is assigned to room type '{ent_rtype}' "
                    f"(id: {entrance_data.get('room_id')}), which is architecturally invalid."
                ),
                "details": {"room_id": entrance_data.get("room_id"), "room_type": ent_rtype},
            })

    # ── Hard Gate 2: No FORBIDDEN doors ──────────────────────────
    for door in doors_raw:
        t_a = all_types_dict.get(door.get("from_room", ""), "").lower()
        t_b = all_types_dict.get(door.get("to_room", ""), "").lower()
        is_forbidden = _matches(DOOR_ADJACENCY_FORBIDDEN, t_a, t_b)
        if not is_forbidden:
            zone_a = ZONE_MAP.get(t_a, "")
            zone_b = ZONE_MAP.get(t_b, "")
            if (
                zone_a == "private" and zone_b == "private"
                and t_a not in ("corridor", "toilet", "bathroom")
                and t_b not in ("corridor", "toilet", "bathroom")
            ):
                is_forbidden = True
        if is_forbidden:
            validation_errors.append({
                "code": "NO_FORBIDDEN_DOORS",
                "severity": "error",
                "message": (
                    f"Forbidden door {door['id']} connects '{door['from_room']}' ({t_a}) "
                    f"↔ '{door['to_room']}' ({t_b})."
                ),
                "details": {"door_id": door["id"], "from_type": t_a, "to_type": t_b},
            })
            break  # one violation is enough to invalidate

    # ── Hard Gate 3: Habitable rooms must have windows ────────────
    HABITABLE_TYPES = {"living", "dining", "bedroom", "master_bedroom", "study"}
    for room_id, rtype in room_types.items():
        if rtype.lower() in HABITABLE_TYPES and room_id not in rooms_with_windows:
            validation_errors.append({
                "code": "HABITABLE_ROOM_WINDOW",
                "severity": "error",
                "message": (
                    f"Habitable room '{room_id}' (type: {rtype}) has no window. "
                    "Habitable rooms must have natural light."
                ),
                "details": {"room_id": room_id, "room_type": rtype},
            })

    # ── Hard Gate 3b: Habitable room natural light >= 10% ─────────
    validation_errors.extend(
        check_natural_light_habitable(room_polygons, room_types, windows_raw)
    )

    # ── Hard Gate 3c: Habitable room inscribed circle >= 2.4m ─────
    validation_errors.extend(
        check_min_room_inscribed_circle(room_polygons, room_types)
    )


    # ── Hard Gate 4: Toilets must have a window or ventilation path ─
    for room_id, rtype in room_types.items():
        if rtype.lower() in ("toilet", "bathroom"):
            has_win = room_id in rooms_with_windows
            has_vent_path = False
            poly = room_polygons.get(room_id)
            if poly:
                if corridor_polys:
                    for cpoly in corridor_polys:
                        if polygons_share_boundary(poly, cpoly, min_length=0.1):
                            has_vent_path = True
                            break
                if not has_vent_path:
                    for other_id, other_type in room_types.items():
                        if other_type.lower() in ("parking", "utility", "shaft", "corridor", "passage") and other_id in room_polygons:
                            if polygons_share_boundary(poly, room_polygons[other_id], min_length=0.1):
                                has_vent_path = True
                                break
            if not has_win and not has_vent_path:
                validation_errors.append({
                    "code": "TOILET_NO_VENTILATION",
                    "severity": "error",
                    "message": (
                        f"Toilet/bathroom '{room_id}' has neither a window nor a ventilation path. "
                        "Toilets require an exterior window or mechanical ventilation via corridor/shaft."
                    ),
                    "details": {"room_id": room_id, "room_type": rtype},
                })

    # ── Hard Gate 5: Parking must have exterior-wall access ────────
    for p in parking_entities:
        if not p.get("road_access", True):
            validation_errors.append({
                "code": "PARKING_EXTERIOR_ACCESS",
                "severity": "error",
                "message": (
                    f"Parking '{p['id']}' has no exterior wall access. "
                    "Parking must be accessible from the road boundary."
                ),
                "details": {"parking_id": p["id"]},
            })

    # ── Hard Gate 6: Circulation connected ────────────────────────
    if not circulation_data.get("connected", True):
        validation_errors.append({
            "code": "CIRCULATION_CONNECTED",
            "severity": "error",
            "message": "One or more rooms are unreachable from the entrance via the door graph.",
            "details": {
                "reachable_rooms": circulation_data.get("reachable_rooms", 0),
                "total_rooms": circulation_data.get("total_rooms", 0),
            },
        })
    # ── Hard Gate 7: Bedroom toilet access ──────────────────────────
    circulation_breakdown = (
        circulation_data.get("circulation_breakdown")
        or circulation_data.get("breakdown")
        or {}
    )
    if circulation_breakdown.get("bedroom_no_toilet_access", False):
        validation_errors.append({
            "code": "BEDROOM_NO_TOILET_ACCESS",
            "severity": "error",
            "message": (
                "One or more bedrooms cannot reach any toilet without "
                "passing through another bedroom."
            ),
            "details": {
                "toilet_access_score": circulation_breakdown.get("toilet_access", 0),
            },
        })

    # ── Hard Gate 8: Opening collisions ────────────────────────────
    # Check that no door, window, or entrance overlaps on any wall, with min 0.3m clearance
    all_openings_to_check = []
    if entrance_data and "position" in entrance_data:
        all_openings_to_check.append({
            "id": "ENTRANCE",
            "position": entrance_data["position"],
            "width": entrance_data.get("width", 1.2),
            "wall_id": entrance_data.get("wall_id"),
        })
    for d in doors_raw:
        if d.get("position") and d.get("wall_id"):
            all_openings_to_check.append(d)
    for w in windows_raw:
        if w.get("position") and w.get("wall_id"):
            all_openings_to_check.append(w)

    openings_by_wall: Dict[str, List[dict]] = defaultdict(list)
    for op in all_openings_to_check:
        wid = op.get("wall_id")
        if wid:
            openings_by_wall[wid].append(op)

    for wid, ops in openings_by_wall.items():
        if len(ops) < 2:
            continue
        for i in range(len(ops)):
            for j in range(i + 1, len(ops)):
                op1, op2 = ops[i], ops[j]
                p1 = op1["position"]
                p2 = op2["position"]
                dist = math.hypot(p1["x"] - p2["x"], p1["y"] - p2["y"])
                w1 = float(op1.get("width", 0.9))
                w2 = float(op2.get("width", 0.9))
                gap = dist - (w1 + w2) / 2.0
                if gap < -0.01:
                    validation_errors.append({
                        "code": "OPENING_COLLISION",
                        "severity": "error",
                        "message": (
                            f"Openings '{op1.get('id')}' and '{op2.get('id')}' overlap "
                            f"on wall '{wid}' by {-gap:.2f} m (min 0.30 m clearance required)."
                        ),
                        "details": {
                            "wall_id": wid,
                            "opening_1": op1.get("id"),
                            "opening_2": op2.get("id"),
                            "overlap_m": round(-gap, 3),
                        },
                    })

    is_candidate_valid = assignment_validation.valid and len(validation_errors) == 0


    validation_data = {
        "valid": is_candidate_valid,
        "warnings": validation_warnings,
        "errors": validation_errors,
        "constraints_checked": all_constraints_checked,
    }

    # Parking warnings
    for p in parking_entities:
        if not p.get("meets_minimum", True):
            validation_warnings.append({
                "code": "PARKING_INFEASIBLE",
                "severity": "warning",
                "message": f"Parking '{p['id']}' does not meet minimum dimensions",
                "details": p,
            })

    # Extract circulation_breakdown ONCE (STEP 4: remove 3x duplication)
    circulation_breakdown = (
        circulation_data.pop("circulation_breakdown", None)
        or circulation_data.pop("breakdown", None)
        or {}
    )
    circulation_data.pop("breakdown", None)

    cand_obj = {
        "id": candidate_id,
        "strategy": strategy,
        "variation": variation,
        "is_fallback": candidate_result.get("is_fallback", False),
        "spaciousness": spaciousness or "standard",
        "added_rooms": added_rooms,
        **({"level": level, "arrival": arrival["stair_id"]} if level else {}),
        "rooms": rooms_output,
        "corridors": corridors_data,
        "walls": walls_raw,
        "doors": doors_raw,
        "windows": windows_raw,
        "entrances": entrances_output,
        "parking": parking_entities,
        "dead_spaces": dead_spaces_raw,
        "circulation": circulation_data,
        "circulation_breakdown": circulation_breakdown,
        "measurements": measurements_data,
        "metrics": metrics_data,
    }
    if footprint_poly is not None:
        cand_obj["footprint"] = {
            "boundary": _poly_to_coords(footprint_poly),
            "area_sqm": round(footprint_poly.area, 4),
        }
    if level == 0:                       # where the garden and the bedrooms are: what an option is chosen by
        cand_obj["design"] = describe_design(
            [(room_types[rid], poly) for rid, poly in room_polygons.items()] + [("passage", poly) for poly in corridor_polys],
            inner_polygon, footprint_poly, access,
        )

    # ── Furniture: proof that a bed, a car and the stair really fit ──
    t0 = time.perf_counter()
    floors = {rid: info.get("carpet_polygon") for rid, info in carpet_accounting["per_room"].items()}
    furniture, missing_furniture = furnish(
        floors, room_types, walls_raw, doors_raw, windows_raw, entrances_output,
        [rid for rid, variant in variants.items() if variant == TWO_WHEELER],
    )
    cand_obj["furniture"] = furniture
    for item in missing_furniture:
        validation_warnings.append({
            "code": "FURNITURE_DOES_NOT_FIT",
            "severity": "warning",
            "message": f"No good place was found for a {item['type'].replace('_', ' ')} in '{item['room_id']}'.",
            "details": item,
        })
    cand_obj["wall_outlines"] = wall_outlines(walls_raw, [*doors_raw, *windows_raw, *entrances_output])
    timings["furniture_ms"] = (time.perf_counter() - t0) * 1000

    if preferences.get("vastu"):
        middles = [(rid, room_types[rid].lower(), (poly.centroid.x, poly.centroid.y)) for rid, poly in room_polygons.items()]
        middles += [(e["id"], "entrance", (e["position"]["x"], e["position"]["y"])) for e in entrances_output]
        cand_obj["vastu"] = vastu_report(middles, envelope_poly.bounds)

    # ── STEP 1: Independent Audit Gate ───────────────────────────
    t0 = time.perf_counter()
    audit_response_ctx = {
        "plot": {"facing": facing, "road_side": road_side},
        "buildable_area": {
            "boundary": _poly_to_coords(envelope_poly),
            "area_sqm": round(envelope_poly.area, 4),
        },
    }
    audit_res = audit_candidate(cand_obj, audit_response_ctx, program_table=program_table_for(spaciousness))
    timings["audit_ms"] = (time.perf_counter() - t0) * 1000

    # Merge audit errors into validation_errors (hard errors reject candidate)
    seen_err_keys = {(e.get("code"), e.get("message")) for e in validation_errors}
    for ae in audit_res["errors"]:
        key = (ae.get("code"), ae.get("message"))
        if key not in seen_err_keys:
            validation_errors.append(ae)
            seen_err_keys.add(key)

    is_candidate_valid = (
        assignment_validation.valid
        and len(validation_errors) == 0
        and audit_res["passed"]
    )

    validation_data = {
        "valid": is_candidate_valid,
        "warnings": validation_warnings,
        "errors": validation_errors,
        "constraints_checked": all_constraints_checked,
    }

    # ── Scoring (using audit constraint_compliance & orthogonality) ──
    t0 = time.perf_counter()
    score_data = score_layout(
        room_polygons_dict=room_polygons,
        room_types=room_types,
        room_polygons_list=room_polygon_list,
        plot_polygon=plot_polygon,
        inner_polygon=envelope_poly,
        zone_polygons=zone_polygons,
        windows=windows_raw,
        dead_spaces=dead_spaces_raw,
        parking_entities=parking_entities,
        circulation_data={**circulation_data, "circulation_breakdown": circulation_breakdown},
        validation_warnings=validation_warnings,
        validation_errors=validation_errors,
        doors=links,
        variants=variants,
        corridors=corridors_data,
        corridor_polygons=corridor_polys,
        audit_compliance=audit_res["constraint_compliance"],
        orthogonality_ratio=audit_res["orthogonality_ratio"],
        carpet_area_sqm=carpet_accounting["total_carpet_area_sqm"],
        program_specs=scaled_program_specs(spaciousness),
    )
    timings["scoring_ms"] = (time.perf_counter() - t0) * 1000

    cand_total_ms = (time.perf_counter() - cand_start) * 1000
    stage_sum = sum(timings.values())
    timings["overhead_ms"] = round(max(0.0, cand_total_ms - stage_sum), 3)
    timings["total_ms"] = round(cand_total_ms, 3)

    cand_obj["score"] = score_data
    cand_obj["validation"] = validation_data
    cand_obj["audit"] = audit_res["audit_checks"]
    cand_obj["fingerprint"] = layout_fingerprint(rooms_output, corridors_data)
    cand_obj["topology_signature"] = hashlib.sha1(
        repr(topology_signature(cand_obj)).encode("utf-8")
    ).hexdigest()[:12]
    cand_obj["timings"] = {k: round(v, 3) for k, v in timings.items()}
    return cand_obj


def _degrade_requirements(room_reqs: List[dict], inner_polygon: Polygon, keep_dining: bool = True) -> List[dict]:
    """1BHK version of a program: one bedroom, one toilet, no extras, and no
    separate dining room on small plots."""
    degraded: List[dict] = []
    seen_types = set()
    for rr in room_reqs:
        rt = rr["type"].lower()
        if rt in ("bedroom", "master_bedroom") and "bedroom" in seen_types:
            continue
        if rt in ("toilet", "bathroom") and "toilet" in seen_types:
            continue
        if rt == "dining" and (inner_polygon.area < 48.0 or not keep_dining):
            continue
        if rt in ("study", "foyer", "utility", "store", "pooja"):
            continue
        seen_types.add("bedroom" if rt in ("bedroom", "master_bedroom") else ("toilet" if rt in ("toilet", "bathroom") else rt))
        degraded.append(rr)
    return degraded


_EXTRA_ROOM_TYPES = ("study", "foyer", "utility", "store", "pooja", "verandah")
_BEDROOM_TYPES = ("bedroom", "master_bedroom")
_TOILET_TYPES = ("toilet", "bathroom")
MAX_REARRANGED_TRIED = 5         # arrangements completed and audited per plan when options are missing
MAX_REARRANGED_SCORE_LOSS = 0.06 # an option may not be much worse than the plan it comes from
# A request must answer before it runs into its time limit, however slow the computer is.
# On an ordinary one none of these is reached.
SEARCH_TIME_LIMIT_S = 0.5 * REQUEST_TIMEOUT_S     # the search ends with the plans it has
RETRY_TIME_LIMIT_S = 0.6 * REQUEST_TIMEOUT_S      # stop trying smaller programmes
FINISH_TIME_LIMIT_S = 0.7 * REQUEST_TIMEOUT_S     # one sound layout is enough
ALTERNATIVES_TIME_LIMIT_S = 0.35 * REQUEST_TIMEOUT_S  # with other ideas still to find: one fit plan of this kind is enough
CONCEPT_TIME_LIMIT_S = SEARCH_TIME_LIMIT_S        # no design concept is started after this
CONCEPT_SEARCH_LIMIT_S = 0.2 * REQUEST_TIMEOUT_S  # one concept search stops here, plan or no plan
CONCEPT_FINISH_LIMIT_S = 0.75 * REQUEST_TIMEOUT_S # no plan of a concept is completed after this
_PASSAGE_ALLOWANCE_M2 = 10.0     # land the passage takes, when judging whether a garden can fit at all
_UPPER_FOOTPRINT_SHARE = 0.95    # of the best ground floor: what another idea needs to carry the same floor above
RETRY_PLOT_BUDGET_S = 1.0       # the same for the plot-filling planner
RETRY_PLANNING_BUDGET_S = 2.0   # planner effort per variation for each smaller programme


def _degradation_ladder(room_reqs: List[dict], inner_polygon: Polygon) -> List[List[dict]]:
    """Progressively smaller versions of a programme, largest first.

    1. drop the optional extras (study, pooja, utility, ...);
    2. keep every bedroom but share a toilet (one attached toilet fewer);
    3. one bedroom (and its toilet) fewer at a time, down to a single bedroom;
    4. finally a 1BHK without a separate dining room.

    Each step comes with its master bedroom first, then as an ordinary bedroom.
    """
    def count(reqs: List[dict], types) -> int:
        return sum(1 for r in reqs if r["type"].lower() in types)

    def drop_last(reqs: List[dict], types) -> List[dict]:
        out = list(reqs)
        for i in range(len(out) - 1, -1, -1):
            if out[i]["type"].lower() in types:
                del out[i]
                break
        return out

    ladder: List[List[dict]] = []
    current = [r for r in room_reqs if r["type"].lower() not in _EXTRA_ROOM_TYPES]
    if len(current) < len(room_reqs):
        ladder.append(current)
    if 1 < count(current, _BEDROOM_TYPES) <= count(current, _TOILET_TYPES):
        shared = current
        while count(shared, _TOILET_TYPES) >= count(shared, _BEDROOM_TYPES):
            shared = drop_last(shared, _TOILET_TYPES)
        ladder.append(shared)
    while count(current, _BEDROOM_TYPES) > 1:
        current = drop_last(current, _BEDROOM_TYPES)
        if count(current, _TOILET_TYPES) > max(1, count(current, _BEDROOM_TYPES)):
            current = drop_last(current, _TOILET_TYPES)
        ladder.append(current)
    ladder.append(_degrade_requirements(room_reqs, inner_polygon, keep_dining=True))
    ladder.append(_degrade_requirements(room_reqs, inner_polygon, keep_dining=False))

    # A master bedroom is the hardest room to place on a narrow irregular plot: every
    # size is also tried with ordinary bedrooms only, before a bedroom is given up.
    # With a single, shared toilet it cannot have its own one, so it never is a master.
    def plain(reqs: List[dict]) -> List[dict]:
        return [{**r, "type": "bedroom"} if r["type"].lower() == "master_bedroom" else r for r in reqs]

    if any(r["type"].lower() == "master_bedroom" for r in room_reqs):
        ladder = [
            version
            for level in ladder
            for version in ([level] if count(level, _TOILET_TYPES) >= 2 else []) + [plain(level)]
        ]
    return ladder


def _ladder_with_stairs(ladder: List[List[dict]], staircase: bool) -> List[Tuple[List[dict], bool]]:
    """(rooms, with a staircase) in the order they are worth trying.

    The stair to the roof is worth more than a study or a second attached toilet,
    but not more than a bedroom: for every number of bedrooms all versions with a
    staircase come first, then the same versions without one.
    """
    if not staircase:
        return [(reqs, False) for reqs in ladder]
    out: List[Tuple[List[dict], bool]] = []
    by_beds: Dict[int, List[List[dict]]] = {}
    for reqs in ladder:
        by_beds.setdefault(sum(1 for r in reqs if r["type"].lower() in _BEDROOM_TYPES), []).append(reqs)
    for beds in sorted(by_beds, reverse=True):
        out += [(reqs, with_stairs) for with_stairs in (True, False) for reqs in by_beds[beds]]
    return out


def _lacks_essentials(candidate: dict) -> bool:
    return any(w.get("code") == "FURNITURE_DOES_NOT_FIT" for w in candidate["validation"]["warnings"])


def _with_more_options(
    ranked: List[dict],
    others: List[dict],
    wanted: int,
    sources: Mapping[str, Tuple[dict, List[RoomSpec], dict]],
    process: Callable[[dict, str, List[RoomSpec], dict], Optional[dict]],
    inner_polygon: Polygon,
    access: str,
    entrance_width: float,
    until: float,
) -> List[dict]:
    """Fill the list up to ``wanted`` with plot-shaped houses that look different.

    First with other arrangements of the plans in the list, which must be as sound as the
    plan they come from and not much worse.  Then with ``others``, finished layouts the
    ranking left out because their rooms are connected in the same way: a mirrored house
    is a weaker choice than another arrangement, but better than a missing option.
    ``until`` (a ``time.perf_counter`` value) ends the search for more.
    """
    def ground(candidate: dict) -> Dict[str, Polygon]:
        return ground_by_use((r["type"], Polygon([(p["x"], p["y"]) for p in r["polygon"]])) for r in candidate["rooms"])

    out = list(ranked)
    shown = [ground(c) for c in out]
    good_enough = max(c["score"]["overall"] for c in ranked) - MAX_REARRANGED_SCORE_LOSS
    for source in list(out):
        if len(out) >= wanted:
            break
        raw, specs, preferences = sources[source["id"]]
        tried = 0
        for other in rearranged(raw, inner_polygon, access, entrance_width, bool(preferences.get("vastu"))):
            if len(out) >= wanted or tried >= MAX_REARRANGED_TRIED or time.perf_counter() > until:
                break
            use = ground_by_use((leaf.room.type, leaf.polygon) for leaf in other["room_leaves"].values())
            if any(visible_change(use, seen) < MIN_VISIBLE_CHANGE for seen in shown):
                continue
            tried += 1
            candidate = process(other, f"{source['id']}_alt{tried}", specs, preferences)
            if candidate is None or not candidate["validation"]["valid"] or _lacks_essentials(candidate):
                continue
            if _bay_opens_into_living(source) and not _bay_opens_into_living(candidate):
                continue
            if candidate["score"]["overall"] < source["score"]["overall"] - MAX_REARRANGED_SCORE_LOSS:
                continue
            out.append(candidate)
            shown.append(use)
    listed = {c["id"] for c in ranked}
    for candidate in sorted(others, key=rank_value, reverse=True):
        if len(out) >= wanted:
            break
        if candidate["id"] in listed or candidate["score"]["overall"] < good_enough:
            continue
        use = ground(candidate)
        if all(visible_change(use, seen) >= MIN_VISIBLE_CHANGE for seen in shown):
            out.append(candidate)
            shown.append(use)
    return sorted(out, key=rank_value, reverse=True)


# Warnings that hold for every option of a request, not only for the plan they were raised on.
_REQUEST_NOTES = ("LIVING_DINING_COMBINED", "TWO_WHEELER_PARKING", "STAIRCASE_OMITTED", "PROGRAM_DEGRADED")


def _carries_concept(concept: str, candidate: dict, land_m2: float) -> bool:
    """Whether the finished plan shows what its concept promises; a label must never claim more."""
    design = candidate["design"]
    if concept == "wing":
        return design["bedrooms"] == "wing"
    return design["open_space"][f"{concept}_sqm"] >= 0.8 * garden_need_m2(land_m2)


def _drawing(candidate: dict, land: Polygon, access: str) -> Drawing:
    """A finished candidate as a drawing that can be compared with others."""
    return Drawing([(r["type"], Polygon([(p["x"], p["y"]) for p in r["polygon"]])) for r in candidate["rooms"]], land, access)


def _design_options(
    ranked: List[dict],
    others: List[dict],
    wanted: int,
    sources: Mapping[str, Tuple[dict, List[RoomSpec], dict]],
    process: Callable[[dict, str, List[RoomSpec], dict], Optional[dict]],
    inner_polygon: Polygon,
    access: str,
    entrance_width: float,
    min_footprint_m2: float,
    layout_id: str,
    started: float,
) -> List[dict]:
    """The best plan followed by up to ``wanted - 1`` plans that offer something else.

    The first of ``ranked`` is the recommendation and stays as it is.  Beside it the planner
    is asked for other design concepts (a front garden, a sheltered garden, a bedroom wing ...)
    with the same rooms.  Plans that differ from each other in no more than a swapped room or
    a mirrored house are not offered twice.
    """
    first = ranked[0]
    raw_first, specs, preferences = sources[first["id"]]
    omitted = list(raw_first.get("omitted_optional_rooms", []))
    programme = [sp for sp in specs if sp.id not in omitted]
    notes = [w for w in first["validation"]["warnings"] if w.get("code") in _REQUEST_NOTES]
    drawings: Dict[str, Drawing] = {}

    def draw(candidate: dict) -> dict:
        drawings[candidate["id"]] = _drawing(candidate, inner_polygon, access)
        return candidate

    draw(first)
    pool = [draw(c) for c in [*ranked[1:], *(c for c in others if c["id"] not in {r["id"] for r in ranked})]]

    if min_footprint_m2:                            # a floor above: an option needs about as much house as the best one
        min_footprint_m2 = max(min_footprint_m2, _UPPER_FOOTPRINT_SHARE * (first.get("footprint") or {}).get("area_sqm", 0.0))

    # Gardens need land that the rooms can do without.
    spare = inner_polygon.area - sum(sp.min_area_sqm for sp in programme) - _PASSAGE_ALLOWANCE_M2
    here = first["design"]["open_space"]["main"]
    concepts = [] if time.perf_counter() - started > CONCEPT_TIME_LIMIT_S else [
        concept for concept in CONCEPTS_IN_ORDER
        if concept != here and not (concept in GARDEN_CONCEPTS and spare < garden_need_m2(inner_polygon.area))
    ]
    searches = ConceptSearches(concepts, {
        "inner_polygon": inner_polygon, "specs": programme, "facing": access, "road_side": "front",
        "entrance_width": entrance_width, "vastu": bool(preferences.get("vastu")), "min_footprint_m2": min_footprint_m2,
        "spaciousness": raw_first.get("spaciousness") or preferences.get("spaciousness") or "standard",
        "keeps": frozenset(essentials(first, kept=True)),
    }, CONCEPT_SEARCH_LIMIT_S, started + CONCEPT_TIME_LIMIT_S)
    offered = 0
    for concept in concepts:
        # finishing a plan takes a while too: a slow computer must still answer in time
        if offered >= wanted - 1 or time.perf_counter() - started > CONCEPT_FINISH_LIMIT_S:
            break
        for number, raw in enumerate(searches.plans(concept), start=1):
            candidate = process({**raw, "omitted_optional_rooms": omitted}, f"{layout_id}_{concept}{number}", specs, preferences)
            if candidate is None or not candidate["validation"]["valid"] or _lacks_essentials(candidate):
                continue
            if _bay_opens_into_living(first) and not _bay_opens_into_living(candidate):
                continue
            if not _carries_concept(concept, candidate, inner_polygon.area):
                continue
            candidate["design"]["concept"] = concept
            candidate["validation"]["warnings"] += [w for w in notes if w not in candidate["validation"]["warnings"]]
            pool.append(draw(candidate))
            if any(c["id"] == candidate["id"] for c in select_options(first, pool, wanted, drawings)):
                offered += 1
                break
    searches.close()

    chosen = select_options(first, pool, wanted, drawings)
    if len(chosen) < wanted:                        # the same rooms arranged differently inside the same house
        known = {c["id"] for c in [first, *pool]}
        more = _with_more_options(
            list(chosen), others, wanted + MAX_REARRANGED_TRIED, sources, process, inner_polygon, access, entrance_width,
            started + FINISH_TIME_LIMIT_S,
        )
        chosen = select_options(first, [draw(c) for c in more if c["id"] not in known], wanted, drawings, chosen=chosen)
    return [first, *sorted(chosen[1:], key=rank_value, reverse=True)]


def _staircase_omitted_warning() -> dict:
    return {
        "code": "STAIRCASE_OMITTED",
        "severity": "warning",
        "message": (
            "There is no room for a staircase inside this house together with the requested rooms. "
            "The roof needs an outside stair, or plan fewer or smaller rooms."
        ),
    }


def _can_degrade(inner_polygon: Polygon, specs: List[RoomSpec]) -> bool:
    max_single_min = max((s.min_area_sqm for s in specs), default=0.0)
    return (
        inner_polygon.area >= 33.8
        and min_dimension(inner_polygon) >= 4.0
        and max_single_min <= inner_polygon.area * 0.70
    )


def prepare_site(plot: PlotInput, timings: Optional[Dict[str, float]] = None) -> Tuple[Polygon, Polygon]:
    """(plot, its buildable part) in clean form, or the matching ``EngineError``."""
    timings = {} if timings is None else timings
    t0 = time.perf_counter()
    plot_points = [(p.x, p.y) for p in plot.points]
    geo_validation = validate_plot_geometry(plot_points)
    timings["geometry_validation_ms"] = (time.perf_counter() - t0) * 1000
    if not geo_validation.valid:
        errors = geo_validation.errors
        raise InvalidPlotError(
            errors[0]["message"] if errors else "Invalid plot geometry",
            validation_errors=errors,
        )
    plot_polygon = normalize_polygon(plot_points)

    t0 = time.perf_counter()
    try:
        inner_polygon = apply_setback(plot_polygon, plot.setback)
    except SetbackError as exc:
        raise NoBuildableAreaError(str(exc))
    timings["setback_ms"] = (time.perf_counter() - t0) * 1000
    return plot_polygon, inner_polygon


def site_output(plot: PlotInput, plot_polygon: Polygon, inner_polygon: Polygon) -> dict:
    """The ``plot`` and ``buildable_area`` parts of a response."""
    return {
        "plot": {
            "boundary": _poly_to_coords(plot_polygon),
            "polygon": _poly_to_coords(plot_polygon),
            "points": _poly_to_coords(plot_polygon),
            "area_sqft": round(plot_polygon.area * SQ_M_TO_SQ_FT, 2),
            "area_sqm": round(plot_polygon.area, 4),
            "facing": plot.facing,
            "road_side": plot.road_side,
        },
        "buildable_area": {
            "boundary": _poly_to_coords(inner_polygon),
            "polygon": _poly_to_coords(inner_polygon),
            "area_sqft": round(inner_polygon.area * SQ_M_TO_SQ_FT, 2),
            "area_sqm": round(inner_polygon.area, 4),
            "setback_m": plot.setback,
        },
    }


def expand_requirements(requirements: List[RoomRequirement]) -> List[dict]:
    """One metric entry per room: "2 bedrooms" becomes ``bedroom_0`` and ``bedroom_1``."""
    out = []
    for req in requirements:
        for i in range(req.count):
            defaults = get_room_defaults(req.type)
            out.append({
                "id": f"{req.type}_{i}",
                "type": req.type,
                "min_area_sqm": req.min_area * SQ_FT_TO_SQ_M,
                "min_width_m": (req.min_width or defaults.min_width_ft) * FT_TO_M,
                "min_length_m": (req.min_length or defaults.min_length_ft) * FT_TO_M,
                "preferred_aspect_ratio": req.preferred_aspect_ratio or defaults.preferred_aspect_ratio,
                "max_aspect_ratio": defaults.max_aspect_ratio,
                "priority": req.priority if req.priority is not None else 50,
                "zone": (
                    req.zone
                    if req.zone is not None
                    else ("private" if i > 0 and req.type.lower() in ("toilet", "bathroom") else None)
                ),
                "requires_exterior_wall": (
                    req.exterior_wall_required
                    if req.exterior_wall_required is not None
                    else defaults.requires_exterior_wall
                ),
            })
    return out


def _combine_living_dining(requirements: List[dict]) -> List[dict]:
    """One living-and-dining room instead of the two, somewhat smaller than both together."""
    living = next((r for r in requirements if r["type"].lower() == "living"), None)
    dining = next((r for r in requirements if r["type"].lower() == "dining"), None)
    if living is None or dining is None:
        return requirements
    sizes = VARIANT_PROGRAM_SPECS[LIVING_DINING]
    area = living["min_area_sqm"] + 0.5 * dining["min_area_sqm"]
    combined = {
        **living, "variant": LIVING_DINING,
        "min_area_sqm": min(max(area, sizes["min"]), sizes["preferred_max"]),
    }
    return [combined if r is living else r for r in requirements if r is not dining]


# Land a programme needs beyond the smallest size of its rooms (walls, ways through).
_LEAST_LAND_PER_ROOM_AREA = 1.1


def _could_fit(specs: List[RoomSpec], land_sqm: float) -> bool:
    """False when not even the smallest rooms fit (the stair to the roof may be left out)."""
    return _LEAST_LAND_PER_ROOM_AREA * sum(s.min_area_sqm for s in specs if s.type != "staircase") <= land_sqm


def _with_two_wheeler_space(specs: List[RoomSpec]) -> List[RoomSpec]:
    """The same programme with the car bay replaced by a space for motorcycles."""
    sizes = VARIANT_PROGRAM_SPECS[TWO_WHEELER]
    return [
        replace(
            s, variant=TWO_WHEELER, min_area_sqm=sizes["min"], max_area_sqm=sizes["max"],
            min_width_m=sizes["min_width"], min_length_m=sizes["min_width"],
        ) if s.type == "parking" else s
        for s in specs
    ]


# What it weighs that something asked for is not in a plan (or only in part).
_SHORTFALL_COST: Dict[str, float] = {
    "parking": 8.0, "staircase": 3.5, "study": 3.0, "pooja": 2.6, "foyer": 2.2, "utility": 2.2, "store": 2.0, "verandah": 2.0,
}
_SHORTFALL_ROOM = 10.0             # a bedroom, toilet, kitchen ...
_SHORTFALL_TWO_WHEELER = 3.0       # a space for motorcycles where a car was asked for
_SHORTFALL_COMBINED = 0.5          # two rooms asked for, one given: only when it buys something


def _shortfall(candidates: List[dict], asked: Dict[str, int], parking: bool, stairs: bool) -> float:
    """What the best valid plan lacks of the request (infinite without a valid plan)."""
    best = math.inf
    for candidate in candidates:
        if not candidate.get("validation", {}).get("valid", True):
            continue
        rooms = candidate.get("rooms", [])
        added = set(candidate.get("added_rooms", []))
        given: Dict[str, int] = {}
        for room in (r for r in rooms if r.get("id") not in added):
            kind = "bedroom" if room["type"] == "master_bedroom" else room["type"]
            given[kind] = given.get(kind, 0) + 1
        cost = 0.0
        if any(r.get("variant") == LIVING_DINING for r in rooms) and asked.get("dining"):
            given["dining"] = given.get("dining", 0) + 1
            cost += _SHORTFALL_COMBINED
        for kind, count in asked.items():
            cost += _SHORTFALL_COST.get(kind, _SHORTFALL_ROOM) * max(0, count - given.get(kind, 0))
        if parking:
            if not candidate.get("parking"):
                cost += _SHORTFALL_COST["parking"]
            elif all(r.get("variant") == TWO_WHEELER for r in rooms if r["type"] == "parking"):
                cost += _SHORTFALL_TWO_WHEELER
        if stairs and "staircase" not in given:
            cost += _SHORTFALL_COST["staircase"]
        best = min(best, cost)
    return best


def clamp_entrance(entrance: EntranceInput) -> Tuple[dict, List[dict]]:
    """A main entrance is a door, not a gate: clamp absurd requested widths."""
    config = entrance.model_dump()
    if config["width"] <= MAX_MAIN_ENTRANCE_WIDTH_M:
        return config, []
    warning = {
        "code": "ENTRANCE_WIDTH_CLAMPED",
        "severity": "warning",
        "message": (
            f"Requested entrance width {config['width']:.2f} m exceeds the "
            f"maximum door width; using {MAX_MAIN_ENTRANCE_WIDTH_M:.1f} m."
        ),
    }
    config["width"] = MAX_MAIN_ENTRANCE_WIDTH_M
    return config, [warning]


def attach_movable_walls(candidate: dict, inner_polygon: Polygon, access: str) -> None:
    """Tell the client which walls of a plan can be dragged, and how far."""
    candidate["movable_walls"] = []
    try:
        rooms = candidate["rooms"]
        specs = {
            r["id"]: RoomSpec(id=r["id"], type=r["type"].lower(), zone=r["zone"], min_area_sqm=0.0) for r in rooms
        }
        plan = read_plan({r["id"]: Polygon([(p["x"], p["y"]) for p in r["polygon"]]) for r in rooms}, specs, inner_polygon, access)
        prog = _Program.from_specs([s for rid, s in specs.items() if s.type != "passage" and rid not in candidate["added_rooms"]])
        factor = SPACIOUSNESS_FACTORS.get(candidate.get("spaciousness", "standard"), 1.0)
        sizer = _Sizer(factor, tuple(prog.attachments()), [s.id for s in prog.parking])
        candidate["movable_walls"] = movable_walls(plan, sizer)
    except EditError:
        logger.info("Plan %s cannot be edited: its walls do not follow the road", candidate.get("id"))


def lock_stair(candidate: dict) -> None:
    """On a house of two floors the staircase joins them: its walls stay where they are."""
    stairs = {r["id"] for r in candidate.get("rooms", []) if r["type"] == "staircase"}
    candidate["movable_walls"] = [w for w in candidate.get("movable_walls", []) if not stairs & set(w["rooms"])]


def describe_upper_floor(floor: dict, outline: Polygon, access: str) -> dict:
    """What the client needs about a floor above, on top of the usual candidate fields."""
    attach_movable_walls(floor, outline, access)
    lock_stair(floor)
    footprint = Polygon([(p["x"], p["y"]) for p in floor["footprint"]["boundary"]])
    floor["terraces"] = [
        {"polygon": _poly_to_coords(part), "area_sqm": round(part.area, 4)} for part in terraces(outline, footprint)
    ]
    floor["name"] = "First floor"
    return floor


def _check_upper_request(upper: UpperRequest, buildable: Polygon) -> None:
    kinds = [s.type for s in upper.specs]
    if any(k in _BEDROOM_TYPES for k in kinds) and not any(k in ("toilet", "bathroom") for k in kinds):
        raise LayoutInfeasibleError("The first floor has bedrooms but no toilet. Add a toilet to the first floor.")
    if upper.min_ground_area_m2 > buildable.area:
        need, have = (round(a * SQ_M_TO_SQ_FT) for a in (upper.min_ground_area_m2, buildable.area))
        raise LayoutInfeasibleError(
            f"The first floor's rooms need a house of at least {need} sq ft, but only {have} sq ft can be built "
            "on this plot. Ask for fewer or smaller rooms upstairs, or reduce the setback.",
            required_area_sqft=need, available_area_sqft=have,
        )


def _with_upper_floors(
    ranked: List[dict], others: List[dict], wanted: int, upper: UpperRequest, process: Callable[..., Optional[dict]],
    inner_polygon: Polygon, access: str, entrance_width: float, vastu: bool, until: float,
) -> List[dict]:
    """Put a first floor on the best ground floors that can carry one, best first.

    ``ranked`` are the chosen options; where one cannot carry a first floor, another ground floor
    takes its place only if it is a real alternative to those already there.
    """
    listed = {c["id"] for c in ranked}
    pool = [*ranked, *(c for c in sorted(others, key=rank_value, reverse=True) if c["id"] not in listed)]
    out: List[dict] = []
    drawings: Dict[str, Drawing] = {}

    def a_real_alternative(candidate: dict) -> bool:
        for plan in (candidate, *out):
            if plan["id"] not in drawings:
                drawings[plan["id"]] = _drawing(plan, inner_polygon, access)
        return len(select_options(out[0], [candidate], len(out) + 1, drawings, chosen=out)) > len(out)

    for candidate in pool:
        if len(out) >= wanted or (out and time.perf_counter() > until):
            break
        if out and candidate["id"] not in listed and not a_real_alternative(candidate):
            continue
        ground = GroundFloor.read(candidate, inner_polygon, access)
        if ground is None:
            continue
        floor = plan_upper_floor(
            ground, upper.specs,
            lambda raw, specs, outline, label, owner=candidate["id"]: process(raw, specs, outline, f"{owner}_{label}"),
            entrance_width, vastu, until,
        )
        if floor is not None:
            out.append({**candidate, "level": 0, "upper_floors": [describe_upper_floor(floor, ground.outline_xy, access)]})
    return out


def generate_layout_response(
    request: GenerateLayoutRequest,
    debug: Optional[str] = None,
) -> dict:
    """
    Full layout generation pipeline.

    This is the main entry point called by the API route.

    Steps:
    1. Validate plot geometry
    2. Build and apply setback
    3. Expand room requirements (with graceful degradation on tight plots)
    4. Check feasibility
    5. Generate candidates
    6. Process each candidate (early gate, walls, doors, windows, audit, scoring)
    7. Rank candidates (distinct topology signatures)
    8. Assemble response

    Returns:
        Complete response dict ready for serialisation
    """
    total_start = time.perf_counter()
    timings: Dict[str, float] = {}

    if request.seed is not None:
        req_payload_str = json.dumps(request.model_dump(mode="json"), sort_keys=True)
        digest = hashlib.sha256(f"{ENGINE_VERSION}:{req_payload_str}".encode("utf-8")).hexdigest()[:12]
        layout_id = f"layout_{digest}"
    else:
        layout_id = f"layout_{uuid.uuid4().hex[:12]}"

    logger.info("Layout request: id=%s", layout_id)

    # ── 1-3. Plot, setback, buildable area ───────────────────────
    plot_polygon, inner_polygon = prepare_site(request.plot, timings)

    # ── 4. Expand room requirements ──────────────────────────────
    room_reqs_expanded = expand_requirements(request.rooms)
    preferences = request.preferences.model_dump() if request.preferences else {"spaciousness": "auto"}
    auto_sizes = preferences.get("spaciousness") == "auto"
    preferences["spaciousness"] = resolve_spaciousness(
        preferences.get("spaciousness"),
        [r["type"] for r in room_reqs_expanded if r["type"].lower() != "parking"],
        inner_polygon.area,
        bool(preferences.get("parking")),
    )
    if preferences.get("living_dining") == "combined":
        room_reqs_expanded = _combine_living_dining(room_reqs_expanded)
    upper = upper_request(expand_requirements(request.upper_rooms)) if request.upper_rooms else None
    if upper is not None:
        _check_upper_request(upper, inner_polygon)
        preferences["staircase"] = True            # the way up
    specs = build_room_specs(room_reqs_expanded, preferences)
    # What was asked for, before anything is given up to make it fit.
    asked_reqs, asked_preferences = list(room_reqs_expanded), dict(preferences)
    asked_parking = bool(preferences.get("parking")) or any(sp.type == "parking" for sp in specs)
    asked_counts: Dict[str, int] = {}
    for sp in specs:
        if sp.type not in ("parking", "staircase"):
            kind = "bedroom" if sp.type == "master_bedroom" else sp.type
            asked_counts[kind] = asked_counts.get(kind, 0) + 1

    # ── 5. Check feasibility (+ Graceful Degradation for small plots) ──
    response_warnings: List[dict] = []
    feasibility = check_feasibility(specs, inner_polygon)
    if not feasibility.feasible and preferences.get("staircase") and upper is None:
        # Not even the area is there: the requested rooms go before the stair to the roof.
        without = {**preferences, "staircase": False}
        plain_specs = build_room_specs(room_reqs_expanded, without)
        if len(plain_specs) < len(specs) and check_feasibility(plain_specs, inner_polygon).feasible:
            preferences, specs = without, plain_specs
            feasibility = check_feasibility(specs, inner_polygon)
            response_warnings.append(_staircase_omitted_warning())
    if not feasibility.feasible:
        # Check if graceful degradation to 1BHK is possible (e.g. 9x12 = 54-70 m2)
        if _can_degrade(inner_polygon, specs):
            # Drop parking first if requested
            if preferences.get("parking"):
                preferences = {**preferences, "parking": False}
                response_warnings.append({
                    "code": "PROGRAM_DEGRADED",
                    "severity": "warning",
                    "message": f"Parking omitted to fit compact buildable area ({inner_polygon.area:.1f} m2).",
                })
            degraded_reqs = _degrade_requirements(room_reqs_expanded, inner_polygon)
            specs = build_room_specs(degraded_reqs, preferences)
            if not any(w.get("code") == "PROGRAM_DEGRADED" for w in response_warnings):
                response_warnings.append({
                    "code": "PROGRAM_DEGRADED",
                    "severity": "warning",
                    "message": f"Program degraded gracefully to 1BHK to fit {inner_polygon.area:.1f} m2 buildable area.",
                })
            feasibility = check_feasibility(specs, inner_polygon)
            if not feasibility.feasible and preferences.get("staircase") and upper is None:
                preferences = {**preferences, "staircase": False}
                specs = build_room_specs(degraded_reqs, preferences)
                feasibility = check_feasibility(specs, inner_polygon)
                response_warnings.append(_staircase_omitted_warning())

        if not feasibility.feasible:
            raise LayoutInfeasibleError(
                "; ".join(feasibility.messages),
                required_area_sqft=round(feasibility.required_area_sqm * SQ_M_TO_SQ_FT, 0),
                available_area_sqft=round(feasibility.available_area_sqm * SQ_M_TO_SQ_FT, 0),
                required_rooms=feasibility.required_rooms,
            )

    entrance_config, entrance_warnings = clamp_entrance(request.entrance)
    response_warnings += entrance_warnings

    # ── 6/7. Generate and process candidates ─────────────────────
    access = access_facing(request.plot.facing, entrance_config.get("side", "front"))
    sources: Dict[str, Tuple[dict, List[RoomSpec], dict]] = {}      # what every candidate was made from

    def _process(raw: dict, candidate_id: str, attempt_specs: List[RoomSpec], attempt_prefs: dict) -> Optional[dict]:
        sources[candidate_id] = (raw, attempt_specs, attempt_prefs)
        try:
            return _process_single_candidate(
                candidate_result=raw,
                specs=attempt_specs,
                plot_polygon=plot_polygon,
                inner_polygon=inner_polygon,
                entrance_config=entrance_config,
                facing=request.plot.facing,
                road_side=request.plot.road_side,
                preferences=attempt_prefs,
                candidate_id=candidate_id,
                extra_warnings=response_warnings,
            )
        except Exception as exc:
            logger.warning("Candidate %s processing failed: %s", candidate_id, exc)
            return None

    def _run_attempt(
        attempt_specs: List[RoomSpec], attempt_prefs: dict, budget_s: float = PLANNING_BUDGET_S, fallback: bool = True,
        planner: str = PRIMARY_STRATEGY, rescue: bool = False,
    ) -> List[dict]:
        t_gen = time.perf_counter()
        raw_candidates = generate_candidates(
            inner_polygon=inner_polygon,
            specs=attempt_specs,
            candidate_count=request.candidate_count,
            seed=request.seed,
            facing=access,
            road_side="front",
            entrance_width=float(entrance_config["width"]),
            planning_budget_s=budget_s,
            allow_fallback=fallback,
            planner=planner,
            # "auto" lets the plot-filling planner grow rooms until the plot is used
            spaciousness="fill" if auto_sizes else attempt_prefs.get("spaciousness", "standard"),
            vastu=bool(attempt_prefs.get("vastu")),
            deadline=total_start + SEARCH_TIME_LIMIT_S,
            rescue=rescue,
            keep=frozenset({"staircase"}) if upper else frozenset(),
            min_footprint_m2=upper.min_ground_area_m2 if upper else 0.0,
        )
        timings["bsp_generation_ms"] = timings.get("bsp_generation_ms", 0.0) + (time.perf_counter() - t_gen) * 1000

        t_proc = time.perf_counter()
        processed: List[dict] = []
        wants_ideas = planner == PLOT_STRATEGY and request.candidate_count > 1 and not upper
        for idx, raw in enumerate(raw_candidates):
            elapsed = time.perf_counter() - total_start
            if elapsed > FINISH_TIME_LIMIT_S and _any_valid(processed):
                break
            # On a slow computer the time is better spent on other ideas than on more plans like these.
            if wants_ideas and elapsed > ALTERNATIVES_TIME_LIMIT_S and any(_can_be_recommended(c) for c in processed):
                break
            candidate_id = f"{layout_id}_{'p' if planner == PLOT_STRATEGY else 'c'}{idx}"
            candidate = _process(raw, candidate_id, attempt_specs, attempt_prefs)
            if candidate is not None:
                processed.append(candidate)
        timings["architectural_elements_ms"] = timings.get("architectural_elements_ms", 0.0) + (time.perf_counter() - t_proc) * 1000
        return processed

    def _any_valid(items: List[dict]) -> bool:
        return any(c.get("validation", {}).get("valid", True) for c in items)

    def _serves_request(items: List[dict]) -> bool:
        """A valid layout exists, with the car bay if one was asked for."""
        valid = [c for c in items if c.get("validation", {}).get("valid", True)]
        return bool(valid) and (not preferences.get("parking") or any(c.get("parking") for c in valid))

    def _can_be_recommended(candidate: dict) -> bool:
        return (
            _serves_request([candidate]) and not _lacks_essentials(candidate)
            and (not preferences.get("parking") or _bay_opens_into_living(candidate))
        )

    # The house should take the shape of the plot.  A rectangular house inside the plot is
    # only planned when no layout does (or none with the car bay); one or two layouts are
    # filled up with other arrangements of the same house further down.
    plot_candidates = _run_attempt(specs, preferences, planner=PLOT_STRATEGY)
    good = [
        c for c in plot_candidates
        if c["validation"]["valid"] and (c.get("parking") or not preferences.get("parking"))
    ]
    processed_candidates = [] if good else _run_attempt(specs, preferences)

    if not good and auto_sizes and preferences["spaciousness"] == "generous" and not _serves_request(processed_candidates):
        # Bigger rooms were our choice, not the user's: they must not cost a plan or the car bay.
        standard_prefs = {**preferences, "spaciousness": "standard"}
        standard_specs = build_room_specs(room_reqs_expanded, standard_prefs)
        standard = _run_attempt(standard_specs, standard_prefs)
        if _serves_request(standard) or not _any_valid(processed_candidates):
            processed_candidates, specs, preferences = standard, standard_specs, standard_prefs

    processed_candidates = plot_candidates + processed_candidates
    if not _any_valid(processed_candidates) and _can_degrade(inner_polygon, specs):
        # The programme does not fit this plot: try progressively smaller ones
        # (no extras, shared toilet, fewer bedrooms, 1BHK, 1BHK without dining).
        # The car bay stays in: the planner leaves it out by itself if it cannot fit.
        tried = {frozenset((sp.id, sp.type) for sp in specs)}
        ladder = [room_reqs_expanded, *_degradation_ladder(room_reqs_expanded, inner_polygon)]
        for degraded_reqs, with_stairs in _ladder_with_stairs(ladder, bool(preferences.get("staircase"))):
            if time.perf_counter() - total_start > RETRY_TIME_LIMIT_S:
                break
            if upper is not None and not with_stairs:
                continue
            degraded_prefs = {**preferences, "staircase": with_stairs}
            degraded_specs = build_room_specs(degraded_reqs, degraded_prefs)
            ids = frozenset((sp.id, sp.type) for sp in degraded_specs)
            if ids in tried or not degraded_specs:
                continue
            tried.add(ids)
            # Small odd plots are where following the plot's outline matters most.
            retry = _run_attempt(degraded_specs, degraded_prefs, RETRY_PLOT_BUDGET_S, planner=PLOT_STRATEGY)
            if not _serves_request(retry):
                retry += _run_attempt(degraded_specs, degraded_prefs, RETRY_PLANNING_BUDGET_S, fallback=False)
            if _any_valid(retry):
                if preferences.get("staircase") and not with_stairs:
                    response_warnings.append(_staircase_omitted_warning())
                processed_candidates, specs, preferences = retry, degraded_specs, degraded_prefs
                if len(degraded_reqs) < len(room_reqs_expanded) and not any(w.get("code") == "PROGRAM_DEGRADED" for w in response_warnings):
                    n_beds = sum(1 for sp in degraded_specs if sp.type in _BEDROOM_TYPES)
                    response_warnings.append({
                        "code": "PROGRAM_DEGRADED",
                        "severity": "warning",
                        "message": (
                            "The requested programme does not fit this plot; planned a smaller one "
                            f"({n_beds} bedroom{'s' if n_beds != 1 else ''}, {len(degraded_specs)} rooms) "
                            f"for {inner_polygon.area:.1f} m2 buildable area."
                        ),
                    })
                break

    # ── Nothing asked for should go missing ──────────────────────
    # Before a plan goes without the car bay or a room: living and dining as one room,
    # then a space for motorcycles where no car fits.
    wants_stairs = bool(asked_preferences.get("staircase"))
    lacking = _shortfall(processed_candidates, asked_counts, asked_parking, wants_stairs)
    if 0.0 < lacking:
        may_combine = preferences.get("living_dining", "auto") == "auto"
        full_specs = build_room_specs(asked_reqs, asked_preferences)
        combined_reqs = _combine_living_dining(asked_reqs) if may_combine else asked_reqs
        combined_specs = build_room_specs(combined_reqs, asked_preferences) if combined_reqs != asked_reqs else []
        attempts = [combined_specs] if combined_specs else []
        if asked_parking:
            attempts += [_with_two_wheeler_space(s) for s in (full_specs, combined_specs) if s]
            # A smaller programme was planned (the full one does not fit): it gets parking too.
            bays = [sp for sp in full_specs if sp.type == "parking"]
            planned = [sp for sp in specs if sp.type != "parking"]
            if {sp.id for sp in planned} != {sp.id for sp in full_specs if sp.type != "parking"}:
                attempts.insert(0, _with_two_wheeler_space(planned + bays))
        attempts = [a for a in attempts if _could_fit(a, inner_polygon.area)]
        # warnings about giving things up are set again only if no attempt does better
        given_up = [w for w in response_warnings if w.get("code") in ("PROGRAM_DEGRADED", "STAIRCASE_OMITTED")]
        response_warnings[:] = [w for w in response_warnings if w not in given_up]
        best: Optional[Tuple[List[dict], List[RoomSpec]]] = None
        for attempt_specs in attempts:
            if time.perf_counter() - total_start > SEARCH_TIME_LIMIT_S:
                break
            two_wheeler = any(sp.variant == TWO_WHEELER for sp in attempt_specs)
            if lacking <= (_SHORTFALL_TWO_WHEELER if two_wheeler else _SHORTFALL_COMBINED):
                continue                        # nothing this attempt could improve
            retry = _run_attempt(attempt_specs, asked_preferences, planner=PLOT_STRATEGY, rescue=True)
            found = _shortfall(retry, asked_counts, asked_parking, wants_stairs)
            if found < lacking - 1e-9:
                lacking, best = found, (retry, attempt_specs)
        if best is None:
            response_warnings += given_up
        else:
            processed_candidates, specs = best
            preferences = asked_preferences
            notes = []
            if asked_counts.get("dining") and any(sp.variant == LIVING_DINING for sp in specs) and combined_specs:
                notes.append({
                    "code": "LIVING_DINING_COMBINED", "severity": "warning",
                    "message": "Living and dining are planned as one room, so that the rest of your request fits.",
                    "details": {"room_type": "living"},
                })
            if any(sp.variant == TWO_WHEELER for sp in specs):
                notes.append({
                    "code": "TWO_WHEELER_PARKING", "severity": "warning",
                    "message": "A car does not fit on this plot together with these rooms; a space for two-wheelers is planned instead.",
                    "details": {"room_type": "parking"},
                })
            # A rescued plan of a smaller programme still does without some rooms: say so.
            planned_ids = {sp.id for sp in specs}
            still_without = {
                sp.type for sp in full_specs
                if sp.id not in planned_ids and sp.type != "parking" and not (sp.type == "dining" and combined_specs)
            }
            notes += [
                w for w in given_up
                if (w["code"] == "STAIRCASE_OMITTED" and "staircase" in still_without)
                or (w["code"] == "PROGRAM_DEGRADED" and still_without - {"staircase"})
            ]
            response_warnings += notes
            for candidate in processed_candidates:
                candidate["validation"]["warnings"] += notes

    if not processed_candidates:
        raise LayoutInfeasibleError(
            "All layout candidates failed processing",
            candidate_count=request.candidate_count,
        )

    # ── 8. Rank candidates ───────────────────────────────────────
    valid_candidates = [c for c in processed_candidates if c.get("validation", {}).get("valid", True)]
    if not valid_candidates and debug != "full":
        # Never hand back an invalid layout as if it were a result.
        failure_counts: Dict[str, int] = {}
        for cand in processed_candidates:
            for code in {e.get("code", "VALIDATION_FAILED") for e in cand.get("validation", {}).get("errors", [])}:
                failure_counts[code] = failure_counts.get(code, 0) + 1
        raise LayoutInfeasibleError(
            "No layout satisfying all architectural checks could be generated for this plot "
            "and room program. Try a smaller program (fewer rooms, no parking), a smaller setback, "
            "or a different road side.",
            candidates_tried=len(processed_candidates),
            failure_codes=dict(sorted(failure_counts.items(), key=lambda kv: -kv[1])[:8]),
        )
    candidates_to_rank = valid_candidates if valid_candidates else processed_candidates
    if preferences.get("parking"):
        # Parking was asked for: an option without a car bay is only worth showing
        # when no option has one.
        with_parking = [c for c in candidates_to_rank if c.get("parking")]
        if with_parking:
            candidates_to_rank = with_parking
            # ...and the car bay should open straight into the living room.
            living_bay = [c for c in with_parking if _bay_opens_into_living(c)]
            if living_bay:
                candidates_to_rank = living_bay
    # A house with a bed, a car and a stair that all fit is better than any without.
    usable = [c for c in candidates_to_rank if not _lacks_essentials(c)]
    if usable:
        candidates_to_rank = usable
    # Layouts that take the plot's shape; rectangular houses only when there are none.
    filling = [c for c in candidates_to_rank if c.get("strategy") == PLOT_STRATEGY]
    if filling:
        ranked = rank_candidates(filling, target_count=request.candidate_count)
        if len(ranked) < request.candidate_count:
            t_more = time.perf_counter()
            # an arrangement of the same house may score above the plan it comes from: then it is the one recommended
            ranked = _with_more_options(
                ranked, filling, request.candidate_count, sources, _process, inner_polygon, access, float(entrance_config["width"]),
                total_start + FINISH_TIME_LIMIT_S,
            )
            timings["rearranging_ms"] = (time.perf_counter() - t_more) * 1000
        if request.candidate_count > 1:
            t_more = time.perf_counter()
            ranked = _design_options(
                ranked, filling, request.candidate_count, sources, _process, inner_polygon, access, float(entrance_config["width"]),
                upper.min_ground_area_m2 if upper else 0.0, layout_id, total_start,
            )
            timings["design_options_ms"] = (time.perf_counter() - t_more) * 1000
    else:
        ranked = rank_candidates(candidates_to_rank, target_count=request.candidate_count)

    if upper is not None:
        def _process_upper(raw: dict, floor_specs: List[RoomSpec], outline: Polygon, candidate_id: str) -> Optional[dict]:
            try:
                floor = _process_single_candidate(
                    candidate_result=raw, specs=floor_specs, plot_polygon=plot_polygon, inner_polygon=outline,
                    entrance_config=entrance_config, facing=request.plot.facing, road_side=request.plot.road_side,
                    preferences={**preferences, "spaciousness": "fill"}, candidate_id=candidate_id,
                )
            except Exception as exc:
                logger.warning("First floor %s processing failed: %s", candidate_id, exc)
                return None
            if not floor["validation"]["valid"] or _lacks_essentials(floor):
                return None
            return floor

        t_upper = time.perf_counter()
        ranked = _with_upper_floors(
            ranked, candidates_to_rank, request.candidate_count, upper, _process_upper, inner_polygon, access,
            float(entrance_config["width"]), bool(preferences.get("vastu")), total_start + FINISH_TIME_LIMIT_S,
        )
        timings["upper_floor_ms"] = (time.perf_counter() - t_upper) * 1000
        if not ranked:
            raise LayoutInfeasibleError(
                "No first floor could be planned over the ground floor layouts for this plot. Try fewer or "
                "smaller rooms upstairs, or give the ground floor more room.",
                candidates_tried=len(candidates_to_rank),
            )

    for position, cand in enumerate(ranked, start=1):
        cand["rank"] = position
    if len(ranked) < min(3, request.candidate_count):
        response_warnings.append({
            "code": "FEWER_THAN_3_DISTINCT_VALID",
            "severity": "warning",
            "message": (
                f"Only {len(ranked)} clearly different layout(s) were found for this plot and these rooms "
                f"({len(valid_candidates)} valid plan(s) looked at)."
            ),
        })
    for cand in ranked:
        attach_movable_walls(cand, inner_polygon, access)
        if upper is not None:
            lock_stair(cand)
    best_id = ranked[0]["id"]
    ranked_ids = {c["id"] for c in ranked}

    # Build rejected_candidates (STEP 4: slim unless ?debug=full)
    rejected_candidates = []
    for c in processed_candidates:
        if c["id"] in ranked_ids:
            continue
        is_valid = c.get("validation", {}).get("valid", True)
        errors = c.get("validation", {}).get("errors", [])
        error_codes = sorted({e.get("code", "VALIDATION_FAILED") for e in errors})
        if not is_valid and error_codes:
            reason = errors[0].get("code", "VALIDATION_FAILED")
        elif not is_valid:
            reason = "VALIDATION_FAILED"
        else:
            reason = "BELOW_DIVERSITY_THRESHOLD"

        if debug == "full":
            rej_item = dict(c)
            rej_item["rejection_reason"] = reason
            rej_item["error_codes"] = error_codes
        else:
            rej_item = {
                "id": c["id"],
                "strategy": c.get("strategy", ""),
                "variation": c.get("variation"),
                "rejection_reason": reason,
                "error_codes": error_codes,
                "score": c.get("score", {}),
            }
        rejected_candidates.append(rej_item)

    # ── 9. Assemble response ─────────────────────────────────────
    total_ms = (time.perf_counter() - total_start) * 1000
    timings["total_ms"] = total_ms

    response = {
        "layout": {
            "id": layout_id,
            "version": "1.0",
            "engine_version": ENGINE_VERSION,
            "engine_build": ENGINE_BUILD,
            "rules_version": RULES_VERSION,
            "units": "metric",
            "spaciousness": preferences.get("spaciousness", "standard"),
            "generation_time_ms": round(total_ms, 2),
        },
        **site_output(request.plot, plot_polygon, inner_polygon),
        "candidates": ranked,
        "best_candidate_id": best_id,
        "timing": timings,
        "rejected_candidates": rejected_candidates,
        "warnings": response_warnings,
    }

    logger.info(
        "Layout generated: id=%s, candidates=%d, best_score=%.4f, time=%.0fms",
        layout_id, len(ranked),
        ranked[0].get("score", {}).get("overall", 0),
        total_ms,
    )

    return response

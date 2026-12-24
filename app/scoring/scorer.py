"""
Redesigned Layout Scoring Engine.

Produces a normalized 0–1 quality score based on multiple
architectural metrics:

1.  Buildable Utilization   — room area / buildable area
2.  Building Coverage       — built-up area / plot area
3.  Aspect Quality          — room-type-aware shape quality
4.  Adjacency               — room-level adjacency correctness
5.  Circulation             — graph-based reachability
6.  Natural Light           — exterior wall + window for light-needing rooms
7.  Ventilation             — airflow accessibility
8.  Parking Accessibility   — dimensional + road access
9.  Dead Space Efficiency   — weighted dead space penalty
10. Constraint Compliance   — hard/soft constraint adherence

Score = weighted average of all metrics.
"""
from __future__ import annotations

import logging
from typing import List, Dict, Optional

from shapely.geometry import Polygon

from ..config import SCORE_WEIGHTS, SQ_M_TO_SQ_FT, get_room_defaults, ROOM_AREA_CAPS_SQM, ROOM_PROGRAM_SPECS, VARIANT_PROGRAM_SPECS
from ..geometry.polygon_utils import aspect_ratio, is_polygon_orthogonal
from .adjacency import score_adjacency
from .metrics import (
    score_natural_light,
    score_ventilation,
    score_dead_space,
    score_parking_accessibility,
    score_constraint_compliance,
)

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# INDIVIDUAL METRICS
# ─────────────────────────────────────────────

def _score_buildable_utilization(
    room_polygons: List[Polygon],
    inner_polygon: Polygon,
    corridor_area: float = 0.0,
) -> float:
    """
    Score buildable utilization.
    Architecturally healthy utilization is 75% to 92%.
    Stop rewarding 100% fill (which inflates rooms artificially).
    Counts corridor area as used area.
    """
    if inner_polygon.area <= 0:
        return 0.0
    total = sum(p.area for p in room_polygons) + corridor_area
    ratio = total / inner_polygon.area

    if 0.75 <= ratio <= 0.95:
        return 1.0
    elif ratio > 0.95:
        # Slight discount for cramming/inflating 100% of the buildable envelope
        return max(0.85, 1.0 - (ratio - 0.95) * 1.5)
    else:
        return max(0.0, ratio / 0.75)


def _score_program_fit(
    room_polygons_dict: Dict[str, Polygon],
    room_types: Dict[str, str],
    program_specs: Optional[Dict[str, Dict[str, float]]] = None,
    variants: Optional[Dict[str, str]] = None,
) -> float:
    """
    Score program fit against ROOM_PROGRAM_SPECS [min, preferred, max].
    Returns 1.0 if rooms fall within [min, max] (highest near preferred band),
    decaying sharply outside [min, max].
    """
    if not room_polygons_dict:
        return 1.0

    fits = []
    for rid, poly in room_polygons_dict.items():
        rtype = room_types.get(rid, "").lower()
        spec = VARIANT_PROGRAM_SPECS.get((variants or {}).get(rid, "")) or (program_specs or ROOM_PROGRAM_SPECS).get(rtype)
        if spec:
            cap_min = spec["min"]
            pref_min = spec.get("preferred_min", cap_min)
            pref_max = spec.get("preferred_max", spec["max"])
            cap_max = spec["max"]
        else:
            cap_min, cap_max = ROOM_AREA_CAPS_SQM.get(rtype, (poly.area * 0.8, poly.area * 1.5))
            pref_min, pref_max = cap_min, cap_max

        area = poly.area
        if pref_min <= area <= pref_max:
            fits.append(1.0)
        elif cap_min <= area <= cap_max:
            fits.append(0.92)
        elif area < cap_min:
            fits.append(max(0.0, 0.5 * (area / max(cap_min, 1e-6))))
        else:
            excess = (area - cap_max) / max(cap_max, 1e-6)
            fits.append(max(0.0, 0.6 - excess))

    return round(sum(fits) / len(fits), 4)


def _score_building_coverage(
    room_polygons: List[Polygon],
    plot_polygon: Polygon,
    corridor_area: float = 0.0,
) -> float:
    """built-up area (rooms + corridors) / original plot area."""
    if plot_polygon.area <= 0:
        return 0.0
    total = sum(p.area for p in room_polygons) + corridor_area
    coverage = total / plot_polygon.area
    # Ideal coverage is 40-70%; penalise extremes
    if 0.35 <= coverage <= 0.75:
        return 1.0
    elif coverage < 0.35:
        return max(0.3, coverage / 0.35)
    else:
        return max(0.5, 1.0 - (coverage - 0.75) / 0.25)


def _aspect_ratio_score_for_type(poly: Polygon, room_type: str) -> float:
    """
    Room-type-aware aspect ratio scoring.

    Uses the preferred ratio from config rather than assuming
    square = best for all rooms.
    """
    ar = aspect_ratio(poly)
    defaults = get_room_defaults(room_type)
    preferred = defaults.preferred_aspect_ratio
    max_ar = defaults.max_aspect_ratio

    if ar <= preferred:
        return 1.0
    elif ar <= max_ar:
        # Linear decay from 1.0 to 0.3 between preferred and max
        return max(0.3, 1.0 - 0.7 * (ar - preferred) / (max_ar - preferred))
    else:
        # Below 0.3 for exceeding max
        return max(0.0, 0.3 - 0.1 * (ar - max_ar))


def _score_aspect_quality(
    room_polygons: Dict[str, Polygon],
    room_types: Dict[str, str],
) -> float:
    """Average room-type-aware aspect ratio quality."""
    if not room_polygons:
        return 0.0

    scores = []
    for room_id, poly in room_polygons.items():
        rtype = room_types.get(room_id, "")
        scores.append(_aspect_ratio_score_for_type(poly, rtype))

    return sum(scores) / len(scores)


# ─────────────────────────────────────────────
# PUBLIC API
# ─────────────────────────────────────────────

def score_layout(
    room_polygons_dict: Dict[str, Polygon],
    room_types: Dict[str, str],
    room_polygons_list: List[Polygon],
    plot_polygon: Polygon,
    inner_polygon: Polygon,
    zone_polygons: Dict[str, Polygon],
    windows: List[dict],
    dead_spaces: List[dict],
    parking_entities: List[dict],
    circulation_data: dict,
    validation_warnings: List[dict],
    validation_errors: List[dict],
    doors: Optional[List[dict]] = None,
    corridors: Optional[List[dict]] = None,
    corridor_polygons: Optional[List[Polygon]] = None,
    audit_compliance: Optional[float] = None,
    orthogonality_ratio: Optional[float] = None,
    carpet_area_sqm: Optional[float] = None,
    program_specs: Optional[Dict[str, Dict[str, float]]] = None,
    variants: Optional[Dict[str, str]] = None,
) -> dict:
    """
    Compute comprehensive quality scores for a generated layout.

    Returns:
        dict with individual metric scores and weighted overall score.
    """
    corridor_area = 0.0
    if corridor_polygons:
        corridor_area = sum(p.area for p in corridor_polygons)
    elif corridors:
        corridor_area = sum(c.get("area_sqm", 0.0) for c in corridors)

    # Individual metrics
    # STEP 2E: Replace the reward in "buildable_utilization" with "program_fit"
    program_fit = _score_program_fit(room_polygons_dict, room_types, program_specs, variants)
    util = program_fit
    coverage = _score_building_coverage(room_polygons_list, plot_polygon, corridor_area=corridor_area)
    aspect = _score_aspect_quality(room_polygons_dict, room_types)
    adj, adjacency_breakdown = score_adjacency(
        room_polygons_dict, room_types,
        zone_polygons=zone_polygons,
        doors=doors,
        corridors=corridors,
        corridor_polygons=corridor_polygons,
        return_breakdown=True,
    )
    circ = circulation_data.get("score", 0.5)
    light = score_natural_light(room_polygons_dict, room_types, inner_polygon, windows)
    vent = score_ventilation(room_polygons_dict, room_types, inner_polygon, windows)
    park = score_parking_accessibility(parking_entities)
    dead = score_dead_space(dead_spaces, inner_polygon)

    if audit_compliance is not None:
        compliance = float(audit_compliance)
    else:
        compliance = score_constraint_compliance(
            validation_warnings, validation_errors, len(room_polygons_dict)
        )

    if orthogonality_ratio is None:
        if room_polygons_dict:
            ortho_flags = [1.0 if is_polygon_orthogonal(p) else 0.0 for p in room_polygons_dict.values()]
            orthogonality_ratio = sum(ortho_flags) / len(ortho_flags)
        else:
            orthogonality_ratio = 1.0

    built_up_total = sum(p.area for p in room_polygons_list) + corridor_area
    if carpet_area_sqm is not None and built_up_total > 0:
        eff_ratio = carpet_area_sqm / built_up_total
        area_efficiency = round(min(1.0, eff_ratio / 0.80), 4)
    else:
        area_efficiency = 1.0

    circ_bd = circulation_data.get("circulation_breakdown") or {}
    privacy_depth = float(circ_bd.get("privacy_depth", 1.0))
    toilet_access = float(circ_bd.get("toilet_access", 1.0))

    # Weighted overall score (augment with program_fit, orthogonality, area_efficiency)
    weights = SCORE_WEIGHTS
    overall = (
        weights["buildable_utilization"] * program_fit +
        weights["building_coverage"] * coverage +
        weights["aspect_quality"] * (0.5 * aspect + 0.5 * orthogonality_ratio) +
        weights["adjacency"] * adj +
        weights["circulation"] * circ +
        weights["natural_light"] * light +
        weights["ventilation"] * vent +
        weights["parking_accessibility"] * park +
        weights["dead_space_efficiency"] * (0.5 * dead + 0.5 * area_efficiency) +
        weights["constraint_compliance"] * compliance
    )
    overall = round(min(1.0, max(0.0, overall)), 4)

    breakdown = {
        "buildable_utilization": round(util, 4),
        "program_fit": round(program_fit, 4),
        "building_coverage": round(coverage, 4),
        "aspect_quality": round(aspect, 4),
        "orthogonality": round(orthogonality_ratio, 4),
        "area_efficiency": round(area_efficiency, 4),
        "privacy_depth": round(privacy_depth, 4),
        "toilet_access": round(toilet_access, 4),
        "adjacency": round(adj, 4),
        "adjacency_breakdown": adjacency_breakdown,
        "circulation": round(circ, 4),
        "natural_light": round(light, 4),
        "window_quality": round(light, 4),
        "ventilation": round(vent, 4),
        "parking_accessibility": round(park, 4),
        "dead_space_efficiency": round(dead, 4),
        "constraint_compliance": round(compliance, 4),
        "overall": overall,
        "weights": weights,
        "score_weights_used": weights,
    }
    # Weighted components in one place, keyed exactly like ``weights``.
    breakdown["components"] = {
        name: breakdown[name] for name in weights if isinstance(breakdown.get(name), (int, float))
    }

    logger.info(
        "Layout score: util=%.3f cov=%.3f asp=%.3f adj=%.3f circ=%.3f "
        "light=%.3f vent=%.3f park=%.3f dead=%.3f comp=%.3f → overall=%.3f",
        util, coverage, aspect, adj, circ, light, vent, park, dead,
        compliance, overall,
    )
    return breakdown


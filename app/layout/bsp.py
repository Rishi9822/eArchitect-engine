"""
Constraint-aware Binary Space Partitioning (BSP) layout generator.

Preserves the working BSP logic from the original layout_generator.py
and enhances it with:
- Minimum room width/length awareness during splits
- Backtracking when a split cannot satisfy requirements
- Deterministic seed support
- Room completeness guarantees

Algorithm:
  1. Partition buildable area into macro zones (public/private/service/parking)
  2. Recursively split each zone to host its assigned rooms
  3. Validate every leaf against room constraints
  4. Collect room-to-leaf assignments and dead spaces
"""
from __future__ import annotations

import math
import logging
import random
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Dict

from shapely.geometry import Polygon
from shapely.ops import unary_union

from ..config import (
    ZONE_MAP,
    ZONE_ORDER,
    ZONE_RATIOS,
    ROOM_AREA_CAPS_SQM,
    VARIANT_PROGRAM_SPECS,
    MAX_BSP_DEPTH,
    MIN_POLYGON_AREA_SQM,
    MAX_ASPECT_RATIO,
    MIN_SPLIT_RATIO,
    MAX_SPLIT_RATIO,
    BSP_AREA_TOLERANCE,
    SQ_FT_TO_SQ_M,
    FT_TO_M,
    PARKING_DEFAULT_AREA_SQM,
    get_room_defaults,
    size_factor,
)
from ..geometry.polygon_utils import (
    aspect_ratio,
    min_dimension,
    compute_longest_axis,
    split_polygon,
    find_best_ratio,
    get_polygon_edge_bearings,
    clip_acute_corners,
    min_polygon_internal_angle,
    get_polygon_internal_angles,
    repair_polygon,
    compute_inscribed_circle_diameter,
)

from ..geometry.normalization import ensure_valid

HABITABLE_ROOM_TYPES = {"living", "dining", "bedroom", "master_bedroom", "study", "foyer", "lobby"}

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# DATA CLASSES
# ─────────────────────────────────────────────

@dataclass
class RoomSpec:
    """Normalised per-room specification (all metric)."""
    id: str
    type: str
    zone: str
    min_area_sqm: float
    max_area_sqm: float = float("inf")
    min_width_m: float = 0.0
    min_length_m: float = 0.0
    preferred_aspect_ratio: float = 2.0
    max_aspect_ratio: float = 3.5
    priority: int = 50
    requires_exterior_wall: bool = False
    size_factor: float = 1.0          # >1 under the "generous" room-size preference
    variant: str = ""                 # see config.VARIANT_PROGRAM_SPECS


@dataclass
class BSPNode:
    """Node in the BSP tree.  Leaf nodes carry a room assignment."""
    polygon: Polygon
    room: Optional[RoomSpec] = None
    left: Optional["BSPNode"] = None
    right: Optional["BSPNode"] = None
    depth: int = 0

    @property
    def is_leaf(self) -> bool:
        return self.left is None and self.right is None


# ─────────────────────────────────────────────
# ROOM SPEC BUILDER
# ─────────────────────────────────────────────

def build_room_specs(
    room_requirements: List[dict],
    preferences: dict,
) -> List[RoomSpec]:
    """
    Expand room requirements into individual RoomSpec objects.

    Handles:
    - count expansion (count=2 → two separate specs)
    - zone assignment from ZONE_MAP
    - default min width/length from config
    - parking injection if preference is set
    """
    specs: List[RoomSpec] = []
    seen_type_counts: Dict[str, int] = {}

    for req in room_requirements:
        room_type = req["type"].lower()
        zone = req.get("zone") or ZONE_MAP.get(room_type, "service")
        defaults = get_room_defaults(room_type)

        count = req.get("count", 1)
        for i in range(count):
            cur_idx = seen_type_counts.get(room_type, 0)
            seen_type_counts[room_type] = cur_idx + 1

            min_area_sqm = req["min_area_sqm"]
            variant = req.get("variant", "")
            if variant:
                cap_min, cap_max = VARIANT_PROGRAM_SPECS[variant]["min"], VARIANT_PROGRAM_SPECS[variant]["max"]
                factor = 1.0
            else:
                cap_min, cap_max = ROOM_AREA_CAPS_SQM.get(room_type, (min_area_sqm, min_area_sqm * 2.0))
                factor = size_factor(room_type, preferences.get("spaciousness"))
            min_area_sqm = max(min_area_sqm, cap_min)
            max_area_sqm = req.get("max_area_sqm", cap_max * factor)
            if max_area_sqm < min_area_sqm:
                max_area_sqm = min_area_sqm * 1.5

            room_zone = req.get("zone")
            if room_zone is None:
                room_zone = zone

            # Use provided min_width/length or fall back to defaults
            min_width_m = req.get("min_width_m", defaults.min_width_ft * FT_TO_M)
            min_length_m = req.get("min_length_m", defaults.min_length_ft * FT_TO_M)

            preferred_ar = req.get(
                "preferred_aspect_ratio", defaults.preferred_aspect_ratio
            )
            max_ar = req.get("max_aspect_ratio", defaults.max_aspect_ratio)

            specs.append(
                RoomSpec(
                    id=req.get("id", f"{room_type}_{i}") if count == 1
                       else f"{room_type}_{i}",
                    type=room_type,
                    zone=room_zone,
                    min_area_sqm=min_area_sqm,
                    max_area_sqm=max_area_sqm,
                    min_width_m=min_width_m,
                    min_length_m=min_length_m,
                    preferred_aspect_ratio=preferred_ar,
                    max_aspect_ratio=max_ar,
                    priority=req.get("priority", 50),
                    variant=variant,
                    requires_exterior_wall=req.get(
                        "requires_exterior_wall",
                        defaults.requires_exterior_wall,
                    ),
                    size_factor=factor,
                )
            )

    # Add parking if requested and not already present
    if preferences.get("parking"):
        has_parking = any(s.type == "parking" for s in specs)
        if not has_parking:
            specs.append(
                RoomSpec(
                    id="parking_0",
                    type="parking",
                    zone="parking",
                    min_area_sqm=PARKING_DEFAULT_AREA_SQM,
                    max_area_sqm=25.0,
                    min_width_m=2.5,
                    min_length_m=5.0,
                    preferred_aspect_ratio=2.5,
                    max_aspect_ratio=4.0,
                    priority=10,
                )
            )

    # The roof has to be reachable, so every house gets a staircase unless told otherwise
    if preferences.get("staircase") and not any(s.type == "staircase" for s in specs):
        cap_min, cap_max = ROOM_AREA_CAPS_SQM["staircase"]
        defaults = get_room_defaults("staircase")
        specs.append(
            RoomSpec(
                id="staircase_0",
                type="staircase",
                zone=ZONE_MAP["staircase"],
                min_area_sqm=cap_min,
                max_area_sqm=cap_max,
                min_width_m=defaults.min_width_ft * FT_TO_M,
                min_length_m=defaults.min_length_ft * FT_TO_M,
                preferred_aspect_ratio=defaults.preferred_aspect_ratio,
                max_aspect_ratio=defaults.max_aspect_ratio,
                priority=60,
            )
        )

    return specs


# ─────────────────────────────────────────────
# ZONE PARTITIONING
# ─────────────────────────────────────────────

def _compute_zone_target_areas(
    plot_area: float, rooms_by_zone: Dict[str, List[RoomSpec]]
) -> Dict[str, float]:
    """
    Compute target area for each zone proportional to the total
    room area requirement for that zone, capped by maximum allowable room sizes.
    """
    zone_required: Dict[str, float] = {}
    zone_max: Dict[str, float] = {}
    total_required = 0.0

    for zone, specs in rooms_by_zone.items():
        zone_required[zone] = sum(s.min_area_sqm for s in specs)
        zone_max[zone] = sum(getattr(s, "max_area_sqm", s.min_area_sqm * 2.0) for s in specs)
        total_required += zone_required[zone]

    if total_required <= 0:
        return {z: plot_area * ZONE_RATIOS.get(z, 0.1) for z in rooms_by_zone}

    scale = min(1.0, (plot_area * 0.95) / total_required)
    targets = {}
    for zone, req in zone_required.items():
        targets[zone] = min(req * scale, zone_max.get(zone, req * scale))
    return targets


def zone_partition(
    polygon: Polygon,
    rooms_by_zone: Dict[str, List[RoomSpec]],
    zone_order_override: Optional[List[str]] = None,
    split_jitter: float = 0.0,
    rng: Optional[random.Random] = None,
    prefer_alternate_axis: bool = False,
    forced_axis: Optional[str] = None,
    flip_sides: bool = False,
) -> Dict[str, Polygon]:
    """
    Slice the buildable polygon into macro zones using BSP.

    Strategy:
    - Sort zones by zone_order_override or default ZONE_ORDER
    - For each zone (except last), split off its proportional area
    - Last zone gets the remainder
    - split_jitter adds deterministic perturbation to split ratios
    - prefer_alternate_axis flips the primary split axis
    - forced_axis forces "x" or "y" split
    - flip_sides inverts which part gets assigned to the active zone
    """
    order = zone_order_override if zone_order_override else ZONE_ORDER
    active_zones = [z for z in order if z in rooms_by_zone]
    if not active_zones:
        return {}

    target_areas = _compute_zone_target_areas(polygon.area, rooms_by_zone)
    zone_polygons: Dict[str, Polygon] = {}
    remainder = polygon

    for i, zone in enumerate(active_zones[:-1]):
        if remainder.area < MIN_POLYGON_AREA_SQM:
            break

        remaining_zones = active_zones[i:]
        remaining_target = sum(target_areas.get(z, 0) for z in remaining_zones)
        if remaining_target <= 0:
            fraction = 1.0 / len(remaining_zones)
        else:
            fraction = target_areas.get(zone, 0) / remaining_target
        fraction = max(MIN_SPLIT_RATIO, min(MAX_SPLIT_RATIO, fraction))

        # Apply jitter for strategy variation
        if split_jitter > 0 and rng is not None:
            jitter = rng.uniform(-split_jitter, split_jitter)
            fraction = max(MIN_SPLIT_RATIO, min(MAX_SPLIT_RATIO, fraction + jitter))

        if forced_axis in ("x", "y"):
            axis = forced_axis
            candidate_axes = [axis]
        else:
            axis = compute_longest_axis(remainder)
            if prefer_alternate_axis:
                axis = "x" if axis == "y" else "y"
            candidate_axes = [axis, "x" if axis == "y" else "y"]
            edge_bearings = get_polygon_edge_bearings(remainder)
            if edge_bearings:
                candidate_axes.extend(edge_bearings)

        part_a, part_b = None, None
        for ax in candidate_axes:
            best_ratio = find_best_ratio(remainder, ax, fraction)
            part_a, part_b = split_polygon(remainder, ax, best_ratio)
            if part_a is not None and part_b is not None:
                break

        if part_a is None or part_b is None:
            logger.warning("Zone split failed for '%s'; assigning remainder.", zone)
            zone_polygons[zone] = remainder
            break


        if flip_sides:
            zone_polygons[zone] = part_b
            remainder = part_a
        else:
            zone_polygons[zone] = part_a
            remainder = part_b

    # Last zone gets remainder
    if active_zones and remainder is not None and not remainder.is_empty:
        last_zone = active_zones[-1]
        if last_zone not in zone_polygons:
            zone_polygons[last_zone] = remainder

    return zone_polygons


# ─────────────────────────────────────────────
# RECURSIVE BSP (WITHIN EACH ZONE)
# ─────────────────────────────────────────────

def recursive_bsp(
    polygon: Polygon,
    rooms: List[RoomSpec],
    depth: int = 0,
    rng: Optional[random.Random] = None,
    inner_polygon: Optional[Polygon] = None,
) -> BSPNode:
    """
    Recursively partition polygon to host the given rooms.

    Enhanced from original with:
    - Constraint-aware: checks min_width after split
    - Backtracking: tries alternate ratios/axes if first fails
    - Deterministic: uses rng for any randomised decisions

    Base cases:
    - depth >= MAX_BSP_DEPTH → assign highest-priority room
    - len(rooms) == 1 → leaf node
    - len(rooms) == 0 → dead leaf
    - polygon too small → dead leaf
    """
    node = BSPNode(polygon=polygon, depth=depth)

    if not rooms:
        return node

    if len(rooms) == 1 or depth >= MAX_BSP_DEPTH:
        rooms_sorted = sorted(rooms, key=lambda r: (-r.priority, -r.min_area_sqm))
        target_room = rooms_sorted[0]
        max_cap = getattr(target_room, "max_area_sqm", float("inf"))
        # If room area exceeds its max cap by at least 3.0 m2, carve off excess into utility, store, or verandah
        if polygon.area > max_cap + 3.0 and depth < MAX_BSP_DEPTH + 2:
            ratio = min(0.85, max(0.15, max_cap / polygon.area))
            axis = compute_longest_axis(polygon)
            part_a, part_b = split_polygon(polygon, axis, ratio)

            # Smart boundary check: if target room requires exterior wall, make sure it gets the exterior-facing piece
            if inner_polygon is not None and part_a is not None and part_b is not None:
                contact_a = part_a.intersection(inner_polygon.boundary).length
                contact_b = part_b.intersection(inner_polygon.boundary).length
                if getattr(target_room, "requires_exterior_wall", False):
                    if contact_a < 0.3 and contact_b >= 0.3:
                        ratio_alt = min(0.85, max(0.15, (polygon.area - max_cap) / polygon.area))
                        pa2, pb2 = split_polygon(polygon, axis, ratio_alt)
                        if pa2 is not None and pb2 is not None:
                            aux_type = "utility" if target_room.type in ("kitchen", "dining") else (
                                "store" if target_room.type in ("bedroom", "master_bedroom") else "verandah"
                            )
                            aux_spec = RoomSpec(
                                id=f"{aux_type}_{depth}",
                                type=aux_type,
                                zone="service" if aux_type in ("utility", "store") else "public",
                                min_area_sqm=3.0,
                                max_area_sqm=pa2.area,
                                min_width_m=1.5,
                                min_length_m=1.5,
                                priority=5,
                            )
                            node.left = BSPNode(polygon=pa2, depth=depth + 1, room=aux_spec)
                            node.right = BSPNode(polygon=pb2, depth=depth + 1, room=target_room)
                            return node

            if part_a is not None and part_b is not None:
                node.left = BSPNode(polygon=part_a, depth=depth + 1, room=target_room)
                aux_type = "utility" if target_room.type in ("kitchen", "dining") else (
                    "store" if target_room.type in ("bedroom", "master_bedroom") else "verandah"
                )
                aux_spec = RoomSpec(
                    id=f"{aux_type}_{depth}",
                    type=aux_type,
                    zone="service" if aux_type in ("utility", "store") else "public",
                    min_area_sqm=3.0,
                    max_area_sqm=part_b.area,
                    min_width_m=1.5,
                    min_length_m=1.5,
                    priority=5,
                )
                node.right = BSPNode(polygon=part_b, depth=depth + 1, room=aux_spec)
                return node

        node.room = target_room
        return node

    # Check if polygon can host at least one room
    if polygon.area < rooms[0].min_area_sqm * BSP_AREA_TOLERANCE:
        logger.debug(
            "Polygon too small (%.2f sqm) for rooms; marking dead.", polygon.area
        )
        return node

    # Sort rooms: high-priority / large rooms first
    sorted_rooms = sorted(rooms, key=lambda r: (-r.priority, -r.min_area_sqm))

    # Split rooms into two groups
    split_idx = max(1, len(sorted_rooms) // 2)
    left_rooms = sorted_rooms[:split_idx]
    right_rooms = sorted_rooms[split_idx:]

    # Determine split ratio from area requirements
    left_area_needed = sum(r.min_area_sqm for r in left_rooms)
    right_area_needed = sum(r.min_area_sqm for r in right_rooms)
    total_needed = left_area_needed + right_area_needed

    if total_needed > 0:
        target_ratio = left_area_needed / total_needed
    else:
        target_ratio = 0.5

    target_ratio = max(MIN_SPLIT_RATIO, min(MAX_SPLIT_RATIO, target_ratio))

    # Apply rng-based split perturbation for strategy variation
    if rng is not None and depth <= 2:
        jitter = rng.uniform(-0.05, 0.05)
        target_ratio = max(MIN_SPLIT_RATIO, min(MAX_SPLIT_RATIO, target_ratio + jitter))

    # Try primary axis first, then alternate, then edge bearings for irregular polygons
    primary_axis = compute_longest_axis(polygon)
    alt_axis = "x" if primary_axis == "y" else "y"

    candidate_axes = [primary_axis, alt_axis]
    edge_bearings = get_polygon_edge_bearings(polygon)
    if edge_bearings:
        candidate_axes.extend(edge_bearings)

    best_split = None
    best_split_inscribed_ok = False

    for axis in candidate_axes:
        best_ratio = find_best_ratio(polygon, axis, target_ratio)
        left_poly, right_poly = split_polygon(polygon, axis, best_ratio)


        if left_poly is None or right_poly is None:
            continue

        # Check both halves can fit their rooms
        left_min_dim = min_dimension(left_poly)
        right_min_dim = min_dimension(right_poly)

        left_min_width_needed = max(
            (r.min_width_m for r in left_rooms), default=0
        )
        right_min_width_needed = max(
            (r.min_width_m for r in right_rooms), default=0
        )

        # Relax width check: allow if at least 60% of needed width
        left_width_ok = left_min_dim >= left_min_width_needed * 0.6
        right_width_ok = right_min_dim >= right_min_width_needed * 0.6

        left_area_ok = left_poly.area >= sum(
            r.min_area_sqm for r in left_rooms
        ) * BSP_AREA_TOLERANCE
        right_area_ok = right_poly.area >= sum(
            r.min_area_sqm for r in right_rooms
        ) * BSP_AREA_TOLERANCE

        left_has_hab = any(getattr(r, "type", "") in HABITABLE_ROOM_TYPES for r in left_rooms)
        right_has_hab = any(getattr(r, "type", "") in HABITABLE_ROOM_TYPES for r in right_rooms)

        left_inscribed_ok = not left_has_hab or (compute_inscribed_circle_diameter(left_poly) >= 2.35)
        right_inscribed_ok = not right_has_hab or (compute_inscribed_circle_diameter(right_poly) >= 2.35)

        if left_area_ok and right_area_ok and left_width_ok and right_width_ok and left_inscribed_ok and right_inscribed_ok:
            best_split = (left_poly, right_poly, axis)
            best_split_inscribed_ok = True
            break
        elif left_area_ok and right_area_ok and left_width_ok and right_width_ok:
            if best_split is None or not best_split_inscribed_ok:
                best_split = (left_poly, right_poly, axis)
                best_split_inscribed_ok = False
        elif left_area_ok and right_area_ok:
            # Area OK but width marginal — keep as fallback
            if best_split is None:
                best_split = (left_poly, right_poly, axis)
                best_split_inscribed_ok = False

    if best_split is None:
        # Split failed entirely — assign highest-priority room to leaf
        node.room = sorted_rooms[0]
        return node

    left_poly, right_poly, _ = best_split
    node.left = recursive_bsp(left_poly, left_rooms, depth + 1, rng, inner_polygon=inner_polygon)
    node.right = recursive_bsp(right_poly, right_rooms, depth + 1, rng, inner_polygon=inner_polygon)
    return node


# ─────────────────────────────────────────────
# LEAF COLLECTION
# ─────────────────────────────────────────────

def collect_leaves(node: BSPNode) -> List[BSPNode]:
    """Depth-first traversal to collect all leaf nodes."""
    if node.is_leaf:
        return [node]
    leaves = []
    if node.left:
        leaves.extend(collect_leaves(node.left))
    if node.right:
        leaves.extend(collect_leaves(node.right))
    return leaves


# ─────────────────────────────────────────────
# DEAD SPACE CLASSIFICATION
# ─────────────────────────────────────────────

def classify_dead_space(poly: Polygon) -> str:
    """
    Heuristic classification of leftover polygons.

    Rules (STEP 2A):
      - Any piece < 1.5 m2 or < 0.9 m wide is never 'storage' -> 'unusable'
      - Area >= 6 sqm AND aspect <= 3:1  -> 'utility'
      - Narrow strip (aspect > 5:1, width >= 0.9m) -> 'passage'
      - Area >= 1.5 sqm & width >= 0.9m  -> 'storage'
      - Else                             -> 'unusable'
    """
    area = poly.area
    mw = min_dimension(poly)
    ar = aspect_ratio(poly)

    if area < 1.5 or mw < 0.9:
        return "unusable"

    if area >= 6.0 and ar <= 3.0:
        return "utility"

    if ar > 5.0 and mw >= 0.9:
        return "passage"

    return "storage"


def merge_slivers_into_neighbors(
    room_leaves: Dict[str, BSPNode],
    leftover_polys: List[Polygon],
    min_area: float = 1.5,
    min_width: float = 0.9,
) -> List[Polygon]:
    """
    Merge any leftover polygon with area < min_area or min_width < min_width
    into the neighbouring room leaf with the longest shared boundary.

    Returns remaining valid non-sliver leftover polygons (>= min_area and >= min_width).
    """
    remaining: List[Polygon] = []
    for raw_g in leftover_polys:
        if raw_g is None or raw_g.is_empty or not isinstance(raw_g, Polygon):
            continue
        g = repair_polygon(raw_g)
        if g.is_empty or g.area < 1e-4:
            continue

        mw = min_dimension(g)
        is_sliver = g.area < min_area or mw < min_width
        if not is_sliver:
            remaining.append(g)
            continue

        # Find neighbour room leaves ranked by shared boundary length descending
        candidates = []
        for rid, leaf in room_leaves.items():
            if leaf.polygon is None or leaf.polygon.is_empty:
                continue
            try:
                shared = leaf.polygon.boundary.intersection(g.boundary.buffer(0.02))
                slen = shared.length if not shared.is_empty else 0.0
            except Exception:
                slen = 0.0
            if slen > 0.05:
                rtype = leaf.room.type.lower() if leaf.room else ""
                if rtype == "parking":
                    continue
                max_cap = getattr(leaf.room, "max_area_sqm", 999.0) if leaf.room else 999.0
                exceeds = 1 if (leaf.polygon.area + g.area > max_cap - 0.05) else 0
                pref_bonus = 1 if rtype in ("verandah", "utility", "store") else 0
                candidates.append((exceeds, -pref_bonus, -slen, rid, leaf))

        candidates.sort(key=lambda item: (item[0], item[1], item[2]))
        merged = False
        for _, _, _, rid, leaf in candidates:
            try:
                u = repair_polygon(unary_union([leaf.polygon, g]))
                if isinstance(u, Polygon) and u.is_valid and u.is_simple:
                    leaf.polygon = u
                    merged = True
                    break
            except Exception:
                continue

        if not merged and g.area >= min_area:
            remaining.append(g)

    return remaining


# ─────────────────────────────────────────────
# TOP-LEVEL GENERATOR
# ─────────────────────────────────────────────

def generate_bsp_layout(
    inner_polygon: Polygon,
    specs: List[RoomSpec],
    seed: Optional[int] = None,
    zone_order_override: Optional[List[str]] = None,
    split_jitter: float = 0.0,
    prefer_alternate_axis: bool = False,
    forced_axis: Optional[str] = None,
    flip_sides: bool = False,
) -> Dict:
    """
    Full BSP layout generation pipeline on the buildable polygon.

    Args:
        inner_polygon:        buildable area polygon (after setback)
        specs:                list of RoomSpec objects
        seed:                 random seed for determinism
        zone_order_override:  custom zone partition order
        split_jitter:         perturbation magnitude for zone split ratios
        prefer_alternate_axis: flip the primary split axis
        forced_axis:          force "x" or "y" primary split axis
        flip_sides:           invert side assignment for zone splits

    Returns:
        dict with:
            zone_polygons  — {zone: Polygon}
            room_leaves    — {room_id: BSPNode}
            dead_polygons  — List[Polygon]
            unplaced_rooms — List[RoomSpec] (rooms that couldn't be placed)
    """
    rng = random.Random(seed) if seed is not None else random.Random(42)

    # Group rooms by zone
    rooms_by_zone: Dict[str, List[RoomSpec]] = {}
    for s in specs:
        rooms_by_zone.setdefault(s.zone, []).append(s)

    # Macro zone partition
    zone_polygons = zone_partition(
        inner_polygon,
        rooms_by_zone,
        zone_order_override=zone_order_override,
        split_jitter=split_jitter,
        rng=rng,
        prefer_alternate_axis=prefer_alternate_axis,
        forced_axis=forced_axis,
        flip_sides=flip_sides,
    )

    # Recursive BSP within each zone
    room_leaves: Dict[str, BSPNode] = {}
    for zone, zone_poly in zone_polygons.items():
        zone_rooms = rooms_by_zone.get(zone, [])
        if not zone_rooms:
            continue
        root = recursive_bsp(zone_poly, zone_rooms, depth=0, rng=rng, inner_polygon=inner_polygon)
        leaves = collect_leaves(root)
        for leaf in leaves:
            if leaf.room is not None:
                room_leaves[leaf.room.id] = leaf

    # Priority 9: Acute Corner Handling (<60°)
    # For any room leaf with corners < 60°, clip the sliver into dead space (storage nook)
    # or absorb into an adjacent room leaf if compatible.
    acute_slivers: List[Polygon] = []
    for room_id, leaf in list(room_leaves.items()):
        if leaf.polygon and not leaf.polygon.is_empty:
            clipped_poly, slivers = clip_acute_corners(leaf.polygon, min_angle_deg=60.0)
            if slivers:
                leaf.polygon = clipped_poly
                for sl in slivers:
                    absorbed = False
                    for other_id, other_leaf in room_leaves.items():
                        if other_id != room_id and other_leaf.polygon.touches(sl):
                            candidate_union = ensure_valid(unary_union([other_leaf.polygon, sl]))
                            if (
                                isinstance(candidate_union, Polygon)
                                and candidate_union.is_valid
                                and min_polygon_internal_angle(candidate_union) >= 60.0
                            ):
                                other_leaf.polygon = candidate_union
                                absorbed = True
                                break
                    if not absorbed:
                        acute_slivers.append(sl)

    # Repair all room leaves: remove duplicate/collinear vertices, resolve self-intersections/spurs
    for room_id, leaf in room_leaves.items():
        if leaf.polygon and not leaf.polygon.is_empty:
            leaf.polygon = repair_polygon(leaf.polygon)

    zone_used_polygons = [leaf.polygon for leaf in room_leaves.values()]

    # Detect dead spaces
    used_union = unary_union(zone_used_polygons) if zone_used_polygons else None
    if used_union is not None and not used_union.is_empty:
        leftover = inner_polygon.difference(used_union)
    else:
        leftover = inner_polygon

    raw_leftovers: List[Polygon] = []
    if not leftover.is_empty:
        geoms = list(leftover.geoms) if hasattr(leftover, "geoms") else [leftover]
        for g in geoms:
            if isinstance(g, Polygon) and g.area > 1e-4:
                raw_leftovers.append(repair_polygon(g))

    for sl in acute_slivers:
        if sl.is_valid and sl.area > 1e-4 and not any(
            sl.intersects(d) and sl.intersection(d).area > 0.9 * sl.area for d in raw_leftovers
        ):
            raw_leftovers.append(repair_polygon(sl))

    dead_polygons = merge_slivers_into_neighbors(room_leaves, raw_leftovers, min_area=1.5, min_width=0.9)

    # Identify unplaced rooms
    placed_ids = set(room_leaves.keys())
    unplaced = [s for s in specs if s.id not in placed_ids]

    return {
        "zone_polygons": zone_polygons,
        "room_leaves": room_leaves,
        "dead_polygons": dead_polygons,
        "unplaced_rooms": unplaced,
    }


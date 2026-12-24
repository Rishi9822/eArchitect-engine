"""
Entrance placement on the buildable boundary.

Priority 2 (Architectural Logic):
  - Select entrance room BEFORE door graph is built.
  - Eligible room types (in preference order): foyer > living > corridor > dining
  - NEVER eligible: bedroom, toilet, kitchen, parking, bathroom, store, utility,
    dressing, master_bedroom, study
  - Selection is based on which eligible room has the longest shared boundary
    segment on the road-facing side of the buildable polygon.
  - If no eligible room touches the road-facing side, emit ENTRANCE_NO_ELIGIBLE_ROOM.
"""
from __future__ import annotations

import math
import logging
from typing import List, Dict, Optional, Tuple

from shapely.geometry import Polygon, LineString, Point as ShapelyPoint
from shapely.ops import linemerge

from ..config import MAIN_ENTRANCE_WIDTH_M, ZONE_MAP
from ..geometry.polygon_utils import polygon_edges, line_bearing
from .doors import _find_shared_wall

logger = logging.getLogger(__name__)

# ─────────────────────────────────────────────
# PRIORITY 2: Entrance-eligible room types
# Lower rank number = higher preference
# ─────────────────────────────────────────────

ENTRANCE_ROOM_PRIORITY: Dict[str, int] = {
    "foyer":    1,
    "living":   2,
    "corridor": 3,
    "dining":   4,
    "verandah": 5,
    "passage":  6,
    "lobby":    2,
}

# Room types that are NEVER allowed to host the main entrance.
ENTRANCE_INELIGIBLE_TYPES = frozenset({
    "bedroom",
    "master_bedroom",
    "toilet",
    "bathroom",
    "kitchen",
    "parking",
    "store",
    "utility",
    "dressing",
    "study",
    "staircase",
})


# Edges whose outward normal is within this many degrees of the requested side
# can host the road frontage ...
ROAD_EDGE_TOLERANCE_DEG = 60.0
# ... but when some edges face the side more squarely, only those within this many
# degrees of the best one are used (a flat road edge beats a slanted neighbour).
ROAD_EDGE_FOCUS_DEG = 20.0
MIN_FOCUSED_ROAD_LENGTH_M = 3.0

# Door placed next to the car bay: gap to the bay and the wall kept free for a window.
ENTRANCE_PARKING_CLEARANCE_M = 0.5
MIN_WINDOW_RUN_M = 1.2

# The front door out of a car porch or bike space: the narrowest that still is a front door,
# the wall kept on each side of it, and how far into the porch it stands when there is room.
MIN_PORCH_DOOR_M = 0.9
PORCH_DOOR_END_M = 0.31
PORCH_DOOR_INSET_M = 0.5
PORCH_ROOM_TYPES = ("foyer", "living", "lobby")
MIN_PORCH_ROAD_M = 1.0

_COMPASS_BEARING = {"north": 0.0, "east": 90.0, "south": 180.0, "west": 270.0}
_SIDE_OFFSET = {"front": 0.0, "right": 90.0, "back": 180.0, "left": 270.0}
_BEARING_COMPASS = {0: "north", 90: "east", 180: "south", 270: "west"}


def access_facing(facing: str, side: str) -> str:
    """Compass direction a plot side looks towards.

    ``side`` is relative to ``facing`` ("front" is ``facing`` itself).  The planner
    organises the house around the side the user enters from, so this is the
    "facing" to hand it together with ``side="front"``.
    """
    bearing = (_COMPASS_BEARING.get(facing, 0.0) + _SIDE_OFFSET.get(side, 0.0)) % 360.0
    return _BEARING_COMPASS[int(round(bearing / 90.0) * 90) % 360]


def _angle_between(a: float, b: float) -> float:
    d = abs(a - b) % 360.0
    return min(d, 360.0 - d)


def _road_side_boundary(
    inner_polygon: Polygon,
    side: str,
    facing: str,
) -> Optional[LineString]:
    """
    Return a merged LineString representing the boundary edges of
    inner_polygon that face the requested road side.

    Uses the true outward normal of every edge.  Edges within
    ``ROAD_EDGE_TOLERANCE_DEG`` of the side qualify, but when some of them face it
    more squarely only those within ``ROAD_EDGE_FOCUS_DEG`` of the best one are
    kept (as long as they are long enough to hold an entrance), so a slanted
    neighbour never steals the frontage from a flat road edge.
    Returns None if no suitable edges exist.
    """
    center = (_COMPASS_BEARING.get(facing, 0.0) + _SIDE_OFFSET.get(side, 0.0)) % 360.0
    scored = []

    for edge in polygon_edges(inner_polygon):
        coords = list(edge.coords)
        dx = coords[-1][0] - coords[0][0]
        dy = coords[-1][1] - coords[0][1]
        seg_len = math.hypot(dx, dy)
        if seg_len < 1e-6:
            continue
        tx = dx / seg_len
        ty = dy / seg_len
        n1 = (ty, -tx)
        n2 = (-ty, tx)
        mx = (coords[0][0] + coords[-1][0]) / 2.0
        my = (coords[0][1] + coords[-1][1]) / 2.0
        probe = ShapelyPoint(mx + 0.05 * n1[0], my + 0.05 * n1[1])
        outward_n = n2 if inner_polygon.contains(probe) else n1
        outward_bearing = math.degrees(math.atan2(outward_n[0], outward_n[1])) % 360
        deviation = _angle_between(outward_bearing, center)
        if deviation <= ROAD_EDGE_TOLERANCE_DEG:
            scored.append((deviation, seg_len, edge, outward_bearing))

    if not scored:
        return None

    best, _, _, best_bearing = min(scored, key=lambda item: item[0])
    # On a house standing at an angle, the side wall can face the road almost as
    # squarely as the front: at such a right-angled corner only the front counts.
    focused = [
        item for item in scored
        if item[0] <= best + ROAD_EDGE_FOCUS_DEG and abs(_angle_between(item[3], best_bearing) - 90.0) > 5.0
    ]
    chosen = focused if sum(item[1] for item in focused) >= MIN_FOCUSED_ROAD_LENGTH_M else scored
    return linemerge([item[2] for item in chosen])


def _shared_road_length(
    room_poly: Polygon,
    road_boundary: LineString,
    buffer_m: float = 0.05,
) -> float:
    """
    Return the total length of room_poly's boundary that lies on the
    road-facing boundary (within buffer_m tolerance).
    """
    try:
        contact = room_poly.boundary.intersection(road_boundary.buffer(buffer_m))
        if contact.is_empty:
            return 0.0
        return contact.length
    except Exception:
        return 0.0


def _midpoint_on_shared_boundary(
    room_poly: Polygon,
    road_boundary: LineString,
    buffer_m: float = 0.05,
    entrance_width: float = 1.2,
    room_type: str = "",
    toward: Optional[Polygon] = None,
) -> Optional[dict]:
    """
    Return the midpoint (or smart offset) of the shared boundary segment
    between room_poly and road_boundary, as {"x": ..., "y": ...}.

    With ``toward`` (the car bay), the door sits at the end of the wall nearest to
    it, so the car port and the entrance are side by side.
    """
    try:
        # Intersect room boundary with straight road sub-segments directly so buffer() corner stubs don't skew interpolation
        straight_segs: List[LineString] = []
        raw_geoms = list(road_boundary.geoms) if hasattr(road_boundary, "geoms") else [road_boundary]
        for rg in raw_geoms:
            rpts = list(rg.coords)
            for k in range(len(rpts) - 1):
                s = LineString([rpts[k], rpts[k + 1]])
                if s.length >= 1e-4:
                    inter_s = room_poly.boundary.intersection(s.buffer(0.01, cap_style=2))
                    if not inter_s.is_empty:
                        sub_gs = list(inter_s.geoms) if hasattr(inter_s, "geoms") else [inter_s]
                        for sg in sub_gs:
                            if isinstance(sg, LineString) and sg.length >= 1e-4:
                                # Project endpoints onto s directly so perp corner stubs drop out
                                p_a = s.interpolate(s.project(ShapelyPoint(sg.coords[0])))
                                p_b = s.interpolate(s.project(ShapelyPoint(sg.coords[-1])))
                                proj_l = LineString([p_a, p_b])
                                if proj_l.length >= 1e-4:
                                    straight_segs.append(proj_l)

        if straight_segs:
            contact = max(straight_segs, key=lambda g: g.length)
        else:
            contact = room_poly.boundary.intersection(road_boundary.buffer(buffer_m))
            if contact.is_empty:
                return None
            if hasattr(contact, "geoms"):
                contact = max(contact.geoms, key=lambda g: g.length)
        if contact.length < 1e-4:
            return None

        L = contact.length
        if toward is not None and not toward.is_empty:
            # leave room for a window on the far side of the door
            needed = entrance_width + 2 * ENTRANCE_PARKING_CLEARANCE_M + MIN_WINDOW_RUN_M
            if L >= needed:
                start, end = ShapelyPoint(contact.coords[0]), ShapelyPoint(contact.coords[-1])
                dist = ENTRANCE_PARKING_CLEARANCE_M + entrance_width / 2.0
                at = dist if start.distance(toward) <= end.distance(toward) else L - dist
                mid = contact.interpolate(at)
                return {"x": round(mid.x, 4), "y": round(mid.y, 4)}
        min_win_space = 0.30 + 0.60 + 0.30  # 1.20m: gap + min_win + end_clearance
        is_habitable = room_type.lower() in ("living", "dining", "bedroom", "foyer", "lobby")
        if is_habitable and L < (entrance_width + 2 * min_win_space) and L >= (entrance_width + min_win_space + 0.32):
            target_dist = 0.32 + entrance_width / 2.0
            mid = contact.interpolate(target_dist)
        else:
            mid = contact.interpolate(0.5, normalized=True)
        return {"x": round(mid.x, 4), "y": round(mid.y, 4)}
    except Exception:
        return None


def find_entrance_wall(
    inner_polygon: Polygon,
    room_polygons: Dict[str, Polygon],
    room_types: Dict[str, str],
    side: str,
    facing: str,
    entrance_width: float = MAIN_ENTRANCE_WIDTH_M,
    parking_polygons: Optional[List[Polygon]] = None,
) -> Optional[dict]:
    """
    Find the best room and wall segment for entrance placement.

    Priority 2 logic:
      1. Build road-facing boundary from inner_polygon edges.
      2. For each room, measure shared boundary with road side.
      3. Only eligible room types may host the entrance:
             foyer > living > corridor > dining
      4. Among eligible rooms, rank by ENTRANCE_ROOM_PRIORITY then by
         shared boundary length (longer is better).
      5. Return entrance dict with room_id, position, bearing, and edge.
         Returns None if no eligible room found (caller must emit
         ENTRANCE_NO_ELIGIBLE_ROOM validation error).
    """
    road_boundary = _road_side_boundary(inner_polygon, side, facing)

    if road_boundary is None:
        logger.warning(
            "No road-facing boundary edges found for side='%s' facing='%s'", side, facing
        )
        return None

    # ── Collect candidates by eligible room type ───────────────────
    eligible: List[dict] = []
    ineligible_on_road: List[str] = []  # rooms that touch road but are wrong type

    for room_id, room_poly in room_polygons.items():
        if room_poly.is_empty or not room_poly.is_valid:
            continue

        rtype = room_types.get(room_id, "")
        shared_len = _shared_road_length(room_poly, road_boundary)

        if shared_len < entrance_width:
            # Room wall too short for entrance, or doesn't touch road side
            continue

        if rtype in ENTRANCE_INELIGIBLE_TYPES:
            ineligible_on_road.append(room_id)
            logger.debug(
                "Room %s (type=%s) touches road side (%.2fm) but is ineligible for entrance",
                room_id, rtype, shared_len,
            )
            continue

        priority = ENTRANCE_ROOM_PRIORITY.get(rtype)
        if priority is None:
            # Only rooms a visitor can walk into may host the entrance; anything
            # unlisted (pooja, balcony, ...) never opens onto the street.
            continue

        eligible.append({
            "room_id": room_id,
            "room_type": rtype,
            "priority": priority,
            "shared_length": shared_len,
        })

    if not eligible:
        if ineligible_on_road:
            logger.warning(
                "Entrance side '%s': only ineligible rooms touch road boundary: %s",
                side, ineligible_on_road,
            )
        else:
            logger.warning(
                "Entrance side '%s': no rooms touch road boundary with sufficient width",
                side,
            )
        return None

    # ── Sort: lower priority number first, then longer shared boundary ─
    eligible.sort(key=lambda c: (c["priority"], -c["shared_length"]))
    best = eligible[0]
    best_room_poly = room_polygons[best["room_id"]]

    # ── Compute midpoint position on shared road boundary ─────────
    toward = None
    if parking_polygons:
        # the nearest car bay, so the entrance and the car port sit together
        toward = min(parking_polygons, key=lambda pk: pk.distance(best_room_poly))
    position = _midpoint_on_shared_boundary(
        best_room_poly, road_boundary, entrance_width=entrance_width,
        room_type=best.get("room_type", ""), toward=toward,
    )
    if position is None:
        logger.error(
            "Could not compute midpoint for entrance room %s", best["room_id"]
        )
        return None

    # ── Compute door bearing (outward normal of owning straight 2-point segment) ───
    try:
        pos_pt = ShapelyPoint(position["x"], position["y"])
        seg_candidates = []
        raw_geoms = list(road_boundary.geoms) if hasattr(road_boundary, "geoms") else [road_boundary]
        for g in raw_geoms:
            pts = list(g.coords)
            for idx in range(len(pts) - 1):
                sub_seg = LineString([pts[idx], pts[idx + 1]])
                if sub_seg.length >= 1e-4:
                    seg_candidates.append(sub_seg)

        if seg_candidates:
            road_seg = min(seg_candidates, key=lambda s: (s.distance(pos_pt), -s.length))
            coords = list(road_seg.coords)
            dx = coords[-1][0] - coords[0][0]
            dy = coords[-1][1] - coords[0][1]
            seg_len = math.hypot(dx, dy)
            if seg_len > 1e-6:
                tx = dx / seg_len
                ty = dy / seg_len
                n1 = (ty, -tx)
                n2 = (-ty, tx)
                mx = (coords[0][0] + coords[-1][0]) / 2.0
                my = (coords[0][1] + coords[-1][1]) / 2.0
                probe = ShapelyPoint(mx + 0.05 * n1[0], my + 0.05 * n1[1])
                outward_n = n2 if (inner_polygon.contains(probe) or best_room_poly.contains(probe)) else n1
                bearing = math.degrees(math.atan2(outward_n[0], outward_n[1])) % 360
            else:
                bearing = 0.0
        else:
            bearing = 0.0
    except Exception:
        bearing = 0.0

    logger.info(
        "Entrance placed on room %s (type=%s, priority=%d, shared=%.2fm)",
        best["room_id"], best["room_type"], best["priority"], best["shared_length"],
    )

    return {
        "position": position,
        "width": entrance_width,
        "side": side,
        "room_id": best["room_id"],
        "direction": f"{bearing:.0f}deg",
        "edge": road_boundary,
        # Diagnostic fields (not in output schema)
        "_entrance_room_type": best["room_type"],
        "_entrance_priority": best["priority"],
    }


def _entrance_from_parking(
    road_boundary: LineString,
    room_polygons: Dict[str, Polygon],
    room_types: Dict[str, str],
    side: str,
    entrance_width: float,
) -> Optional[dict]:
    """
    The front door in the wall between a parking space and the foyer or living room,
    so that one parks, steps to the door and is inside: road, porch, living room.

    Returns ``None`` when no parking space that reaches the road shares a wall wide
    enough for the door with such a room.
    """
    options = []
    for bay_id, bay in room_polygons.items():
        if room_types.get(bay_id) != "parking" or bay.is_empty or _shared_road_length(bay, road_boundary) < MIN_PORCH_ROAD_M:
            continue
        for room_id, poly in room_polygons.items():
            rtype = room_types.get(room_id, "")
            if rtype not in PORCH_ROOM_TYPES or poly.is_empty:
                continue
            shared = _find_shared_wall(poly, bay)
            if shared is None:
                continue
            # the longest straight piece of what the two have in common
            a, b = max(zip(shared.coords, list(shared.coords)[1:]), key=lambda ends: math.dist(*ends))
            if math.dist(a, b) < MIN_PORCH_DOOR_M + 2 * PORCH_DOOR_END_M:
                continue
            options.append((ENTRANCE_ROOM_PRIORITY[rtype], -round(math.dist(a, b), 3), room_id, bay_id, a, b))
    if not options:
        return None

    _, _, room_id, bay_id, a, b = min(options)
    length = math.dist(a, b)
    width = min(entrance_width, math.floor((length - 2 * PORCH_DOOR_END_M) * 100.0) / 100.0)
    if road_boundary.distance(ShapelyPoint(b)) < road_boundary.distance(ShapelyPoint(a)):
        a, b = b, a                                   # measure from the end at the road
    centre = min(PORCH_DOOR_INSET_M, (length - width) / 2.0) + width / 2.0
    ux, uy = (b[0] - a[0]) / length, (b[1] - a[1]) / length
    x, y = a[0] + ux * centre, a[1] + uy * centre
    nx, ny = -uy, ux                                  # out of the house, into the porch
    if not room_polygons[bay_id].contains(ShapelyPoint(x + 0.05 * nx, y + 0.05 * ny)):
        nx, ny = -nx, -ny
    return {
        "id": "ENT001",
        "type": "main",
        "side": side,
        "position": {"x": round(x, 4), "y": round(y, 4)},
        "width": round(width, 2),
        "wall_id": None,  # Will be resolved after wall extraction
        "room_id": room_id,
        "from_room": bay_id,
        "direction": f"{math.degrees(math.atan2(nx, ny)) % 360:.0f}deg",
    }


def generate_entrance(
    inner_polygon: Polygon,
    room_polygons: Dict[str, Polygon],
    room_types: Dict[str, str],
    entrance_config: dict,
    facing: str,
) -> Optional[dict]:
    """
    Generate the main entrance entity.

    Args:
        inner_polygon:   buildable boundary polygon
        room_polygons:   {room_id: Polygon}
        room_types:      {room_id: room_type_str}
        entrance_config: {'side': str, 'width': float}
        facing:          plot facing direction

    Returns:
        Entrance dict or None.  When None, the caller should emit
        ENTRANCE_NO_ELIGIBLE_ROOM as a hard validation error.
    """
    side = entrance_config.get("side", "front")
    width = entrance_config.get("width", MAIN_ENTRANCE_WIDTH_M)

    parking = [
        poly for rid, poly in room_polygons.items()
        if room_types.get(rid, "") == "parking" and not poly.is_empty
    ]
    if parking:
        road_boundary = _road_side_boundary(inner_polygon, side, facing)
        if road_boundary is not None:
            porch = _entrance_from_parking(road_boundary, room_polygons, room_types, side, width)
            if porch is not None:
                return porch
    result = find_entrance_wall(
        inner_polygon, room_polygons, room_types,
        side, facing, width, parking_polygons=parking,
    )

    if result is None:
        logger.warning("Could not place entrance on side '%s'", side)
        return None

    return {
        "id": "ENT001",
        "type": "main",
        "side": side,
        "position": result["position"],
        "width": width,
        "wall_id": None,  # Will be resolved after wall extraction
        "room_id": result["room_id"],
        "direction": result["direction"],
    }

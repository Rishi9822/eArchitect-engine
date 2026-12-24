"""
Window placement on exterior walls.

Places windows on exterior walls AFTER doors & entrance are placed,
respecting >= 0.30 m clearance between openings and from wall ends,
window width <= 60% of host wall length, and >= 12% floor area for habitable rooms
(>= 10% for kitchen).
"""
from __future__ import annotations

import logging
import math
from typing import Dict, List, Optional, Tuple

from shapely.geometry import LineString, Point, Polygon

from ..config import (
    DEFAULT_SILL_HEIGHT_M,
    DEFAULT_WINDOW_WIDTH_M,
    MIN_WALL_FOR_WINDOW_M,
    MIN_WINDOW_WIDTH_M,
    VENTILATION_WINDOW_WIDTH_M,
    get_room_defaults,
)
from ..geometry.polygon_utils import line_orientation, polygon_edges

logger = logging.getLogger(__name__)


def _find_exterior_edges(
    room_poly: Polygon,
    boundary_poly: Polygon,
    min_length: float = MIN_WALL_FOR_WINDOW_M,
) -> List[LineString]:
    """Find edges of a room polygon that lie on the exterior boundary."""
    boundary = boundary_poly.boundary
    boundary_buf = boundary.buffer(0.08)
    result = []

    for edge in polygon_edges(room_poly):
        if edge.length < min_length:
            continue
        overlap = edge.intersection(boundary_buf)
        if not overlap.is_empty and overlap.length >= min_length * 0.5:
            result.append(edge)

    return result


def _get_free_intervals(
    edge: LineString,
    occupied_openings: List[dict],
    min_clearance: float = 0.30,
    end_clearance: float = 0.30,
    wall_id: Optional[str] = None,
) -> List[Tuple[float, float]]:
    """
    Compute 1D free intervals [s_start, s_end] along edge (0 to edge.length)
    that do not collide with occupied openings and maintain min_clearance (0.30 m)
    between openings and end_clearance (0.30 m) from wall ends.
    """
    L = edge.length
    if L <= 2 * end_clearance + MIN_WINDOW_WIDTH_M - 1e-4:
        return []

    blocked: List[Tuple[float, float]] = []
    for op in occupied_openings:
        op_wid = op.get("wall_id")
        if wall_id and op_wid and op_wid != wall_id:
            # Check geometric proximity too in case wall_id was unset earlier
            pass
        pos = op.get("position")
        if not pos:
            continue
        pt = Point(pos["x"], pos["y"])
        if (wall_id and op_wid == wall_id) or edge.distance(pt) <= 0.15:
            s = edge.project(pt)
            w = float(op.get("width", DEFAULT_WINDOW_WIDTH_M))
            b_start = max(0.0, s - w / 2.0 - min_clearance)
            b_end = min(L, s + w / 2.0 + min_clearance)
            if b_end > b_start:
                blocked.append((b_start, b_end))

    if not blocked:
        return [(end_clearance, L - end_clearance)]

    blocked.sort()
    merged = [blocked[0]]
    for cur_s, cur_e in blocked[1:]:
        prev_s, prev_e = merged[-1]
        if cur_s <= prev_e:
            merged[-1] = (prev_s, max(prev_e, cur_e))
        else:
            merged.append((cur_s, cur_e))

    free: List[Tuple[float, float]] = []
    curr = end_clearance
    for b_s, b_e in merged:
        if b_s > curr:
            free.append((curr, min(b_s, L - end_clearance)))
        curr = max(curr, b_e)
    if curr < L - end_clearance:
        free.append((curr, L - end_clearance))

    return [f for f in free if f[1] - f[0] >= MIN_WINDOW_WIDTH_M - 1e-4]


def generate_windows(
    room_polygons: Dict[str, Polygon],
    room_types: Dict[str, str],
    inner_polygon: Polygon,
    preferences: dict,
    existing_openings: Optional[List[dict]] = None,
    walls: Optional[List[dict]] = None,
) -> List[dict]:
    """
    Generate windows for rooms on exterior walls AFTER doors & entrance.

    Enforces:
      - >= 0.30 m clearance from wall ends and between openings
      - window width <= 60% of host wall length
      - habitable rooms target >= 12% floor area (kitchen >= 10%)
      - centered placement in free segments
    """
    windows: List[dict] = []
    window_counter = 1
    all_openings: List[dict] = list(existing_openings or [])

    # Group extracted exterior walls by owning room when available
    ext_walls_by_room: Dict[str, List[Tuple[Optional[str], LineString]]] = {}
    if walls:
        for w in walls:
            if w.get("type") != "exterior":
                continue
            rid = w.get("room_a")
            if not rid or rid not in room_polygons:
                continue
            s, e = w.get("start"), w.get("end")
            if not s or not e:
                continue
            line = LineString([(s["x"], s["y"]), (e["x"], e["y"])])
            if line.length >= MIN_WALL_FOR_WINDOW_M:
                ext_walls_by_room.setdefault(rid, []).append((w.get("id"), line))

    for room_id, room_poly in room_polygons.items():
        room_type = room_types.get(room_id, "").lower()
        defaults = get_room_defaults(room_type)

        wall_entries = ext_walls_by_room.get(room_id)
        if not wall_entries and not walls:       # with walls at hand: none is long enough for a window
            edges = _find_exterior_edges(room_poly, inner_polygon)
            wall_entries = [(None, e) for e in edges]

        if not wall_entries:
            continue

        # Sort exterior walls deterministically by length descending
        wall_entries.sort(key=lambda item: -item[1].length)

        is_habitable = room_type in (
            "bedroom",
            "living",
            "dining",
            "master_bedroom",
            "study",
        )
        is_foyer_like = room_type in ("foyer", "lobby")

        if room_type in ("toilet", "bathroom"):
            window_width = VENTILATION_WINDOW_WIDTH_M
            window_height = 0.6
            window_type = "ventilation"
            sill_height = defaults.window_sill_height_m
            max_windows = 1
            needed_area = 0.36
        elif is_habitable or room_type == "kitchen" or is_foyer_like:
            target_ratio = 0.12 if is_habitable else (0.10 if room_type == "kitchen" else 0.08)
            needed_area = room_poly.area * target_ratio
            window_type = "standard"

            # Compute total usable free window width respecting <= 60% of wall length
            total_usable_w = 0.0
            for wid, edge in wall_entries:
                max_w_wall = 0.60 * edge.length
                free_ints = _get_free_intervals(
                    edge, all_openings, min_clearance=0.30, end_clearance=0.30, wall_id=wid,
                )
                for f_s, f_e in free_ints:
                    total_usable_w += min(f_e - f_s, max_w_wall)

            # Choose smallest architectural window height that reaches needed_area
            chosen_h = 1.2
            if total_usable_w > 1e-3:
                for h_opt in (1.2, 1.5, 1.8, 2.1):
                    if total_usable_w * h_opt >= needed_area - 1e-4:
                        chosen_h = h_opt
                        break
                else:
                    chosen_h = 2.1
            window_height = chosen_h
            sill_height = 0.3 if window_height >= 1.8 else (0.6 if window_height > 1.4 else DEFAULT_SILL_HEIGHT_M)
            window_width = defaults.default_window_width_m
            max_windows = 6
        elif room_type == "staircase":
            window_width = defaults.default_window_width_m
            window_height = 1.2
            window_type = "standard"
            sill_height = defaults.window_sill_height_m
            max_windows = 1
            needed_area = 0.0
        elif room_type in ("store", "utility", "parking", "pooja", "verandah"):
            continue
        else:
            window_width = DEFAULT_WINDOW_WIDTH_M
            window_height = 1.2
            window_type = "standard"
            sill_height = DEFAULT_SILL_HEIGHT_M
            max_windows = 1
            needed_area = 0.0

        placed = 0
        placed_area = 0.0

        for wid, edge in wall_entries:
            if placed >= max_windows:
                break
            if needed_area > 0 and placed_area >= needed_area - 1e-4 and placed >= 1:
                break

            free_intervals = _get_free_intervals(
                edge, all_openings, min_clearance=0.30, end_clearance=0.30, wall_id=wid,
            )
            if not free_intervals:
                continue

            # Prefer the largest free interval first
            free_intervals.sort(key=lambda iv: -(iv[1] - iv[0]))
            max_w_on_wall = 0.60 * edge.length

            for f_start, f_end in free_intervals:
                if placed >= max_windows:
                    break
                if needed_area > 0 and placed_area >= needed_area - 1e-4 and placed >= 1:
                    break

                avail_len = min(f_end - f_start, max_w_on_wall)
                if avail_len < MIN_WINDOW_WIDTH_M - 1e-4:
                    continue

                if needed_area > 0 and (is_habitable or room_type == "kitchen" or is_foyer_like):
                    rem_area = max(0.0, needed_area - placed_area)
                    rem_w = rem_area / window_height
                    w_target = min(avail_len, max(MIN_WINDOW_WIDTH_M, rem_w))
                else:
                    w_target = min(window_width, avail_len)

                if w_target < MIN_WINDOW_WIDTH_M - 1e-4:
                    continue

                # Center in this free interval
                mid_s = (f_start + f_end) / 2.0
                mid = edge.interpolate(mid_s)
                orientation = line_orientation(edge)

                win_dict = {
                    "id": f"WIN{window_counter:03d}",
                    "room_id": room_id,
                    "wall_id": wid,
                    "position": {"x": round(mid.x, 4), "y": round(mid.y, 4)},
                    "width": round(w_target, 3),
                    "height_m": round(window_height, 2),
                    "area_sqm": round(w_target * window_height, 4),
                    "type": window_type,
                    "sill_height_m": sill_height,
                    "orientation": orientation,
                }
                windows.append(win_dict)
                all_openings.append(win_dict)
                window_counter += 1
                placed += 1
                placed_area += w_target * window_height

                if room_type in ("toilet", "bathroom"):
                    break

    logger.info("Generated %d windows", len(windows))
    return windows

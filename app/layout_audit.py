"""
Independent architectural & geometric audit module (Shapely-only).

Has ZERO dependency on generator internals (`app.*`).
Runs against serialized layout responses / candidate dicts to verify:
  1. POLYGON_HYGIENE
  2. ENVELOPE_CLOSED
  3. OPENING_OVERLAP / OPENING_FITS_WALL / OPENING_CLEARANCE
  4. TOILET_ACCESS
  5. CIRCULATION
  6. ROOM_SIZE (+ ROOM_DIMENSION_MINIMUM, ROOM_ASPECT_RATIO)
  7. LIGHT
  8. ENTRANCE
  9. AREA_ACCOUNTING
 10. ORTHOGONALITY
"""
from __future__ import annotations

import itertools
import math
from collections import defaultdict, deque
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import polylabel, unary_union
from shapely.validation import explain_validity

from .config import TWO_WHEELER, VARIANT_PROGRAM_SPECS, VARIANT_ROOM_TYPE


# ─────────────────────────────────────────────
# STANDALONE ARCHITECTURAL CONSTANTS
# ─────────────────────────────────────────────

HABITABLE_TYPES: Set[str] = {
    "living",
    "dining",
    "bedroom",
    "master_bedroom",
    "study",
    "foyer",
    "lobby",
}

LIGHT_REQUIRED_TYPES: Set[str] = {
    "living",
    "dining",
    "bedroom",
    "master_bedroom",
    "study",
}

BEDROOM_TYPES: Set[str] = {"bedroom", "master_bedroom"}
TOILET_TYPES: Set[str] = {"toilet", "bathroom"}
ENTRANCE_ELIGIBLE_TYPES: Set[str] = {"living", "foyer", "passage", "corridor"}

FORBIDDEN_DOOR_PAIRS: Set[frozenset] = {
    frozenset(("toilet", "toilet")),
    frozenset(("toilet", "bathroom")),
    frozenset(("bathroom", "bathroom")),
    frozenset(("toilet", "kitchen")),
    frozenset(("bathroom", "kitchen")),
    frozenset(("toilet", "dining")),
    frozenset(("bathroom", "dining")),
    frozenset(("bedroom", "bedroom")),
    frozenset(("bedroom", "master_bedroom")),
    frozenset(("master_bedroom", "master_bedroom")),
    frozenset(("bedroom", "kitchen")),
    frozenset(("master_bedroom", "kitchen")),
    frozenset(("parking", "toilet")),
    frozenset(("parking", "bathroom")),
    frozenset(("parking", "bedroom")),
    frozenset(("parking", "master_bedroom")),
    frozenset(("staircase", "bedroom")),
    frozenset(("staircase", "master_bedroom")),
    frozenset(("staircase", "toilet")),
    frozenset(("staircase", "bathroom")),
    frozenset(("staircase", "kitchen")),
    frozenset(("staircase", "parking")),
}

# Program table (area in sqm, width in m, aspect ratio cap)
DEFAULT_PROGRAM_TABLE: Dict[str, Dict[str, float]] = {
    "living": {"min": 14.0, "max": 26.0, "min_width": 3.0, "max_aspect": 2.5},
    "dining": {"min": 8.0, "max": 14.0, "min_width": 2.4, "max_aspect": 2.5},
    "kitchen": {"min": 7.0, "max": 12.0, "min_width": 2.0, "max_aspect": 3.0},
    "master_bedroom": {"min": 12.0, "max": 18.0, "min_width": 2.8, "max_aspect": 2.5},
    "bedroom": {"min": 10.0, "max": 15.0, "min_width": 2.4, "max_aspect": 2.5},
    "attached_toilet": {"min": 3.5, "max": 6.0, "min_width": 1.2, "max_aspect": 3.5},
    "common_toilet": {"min": 2.8, "max": 6.0, "min_width": 1.2, "max_aspect": 3.5},
    "toilet": {"min": 2.8, "max": 6.0, "min_width": 1.2, "max_aspect": 3.5},
    "bathroom": {"min": 2.8, "max": 6.0, "min_width": 1.2, "max_aspect": 3.5},
    "passage": {"min": 1.2, "max": 25.0, "min_width": 1.0, "max_aspect": 15.0},
    "corridor": {"min": 1.2, "max": 25.0, "min_width": 1.0, "max_aspect": 15.0},
    "parking": {"min": 15.0, "max": 32.0, "min_width": 2.5, "max_aspect": 3.0},
    "foyer": {"min": 3.0, "max": 8.0, "min_width": 1.4, "max_aspect": 3.0},
    "utility": {"min": 3.0, "max": 8.0, "min_width": 1.2, "max_aspect": 3.5},
    "store": {"min": 1.5, "max": 8.0, "min_width": 0.9, "max_aspect": 3.5},
    "pooja": {"min": 2.0, "max": 5.0, "min_width": 1.1, "max_aspect": 2.5},
    "verandah": {"min": 1.5, "max": 25.0, "min_width": 1.0, "max_aspect": 8.0},
    "study": {"min": 8.0, "max": 16.0, "min_width": 2.4, "max_aspect": 2.5},
    "staircase": {"min": 5.8, "max": 12.0, "min_width": 2.0, "max_aspect": 3.5},
}


def program_table_for(spaciousness: Optional[str] = None) -> Dict[str, Dict[str, float]]:
    """``DEFAULT_PROGRAM_TABLE`` with the area ceiling raised for the 'generous' preference."""
    from .config import size_factor

    if not spaciousness or spaciousness == "standard":
        return DEFAULT_PROGRAM_TABLE
    return {
        rtype: {**spec, "max": spec["max"] * size_factor(rtype, spaciousness)}
        for rtype, spec in DEFAULT_PROGRAM_TABLE.items()
    }


# ─────────────────────────────────────────────
# GEOMETRY HELPERS
# ─────────────────────────────────────────────

def _to_poly(pts: Optional[List[Dict[str, float]]]) -> Optional[Polygon]:
    if not pts or len(pts) < 3:
        return None
    return Polygon([(float(p["x"]), float(p["y"])) for p in pts])


def _room_type(room: dict) -> str:
    t = room.get("type")
    if t:
        return str(t).lower()
    rid = str(room.get("id", ""))
    return rid.rsplit("_", 1)[0].lower()


def _interior_angles(poly: Polygon) -> Tuple[List[Tuple[Tuple[float, float], float]], List[Tuple[float, float]]]:
    """
    Compute interior angles (in degrees) at non-collinear vertices, and detect
    back-tracking / duplicate / spike vertices.
    Returns ([(coord, angle_deg), ...], [spike_or_dup_coords]).
    """
    coords = list(poly.exterior.coords)[:-1]
    if len(coords) < 3:
        return [], list(coords)

    if not poly.exterior.is_ccw:
        coords = coords[::-1]

    angles_out: List[Tuple[Tuple[float, float], float]] = []
    bad_pts: List[Tuple[float, float]] = []
    n = len(coords)

    for i in range(n):
        a = coords[i - 1]
        b = coords[i]
        c = coords[(i + 1) % n]
        v1 = (a[0] - b[0], a[1] - b[1])
        v2 = (c[0] - b[0], c[1] - b[1])
        l1 = math.hypot(*v1)
        l2 = math.hypot(*v2)
        if l1 < 1e-6 or l2 < 1e-6:
            bad_pts.append(b)
            angles_out.append((b, 0.0))
            continue

        dot = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (l1 * l2)))
        ang = math.degrees(math.acos(dot))
        # Check cross product (b-a) x (c-b) for CCW polygon:
        # > 0 is convex (<180), < 0 is reflex (>180), ~0 with dot > 0 is 0-deg back-tracking spike!
        cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
        if abs(ang - 180.0) < 0.5:
            # Collinear straight continuation vertex; skip angle threshold
            continue
        if ang < 5.0:
            bad_pts.append(b)
            angles_out.append((b, ang))
            continue
        if cross < 0:
            ang = 360.0 - ang
        angles_out.append((b, ang))

    return angles_out, bad_pts


def _mrr_dims(poly: Polygon) -> Tuple[float, float, float]:
    """Return (min_width, max_length, aspect_ratio) from minimum rotated rectangle."""
    try:
        mrr = poly.minimum_rotated_rectangle
        c = list(mrr.exterior.coords)
        e1 = math.hypot(c[1][0] - c[0][0], c[1][1] - c[0][1])
        e2 = math.hypot(c[2][0] - c[1][0], c[2][1] - c[1][1])
        w = min(e1, e2)
        l = max(e1, e2)
        ar = l / w if w > 1e-6 else float("inf")
        return w, l, ar
    except Exception:
        minx, miny, maxx, maxy = poly.bounds
        w = min(maxx - minx, maxy - miny)
        l = max(maxx - minx, maxy - miny)
        ar = l / w if w > 1e-6 else float("inf")
        return w, l, ar


# Rooms that are of no use without this piece.
ESSENTIAL_FURNITURE: Dict[str, Tuple[str, ...]] = {
    "bedroom": ("bed",), "master_bedroom": ("bed",), "living": ("sofa",), "dining": ("dining_table",),
    "kitchen": ("kitchen_counter",), "toilet": ("wc", "basin"), "bathroom": ("wc", "basin"),
    "parking": ("car",), "staircase": ("stairs",),
}


def _inscribed_diameter(poly: Polygon) -> float:
    try:
        # In a rectangle it is exactly the short side; searching for it is slow, above all in a long passage.
        box = poly.minimum_rotated_rectangle
        if isinstance(box, Polygon) and box.area - poly.area <= 1e-3 * math.sqrt(box.area):
            (x0, y0), (x1, y1), (x2, y2) = box.exterior.coords[:3]
            return min(math.hypot(x1 - x0, y1 - y0), math.hypot(x2 - x1, y2 - y1))
        pt = polylabel(poly, tolerance=0.01)
        return 2.0 * pt.distance(poly.exterior)
    except Exception:
        return 0.0


def _outward_normal_bearing(edge: LineString, container_poly: Polygon) -> float:
    coords = list(edge.coords)
    dx = coords[-1][0] - coords[0][0]
    dy = coords[-1][1] - coords[0][1]
    L = math.hypot(dx, dy)
    if L < 1e-6:
        return 0.0
    tx, ty = dx / L, dy / L
    n1 = (ty, -tx)
    n2 = (-ty, tx)
    mx = (coords[0][0] + coords[-1][0]) / 2.0
    my = (coords[0][1] + coords[-1][1]) / 2.0
    probe = Point(mx + 0.05 * n1[0], my + 0.05 * n1[1])
    out_n = n2 if container_poly.contains(probe) else n1
    return math.degrees(math.atan2(out_n[0], out_n[1])) % 360.0


def _angle_diff_deg(a: float, b: float) -> float:
    d = abs((a - b) % 360.0)
    return min(d, 360.0 - d)


def _porch_door_problem(
    ent: dict, wall: LineString, porch: Optional[Polygon], room: Optional[Polygon], porch_type: str,
    footprint: Polygon, plot_facing: str,
) -> Optional[str]:
    """Why a front door in the wall of a parking space does not work (``None`` when it does)."""
    if porch_type != "parking" or porch is None or room is None:
        return "is not a parking space"
    (x0, y0), (x1, y1) = wall.coords[0], wall.coords[-1]
    length = math.hypot(x1 - x0, y1 - y0)
    if length < 1e-6:
        return "has no wall to stand in"
    half = 0.5 * float(ent.get("width", 1.2))
    ux, uy = (x1 - x0) / length, (y1 - y0) / length
    x, y = float(ent["position"]["x"]), float(ent["position"]["y"])
    door = LineString([(x - ux * half, y - uy * half), (x + ux * half, y + uy * half)])
    if any(door.difference(shape.exterior.buffer(0.02)).length > 0.02 for shape in (porch, room)):
        return "is not in a wall between the two"

    compass = {"north": 0.0, "east": 90.0, "south": 180.0, "west": 270.0}
    offset = {"front": 0.0, "right": 90.0, "back": 180.0, "left": 270.0}
    road = (compass.get(plot_facing, 0.0) + offset.get(str(ent.get("side", "front")).lower(), 0.0)) % 360.0
    corners = list(porch.exterior.coords)
    for a, b in zip(corners, corners[1:]):
        edge = LineString([a, b])
        if (
            edge.length >= 1.0 and edge.interpolate(0.5, normalized=True).distance(footprint.exterior) < 0.05
            and _angle_diff_deg(_outward_normal_bearing(edge, porch), road) <= 65.0
        ):
            return None
    return "does not reach the road"


# ─────────────────────────────────────────────
# MAIN AUDIT FUNCTION
# ─────────────────────────────────────────────

def audit_candidate(
    candidate: Dict[str, Any],
    response_data: Dict[str, Any],
    program_table: Optional[Dict[str, Dict[str, float]]] = None,
    area_tol: float = 0.05,
    clearance_m: float = 0.30,
) -> Dict[str, Any]:
    """
    Run all 10 independent architectural & geometric checks on a single candidate.

    Returns:
        {
            "passed": bool,
            "audit_checks": List[{"name", "passed", "details"}],
            "errors": List[{"code", "severity", "message", "details"}],
            "warnings": List[{"code", "severity", "message", "details"}],
            "constraint_compliance": float,
            "orthogonality_ratio": float,
        }
    """
    prog = program_table or program_table_for(
        candidate.get("spaciousness") or (response_data.get("layout") or {}).get("spaciousness")
    )
    audit_checks: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []
    warnings: List[Dict[str, Any]] = []

    def add_error(code: str, msg: str, details: Optional[dict] = None) -> None:
        errors.append({
            "code": code,
            "severity": "error",
            "message": msg,
            "details": details or {},
        })

    def add_warning(code: str, msg: str, details: Optional[dict] = None) -> None:
        warnings.append({
            "code": code,
            "severity": "warning",
            "message": msg,
            "details": details or {},
        })

    # A floor above the ground is entered by the stair (``arrival``), not by a front door,
    # and needs no toilet for guests: that one is downstairs.
    level = int(candidate.get("level") or 0)
    rooms_raw = candidate.get("rooms", [])
    corridors_raw = candidate.get("corridors", [])
    dead_spaces_raw = candidate.get("dead_spaces", [])
    walls_raw = candidate.get("walls", [])
    doors_raw = candidate.get("doors", [])
    windows_raw = candidate.get("windows", [])
    entrances_raw = candidate.get("entrances", [])
    measurements = candidate.get("measurements", {})

    # The building envelope is the candidate's own footprint when it has one (a
    # footprint-first plan occupies only part of the setback-reduced plot);
    # otherwise the whole buildable area.
    envelope_src = candidate.get("footprint") or response_data.get("buildable_area", {})
    buildable_pts = envelope_src.get("boundary") or envelope_src.get("polygon")
    buildable_poly = _to_poly(buildable_pts)
    buildable_area_sqm = float(
        envelope_src.get("area_sqm")
        or (buildable_poly.area if buildable_poly else 0.0)
    )
    plot_facing = str(response_data.get("plot", {}).get("facing", "north")).lower()

    room_map: Dict[str, dict] = {r["id"]: r for r in rooms_raw}
    corr_map: Dict[str, dict] = {c["id"]: c for c in corridors_raw}
    room_polys: Dict[str, Polygon] = {}
    room_types: Dict[str, str] = {}

    for r in rooms_raw:
        rid = r["id"]
        room_types[rid] = _room_type(r)
        p = _to_poly(r.get("polygon"))
        if p is not None:
            room_polys[rid] = p

    corr_polys: Dict[str, Polygon] = {}
    for c in corridors_raw:
        cid = c["id"]
        room_types[cid] = "corridor"
        p = _to_poly(c.get("polygon"))
        if p is not None:
            corr_polys[cid] = p

    all_space_polys: Dict[str, Polygon] = {**room_polys, **corr_polys}
    # a variant only counts on a room of its own type
    variants: Dict[str, str] = {
        r["id"]: r["variant"] for r in rooms_raw if VARIANT_ROOM_TYPE.get(r.get("variant") or "") == room_types[r["id"]]
    }
    ds_polys: Dict[str, Polygon] = {}
    for d in dead_spaces_raw:
        p = _to_poly(d.get("polygon"))
        if p is not None:
            ds_polys[d.get("id", "DS")] = p

    walls_by_id: Dict[str, dict] = {w["id"]: w for w in walls_raw if w.get("id")}

    # ── 1. POLYGON_HYGIENE ────────────────────────────────────
    hygiene_failures: List[dict] = []
    for sid, poly in all_space_polys.items():
        stype = room_types.get(sid, "")
        if not poly.is_valid or not poly.is_simple:
            reason = explain_validity(poly)
            detail = {"id": sid, "type": stype, "reason": reason}
            hygiene_failures.append(detail)
            add_error("POLYGON_HYGIENE", f"Polygon '{sid}' invalid/non-simple: {reason}", detail)
            continue

        # Spike / degenerate sliver check via morphological opening
        opened = poly.buffer(-1e-3).buffer(1e-3)
        if abs(poly.area - opened.area) > 0.01:
            detail = {"id": sid, "type": stype, "area": round(poly.area, 4), "opened_area": round(opened.area, 4)}
            hygiene_failures.append(detail)
            add_error("POLYGON_HYGIENE", f"Polygon '{sid}' has zero-area spike/sliver", detail)

        angs, bad_pts = _interior_angles(poly)
        if bad_pts:
            detail = {"id": sid, "type": stype, "spike_coords": bad_pts}
            hygiene_failures.append(detail)
            add_error("POLYGON_HYGIENE", f"Polygon '{sid}' has back-tracking/spike vertex at {bad_pts[0]}", detail)

        if angs:
            min_ang = min(a for _, a in angs)
            min_req = 45.0 if (stype in HABITABLE_TYPES or stype == "kitchen") else (
                30.0 if stype in (TOILET_TYPES | {"utility", "store", "dressing", "staircase"}) else 20.0
            )
            if min_ang < min_req - 0.1:
                detail = {"id": sid, "type": stype, "min_angle_deg": round(min_ang, 2), "required_deg": min_req}
                hygiene_failures.append(detail)
                add_error(
                    "POLYGON_HYGIENE",
                    f"Polygon '{sid}' ({stype}) min angle {min_ang:.1f} deg < {min_req:.1f} deg",
                    detail,
                )

    # Check pairwise interior overlap among spaces
    space_ids = list(all_space_polys.keys())
    for i in range(len(space_ids)):
        for j in range(i + 1, len(space_ids)):
            a_id, b_id = space_ids[i], space_ids[j]
            pa, pb = all_space_polys[a_id], all_space_polys[b_id]
            if pa.is_valid and pb.is_valid and pa.intersects(pb):
                try:
                    ov = shapely.intersection(pa, pb, grid_size=1e-6).area
                except Exception:
                    ov = 0.0
                if ov > area_tol:
                    detail = {"room_a": a_id, "room_b": b_id, "overlap_sqm": round(ov, 4)}
                    hygiene_failures.append(detail)
                    add_error("POLYGON_HYGIENE", f"Spaces '{a_id}' and '{b_id}' overlap by {ov:.3f} m2", detail)

    audit_checks.append({
        "name": "POLYGON_HYGIENE",
        "passed": len(hygiene_failures) == 0,
        "details": {"failures": hygiene_failures},
    })

    # ── 2. ENVELOPE_CLOSED ────────────────────────────────────
    envelope_failures: List[dict] = []
    all_envelope_polys = list(all_space_polys.values()) + list(ds_polys.values())
    if all_envelope_polys and buildable_area_sqm > 0:
        valid_env = [p if p.is_valid else p.buffer(0) for p in all_envelope_polys]
        try:
            union_poly = unary_union(valid_env)
            union_area = union_poly.area
        except Exception:
            union_area = sum(p.area for p in valid_env)
        ds_gap_only = sum(
            float(d.get("area_sqm", 0.0)) for d in dead_spaces_raw if not _to_poly(d.get("polygon"))
        )
        # If there is an unassigned polygon gap (> tol), flag it
        if abs(union_area - buildable_area_sqm) > area_tol:
            detail = {
                "union_area_sqm": round(union_area, 4),
                "buildable_area_sqm": round(buildable_area_sqm, 4),
                "unassigned_gap_sqm": round(ds_gap_only, 4),
            }
            envelope_failures.append(detail)
            add_error(
                "ENVELOPE_CLOSED",
                f"Union of polygons {union_area:.3f} m2 != buildable area {buildable_area_sqm:.3f} m2",
                detail,
            )
        elif ds_gap_only > area_tol:
            detail = {"unassigned_gap_sqm": round(ds_gap_only, 4)}
            envelope_failures.append(detail)
            add_error("ENVELOPE_CLOSED", f"Unassigned dead-space gap {ds_gap_only:.3f} m2 lacks polygon", detail)

    # Check wall set forms a closed ring around EVERY polygon (including dead_spaces)
    wall_buffers = []
    for w in walls_raw:
        s, e = w.get("start"), w.get("end")
        if s and e:
            ls = LineString([(float(s["x"]), float(s["y"])), (float(e["x"]), float(e["y"]))])
            if ls.length >= 1e-4:
                wall_buffers.append(ls.buffer(0.03))
    wall_union = unary_union(wall_buffers) if wall_buffers else Polygon()

    for label, pdict in [("space", all_space_polys), ("dead_space", ds_polys)]:
        for pid, poly in pdict.items():
            if not poly.is_valid:
                poly_chk = poly.buffer(0)
            else:
                poly_chk = poly
            try:
                uncovered = poly_chk.exterior.difference(wall_union)
                uncov_len = uncovered.length if not uncovered.is_empty else 0.0
            except Exception:
                uncov_len = 0.0
            if uncov_len > 0.05:
                detail = {
                    "kind": label,
                    "id": pid,
                    "uncovered_length_m": round(uncov_len, 4),
                    "uncovered_wkt": uncovered.wkt if hasattr(uncovered, "wkt") else "",
                }
                envelope_failures.append(detail)
                add_error(
                    "ENVELOPE_CLOSED",
                    f"Wall set does not close {label} '{pid}' boundary (uncovered {uncov_len:.3f} m)",
                    detail,
                )

    audit_checks.append({
        "name": "ENVELOPE_CLOSED",
        "passed": len(envelope_failures) == 0,
        "details": {"failures": envelope_failures},
    })

    # ── 3. OPENING_OVERLAP / OPENING_FITS_WALL / OPENING_CLEARANCE ──
    opening_overlap_failures: List[dict] = []
    opening_fit_failures: List[dict] = []
    opening_clearance_failures: List[dict] = []

    by_wall: Dict[str, List[Tuple[str, str, float, float, float]]] = defaultdict(list)

    def _project_opening(kind: str, op: dict) -> None:
        oid = str(op.get("id", kind))
        wid = op.get("wall_id")
        w = walls_by_id.get(wid) if wid else None
        if not w:
            detail = {"kind": kind, "id": oid, "wall_id": wid}
            opening_fit_failures.append(detail)
            add_error("OPENING_FITS_WALL", f"{kind} '{oid}' references missing wall '{wid}'", detail)
            return
        sx, sy = float(w["start"]["x"]), float(w["start"]["y"])
        ex, ey = float(w["end"]["x"]), float(w["end"]["y"])
        dx, dy = ex - sx, ey - sy
        L = math.hypot(dx, dy)
        if L < 1e-6:
            return
        pos = op.get("position", {})
        rx, ry = float(pos.get("x", 0.0)) - sx, float(pos.get("y", 0.0)) - sy
        perp = abs(rx * dy - ry * dx) / L
        t = (rx * dx + ry * dy) / L
        width = float(op.get("width", 0.9))
        a = t - width / 2.0
        b = t + width / 2.0

        if perp > 0.05:
            detail = {"kind": kind, "id": oid, "wall_id": wid, "offset_m": round(perp, 4)}
            opening_fit_failures.append(detail)
            add_error("OPENING_FITS_WALL", f"{kind} '{oid}' is {perp:.3f} m off wall '{wid}'", detail)
        if a < -0.01 or b > L + 0.01:
            detail = {"kind": kind, "id": oid, "wall_id": wid, "interval": [round(a, 3), round(b, 3)], "wall_length": round(L, 3)}
            opening_fit_failures.append(detail)
            add_error("OPENING_FITS_WALL", f"{kind} '{oid}' exceeds wall '{wid}' bounds", detail)
        elif a < clearance_m - 0.01 or (L - b) < clearance_m - 0.01:
            # Check wall-end clearance >= 0.30 m
            end_clear = min(a, L - b)
            detail = {
                "kind": kind,
                "id": oid,
                "wall_id": wid,
                "end_clearance_m": round(end_clear, 3),
                "required_m": clearance_m,
            }
            opening_clearance_failures.append(detail)
            add_error(
                "OPENING_CLEARANCE",
                f"{kind} '{oid}' on '{wid}' end clearance {end_clear:.2f} m < {clearance_m:.2f} m",
                detail,
            )

        by_wall[wid].append((kind, oid, a, b, width))

    for d in doors_raw:
        _project_opening("door", d)
    for e in entrances_raw:
        _project_opening("entrance", e)
    for win in windows_raw:
        _project_opening("window", win)

    for wid, ops in by_wall.items():
        for op1, op2 in itertools.combinations(ops, 2):
            ov = min(op1[3], op2[3]) - max(op1[2], op2[2])
            if ov > 0.01:
                detail = {
                    "wall_id": wid,
                    "opening_a": op1[1],
                    "opening_b": op2[1],
                    "overlap_m": round(ov, 2),
                }
                opening_overlap_failures.append(detail)
                add_error(
                    "OPENING_OVERLAP",
                    f"Wall '{wid}': {op1[1]} x {op2[1]} overlap by {ov:.2f} m",
                    detail,
                )
            else:
                gap = max(op1[2], op2[2]) - min(op1[3], op2[3])
                if gap < clearance_m - 0.01:
                    detail = {
                        "wall_id": wid,
                        "opening_a": op1[1],
                        "opening_b": op2[1],
                        "gap_m": round(gap, 2),
                        "required_m": clearance_m,
                    }
                    opening_clearance_failures.append(detail)
                    add_error(
                        "OPENING_CLEARANCE",
                        f"Wall '{wid}': {op1[1]} x {op2[1]} gap {gap:.2f} m < {clearance_m:.2f} m",
                        detail,
                    )

    audit_checks.append({
        "name": "OPENING_OVERLAP",
        "passed": len(opening_overlap_failures) == 0,
        "details": {"failures": opening_overlap_failures},
    })
    audit_checks.append({
        "name": "OPENING_FITS_WALL",
        "passed": len(opening_fit_failures) == 0,
        "details": {"failures": opening_fit_failures},
    })
    audit_checks.append({
        "name": "OPENING_CLEARANCE",
        "passed": len(opening_clearance_failures) == 0,
        "details": {"failures": opening_clearance_failures},
    })

    # ── Build Permitted Door Adjacency Graph ──────────────────
    adj: Dict[str, Set[str]] = defaultdict(set)
    forbidden_doors_found: List[dict] = []
    forbidden_toilet_doors: List[dict] = []

    for d in doors_raw:
        u = d.get("from_room")
        v = d.get("to_room")
        if not u or not v:
            continue
        tu = room_types.get(u, "").lower()
        tv = room_types.get(v, "").lower()
        if frozenset((tu, tv)) in FORBIDDEN_DOOR_PAIRS:
            detail = {"door_id": d.get("id"), "from": u, "to": v, "types": [tu, tv]}
            forbidden_doors_found.append(detail)
            if tu in TOILET_TYPES or tv in TOILET_TYPES:
                forbidden_toilet_doors.append(detail)
            continue
        adj[u].add(v)
        adj[v].add(u)

    def _bfs(start: str, stop_fn: Optional[Callable[[str], bool]] = None) -> Dict[str, int]:
        dist: Dict[str, int] = {start: 0}
        q = deque([start])
        while q:
            curr = q.popleft()
            if curr != start and stop_fn and stop_fn(curr):
                continue
            for nbr in adj.get(curr, set()):
                if nbr not in dist:
                    dist[nbr] = dist[curr] + 1
                    q.append(nbr)
        return dist

    # ── 4. TOILET_ACCESS ──────────────────────────────────────
    toilet_failures: List[dict] = []
    toilets = [rid for rid, t in room_types.items() if t in TOILET_TYPES]
    bedrooms = [rid for rid, t in room_types.items() if t in BEDROOM_TYPES]

    for fd in forbidden_toilet_doors:
        toilet_failures.append({"code": "FORBIDDEN_TOILET_DOOR", **fd})
        add_error(
            "TOILET_ACCESS",
            f"Forbidden toilet door {fd['door_id']}: {fd['from']} <-> {fd['to']}",
            fd,
        )

    if toilets:
        # (a) Every bedroom must have an attached toilet (master mandatory directly;
        #     other bedrooms directly attached or reachable via passage without crossing another bedroom)
        for bid in bedrooms:
            btype = room_types[bid]
            direct_toilets = [nbr for nbr in adj.get(bid, set()) if room_types.get(nbr) in TOILET_TYPES]
            if btype == "master_bedroom" and not direct_toilets:
                detail = {"room_id": bid, "reason": "master_bedroom lacks direct attached toilet"}
                toilet_failures.append({"code": "BEDROOM_NO_TOILET", **detail})
                add_error("BEDROOM_NO_TOILET", f"Master bedroom '{bid}' has no direct attached toilet", detail)
                continue

            # Reachable without crossing another bedroom
            reach_no_other_bed = _bfs(
                bid,
                stop_fn=lambda n, self_b=bid: room_types.get(n) in BEDROOM_TYPES and n != self_b,
            )
            # Only count attached (direct) or via passage/corridor (not crossing living if avoidable,
            # wait: must NOT cross another bedroom or public living? Let's check!)
            # Actually: if bedrooms >= 2, reaching toilet by walking through living_0 is NOT "attached or via passage"!
            if len(bedrooms) >= 2:
                reach_priv = _bfs(
                    bid,
                    stop_fn=lambda n, self_b=bid: (
                        room_types.get(n) not in (TOILET_TYPES | {"corridor", "passage"})
                        and n != self_b
                    ),
                )
                has_t = any(t in reach_priv for t in toilets)
            else:
                has_t = any(t in reach_no_other_bed for t in toilets)

            if not has_t:
                detail = {"room_id": bid}
                toilet_failures.append({"code": "BEDROOM_NO_TOILET", **detail})
                add_error(
                    "BEDROOM_NO_TOILET",
                    f"Bedroom '{bid}' has no attached or passage-accessible toilet",
                    detail,
                )

        # (b) At least one common toilet reachable from living/dining/passage without crossing a bedroom
        public_anchors = [
            rid for rid, t in room_types.items()
            if t in ("living", "dining", "passage", "corridor", "foyer")
        ]
        common_toilets_found: Set[str] = set()
        for anchor in public_anchors:
            reach_pub = _bfs(anchor, stop_fn=lambda n: room_types.get(n) in BEDROOM_TYPES)
            for t in toilets:
                if t in reach_pub:
                    common_toilets_found.add(t)

        if not common_toilets_found and not level:
            detail = {"toilets": toilets, "doors": [(d["id"], d["from_room"], d["to_room"]) for d in doors_raw]}
            toilet_failures.append({"code": "NO_COMMON_TOILET", **detail})
            add_error(
                "NO_COMMON_TOILET",
                "No common toilet reachable from living/dining/passage without crossing a bedroom",
                detail,
            )

    audit_checks.append({
        "name": "TOILET_ACCESS",
        "passed": len(toilet_failures) == 0,
        "details": {"failures": toilet_failures},
    })

    # ── 5. CIRCULATION ────────────────────────────────────────
    circ_failures: List[dict] = []
    if forbidden_doors_found:
        for fd in forbidden_doors_found:
            if fd not in forbidden_toilet_doors:
                circ_failures.append({"code": "FORBIDDEN_DOOR", **fd})
                add_error("CIRCULATION", f"Forbidden door {fd['door_id']}: {fd['from']} <-> {fd['to']}", fd)

    if level or len(entrances_raw) == 1:
        er = candidate.get("arrival") if level else entrances_raw[0].get("room_id")
        if level and er not in room_types:
            detail = {"arrival": er}
            circ_failures.append({"code": "NO_STAIR", **detail})
            add_error("CIRCULATION", "A floor above the ground needs the staircase to arrive on it", detail)
        if er and er in room_types:
            dist_map = _bfs(er)
            expected_nodes = {nid for nid, t in room_types.items() if t != "parking"}
            unreached = sorted(expected_nodes - set(dist_map.keys()))
            if unreached:
                detail = {"unreachable": unreached}
                circ_failures.append({"code": "UNREACHABLE", **detail})
                add_error("CIRCULATION", f"Unreachable rooms from entrance '{er}': {unreached}", detail)

            if len(bedrooms) >= 2:
                for bid in bedrooms:
                    hops = dist_map.get(bid)
                    if hops is not None and hops < 2:
                        detail = {"room_id": bid, "hops": hops, "min_hops": 2}
                        circ_failures.append({"code": "PRIVACY_DEPTH", **detail})
                        add_error(
                            "CIRCULATION",
                            f"Bedroom '{bid}' is only {hops} hop(s) from entrance (need >= 2 via passage/lobby)",
                            detail,
                        )
    else:
        detail = {"entrance_count": len(entrances_raw)}
        circ_failures.append({"code": "NO_ENTRANCE", **detail})
        add_error("CIRCULATION", f"Expected 1 entrance for circulation, found {len(entrances_raw)}", detail)

    audit_checks.append({
        "name": "CIRCULATION",
        "passed": len(circ_failures) == 0,
        "details": {"failures": circ_failures},
    })

    # ── 6. ROOM_SIZE ──────────────────────────────────────────
    size_failures: List[dict] = []
    for sid, poly in all_space_polys.items():
        stype = room_types.get(sid, "")
        if stype in TOILET_TYPES:
            # Distinguish attached vs common toilet
            nbrs = adj.get(sid, set())
            has_bed_door = any(room_types.get(n) in BEDROOM_TYPES for n in nbrs)
            has_pub_door = any(room_types.get(n) in ("living", "corridor", "passage", "foyer", "dining") for n in nbrs)
            if has_bed_door and not has_pub_door:
                spec = prog.get("attached_toilet", prog["toilet"])
            elif has_pub_door and not has_bed_door:
                spec = prog.get("common_toilet", prog["toilet"])
            else:
                spec = prog["toilet"]
        else:
            spec = prog.get(stype)
        variant = variants.get(sid)
        if variant:
            spec = VARIANT_PROGRAM_SPECS[variant]

        if spec:
            min_a = spec.get("min", 0.0)
            max_a = spec.get("max", float("inf"))
            if poly.area < min_a - 0.05 or poly.area > max_a + 0.05:
                detail = {
                    "room_id": sid,
                    "type": stype,
                    "area_sqm": round(poly.area, 2),
                    "min_sqm": min_a,
                    "max_sqm": max_a,
                }
                size_failures.append({"code": "ROOM_SIZE", **detail})
                add_error(
                    "ROOM_SIZE",
                    f"Room '{sid}' ({stype}) area {poly.area:.1f} m2 outside [{min_a}, {max_a}] m2",
                    detail,
                )

            mw, _ml, ar = _mrr_dims(poly)
            dia = _inscribed_diameter(poly)
            if stype in HABITABLE_TYPES or stype == "kitchen":
                min_w_req = spec.get("min_width", 2.0)
                if stype == "living":
                    # Clear width >= 3.0 m
                    if min(mw, dia) < 3.0 - 0.05:
                        detail = {"room_id": sid, "type": stype, "clear_width_m": round(min(mw, dia), 3), "required_m": 3.0}
                        size_failures.append({"code": "ROOM_DIMENSION_MINIMUM", **detail})
                        add_error("ROOM_DIMENSION_MINIMUM", f"Living '{sid}' clear width {min(mw, dia):.2f} m < 3.0 m", detail)
                elif stype in LIGHT_REQUIRED_TYPES:
                    if dia < 2.4 - 0.05 or mw < min_w_req - 0.05:
                        detail = {"room_id": sid, "type": stype, "inscribed_dia_m": round(dia, 3), "min_width_m": round(mw, 3)}
                        size_failures.append({"code": "ROOM_DIMENSION_MINIMUM", **detail})
                        add_error("ROOM_DIMENSION_MINIMUM", f"Room '{sid}' ({stype}) below minimum dimension/inscribed 2.4m", detail)

                max_ar_req = spec.get("max_aspect", 2.5)
                if stype in HABITABLE_TYPES and ar > max_ar_req + 0.05:
                    detail = {"room_id": sid, "type": stype, "aspect_ratio": round(ar, 2), "max_aspect": max_ar_req}
                    size_failures.append({"code": "ROOM_ASPECT_RATIO", **detail})
                    add_error("ROOM_ASPECT_RATIO", f"Room '{sid}' ({stype}) aspect {ar:.2f} > {max_ar_req}", detail)

    audit_checks.append({
        "name": "ROOM_SIZE",
        "passed": len(size_failures) == 0,
        "details": {"failures": size_failures},
    })

    # ── 7. LIGHT ──────────────────────────────────────────────
    light_failures: List[dict] = []
    win_area_by_room: Dict[str, float] = defaultdict(float)
    win_count_by_room: Dict[str, int] = defaultdict(int)
    # Also compute valid (non-overlapping with entrance/doors) window area
    valid_win_area_by_room: Dict[str, float] = defaultdict(float)

    overlapping_opening_ids: Set[str] = set()
    for wid, ops in by_wall.items():
        for op1, op2 in itertools.combinations(ops, 2):
            ov = min(op1[3], op2[3]) - max(op1[2], op2[2])
            if ov > 0.01:
                if op1[0] == "window":
                    overlapping_opening_ids.add(op1[1])
                if op2[0] == "window":
                    overlapping_opening_ids.add(op2[1])

    for win in windows_raw:
        rid = win.get("room_id")
        if not rid:
            continue
        area_w = float(win.get("area_sqm", 0.0))
        if win.get("type") != "ventilation":
            win_area_by_room[rid] += area_w
            if win.get("id") not in overlapping_opening_ids:
                valid_win_area_by_room[rid] += area_w
        win_count_by_room[rid] += 1

    ext_ring = buildable_poly.exterior.buffer(0.08) if buildable_poly else None

    for rid, poly in room_polys.items():
        rtype = room_types.get(rid, "")
        ext_frontage = 0.0
        if ext_ring is not None:
            try:
                ext_frontage = poly.exterior.intersection(ext_ring).length
            except Exception:
                ext_frontage = 0.0

        if rtype in LIGHT_REQUIRED_TYPES:
            if ext_frontage < 1.8 - 0.05:
                detail = {"room_id": rid, "type": rtype, "exterior_frontage_m": round(ext_frontage, 3), "required_m": 1.8}
                light_failures.append(detail)
                add_error("LIGHT", f"Habitable '{rid}' exterior frontage {ext_frontage:.2f} m < 1.80 m", detail)

            pct_raw = (win_area_by_room[rid] / poly.area * 100.0) if poly.area > 0 else 0.0
            pct_valid = (valid_win_area_by_room[rid] / poly.area * 100.0) if poly.area > 0 else 0.0
            if pct_raw < 12.0 - 0.05 or pct_valid < 10.0 - 0.05:
                detail = {
                    "room_id": rid,
                    "type": rtype,
                    "window_pct": round(pct_raw, 2),
                    "valid_window_pct": round(pct_valid, 2),
                    "required_pct": 12.0,
                }
                light_failures.append(detail)
                add_error(
                    "LIGHT",
                    f"Habitable '{rid}' window area {pct_raw:.1f}% (after clearances {pct_valid:.1f}%) < 12.0%",
                    detail,
                )
        elif rtype == "kitchen":
            if ext_frontage < 0.8:
                detail = {"room_id": rid, "type": rtype, "exterior_frontage_m": round(ext_frontage, 3)}
                light_failures.append(detail)
                add_error("LIGHT", f"Kitchen '{rid}' lacks exterior wall ({ext_frontage:.2f} m)", detail)
            pct_raw = (win_area_by_room[rid] / poly.area * 100.0) if poly.area > 0 else 0.0
            if pct_raw < 10.0 - 0.05:
                detail = {"room_id": rid, "type": rtype, "window_pct": round(pct_raw, 2), "required_pct": 10.0}
                light_failures.append(detail)
                add_error("LIGHT", f"Kitchen '{rid}' window area {pct_raw:.1f}% < 10.0%", detail)
        elif rtype in TOILET_TYPES:
            rdict = room_map.get(rid, {})
            has_vent = (
                win_count_by_room[rid] > 0
                or bool(rdict.get("ventilation_shaft", False))
                or bool(rdict.get("mechanical_ventilation", False))
            )
            if not has_vent:
                detail = {"room_id": rid, "type": rtype}
                light_failures.append(detail)
                add_error("LIGHT", f"Toilet '{rid}' has no window or ventilation shaft", detail)

    audit_checks.append({
        "name": "LIGHT",
        "passed": len(light_failures) == 0,
        "details": {"failures": light_failures},
    })

    # ── 8. ENTRANCE ───────────────────────────────────────────
    entrance_failures: List[dict] = []
    if level:
        if entrances_raw:
            detail = {"count": len(entrances_raw)}
            entrance_failures.append(detail)
            add_error("ENTRANCE", "A floor above the ground has no front door", detail)
    elif len(entrances_raw) != 1:
        detail = {"count": len(entrances_raw)}
        entrance_failures.append(detail)
        add_error("ENTRANCE", f"Expected 1 entrance, found {len(entrances_raw)}", detail)
    else:
        ent = entrances_raw[0]
        er = ent.get("room_id", "")
        ert = room_types.get(er, "")
        if ert not in ENTRANCE_ELIGIBLE_TYPES:
            detail = {"room_id": er, "room_type": ert, "allowed": sorted(ENTRANCE_ELIGIBLE_TYPES)}
            entrance_failures.append(detail)
            add_error("ENTRANCE", f"Entrance opens into '{ert}' ({er}), must be living/foyer/passage", detail)

        wid = ent.get("wall_id")
        w = walls_by_id.get(wid) if wid else None
        if not w:
            detail = {"wall_id": wid}
            entrance_failures.append(detail)
            add_error("ENTRANCE", f"Entrance host wall '{wid}' not found", detail)
        elif buildable_poly is not None:
            w_line = LineString([
                (float(w["start"]["x"]), float(w["start"]["y"])),
                (float(w["end"]["x"]), float(w["end"]["y"])),
            ])
            porch = ent.get("from_room")
            if porch:
                problem = _porch_door_problem(ent, w_line, all_space_polys.get(porch), all_space_polys.get(er),
                                              room_types.get(porch, ""), buildable_poly, plot_facing)
                if problem:
                    detail = {"wall_id": wid, "from_room": porch, "problem": problem}
                    entrance_failures.append(detail)
                    add_error("ENTRANCE", f"Entrance from '{porch}' {problem}", detail)
                true_bearing = _outward_normal_bearing(w_line, all_space_polys.get(er) or buildable_poly)
            else:
                # Check host wall lies on buildable exterior
                if w_line.distance(buildable_poly.exterior) > 0.1 or w.get("type") != "exterior":
                    detail = {"wall_id": wid, "wall_type": w.get("type")}
                    entrance_failures.append(detail)
                    add_error("ENTRANCE", f"Entrance wall '{wid}' is not on exterior boundary", detail)

                # Check true outward normal bearing vs direction and road side
                true_bearing = _outward_normal_bearing(w_line, buildable_poly)
            facing_map = {"north": 0.0, "east": 90.0, "south": 180.0, "west": 270.0}
            side_offset = {"front": 0.0, "right": 90.0, "back": 180.0, "left": 270.0}
            target_road_bearing = (
                facing_map.get(plot_facing, 0.0) + side_offset.get(str(ent.get("side", "front")).lower(), 0.0)
            ) % 360.0

            if not porch and _angle_diff_deg(true_bearing, target_road_bearing) > 65.0:
                detail = {
                    "wall_id": wid,
                    "wall_normal_deg": round(true_bearing, 1),
                    "expected_road_deg": target_road_bearing,
                }
                entrance_failures.append(detail)
                add_error(
                    "ENTRANCE",
                    f"Entrance wall '{wid}' normal {true_bearing:.0f}deg does not face road side (~{target_road_bearing:.0f}deg)",
                    detail,
                )

            dir_str = str(ent.get("direction", "")).replace("deg", "").strip()
            try:
                reported_deg = float(dir_str) % 360.0
            except ValueError:
                reported_deg = None

            if reported_deg is None or _angle_diff_deg(reported_deg, true_bearing) > 5.0:
                detail = {
                    "wall_id": wid,
                    "reported_direction": ent.get("direction"),
                    "expected_normal_deg": round(true_bearing, 1),
                }
                entrance_failures.append(detail)
                add_error(
                    "ENTRANCE",
                    f"Entrance direction '{ent.get('direction')}' wrong for wall '{wid}' (true outward normal {true_bearing:.0f}deg)",
                    detail,
                )

    audit_checks.append({
        "name": "ENTRANCE",
        "passed": len(entrance_failures) == 0,
        "details": {"failures": entrance_failures},
    })

    # ── 9. AREA_ACCOUNTING ────────────────────────────────────
    acct_failures: List[dict] = []
    carpet_sum = sum(float(r.get("carpet_area_sqm", 0.0)) for r in rooms_raw)
    meas_carpet = float(measurements.get("carpet_area_sqm", 0.0))
    if abs(carpet_sum - meas_carpet) > area_tol:
        detail = {"room_carpet_sum": round(carpet_sum, 4), "measurements_carpet": round(meas_carpet, 4)}
        acct_failures.append(detail)
        add_error(
            "AREA_ACCOUNTING",
            f"Sum(room carpet) {carpet_sum:.3f} != measurements.carpet {meas_carpet:.3f}",
            detail,
        )

    wf_sum = sum(float(r.get("wall_footprint_area_sqm", 0.0)) for r in rooms_raw) + sum(
        float(c.get("wall_footprint_area_sqm", 0.0)) for c in corridors_raw
    )
    meas_wf = float(measurements.get("total_wall_footprint_area_sqm", 0.0))
    if abs(wf_sum - meas_wf) > area_tol:
        detail = {"room_wf_sum": round(wf_sum, 4), "measurements_wf": round(meas_wf, 4)}
        acct_failures.append(detail)
        add_error(
            "AREA_ACCOUNTING",
            f"Sum(wall_footprint) {wf_sum:.3f} != total_wall_footprint_area_sqm {meas_wf:.3f}",
            detail,
        )

    floor_area = float(measurements.get("floor_area_sqm", 0.0) or measurements.get("built_up_area_sqm", 0.0))
    corr_area_total = sum(p.area for p in corr_polys.values())
    if floor_area > 0 and corr_area_total > 0.10 * floor_area + area_tol:
        detail = {"corridor_area_sqm": round(corr_area_total, 3), "floor_area_sqm": round(floor_area, 3)}
        acct_failures.append(detail)
        add_error(
            "AREA_ACCOUNTING",
            f"Corridor area {corr_area_total:.2f} m2 > 10% of floor area ({0.10 * floor_area:.2f} m2)",
            detail,
        )
    for cid, cpoly in corr_polys.items():
        dia = _inscribed_diameter(cpoly)
        if dia < 1.0 - 0.02:
            detail = {"corridor_id": cid, "width_m": round(dia, 3), "required_m": 1.0}
            acct_failures.append(detail)
            add_error("AREA_ACCOUNTING", f"Corridor '{cid}' inscribed width {dia:.2f} m < 1.0 m", detail)

    audit_checks.append({
        "name": "AREA_ACCOUNTING",
        "passed": len(acct_failures) == 0,
        "details": {"failures": acct_failures},
    })

    # ── 10. ORTHOGONALITY ─────────────────────────────────────
    ortho_failures: List[dict] = []
    ortho_room_scores: List[float] = []
    for rid, poly in room_polys.items():
        rtype = room_types.get(rid, "")
        angs, _ = _interior_angles(poly)
        if not angs:
            continue
        non_ortho = [a for _, a in angs if not (75.0 <= a <= 105.0)]
        ortho_room_scores.append(1.0 if not non_ortho else max(0.0, 1.0 - len(non_ortho) / len(angs)))

        if rtype in LIGHT_REQUIRED_TYPES:
            # Count oblique walls: edges whose orientation deviates >15 deg from dominant orthogonal frame
            coords = list(poly.exterior.coords)
            edges = []
            for i in range(len(coords) - 1):
                dx = coords[i + 1][0] - coords[i][0]
                dy = coords[i + 1][1] - coords[i][1]
                L = math.hypot(dx, dy)
                if L >= 0.05:
                    middle = Point(coords[i][0] + 0.5 * dx, coords[i][1] + 0.5 * dy)
                    on_outline = buildable_poly is not None and buildable_poly.exterior.distance(middle) < 0.05
                    edges.append((L, math.degrees(math.atan2(dy, dx)) % 90.0, on_outline))
            if edges:
                # Dominant angle mod 90: the direction most of the wall length follows.
                # (The longest single wall may be the slanted one.)
                def _off(a: float, b: float) -> float:
                    return min(abs(a - b), 90.0 - abs(a - b))

                dom_ang = max(
                    edges,
                    key=lambda e: (round(sum(o[0] for o in edges if _off(o[1], e[1]) <= 2.0), 3), e[0]),
                )[1]
                oblique_edges = [
                    e for e in edges
                    if _off(e[1], dom_ang) > 15.0
                ]
                too_acute = [a for _, a in angs if a < 60.0 - 0.1]
                # The house may follow the plot: two slanted walls are fine when they are
                # the plot's own outline, inside the house one is the limit.
                inside_oblique = [e for e in oblique_edges if not e[2]]
                if len(inside_oblique) > 1 or len(oblique_edges) > 2 or too_acute:
                    detail = {
                        "room_id": rid,
                        "type": rtype,
                        "oblique_wall_count": len(oblique_edges),
                        "min_angle_deg": round(min(a for _, a in angs), 1),
                    }
                    ortho_failures.append(detail)
                    add_error(
                        "ORTHOGONALITY",
                        f"Habitable room '{rid}' has {len(oblique_edges)} oblique wall(s) / min angle {detail['min_angle_deg']} deg",
                        detail,
                    )

    orthogonality_ratio = round(sum(ortho_room_scores) / len(ortho_room_scores), 4) if ortho_room_scores else 1.0
    audit_checks.append({
        "name": "ORTHOGONALITY",
        "passed": len(ortho_failures) == 0,
        "details": {"orthogonality_ratio": orthogonality_ratio, "failures": ortho_failures},
    })

    # ──────────────────────────────────────────────────────────────
    # FURNITURE_FIT: pieces stand on clear floor, apart from each other and clear of doors
    # ──────────────────────────────────────────────────────────────
    if candidate.get("furniture") is not None:
        furniture_failures: List[Dict[str, Any]] = []
        placed: Dict[str, List[Tuple[str, Polygon]]] = defaultdict(list)
        for item in candidate["furniture"]:
            room, shape = room_map.get(item["room_id"]), _to_poly(item["polygon"])
            floor = _to_poly((room or {}).get("carpet_polygon") or [])
            if room is None or shape is None or floor is None or shape.difference(floor.buffer(0.01)).area > 0.005:
                furniture_failures.append({"id": item["id"], "problem": "not on the clear floor of its room"})
                continue
            for other_id, other in placed[item["room_id"]]:
                if shape.intersection(other).area > 0.005:
                    furniture_failures.append({"id": item["id"], "problem": f"overlaps {other_id}"})
            placed[item["room_id"]].append((item["id"], shape))
            if item["type"] in ("car", "stairs"):
                continue            # reached through their own opening
            for door in [*doors_raw, *entrances_raw]:
                if item["room_id"] not in (door.get("from_room"), door.get("to_room"), door.get("room_id")):
                    continue
                if item["type"] == "bike" and door.get("type") == "shutter":
                    continue        # they stand just inside the gate they are ridden through
                way_in = Point(door["position"]["x"], door["position"]["y"]).buffer(0.45 * float(door["width"]))
                if shape.intersection(way_in).area > 0.005:
                    furniture_failures.append({"id": item["id"], "problem": f"blocks door {door.get('id')}"})
        for failure in furniture_failures:
            add_error("FURNITURE_FIT", f"Furniture '{failure['id']}' {failure['problem']}", failure)
        standing = {(i["room_id"], i["type"]) for i in candidate["furniture"]}
        without = [
            {"room_id": rid, "type": needed}
            for rid, room in room_map.items()
            for needed in (("bike",) if variants.get(rid) == TWO_WHEELER else ESSENTIAL_FURNITURE.get(str(room.get("type", "")).lower(), ()))
            if (rid, needed) not in standing
        ]
        audit_checks.append({
            "name": "FURNITURE_FIT",
            "passed": not furniture_failures and not without,
            "details": {"failures": furniture_failures, "without": without},
        })

    passed_count = sum(1 for c in audit_checks if c["passed"])
    constraint_compliance = round(passed_count / len(audit_checks), 4) if audit_checks else 1.0

    return {
        "passed": len(errors) == 0,
        "audit_checks": audit_checks,
        "errors": errors,
        "warnings": warnings,
        "constraint_compliance": constraint_compliance,
        "orthogonality_ratio": orthogonality_ratio,
    }

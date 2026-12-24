"""
Walls as they are drawn: closed outlines with the openings cut out.

``walls`` describes every wall by its centre line, one piece per pair of rooms,
which is right for measuring but leaves notches and overlaps at the corners when
each piece is drawn on its own.  Here all pieces are joined first.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Dict, Iterable, List, Sequence, Tuple

from shapely.geometry import LineString, MultiLineString, Point, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import linemerge, unary_union

MITRE_LIMIT = 3.0
MIN_PIECE_M2 = 1e-3
SAME_CORNER_M = 0.005


def _polygons(geometry: BaseGeometry) -> List[Polygon]:
    parts = [geometry] if isinstance(geometry, Polygon) else getattr(geometry, "geoms", [])
    return [p for p in parts if isinstance(p, Polygon) and p.area > MIN_PIECE_M2]


def _band(lines: List[LineString], thickness: float) -> BaseGeometry:
    """All walls of one thickness as one area, with sharp corners and closed junctions."""
    if not lines:
        return Polygon()
    ends: Dict[Tuple[float, float], int] = defaultdict(int)
    for line in lines:
        for x, y in (line.coords[0], line.coords[-1]):
            ends[(round(x, 3), round(y, 3))] += 1
    merged = linemerge(MultiLineString(lines)) if len(lines) > 1 else lines[0]
    runs = [merged] if isinstance(merged, LineString) else list(merged.geoms)
    half = 0.5 * thickness
    areas = [run.buffer(half, cap_style=2, join_style=2, mitre_limit=MITRE_LIMIT) for run in runs]
    areas += [Point(at).buffer(half) for at, n in ends.items() if n > 2]       # where three or more walls meet
    return unary_union(areas)


def _joined(walls: Sequence[dict]) -> List[LineString]:
    """Centre lines whose ends are exactly the same point where walls meet.

    Pieces of one straight wall are measured from different rooms, so their ends can
    be a rounding error apart, which would show as a hairline gap in the wall.
    """
    corners: List[Tuple[float, float]] = []

    def corner(point: dict) -> Tuple[float, float]:
        at = (point["x"], point["y"])
        near = min(corners, key=lambda c: math.dist(c, at), default=None)
        if near is not None and math.dist(near, at) <= SAME_CORNER_M:
            return near
        corners.append(at)
        return at

    return [LineString([corner(w["start"]), corner(w["end"])]) for w in walls]


def _cut(opening: dict, wall: dict) -> Polygon:
    """The hole an opening makes in its wall."""
    ax, ay, bx, by = wall["start"]["x"], wall["start"]["y"], wall["end"]["x"], wall["end"]["y"]
    length = math.hypot(bx - ax, by - ay)
    ux, uy = (bx - ax) / length, (by - ay) / length
    at = (opening["position"]["x"] - ax) * ux + (opening["position"]["y"] - ay) * uy      # on the centre line
    half = 0.5 * float(opening["width"])
    line = LineString([(ax + (at + s * half) * ux, ay + (at + s * half) * uy) for s in (-1.0, 1.0)])
    return line.buffer(0.5 * float(wall["thickness"]) + 0.02, cap_style=2)


def wall_outlines(walls: Sequence[dict], openings: Iterable[dict]) -> List[dict]:
    """``[{"type", "boundary", "holes"}]``: exterior walls, then interior ones up to their inner face."""
    by_id = {w["id"]: w for w in walls}
    groups: Dict[Tuple[str, float], List[LineString]] = defaultdict(list)
    for wall, line in zip(walls, _joined(walls)):
        if line.length > 1e-6:
            groups[(wall["type"], float(wall["thickness"]))].append(line)
    holes = unary_union([_cut(o, by_id[o["wall_id"]]) for o in openings if o.get("wall_id") in by_id])
    out: List[dict] = []
    drawn: BaseGeometry = Polygon()
    for kind in ("exterior", "interior"):
        area = unary_union([_band(lines, thickness) for (k, thickness), lines in sorted(groups.items()) if k == kind])
        visible = area.difference(unary_union([drawn, holes]))
        drawn = area
        for part in _polygons(visible):
            out.append({
                "type": kind,
                "boundary": _ring(part.exterior.coords),
                "holes": [_ring(ring.coords) for ring in part.interiors],
            })
    return out


def _ring(coords: Iterable[Tuple[float, float]]) -> List[dict]:
    return [{"x": round(c[0], 4), "y": round(c[1], 4)} for c in list(coords)[:-1]]

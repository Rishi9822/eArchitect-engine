"""
Road-aligned (u, v) coordinate frame.

Architects draw a plan relative to the street: the front of the house faces
the road and every wall runs parallel or perpendicular to it.  To do the same
on an arbitrarily rotated, irregular plot we work in a local frame where

    * ``v`` points INWARD from the primary road edge (front -> rear), and
    * ``u`` runs ALONG the road edge,

solve the plan with axis-aligned rectangles, then rotate the result back.
The transforms are exact inverses of each other (orthonormal basis).
"""
from __future__ import annotations

import math
from typing import List, Optional, Tuple

from shapely.affinity import affine_transform
from shapely.geometry import LineString, Point, Polygon

from .entrance import _road_side_boundary

Vec = Tuple[float, float]
Frame = Tuple[Vec, Vec, Vec]  # (origin, u_hat, v_hat)

_MIN_ROAD_SEGMENT_M = 0.5
_PROBE_M = 0.1


def road_frame(
    inner_polygon: Polygon,
    facing: str = "north",
    road_side: str = "front",
) -> Frame:
    """
    Return ``(origin, u_hat, v_hat)`` for ``inner_polygon``.

    The longest straight segment of the road-facing boundary defines the
    frame.  If the road side has no usable edge, the longest edge of the
    minimum rotated rectangle is used instead.
    """
    cx, cy = inner_polygon.centroid.x, inner_polygon.centroid.y
    road_boundary = _road_side_boundary(inner_polygon, road_side, facing)

    best_seg: Optional[LineString] = None
    if road_boundary is not None and not road_boundary.is_empty:
        geoms = list(road_boundary.geoms) if hasattr(road_boundary, "geoms") else [road_boundary]
        segments: List[LineString] = []
        for geom in geoms:
            pts = list(geom.coords)
            for i in range(len(pts) - 1):
                seg = LineString([pts[i], pts[i + 1]])
                if seg.length >= _MIN_ROAD_SEGMENT_M:
                    segments.append(seg)
        if segments:
            best_seg = max(segments, key=lambda s: s.length)

    if best_seg is None:
        coords = list(inner_polygon.minimum_rotated_rectangle.exterior.coords)
        best_seg = max(
            (LineString([coords[i], coords[i + 1]]) for i in range(len(coords) - 1)),
            key=lambda s: s.length,
        )

    c0, c1 = best_seg.coords[0], best_seg.coords[-1]
    dx, dy = c1[0] - c0[0], c1[1] - c0[1]
    length = math.hypot(dx, dy)
    if length < 1e-6:
        return (cx, cy), (1.0, 0.0), (0.0, 1.0)

    tx, ty = dx / length, dy / length
    n1 = (-ty, tx)
    n2 = (ty, -tx)
    mx, my = (c0[0] + c1[0]) / 2.0, (c0[1] + c1[1]) / 2.0
    probe = Point(mx + _PROBE_M * n1[0], my + _PROBE_M * n1[1])
    v_hat = n1 if inner_polygon.contains(probe) else n2
    u_hat = (v_hat[1], -v_hat[0])
    return (cx, cy), u_hat, v_hat


def to_uv(geom, origin: Vec, u_hat: Vec, v_hat: Vec):
    """Transform world (x, y) geometry into the road-aligned (u, v) frame."""
    ox, oy = origin
    ux, uy = u_hat
    vx, vy = v_hat
    return affine_transform(geom, [ux, uy, vx, vy, -(ux * ox + uy * oy), -(vx * ox + vy * oy)])


def to_xy(geom, origin: Vec, u_hat: Vec, v_hat: Vec):
    """Inverse of :func:`to_uv`."""
    ox, oy = origin
    ux, uy = u_hat
    vx, vy = v_hat
    return affine_transform(geom, [ux, vx, uy, vy, ox, oy])


def horizontal_intervals(poly: Polygon, v_val: float) -> List[Tuple[float, float]]:
    """Return the ``(u_min, u_max)`` intervals of ``poly`` along the line ``v = v_val``."""
    minx, _, maxx, _ = poly.bounds
    line = LineString([(minx - 1.0, v_val), (maxx + 1.0, v_val)])
    inter = poly.intersection(line)
    if inter.is_empty:
        return []
    geoms = list(inter.geoms) if hasattr(inter, "geoms") else [inter]
    out: List[Tuple[float, float]] = []
    for geom in geoms:
        if isinstance(geom, LineString) and geom.length > 1e-6:
            us = [c[0] for c in geom.coords]
            out.append((min(us), max(us)))
    return sorted(out)

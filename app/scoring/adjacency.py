"""
Room-level adjacency scoring.

Grades a plan against the architectural rules in ``config.ADJACENCY_RELATIONS``
(see ``layout/adjacency_rules.py`` for the semantics): required and preferred
neighbours must share a wall and, once doors exist, a door; rooms that should
not touch (kitchen / toilet, kitchen / bedroom, pooja / toilet, ...) are
penalised.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Set, Tuple

from shapely.geometry import Polygon

from ..geometry.polygon_utils import polygons_share_boundary
from ..layout.adjacency_rules import evaluate_adjacency
from ..layout.doors import _find_shared_wall

logger = logging.getLogger(__name__)



def compute_room_adjacency(
    room_polygons: Dict[str, Polygon],
    room_types: Dict[str, str],
) -> Dict[str, Set[str]]:
    """
    Build room adjacency map from geometric proximity.

    Returns:
        {room_id: set of adjacent room_ids}
    """
    adjacency: Dict[str, Set[str]] = {rid: set() for rid in room_polygons}
    room_ids = list(room_polygons.keys())

    for i in range(len(room_ids)):
        for j in range(i + 1, len(room_ids)):
            id_a, id_b = room_ids[i], room_ids[j]
            if polygons_share_boundary(
                room_polygons[id_a], room_polygons[id_b],
                min_length=0.1,
            ):
                adjacency[id_a].add(id_b)
                adjacency[id_b].add(id_a)

    return adjacency


def score_adjacency(
    room_polygons: Dict[str, Polygon],
    room_types: Dict[str, str],
    zone_polygons: Optional[Dict[str, Polygon]] = None,
    doors: Optional[List[dict]] = None,
    corridors: Optional[List[dict]] = None,
    corridor_polygons: Optional[List[Polygon]] = None,
    return_breakdown: bool = False,
) -> float | Tuple[float, List[Dict[str, Any]]]:
    """
    Score room adjacency against the architectural rules.

    Args:
        room_polygons:     {room_id: Polygon}
        room_types:        {room_id: type_str}
        zone_polygons:     unused (kept for API compatibility)
        doors:             door dicts; when given, required/preferred pairs also need a door
        corridors:         legacy corridor entities (id + polygon)
        corridor_polygons: legacy corridor polygons
        return_breakdown:  also return the per-rule breakdown

    Returns:
        score in [0, 1], or ``(score, breakdown)`` when ``return_breakdown``.
    """
    polys: Dict[str, Polygon] = dict(room_polygons)
    types: Dict[str, str] = {rid: str(t) for rid, t in room_types.items() if rid in polys}

    # legacy corridors are rooms of type "corridor" for the rules
    for idx, corr in enumerate(corridors or []):
        cid = corr.get("id", f"corridor_{idx}")
        poly = corridor_polygons[idx] if corridor_polygons and idx < len(corridor_polygons) else corr.get("polygon")
        if isinstance(poly, list) and len(poly) >= 3:
            poly = Polygon([(p["x"], p["y"]) for p in poly])
        if isinstance(poly, Polygon) and cid not in polys:
            polys[cid] = poly
            types[cid] = "corridor"
    if not corridors and corridor_polygons:
        for idx, poly in enumerate(corridor_polygons):
            polys.setdefault(f"corridor_{idx}", poly)
            types.setdefault(f"corridor_{idx}", "corridor")

    door_pairs: Optional[Set[Tuple[str, str]]] = None
    if doors is not None:
        door_pairs = set()
        for d in doors:
            fr, to = d.get("from_room"), d.get("to_room")
            if fr and to:
                door_pairs.add((fr, to))
                door_pairs.add((to, fr))

    wall_cache: Dict[Tuple[str, str], float] = {}

    def wall(a: str, b: str) -> float:
        key = (a, b) if a < b else (b, a)
        if key not in wall_cache:
            shared = _find_shared_wall(polys[a], polys[b]) if polys[a].distance(polys[b]) <= 0.02 else None
            wall_cache[key] = shared.length if shared is not None else 0.0
        return wall_cache[key]

    connected = None if door_pairs is None else (lambda a, b: (a, b) in door_pairs)
    score, breakdown = evaluate_adjacency(types, wall, connected)
    return (score, breakdown) if return_breakdown else score

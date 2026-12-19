"""
Architectural adjacency evaluation, shared by the planner and the scorer.

The rules live in ``config.ADJACENCY_RELATIONS``.  This module only evaluates
them for a set of rooms, so it knows nothing about polygons: callers pass a
``wall(a, b)`` function returning the length of the wall two rooms share and,
once doors exist, a ``connected(a, b)`` function telling whether a door joins
them.

Semantics
---------
* required / preferred: satisfied when two rooms of the types share a wall long
  enough for a door and (when doors are known) a door joins them.
  "bedroom - toilet" is counted per room: every bedroom that can have an
  attached toilet should have one (at least one toilet always stays common).
* avoid: violated by the share of rooms of the first type that touch a room of
  the second type along a wall of ``AVOID_MIN_WALL_M`` or more.
* score = (earned weight - penalties) / achievable weight, in [0, 1].
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

from ..config import ADJACENCY_RELATIONS

DOOR_WALL_M = 1.5          # 0.9 m door + 2 x 0.3 m clearance
TOILET_DOOR_WALL_M = 1.35  # 0.75 m toilet door + clearance
AVOID_MIN_WALL_M = 1.0     # a shorter shared wall is just a corner touch

WallFn = Callable[[str, str], float]
ConnectedFn = Callable[[str, str], bool]

_BEDROOM_TYPES = ("bedroom", "master_bedroom")
_TOILET_TYPES = ("toilet", "bathroom")


def canonical_type(room_type: str) -> str:
    t = (room_type or "").lower()
    return "corridor" if t == "passage" else t


def _min_wall(a: str, b: str) -> float:
    return TOILET_DOOR_WALL_M if (a in _TOILET_TYPES or b in _TOILET_TYPES) else DOOR_WALL_M


def _toilet_types_for(rel_b: str) -> Tuple[str, ...]:
    return _TOILET_TYPES if rel_b == "toilet" else (rel_b,)


def evaluate_adjacency(
    room_types: Dict[str, str],
    wall: WallFn,
    connected: Optional[ConnectedFn] = None,
) -> Tuple[float, List[Dict[str, Any]]]:
    """Score ``room_types`` against the architectural adjacency rules.

    Returns ``(score, breakdown)``; every breakdown item has ``pair``, ``kind``,
    ``weight``, ``satisfied`` (bool) and ``fraction`` (0..1; for "avoid" rules
    the share of rooms that break the rule).
    """
    by_type: Dict[str, List[str]] = {}
    for rid, t in room_types.items():
        by_type.setdefault(canonical_type(t), []).append(rid)
    n_masters = len(by_type.get("master_bedroom", []))
    n_plain = len(by_type.get("bedroom", []))
    n_toilets = sum(len(by_type.get(t, [])) for t in _TOILET_TYPES)

    def rooms(types: Tuple[str, ...]) -> List[str]:
        return [rid for t in types for rid in by_type.get(t, [])]

    def joined(a: str, b: str, need_door: bool) -> bool:
        if wall(a, b) < _min_wall(canonical_type(room_types[a]), canonical_type(room_types[b])) - 1e-6:
            return False
        return not (need_door and connected is not None and not connected(a, b))

    earned = achievable = penalty = penalty_scale = 0.0
    breakdown: List[Dict[str, Any]] = []

    for rel in ADJACENCY_RELATIONS:
        if rel.unless_present and by_type.get(rel.unless_present):
            continue
        side_a = rooms((rel.a,))
        side_b = rooms(_toilet_types_for(rel.b))
        if not side_a or not side_b:
            continue

        if rel.kind == "avoid":
            touching = [
                a for a in side_a
                if any(b != a and wall(a, b) >= AVOID_MIN_WALL_M for b in side_b)
            ]
            fraction = len(touching) / len(side_a)
            penalty += rel.weight * fraction
            penalty_scale += rel.weight
            breakdown.append({
                "pair": [rel.a, rel.b], "kind": "avoid", "weight": rel.weight,
                "satisfied": not touching, "fraction": round(fraction, 4),
            })
            continue

        if rel.a in _BEDROOM_TYPES and rel.b == "toilet":
            # bedrooms that can have an attached toilet (one toilet stays common)
            if rel.a == "master_bedroom":
                need = min(n_masters, max(0, n_toilets - 1))
            else:
                need = min(n_plain, max(0, n_toilets - 1 - n_masters))
            if need <= 0:
                continue
            have = sum(1 for a in side_a if any(joined(a, b, rel.door) for b in side_b))
            fraction = min(1.0, have / need)
        else:
            fraction = 1.0 if any(
                a != b and joined(a, b, rel.door) for a in side_a for b in side_b
            ) else 0.0

        achievable += rel.weight
        earned += rel.weight * fraction
        breakdown.append({
            "pair": [rel.a, rel.b], "kind": rel.kind, "weight": rel.weight,
            "satisfied": fraction >= 1.0 - 1e-9, "fraction": round(fraction, 4),
        })

    if achievable > 0:
        score = (earned - penalty) / achievable
    elif penalty_scale > 0:
        score = 1.0 - penalty / penalty_scale
    else:
        score = 1.0
    return round(max(0.0, min(1.0, score)), 4), breakdown


def adjacency_quality(
    room_types: Dict[str, str], wall: WallFn,
) -> float:
    """Geometry-only adjacency score (no doors yet), used while planning."""
    return evaluate_adjacency(room_types, wall, None)[0]

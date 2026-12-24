"""
Vastu: which part of the house each room stands in.

An optional preference.  The house is divided into the nine squares of the Vastu
mandala, three by three over its extent along the compass directions, and every
room is rated by the square its middle lies in.  Schools differ in the details;
the table below keeps to placements most of them agree on.

It never overrides a building rule: it only decides between plans that are sound
without it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

Point2 = Tuple[float, float]
Bounds = Tuple[float, float, float, float]

RATING_SCORES = {"ideal": 1.0, "acceptable": 0.65, "avoid": 0.0}
_COLUMNS, _ROWS = ("W", "", "E"), ("S", "", "N")      # x points east, y north


@dataclass(frozen=True)
class VastuRule:
    ideal: Tuple[str, ...]
    avoid: Tuple[str, ...] = ()
    weight: float = 1.0


VASTU_RULES: Dict[str, VastuRule] = {
    "entrance": VastuRule(("N", "E", "NE"), ("SW",), 2.0),
    "kitchen": VastuRule(("SE", "NW"), ("NE", "SW", "N", "C"), 3.0),
    "master_bedroom": VastuRule(("SW", "S"), ("NE", "SE", "C"), 3.0),
    "bedroom": VastuRule(("W", "NW", "S"), ("NE", "SE", "C"), 1.0),
    "pooja": VastuRule(("NE", "E", "N"), ("S", "SW", "SE"), 3.0),
    "living": VastuRule(("N", "E", "NE", "NW"), ("SW",), 1.5),
    "dining": VastuRule(("W", "E", "S"), ("SW",), 1.0),
    "toilet": VastuRule(("NW", "W"), ("NE", "SW", "C"), 2.0),
    "bathroom": VastuRule(("NW", "W"), ("NE", "SW", "C"), 2.0),
    "staircase": VastuRule(("S", "W", "SW"), ("NE", "C"), 2.0),
    "study": VastuRule(("W", "N", "E", "NE"), (), 1.0),
    "store": VastuRule(("SW", "S", "W", "NW"), ("NE",), 0.5),
    "utility": VastuRule(("NW", "SE"), ("NE", "SW"), 0.5),
    "parking": VastuRule(("NW", "SE"), ("SW",), 0.5),
}


def zone_of(point: Point2, house: Bounds) -> str:
    """The square of the mandala ``point`` lies in: ``N``, ``NE`` ... or ``C`` for the centre."""
    def third(value: float, low: float, high: float) -> int:
        # a middle exactly on a line must not depend on rounding
        return min(2, max(0, int(3.0 * (value - low) / max(1e-9, high - low) + 1e-6)))

    column, row = third(point[0], house[0], house[2]), third(point[1], house[1], house[3])
    return (_ROWS[row] + _COLUMNS[column]) or "C"


def rate(kind: str, zone: str) -> Optional[str]:
    """``ideal`` | ``acceptable`` | ``avoid``, or ``None`` when Vastu says nothing about the room."""
    rule = VASTU_RULES.get(kind)
    if rule is None:
        return None
    return "ideal" if zone in rule.ideal else "avoid" if zone in rule.avoid else "acceptable"


def vastu_score(rooms: Iterable[Tuple[str, Point2]], house: Bounds) -> float:
    """Weighted share of the rules the plan satisfies, 0..1 (1 when no rule applies)."""
    total = reached = 0.0
    for kind, middle in rooms:
        rating = rate(kind, zone_of(middle, house))
        if rating is not None:
            weight = VASTU_RULES[kind].weight
            total += weight
            reached += weight * RATING_SCORES[rating]
    return reached / total if total else 1.0


def vastu_report(rooms: List[Tuple[str, str, Point2]], house: Bounds) -> dict:
    """``{"score", "rules": [...]}`` for ``rooms`` given as (id, type, middle)."""
    rules = []
    for room_id, kind, middle in rooms:
        zone = zone_of(middle, house)
        rating = rate(kind, zone)
        if rating is not None:
            rules.append({
                "room_id": room_id, "type": kind, "zone": zone, "rating": rating,
                "ideal": list(VASTU_RULES[kind].ideal), "weight": VASTU_RULES[kind].weight,
            })
    order = {"avoid": 0, "acceptable": 1, "ideal": 2}
    rules.sort(key=lambda r: (order[r["rating"]], -r["weight"], r["room_id"]))
    return {"score": round(vastu_score(((kind, middle) for _, kind, middle in rooms), house), 4), "rules": rules}

"""What the ground is used for, and how much two plans differ in that."""
from __future__ import annotations

from collections import defaultdict
from typing import Dict, Iterable, List, Mapping, Tuple

from shapely.geometry import Polygon
from shapely.ops import unary_union

# Share of the house that must serve another purpose before two layouts are two options.
MIN_VISIBLE_CHANGE = 0.15


def ground_by_use(rooms: Iterable[Tuple[str, Polygon]]) -> Dict[str, Polygon]:
    """What the ground is used for: the rooms of a plan merged by type."""
    parts: Dict[str, List[Polygon]] = defaultdict(list)
    for kind, poly in rooms:
        parts[kind].append(poly)
    return {kind: unary_union(polys) for kind, polys in parts.items()}


def visible_change(a: Mapping[str, Polygon], b: Mapping[str, Polygon]) -> float:
    """Share of the larger house that serves another purpose in the other one (0..1).

    Rooms count by type: two bedrooms that changed places are the same drawing.
    """
    larger = max(sum(p.area for p in a.values()), sum(p.area for p in b.values()))
    if larger <= 0.0:
        return 0.0
    same = sum(a[kind].intersection(b[kind]).area for kind in a.keys() & b.keys())
    return max(0.0, 1.0 - same / larger)

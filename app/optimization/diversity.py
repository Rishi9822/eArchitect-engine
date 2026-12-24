"""
Candidate diversity analysis and selection.

Compares topology signatures (adjacency graph + zone order + corridor type)
rather than rounded coordinates, ensuring diverse valid topologies are
returned while preserving valid corridor-type and architect candidates.
"""
from __future__ import annotations

import logging
import math
from typing import Dict, List, Tuple

from .fingerprint import deduplicate_candidates

logger = logging.getLogger(__name__)


# Average difference in room size that makes a mirrored arrangement a layout of its own
MIN_MIRROR_AREA_DIFFERENCE_M2 = 0.75


def _centroid_distance(rooms_a: List[dict], rooms_b: List[dict]) -> float:
    """Compute average centroid displacement between two candidate layouts."""
    map_a = {r["id"]: r for r in rooms_a}
    map_b = {r["id"]: r for r in rooms_b}
    common = set(map_a.keys()) & set(map_b.keys())
    if not common:
        return 10.0
    total_dist = 0.0
    for rid in common:
        ca = map_a[rid].get("centroid", {})
        cb = map_b[rid].get("centroid", {})
        total_dist += math.hypot(ca.get("x", 0) - cb.get("x", 0), ca.get("y", 0) - cb.get("y", 0))
    return total_dist / len(common)


def _area_difference(rooms_a: List[dict], rooms_b: List[dict]) -> float:
    """Compute average area difference between two candidates."""
    map_a = {r["id"]: r for r in rooms_a}
    map_b = {r["id"]: r for r in rooms_b}
    common = set(map_a.keys()) & set(map_b.keys())
    if not common:
        return 5.0
    return sum(abs(map_a[r].get("area_sqm", 0) - map_b[r].get("area_sqm", 0)) for r in common) / len(common)


def topology_signature(cand: dict) -> Tuple:
    """
    Build a rotation-invariant topological signature for a candidate:
      - sorted room-type door graph edges
      - entrance room type
      - corridor presence / corridor type (passage vs wing corridor vs none)
      - layout family (variation without its "_mirror" suffix)
    """
    rooms = cand.get("rooms", [])
    corridors = cand.get("corridors", [])
    doors = cand.get("doors", [])
    entrances = cand.get("entrances", [])

    types: Dict[str, str] = {r["id"]: str(r.get("type", "")).lower() for r in rooms if "id" in r}
    for c in corridors:
        if "id" in c:
            types[c["id"]] = "corridor"

    edge_pairs = tuple(sorted({
        tuple(sorted([
            types.get(d.get("from_room", ""), str(d.get("from_room", "")).rsplit("_", 1)[0]),
            types.get(d.get("to_room", ""), str(d.get("to_room", "")).rsplit("_", 1)[0]),
        ]))
        for d in doors
        if d.get("from_room") and d.get("to_room")
    }))

    ent_type = ""
    if entrances:
        er = entrances[0].get("room_id", "")
        ent_type = types.get(er, "")

    corr_kind = "none"
    if corridors:
        # Distinguish spine/horizontal vs wing/side corridor using variation or aspect
        var = str(cand.get("variation", ""))
        corr_kind = f"corridor:{var}" if var else "corridor"

    # Same door graph, different plan: rows vs columns vs spine vs strip (and the
    # stacked dining/kitchen "hub") are different layouts; a mirror image is not.
    family = str(cand.get("variation", "")).removesuffix("_mirror")

    return (edge_pairs, ent_type, corr_kind, family)


def _has_valid_corridor(cand: dict) -> bool:
    corrs = cand.get("corridors", [])
    if corrs:
        return True
    return any(r.get("type", "").lower() in ("corridor", "passage") for r in cand.get("rooms", []))


def _topological_door_graph_distance(c_a: dict, c_b: dict) -> float:
    """Jaccard distance between door graphs (both room-level and room-type-level)."""
    doors_a = c_a.get("doors", [])
    doors_b = c_b.get("doors", [])

    types_a = {r["id"]: r.get("type", "") for r in c_a.get("rooms", [])}
    types_b = {r["id"]: r.get("type", "") for r in c_b.get("rooms", [])}

    pairs_a = {
        tuple(sorted([d.get("from_room", ""), d.get("to_room", "")]))
        for d in doors_a if d.get("from_room") and d.get("to_room")
    }
    pairs_b = {
        tuple(sorted([d.get("from_room", ""), d.get("to_room", "")]))
        for d in doors_b if d.get("from_room") and d.get("to_room")
    }

    union_p = pairs_a | pairs_b
    jaccard_concrete = 0.0 if not union_p else 1.0 - len(pairs_a & pairs_b) / len(union_p)

    type_pairs_a = {tuple(sorted([types_a.get(u, u), types_a.get(v, v)])) for u, v in pairs_a}
    type_pairs_b = {tuple(sorted([types_b.get(u, u), types_b.get(v, v)])) for u, v in pairs_b}
    union_tp = type_pairs_a | type_pairs_b
    jaccard_type = 0.0 if not union_tp else 1.0 - len(type_pairs_a & type_pairs_b) / len(union_tp)

    return 0.5 * jaccard_concrete + 0.5 * jaccard_type


def _topological_adjacency_distance(c_a: dict, c_b: dict) -> float:
    """Jaccard distance between satisfied adjacency pairs."""
    adj_a = {
        tuple(item.get("pair", []))
        for item in c_a.get("score", {}).get("adjacency_breakdown", [])
        if item.get("satisfied") or item.get("achieved")
    }
    adj_b = {
        tuple(item.get("pair", []))
        for item in c_b.get("score", {}).get("adjacency_breakdown", [])
        if item.get("satisfied") or item.get("achieved")
    }
    union_adj = adj_a | adj_b
    if not union_adj:
        return 0.0
    return 1.0 - len(adj_a & adj_b) / len(union_adj)


def pairwise_diversity(c_a: dict, c_b: dict) -> float:
    """Compute a topological diversity score between two candidates."""
    door_dist = _topological_door_graph_distance(c_a, c_b)
    adj_dist = _topological_adjacency_distance(c_a, c_b)
    sb = 1.0 if (c_a.get("strategy"), c_a.get("variation")) != (c_b.get("strategy"), c_b.get("variation")) else 0.0
    corr_dist = 1.0 if _has_valid_corridor(c_a) != _has_valid_corridor(c_b) else 0.0

    diversity = 0.50 * door_dist + 0.25 * adj_dist + 0.15 * sb + 0.10 * corr_dist
    return min(1.0, max(0.0, diversity))


def select_diverse_candidates(
    candidates: List[dict],
    target_count: int = 3,
    min_diversity: float = 0.05,
) -> List[dict]:
    """
    Select top candidates with distinct topology signatures (quality-first).

    Guarantees:
      - Preserves at least one valid architect candidate if present
      - Never drops the only valid corridor-type candidate via diversity pruning
      - Selects distinct topology signatures first (up to target_count)
    """
    if not candidates:
        return []
    # Synthetic unit tests may lack doors altogether; keep fallback simple
    has_topology_data = any(bool(c.get("doors")) for c in candidates)
    if not has_topology_data:
        return candidates[:target_count]

    selected: List[dict] = []
    seen_sigs = set()

    def _add_if_new(cand: dict) -> bool:
        sig = topology_signature(cand)
        if sig in seen_sigs:
            return False
        seen_sigs.add(sig)
        selected.append(cand)
        return True

    # 1. Always preserve the top valid candidate
    _add_if_new(candidates[0])

    # 2. Ensure at least one valid architect candidate is included (STEP 2F)
    if not any(c.get("strategy") == "architect" for c in selected):
        for c in candidates:
            if c.get("strategy") == "architect" and c.get("validation", {}).get("valid", True):
                if _add_if_new(c):
                    break

    # 3. Never drop the only valid corridor-type candidate (STEP 3)
    valid_corridors = [
        c for c in candidates
        if _has_valid_corridor(c) and c.get("validation", {}).get("valid", True)
    ]
    if valid_corridors and not any(_has_valid_corridor(c) for c in selected):
        for c in valid_corridors:
            if _add_if_new(c):
                break

    # 4. Fill remaining slots with top distinct topology signatures
    for c in candidates:
        if len(selected) >= target_count:
            break
        _add_if_new(c)

    # 5. Slots left: on an irregular plot the mirrored arrangement is a different house.
    # A true mirror image has the same room sizes and is still left out.
    for c in candidates:
        if len(selected) >= target_count:
            break
        if not any(c is s for s in selected) and all(
            _area_difference(c.get("rooms", []), s.get("rooms", [])) >= MIN_MIRROR_AREA_DIFFERENCE_M2 for s in selected
        ):
            selected.append(c)

    return selected[:target_count]

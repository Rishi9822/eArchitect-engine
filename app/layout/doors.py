"""
Internal door generation using architectural adjacency graph and MST.

Priority 1 Implementation:
1. Build room-adjacency graph with candidate edges meeting clearance requirements:
   shared_wall_length >= door_width + DOOR_WALL_CLEARANCE_M (0.30m).
2. Classify edges using DOOR_ADJACENCY tables (FORBIDDEN = inf, PREFERRED = 1,
   ACCEPTABLE = 3, DISCOURAGED = 8).
3. Compute Minimum Spanning Tree (MST) rooted at the entrance room.
4. Add back at most MAX_CONVENIENCE_DOORS (2) convenience edges where cost == 1.
5. Never place a FORBIDDEN door; mark candidate invalid if a room (e.g. toilet)
   has no valid non-forbidden connection.
6. Target total door count between room_count+1 and room_count+3.
"""
from __future__ import annotations

import logging
from collections import defaultdict, deque
from typing import List, Dict, Optional, Tuple, Set

from shapely.geometry import Polygon, LineString

from ..config import (
    DOOR_PARTNERS,
    DEFAULT_DOOR_WIDTH_M,
    TOILET_DOOR_WIDTH_M,
    MAX_STAIR_OPENING_M,
    PARKING_SHUTTER_WIDTH_M,
    DOOR_WALL_CLEARANCE_M,
    MIN_WALL_FOR_DOOR_M,
    MAX_CONVENIENCE_DOORS,
    DOOR_ADJACENCY_FORBIDDEN,
    DOOR_ADJACENCY_PREFERRED,
    DOOR_ADJACENCY_ACCEPTABLE,
    DOOR_ADJACENCY_DISCOURAGED,
    ZONE_MAP,
    get_room_defaults,
)
from ..geometry.polygon_utils import polygons_share_boundary
from ..walls.extractor import _collinear_shared_segments
from .stairs import stair_room_fits

logger = logging.getLogger(__name__)



# Rooms a parking bay may have an internal door to.
PARKING_DOOR_NEIGHBOURS = frozenset({"living", "dining", "kitchen", "foyer", "utility", "store", "verandah"})


def _edge_order(edge: dict) -> tuple:
    """Rotation-invariant ordering of candidate door edges.

    Wall lengths of the same plan differ by ~1e-12 once the plot is rotated, so
    equal-looking edges are compared on rounded values and finally by room ids.
    """
    return (round(edge["cost"], 6), -round(edge["length"], 3), edge["id_a"], edge["id_b"])


def _find_shared_wall(poly_a: Polygon, poly_b: Polygon) -> Optional[LineString]:
    """
    Find the longest shared boundary segment between two room polygons
    (robust to micro floating-point rotation offsets via snap + collinear projection).
    """
    try:
        candidates: List[LineString] = []
        inters = poly_a.boundary.intersection(poly_b.boundary)
        if not inters.is_empty:
            if hasattr(inters, "geoms"):
                candidates.extend(
                    g for g in inters.geoms
                    if isinstance(g, LineString) and g.length >= 0.10
                )
            elif isinstance(inters, LineString) and inters.length >= 0.10:
                candidates.append(inters)

        if poly_a.distance(poly_b) <= 0.02:
            from shapely import snap
            for g1, g2 in ((poly_a, poly_b), (poly_b, poly_a)):
                b_snapped = snap(g2, g1, 0.02)
                s_inter = g1.boundary.intersection(b_snapped.boundary)
                if not s_inter.is_empty:
                    if hasattr(s_inter, "geoms"):
                        candidates.extend(
                            g for g in s_inter.geoms
                            if isinstance(g, LineString) and g.length >= 0.10
                        )
                    elif isinstance(s_inter, LineString) and s_inter.length >= 0.10:
                        candidates.append(s_inter)
            candidates.extend(_collinear_shared_segments(poly_a, poly_b, tol=0.01))

        if candidates:
            return max(candidates, key=lambda l: l.length)

        return None
    except Exception:
        return None


def get_door_width(type_a: str, type_b: str) -> float:
    """
    Get architecturally standard door width based on room types.
    - Toilet/Bathroom: 0.75 m
    - Bedroom/Living/Kitchen/Dining: 0.90 m
    - Parking service door: 0.90 m
    """
    t_a = type_a.lower()
    t_b = type_b.lower()
    if t_a in ("toilet", "bathroom") or t_b in ("toilet", "bathroom"):
        return TOILET_DOOR_WIDTH_M
    return DEFAULT_DOOR_WIDTH_M


def _matches(pair_set: Set[Tuple[str, str]], t_a: str, t_b: str) -> bool:
    return (t_a, t_b) in pair_set or (t_b, t_a) in pair_set


def _canonical_type(room_type: str) -> str:
    """A passage circulates exactly like a corridor for door-cost purposes."""
    t = room_type.lower()
    return "corridor" if t == "passage" else t


def classify_door_edge(
    type_a: str,
    type_b: str,
    has_corridor: bool = False,
) -> float:
    """
    Classify candidate door edge cost based on the Priority 1 table:
    - FORBIDDEN = infinity (never place a door)
    - PREFERRED = 1
    - ACCEPTABLE = 3
    - DISCOURAGED = 8
    """
    t_a = _canonical_type(type_a)
    t_b = _canonical_type(type_b)

    # Explicit FORBIDDEN pairs
    if _matches(DOOR_ADJACENCY_FORBIDDEN, t_a, t_b):
        return float("inf")

    # A car bay opens onto the street and, at most, into the public / service side
    # of the house: never into the passage, a bedroom or any other private room.
    if "parking" in (t_a, t_b):
        other = t_b if t_a == "parking" else t_a
        if other not in PARKING_DOOR_NEIGHBOURS:
            return float("inf")

    # A prayer room or a utility is not reached through a bedroom or a toilet.
    for room, other in ((t_a, t_b), (t_b, t_a)):
        if room in DOOR_PARTNERS and other in ("bedroom", "master_bedroom", "toilet", "bathroom"):
            return float("inf")

    # One does not walk through the kitchen into a study: only when there is no other way.
    if _matches({("study", "kitchen")}, t_a, t_b):
        return 50.0
    # A prayer room opens from the living side of the house rather than from the kitchen.
    if _matches({("pooja", "living"), ("pooja", "dining"), ("pooja", "passage"), ("pooja", "corridor"), ("pooja", "foyer")}, t_a, t_b):
        return 2.0
    if _matches({("pooja", "kitchen")}, t_a, t_b):
        return 8.0

    # Both rooms private (and neither is corridor/toilet/bathroom) -> FORBIDDEN (e.g. bedroom <-> bedroom)
    zone_a = ZONE_MAP.get(t_a, "")
    zone_b = ZONE_MAP.get(t_b, "")
    if (
        zone_a == "private" and zone_b == "private"
        and t_a not in ("corridor", "toilet", "bathroom")
        and t_b not in ("corridor", "toilet", "bathroom")
    ):
        return float("inf")

    # living <-> bedroom: ACCEPTABLE (3) only if no corridor exists; DISCOURAGED (8) if corridor exists
    if _matches({("bedroom", "living"), ("living", "master_bedroom")}, t_a, t_b):
        return 8.0 if has_corridor else 3.0

    # Public/corridor to storage/utility/passage is acceptable
    if _matches({
        ("living", "store"), ("living", "utility"), ("living", "passage"),
        ("corridor", "store"), ("corridor", "utility"), ("corridor", "passage"),
        ("dining", "store"), ("dining", "utility"),
    }, t_a, t_b):
        return 3.0

    # Avoid exterior verandah doors opening out of toilets/bathrooms
    if _matches({("toilet", "verandah"), ("bathroom", "verandah")}, t_a, t_b):
        return 50.0

    if _matches(DOOR_ADJACENCY_PREFERRED, t_a, t_b):
        return 1.0

    if _matches(DOOR_ADJACENCY_ACCEPTABLE, t_a, t_b):
        return 3.0

    if _matches(DOOR_ADJACENCY_DISCOURAGED, t_a, t_b):
        return 8.0

    # Parking connections: only parking <-> kitchen is acceptable (cost 3), all others discouraged/forbidden
    if t_a == "parking" or t_b == "parking":
        return 8.0

    return 4.0


def _own_toilets(candidate_edges: List[dict], keep_common: bool = True) -> Dict[str, str]:
    """toilet id -> bedroom id: which toilet belongs to which bedroom.

    Master bedrooms choose first.  A toilet nobody else can reach is taken before one that
    could also serve the whole house, and one toilet with a door to the passage or the
    living room always stays common (unless ``keep_common`` is off).
    """
    beds: Dict[str, Set[str]] = defaultdict(set)
    masters: Set[str] = set()
    common: Set[str] = set()
    for edge in candidate_edges:
        for bath, other in (("a", "b"), ("b", "a")):
            if edge[f"type_{bath}"].lower() not in ("toilet", "bathroom"):
                continue
            kind = _canonical_type(edge[f"type_{other}"])
            if kind in ("bedroom", "master_bedroom"):
                beds[edge[f"id_{other}"]].add(edge[f"id_{bath}"])
                if kind == "master_bedroom":
                    masters.add(edge[f"id_{other}"])
            elif kind in ("living", "foyer", "corridor"):
                common.add(edge[f"id_{bath}"])
    own: Dict[str, str] = {}
    for bed in sorted(beds, key=lambda b: (b not in masters, len(beds[b]), b)):
        for toilet in sorted(beds[bed] - set(own), key=lambda t: (t in common, t)):
            if not keep_common or toilet not in common or common - set(own) - {toilet}:
                own[toilet] = bed
                break
    return own


class DoorList(list):
    """List subclass carrying door placement metadata and reachability info."""
    unreachable_rooms: List[str] = []
    has_forbidden_doors: bool = False
    flagged_for_review: bool = False


def generate_doors(
    room_polygons: Dict[str, Polygon],
    room_types: Dict[str, str],
    entrance_room_id: Optional[str] = None,
    keep_common_toilet: bool = True,
    front_door: bool = True,
) -> List[dict]:
    """
    Generate architecturally valid doors using an adjacency graph and MST.

    1. Build candidate edges with clearance check:
       shared_wall.length >= door_width + 0.30 m
    2. Classify candidate edges using config rules.
    3. Compute Minimum Spanning Tree rooted at entrance_room_id.
    4. Add at most 2 convenience edges where cost == 1.
    5. Never place forbidden doors.

    Args:
        room_polygons:    {room_id: Polygon}
        room_types:       {room_id: room_type_str}
        entrance_room_id: room connected to main entrance (root of spanning tree)
        keep_common_toilet: one toilet stays open to the whole house
        front_door:       ``False`` upstairs, where the root is a stair landing, not an entrance

    Returns:
        DoorList of door dicts
    """
    room_ids = list(room_polygons.keys())
    doors = DoorList()

    if len(room_ids) <= 1:
        return doors

    has_corridor = any(
        room_types.get(rid, "").lower() in ("corridor", "passage") or "corridor" in rid
        for rid in room_ids
    )

    # ── 1. Find Candidate Edges ───────────────────────────────────────────
    candidate_edges = []
    n = len(room_ids)

    for i in range(n):
        for j in range(i + 1, n):
            id_a, id_b = room_ids[i], room_ids[j]
            poly_a = room_polygons[id_a]
            poly_b = room_polygons[id_b]

            if poly_a.distance(poly_b) > 0.02:
                continue

            shared = _find_shared_wall(poly_a, poly_b)
            if shared is None:
                continue

            type_a = room_types.get(id_a, "")
            type_b = room_types.get(id_b, "")
            door_width = get_door_width(type_a, type_b)

            # Clearance check: shared wall must be >= door_width + 2 * 0.30m (0.30m each end)
            min_wall_needed = door_width + 2 * DOOR_WALL_CLEARANCE_M
            if shared.length < min_wall_needed:
                logger.debug(
                    "Wall between %s and %s length %.2f < needed %.2f; discarded.",
                    id_a, id_b, shared.length, min_wall_needed,
                )
                continue

            if "staircase" in (type_a.lower(), type_b.lower()):
                # You step from the opening straight onto the stair: the flight must fit from this wall.
                if not stair_room_fits(poly_a if type_a.lower() == "staircase" else poly_b, shared):
                    continue
                door_width = min(MAX_STAIR_OPENING_M, shared.length - 2 * DOOR_WALL_CLEARANCE_M)

            cost = classify_door_edge(type_a, type_b, has_corridor=has_corridor)
            if cost == float("inf"):
                logger.debug(
                    "Forbidden edge between %s (%s) and %s (%s)",
                    id_a, type_a, id_b, type_b,
                )
                continue

            # The entrance room never opens straight into a bedroom unless that is the
            # only way in (cost 50 keeps it a last resort).
            if front_door and entrance_room_id and (
                (id_a == entrance_room_id and type_b.lower() in ("bedroom", "master_bedroom"))
                or (id_b == entrance_room_id and type_a.lower() in ("bedroom", "master_bedroom"))
            ):
                cost = max(cost, 50.0)

            candidate_edges.append({
                "id_a": id_a,
                "id_b": id_b,
                "type_a": type_a,
                "type_b": type_b,
                "door_width": door_width,
                "cost": cost,
                "shared": shared,
                "length": shared.length,
            })

    # ── 2. Determine Spanning Tree Root ───────────────────────────────────
    root = None
    if entrance_room_id and entrance_room_id in room_polygons:
        root = entrance_room_id
    else:
        # Fallback to public room or first room
        for rid in room_ids:
            if ZONE_MAP.get(room_types.get(rid, "").lower(), "") == "public":
                root = rid
                break
        if root is None:
            root = room_ids[0]

    # ── 3. Compute Minimum Spanning Tree (Prim's Algorithm) ───────────────
    visited: Set[str] = {root}
    tree_edges: List[dict] = []
    parking_kitchen_used = False

    bedroom_count = sum(1 for rid in room_ids if room_types.get(rid, "").lower() in ("bedroom", "master_bedroom"))
    toilet_count = sum(1 for rid in room_ids if room_types.get(rid, "").lower() in ("toilet", "bathroom"))
    attached_to_bedroom: Dict[str, Set[str]] = defaultdict(set)
    public_toilet_connected = False
    # toilets that touch each master bedroom: the master has first claim on them
    master_toilets: Dict[str, Set[str]] = defaultdict(set)
    for edge in candidate_edges:
        ta, tb = edge["type_a"].lower(), edge["type_b"].lower()
        if ta == "master_bedroom" and tb in ("toilet", "bathroom"):
            master_toilets[edge["id_a"]].add(edge["id_b"])
        elif tb == "master_bedroom" and ta in ("toilet", "bathroom"):
            master_toilets[edge["id_b"]].add(edge["id_a"])

    own_toilet = _own_toilets(candidate_edges, keep_common_toilet)
    # toilets that can open onto the passage: there the bedrooms reach them without crossing the living room
    by_passage: Set[str] = {
        edge[f"id_{bath}"] for edge in candidate_edges for bath, other in (("a", "b"), ("b", "a"))
        if edge[f"type_{bath}"].lower() in ("toilet", "bathroom") and _canonical_type(edge[f"type_{other}"]) == "corridor"
    }

    while len(visited) < len(room_ids):
        best_edge = None
        best_key = (float("inf"), 0.0)  # (cost, -length)

        for edge in candidate_edges:
            u, v = edge["id_a"], edge["id_b"]
            if (u in visited and v not in visited) or (v in visited and u not in visited):
                ta = edge["type_a"].lower()
                tb = edge["type_b"].lower()

                # A toilet or a staircase is a dead end: nobody walks through it to reach another room
                visited_type = ta if u in visited else tb
                if visited_type in ("toilet", "bathroom", "staircase"):
                    continue

                # Service access check: allow at most ONE parking <-> kitchen door
                is_parking_kitchen = tuple(sorted([ta, tb])) == ("kitchen", "parking")
                if is_parking_kitchen and parking_kitchen_used:
                    continue

                # Toilet allocation check: Max 1 attached toilet per bedroom, and if toilet touches
                # a public/corridor/passage room when we have > bedroom_count toilets, keep common access preferred.
                bed_id, toi_id = None, None
                if ta in ("bedroom", "master_bedroom") and tb in ("toilet", "bathroom"):
                    bed_id, toi_id = edge["id_a"], edge["id_b"]
                elif tb in ("bedroom", "master_bedroom") and ta in ("toilet", "bathroom"):
                    bed_id, toi_id = edge["id_b"], edge["id_a"]

                if bed_id and toi_id:
                    if len(attached_to_bedroom[bed_id]) >= 1:
                        continue
                    if room_types.get(bed_id, "").lower() == "bedroom" and any(
                        toi_id in tset and not attached_to_bedroom[mid]
                        for mid, tset in master_toilets.items()
                    ):
                        continue    # a toilet beside a master bedroom that has none yet is the master's first
                    if own_toilet.get(toi_id, bed_id) != bed_id:
                        continue

                # Common toilet prioritization: at least one toilet must be reachable from
                # living/foyer/corridor/passage without crossing a bedroom or opening onto kitchen/dining/verandah
                public_ok = {"living", "foyer", "corridor", "passage"}
                is_public_toilet = (
                    (ta in ("toilet", "bathroom") and (tb in public_ok or "corridor" in tb or "passage" in tb))
                    or (tb in ("toilet", "bathroom") and (ta in public_ok or "corridor" in ta or "passage" in ta))
                )

                cost = edge["cost"]
                if is_public_toilet and not public_toilet_connected:
                    # Strictly prefer connecting common toilet directly to public/corridor/passage
                    cost = min(cost, 0.25)
                if is_public_toilet and "corridor" not in (_canonical_type(ta), _canonical_type(tb)) and by_passage & {edge["id_a"], edge["id_b"]}:
                    cost = 30.0
                if is_public_toilet and own_toilet.get(edge["id_a"], own_toilet.get(edge["id_b"])):
                    cost = 40.0     # a bedroom's own toilet, unless there is no other way in

                key = (round(cost, 6), -round(edge["length"], 3))   # rounded: rotating the plot must not change ties
                if key < best_key:
                    best_key = key
                    best_edge = edge

        if best_edge is None:
            # Graph is disconnected by non-forbidden edges
            break

        new_node = best_edge["id_b"] if best_edge["id_a"] in visited else best_edge["id_a"]
        visited.add(new_node)
        tree_edges.append(best_edge)

        eta = best_edge["type_a"].lower()
        etb = best_edge["type_b"].lower()

        if tuple(sorted([eta, etb])) == ("kitchen", "parking"):
            parking_kitchen_used = True

        if eta in ("bedroom", "master_bedroom") and etb in ("toilet", "bathroom"):
            attached_to_bedroom[best_edge["id_a"]].add(best_edge["id_b"])
        elif etb in ("bedroom", "master_bedroom") and eta in ("toilet", "bathroom"):
            attached_to_bedroom[best_edge["id_b"]].add(best_edge["id_a"])

        public_ok = {"living", "foyer", "corridor", "passage"}
        if (
            (eta in ("toilet", "bathroom") and (etb in public_ok or "corridor" in etb or "passage" in etb))
            or (etb in ("toilet", "bathroom") and (eta in public_ok or "corridor" in eta or "passage" in eta))
        ):
            # Verify the non-toilet room is reachable from root without crossing a bedroom
            public_toilet_connected = True

    # Check for unreached rooms (e.g. toilet with only forbidden edges)
    # Note: Parking is an exterior vehicular space with an outside shutter;
    # lack of an internal door does not make parking unreachable.
    unreached = [
        rid for rid in room_ids
        if rid not in visited and room_types.get(rid, "").lower() != "parking"
    ]
    doors.unreachable_rooms = unreached
    if unreached:
        logger.warning(
            "Rooms unreachable via architecturally valid doors: %s", unreached
        )

    # ── 4. Add Convenience Edges & Common Toilet Enforcement ──────────────
    tree_edge_set = {
        tuple(sorted([e["id_a"], e["id_b"]])) for e in tree_edges
    }

    # Check whether root can actually reach a toilet without crossing a bedroom
    def _root_has_public_toilet(edges: List[dict]) -> bool:
        if not root:
            return False
        adj = defaultdict(set)
        for ed in edges:
            adj[ed["id_a"]].add(ed["id_b"])
            adj[ed["id_b"]].add(ed["id_a"])
        bed_ids = {
            rid for rid in room_ids
            if room_types.get(rid, "").lower() in ("bedroom", "master_bedroom")
        }
        q = deque([root])
        seen = {root}
        while q:
            curr = q.popleft()
            if curr != root and curr in bed_ids:
                continue
            if room_types.get(curr, "").lower() in ("toilet", "bathroom"):
                return True
            for nbr in adj.get(curr, set()):
                if nbr not in seen:
                    seen.add(nbr)
                    q.append(nbr)
        return False

    extra_required_edges = []
    # If public toilet is not yet reachable without crossing a bedroom, add an edge from public/corridor to any toilet
    if keep_common_toilet and toilet_count > 0 and not _root_has_public_toilet(tree_edges):
        for e in sorted(candidate_edges, key=_edge_order):
            pair = tuple(sorted([e["id_a"], e["id_b"]]))
            if pair in tree_edge_set:
                continue
            ta = e["type_a"].lower()
            tb = e["type_b"].lower()
            public_ok = {"living", "foyer", "corridor", "passage"}
            if (
                (ta in ("toilet", "bathroom") and (tb in public_ok or "corridor" in tb or "passage" in tb))
                or (tb in ("toilet", "bathroom") and (ta in public_ok or "corridor" in ta or "passage" in ta))
            ):
                extra_required_edges.append(e)
                tree_edge_set.add(pair)
                public_toilet_connected = True
                break

    # A car bay that shares a wall with the living room opens into it: park, step in.
    if not any({e["type_a"].lower(), e["type_b"].lower()} == {"parking", "living"} for e in tree_edges):
        for e in sorted(candidate_edges, key=_edge_order):
            pair = tuple(sorted([e["id_a"], e["id_b"]]))
            if {e["type_a"].lower(), e["type_b"].lower()} == {"parking", "living"} and pair not in tree_edge_set:
                extra_required_edges.append(e)
                tree_edge_set.add(pair)
                break

    # Helper to check if a bedroom has toilet access without crossing other bedrooms
    def _bedroom_has_toilet(b_id: str, edges: List[dict]) -> bool:
        adj = defaultdict(set)
        for ed in edges:
            adj[ed["id_a"]].add(ed["id_b"])
            adj[ed["id_b"]].add(ed["id_a"])
        other_beds = {
            rid for rid in room_ids
            if room_types.get(rid, "").lower() in ("bedroom", "master_bedroom") and rid != b_id
        }
        q = deque([b_id])
        visited_nodes = {b_id}
        while q:
            curr = q.popleft()
            if room_types.get(curr, "").lower() in ("toilet", "bathroom"):
                return True
            for nbr in adj.get(curr, set()):
                if nbr not in visited_nodes and nbr not in other_beds:
                    visited_nodes.add(nbr)
                    q.append(nbr)
        return False

    # Check each bedroom for toilet access; add connecting edges if missing
    bedrooms_list = [rid for rid in room_ids if room_types.get(rid, "").lower() in ("bedroom", "master_bedroom")]
    if toilet_count > 0 and bedrooms_list:
        current_edges = tree_edges + extra_required_edges
        for b_id in bedrooms_list:
            if not _bedroom_has_toilet(b_id, current_edges):
                # Search for candidate edges that can connect b_id to a toilet
                sorted_cands = sorted(
                    [e for e in candidate_edges if tuple(sorted([e["id_a"], e["id_b"]])) not in tree_edge_set and e["cost"] < float("inf")],
                    key=_edge_order,
                )
                for cand in sorted_cands:
                    trial_edges = current_edges + [cand]
                    if _bedroom_has_toilet(b_id, trial_edges):
                        extra_required_edges.append(cand)
                        tree_edge_set.add(tuple(sorted([cand["id_a"], cand["id_b"]])))
                        current_edges = trial_edges
                        break

    has_parking = any(room_types.get(rid, "").lower() == "parking" for rid in room_ids)
    # Keep total doors + entrance (+ shutter) within [rooms+1, rooms+3]
    non_corr_count = sum(1 for rid in room_ids if room_types.get(rid, "").lower() not in ("corridor", "passage"))
    max_total_internal_doors = max(len(tree_edges), non_corr_count + (1 if not has_parking else 0) + 1)
    max_extra = max(0, min(MAX_CONVENIENCE_DOORS, max_total_internal_doors - len(tree_edges) - len(extra_required_edges)))

    convenience_candidates = [
        e for e in candidate_edges
        if tuple(sorted([e["id_a"], e["id_b"]])) not in tree_edge_set and e["cost"] == 1.0
    ]
    # Avoid hoarding toilets or bypassing passage via extra convenience doors
    filtered_conv = []
    for e in convenience_candidates:
        ta, tb = e["type_a"].lower(), e["type_b"].lower()
        if ta in ("toilet", "bathroom") or tb in ("toilet", "bathroom"):
            continue
        filtered_conv.append(e)
    # Sort by wall length descending
    filtered_conv.sort(key=lambda e: (-round(e["length"], 3), e["id_a"], e["id_b"]))

    selected_convenience = extra_required_edges + filtered_conv[:max_extra]
    all_selected_edges = tree_edges + selected_convenience

    # ── 5. Generate Door Dicts ────────────────────────────────────────────
    door_counter = 1
    for edge in all_selected_edges:
        id_a = edge["id_a"]
        id_b = edge["id_b"]
        type_a = edge["type_a"]
        type_b = edge["type_b"]
        door_width = edge["door_width"]
        shared = edge["shared"]

        mid = shared.interpolate(0.5, normalized=True)

        door_type = "internal"
        if "staircase" in (type_a.lower(), type_b.lower()):
            door_type = "opening"
        elif type_a == "parking" or type_b == "parking":
            door_type = "service"

        doors.append({
            "id": f"D{door_counter:03d}",
            "type": door_type,
            "width": round(door_width, 3),
            "position": {"x": round(mid.x, 4), "y": round(mid.y, 4)},
            "wall_id": None,  # Resolved after wall extraction
            "from_room": id_a,
            "to_room": id_b,
        })
        door_counter += 1

    # Check target door count
    # Expected target: roughly room_count - 1 to room_count + 3
    if len(doors) > len(room_ids) + 4:
        logger.warning(
            "Door count %d exceeds threshold (room_count %d + 4); flagging for review.",
            len(doors), len(room_ids),
        )
        doors.flagged_for_review = True

    logger.info(
        "Generated %d doors (%d spanning tree, %d convenience) for %d rooms.",
        len(doors), len(tree_edges), len(selected_convenience), len(room_ids),
    )
    return doors

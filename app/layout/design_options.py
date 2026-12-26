"""What sets one finished plan apart from another, and which plans to offer together.

A person choosing between options needs them to differ in something they can weigh: where
the garden is, where the bedrooms are, or a floor that is really divided differently.  Two
rooms that changed places, or the same house mirrored, are not a second choice.
"""
from __future__ import annotations

from typing import Dict, List, Mapping, Optional, Sequence, Set, Tuple

from shapely import affinity
from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from .frame import road_frame, to_uv
from .ground import ground_by_use, visible_change
from .open_space import open_space

MIN_OPTION_CHANGE = 0.30          # share of the house that serves another purpose in a different option
MIN_CHANGE_NEW_PLACE = 0.20       # enough when the garden or the bedrooms moved as well
MAX_OPTION_SCORE_SPREAD = 0.1     # an option may trade some quality for its idea, not more
_HYGIENE_WEIGHT = 2.0             # "avoid" rules this heavy are hygiene; lighter ones are comfort, left to the score
_BEDROOMS = ("bedroom", "master_bedroom")
_BESIDE_SHARE = 1.0 / 3.0         # a bedroom this little in the living room's strip stands beside it


def bedroom_place(rooms: Sequence[Tuple[str, BaseGeometry]]) -> Optional[str]:
    """Where the bedrooms are in relation to the living room, in the road frame.

    ``behind`` or ``front``: all further from, or nearer to, the road.  ``wing``: all beside it
    on one side.  ``split``: beside it on both sides.  ``mixed``: none of these.  ``None``
    without a living room or bedroom.
    """
    living = next((poly for kind, poly in rooms if kind == "living"), None)
    beds = [poly for kind, poly in rooms if kind in _BEDROOMS]
    if living is None or not beds:
        return None
    u0, v0, u1, v1 = living.bounds
    places = []
    for bed in beds:
        b0, c0, b1, c1 = bed.bounds
        if (min(u1, b1) - max(u0, b0)) <= _BESIDE_SHARE * (b1 - b0):
            places.append("left" if b0 + b1 < u0 + u1 else "right")
        else:
            places.append("behind" if c0 + c1 > v0 + v1 else "front")
    if set(places) <= {"left", "right"}:
        return "wing" if len(set(places)) == 1 else "split"
    return places[0] if len(set(places)) == 1 else "mixed"


def describe_design(
    rooms: Sequence[Tuple[str, Polygon]], land: Polygon, house: Optional[Polygon], access: str,
) -> Dict[str, object]:
    """The facts an option is chosen by.  ``rooms`` are (type, polygon) in plot coordinates,
    ``land`` the buildable area, ``house`` the outline of the house if it is one piece and
    ``access`` the compass side the house is entered from."""
    frame = road_frame(land, facing=access, road_side="front")
    turned = [(kind, to_uv(poly, *frame)) for kind, poly in rooms]
    outline = to_uv(house, *frame) if house is not None else unary_union([poly.buffer(0.01) for _, poly in turned])
    return {
        "concept": None,
        "open_space": open_space(outline, to_uv(land, *frame)),
        "bedrooms": bedroom_place(turned),
    }


def essentials(candidate: Mapping, kept: bool) -> Set[Tuple[str, str, str]]:
    """The essential adjacency rules a finished plan keeps (or, with ``kept=False``, breaks):
    rooms that must be joined, and toilets that must not share a wall with food or prayer."""
    return {
        (item["kind"], *item["pair"])
        for item in candidate["score"].get("adjacency_breakdown", ())
        if (item["kind"] == "required" or (item["kind"] == "avoid" and item["weight"] >= _HYGIENE_WEIGHT))
        and bool(item["satisfied"]) is kept
    }


class Drawing:
    """A plan as ground used by kind of room, ready to be compared, also with its mirror image."""

    def __init__(self, rooms: Sequence[Tuple[str, Polygon]], land: Polygon, access: str):
        frame = road_frame(land, facing=access, road_side="front")
        u0, _, u1, _ = to_uv(land, *frame).bounds
        self.use = ground_by_use((kind, to_uv(poly, *frame)) for kind, poly in rooms)
        axis = ((u0 + u1) / 2.0, 0.0)
        self.mirrored = {kind: affinity.scale(ground, xfact=-1.0, yfact=1.0, origin=axis) for kind, ground in self.use.items()}

    def change_from(self, other: "Drawing") -> float:
        """Share of the house that differs (0..1); a mirrored house does not count as different."""
        return min(visible_change(self.use, other.use), visible_change(self.mirrored, other.use))


def _place(candidate: Mapping) -> str:
    design = candidate.get("design") or {}
    return design.get("concept") or (design.get("open_space") or {}).get("main") or "none"


def select_options(
    first: dict, others: Sequence[dict], wanted: int, drawings: Mapping[str, Drawing],
    chosen: Sequence[dict] = (),
) -> List[dict]:
    """``first`` and up to ``wanted - 1`` of ``others`` that each offer something else.

    No plan is offered that breaks an essential adjacency rule which ``first`` keeps: a garden
    is no reason to lose the door between living and dining.
    ``drawings`` holds a ``Drawing`` per candidate id.  Plans with a design concept come first,
    then plans whose garden is somewhere new, then the most different one.  Fewer than
    ``wanted`` are returned when nothing else is really different; rather than offering no
    choice at all, the second plan may be one that differs less, but still by more than a swap.
    """
    out = list(chosen) or [first]
    already_broken = essentials(first, kept=False)
    while len(out) < wanted:
        scores = [c["score"]["overall"] for c in out]
        least, most = max(scores) - MAX_OPTION_SCORE_SPREAD, min(scores) + MAX_OPTION_SCORE_SPREAD
        best: Optional[Tuple[tuple, dict]] = None
        taken = {c["id"] for c in out}
        places = {_place(c) for c in out}
        for candidate in others:
            if candidate["id"] in taken or not least <= candidate["score"]["overall"] <= most:
                continue
            if essentials(candidate, kept=False) - already_broken:
                continue
            changes = [(drawings[candidate["id"]].change_from(drawings[c["id"]]), _place(c)) for c in out]
            here = _place(candidate)
            alone = len(out) == 1                       # no choice yet
            if not all(d >= MIN_OPTION_CHANGE or (d >= MIN_CHANGE_NEW_PLACE and (alone or here != there)) for d, there in changes):
                continue
            concept = (candidate.get("design") or {}).get("concept")
            key = (concept is not None and concept not in places, here not in places, round(min(d for d, _ in changes), 2), candidate["score"]["overall"])
            if best is None or key > best[0]:
                best = (key, candidate)
        if best is None:
            break
        out.append(best[1])
    return out

"""
Architectural adjacency: the rule evaluator, the planner that follows the rules
and the scorer that grades them.
"""
import copy
import random

import pytest
from fastapi.testclient import TestClient
from shapely.geometry import box

from app.layout.adjacency_rules import evaluate_adjacency
from app.layout.strategies import architect
from app.main import app
from app.scoring.adjacency import score_adjacency
from app.testing.corpus import CORPUS_20
from tests.test_architect_planner import _inputs

client = TestClient(app)


def _walls(table):
    """wall(a, b) from {(a, b): length}, symmetric, 0 when missing."""
    def wall(a, b):
        return table.get((a, b), table.get((b, a), 0.0))
    return wall


def _item(plot_id, rooms, parking=False):
    item = copy.deepcopy(next(i for i in CORPUS_20 if i["id"] == plot_id))
    item["request"]["rooms"] = copy.deepcopy(rooms)
    item["request"]["preferences"] = {"parking": parking}
    return item


TWO_BHK = [
    {"type": "living", "count": 1, "min_area": 160},
    {"type": "dining", "count": 1, "min_area": 90},
    {"type": "kitchen", "count": 1, "min_area": 80},
    {"type": "bedroom", "count": 2, "min_area": 120},
    {"type": "toilet", "count": 2, "min_area": 40},
]


# ─────────────────────────────────────────────
# Rule evaluator
# ─────────────────────────────────────────────

def _by_kind(breakdown, kind):
    return {tuple(i["pair"]): i for i in breakdown if i["kind"] == kind}


def test_kitchen_must_open_onto_the_dining_room():
    types = {"k": "kitchen", "d": "dining", "l": "living"}
    good = evaluate_adjacency(types, _walls({("k", "d"): 3.0, ("d", "l"): 3.0}))
    bad = evaluate_adjacency(types, _walls({("k", "l"): 3.0, ("d", "l"): 3.0}))
    assert _by_kind(good[1], "required")[("kitchen", "dining")]["satisfied"]
    assert not _by_kind(bad[1], "required")[("kitchen", "dining")]["satisfied"]
    assert good[0] > bad[0]


def test_kitchen_belongs_next_to_living_only_without_a_dining_room():
    with_dining = evaluate_adjacency({"k": "kitchen", "l": "living", "d": "dining"}, _walls({}))[1]
    without = evaluate_adjacency({"k": "kitchen", "l": "living"}, _walls({("k", "l"): 2.0}))[1]
    assert ("kitchen", "living") not in _by_kind(with_dining, "required")
    assert _by_kind(without, "required")[("kitchen", "living")]["satisfied"]


def test_a_door_is_needed_when_doors_exist():
    types = {"k": "kitchen", "d": "dining"}
    wall = _walls({("k", "d"): 3.0})
    no_door = evaluate_adjacency(types, wall, lambda a, b: False)
    door = evaluate_adjacency(types, wall, lambda a, b: True)
    assert not _by_kind(no_door[1], "required")[("kitchen", "dining")]["satisfied"]
    assert _by_kind(door[1], "required")[("kitchen", "dining")]["satisfied"]
    assert door[0] == 1.0


def test_toilet_attachment_is_counted_per_bedroom():
    types = {"b1": "bedroom", "b2": "bedroom", "t1": "toilet", "t2": "toilet", "t3": "toilet"}
    one = evaluate_adjacency(types, _walls({("b1", "t1"): 2.0}))[1]
    both = evaluate_adjacency(types, _walls({("b1", "t1"): 2.0, ("b2", "t2"): 2.0}))[1]
    # three toilets, two bedrooms: both bedrooms can have one (one toilet stays common)
    assert _by_kind(one, "required")[("bedroom", "toilet")]["fraction"] == pytest.approx(0.5)
    assert _by_kind(both, "required")[("bedroom", "toilet")]["fraction"] == pytest.approx(1.0)


def test_a_lone_toilet_stays_common_and_needs_no_attachment():
    items = evaluate_adjacency({"b": "bedroom", "t": "toilet"}, _walls({}))[1]
    assert ("bedroom", "toilet") not in _by_kind(items, "required")


@pytest.mark.parametrize("a, b", [
    ("kitchen", "toilet"), ("kitchen", "bedroom"), ("dining", "toilet"), ("pooja", "toilet"), ("parking", "bedroom"),
])
def test_rooms_that_should_not_touch_are_penalised(a, b):
    types = {"x": a, "y": b}
    apart = evaluate_adjacency(types, _walls({}))
    touching = evaluate_adjacency(types, _walls({("x", "y"): 2.5}))
    assert not _by_kind(touching[1], "avoid")[(a, b)]["satisfied"]
    assert touching[0] < apart[0]


def test_a_corner_touch_is_not_a_violation():
    types = {"k": "kitchen", "b": "bedroom"}
    items = evaluate_adjacency(types, _walls({("k", "b"): 0.4}))[1]
    assert _by_kind(items, "avoid")[("kitchen", "bedroom")]["satisfied"]


def test_score_stays_between_zero_and_one():
    types = {"k": "kitchen", "t": "toilet", "b": "bedroom", "d": "dining"}
    score, _ = evaluate_adjacency(types, _walls({("k", "t"): 3, ("k", "b"): 3, ("d", "t"): 3}))
    assert 0.0 <= score <= 1.0


# ─────────────────────────────────────────────
# Scorer on polygons
# ─────────────────────────────────────────────

def test_scorer_rewards_kitchen_next_to_dining_with_a_door():
    polys = {"living_0": box(0, 0, 4, 4), "dining_0": box(4, 0, 8, 4), "kitchen_0": box(8, 0, 11, 4)}
    types = {"living_0": "living", "dining_0": "dining", "kitchen_0": "kitchen"}
    doors = [
        {"from_room": "living_0", "to_room": "dining_0"},
        {"from_room": "dining_0", "to_room": "kitchen_0"},
    ]
    with_doors, items = score_adjacency(polys, types, doors=doors, return_breakdown=True)
    walled_off = score_adjacency(polys, types, doors=[])
    required = _by_kind(items, "required")
    assert required[("kitchen", "dining")]["satisfied"] and required[("living", "dining")]["satisfied"]
    # only the optional living-kitchen wall is missing in a straight living | dining | kitchen row
    assert with_doors == pytest.approx(6 / 7, abs=1e-3)
    assert walled_off < with_doors


def test_scorer_penalises_a_kitchen_against_a_bedroom():
    types = {"k": "kitchen", "b": "bedroom", "d": "dining", "l": "living"}
    polys = {"k": box(0, 0, 3, 3), "d": box(3, 0, 6, 3), "l": box(6, 0, 9, 3), "b": box(0, 3, 3, 6)}
    score, items = score_adjacency(polys, types, return_breakdown=True)
    assert not _by_kind(items, "avoid")[("kitchen", "bedroom")]["satisfied"]


# ─────────────────────────────────────────────
# Planner follows the rules
# ─────────────────────────────────────────────

def _rect_walls(leaves):
    rects = {rid: leaf.polygon.bounds for rid, leaf in leaves.items()}

    def wall(a, b):
        return architect._shared_length(rects[a], rects[b])
    return wall


@pytest.mark.parametrize("variation", [
    "rows_public_front", "rows_living_hub", "rows_public_front_mirror", "rows_living_hub_mirror",
    "cols_central_passage", "spine_hub", "strip_side_passage",
])
def test_every_plan_opens_the_kitchen_onto_the_dining_room(variation):
    req, inner, specs = _inputs(_item("rect_20x15_north", TWO_BHK))
    try:
        result = architect.generate(inner, specs, random.Random(0), req.plot.facing, variation, req.plot.road_side)
    except architect.PlanningError:
        pytest.skip(f"{variation} has no plan on this plot")
    leaves = result["room_leaves"]
    wall = _rect_walls(leaves)
    assert wall("kitchen_0", "dining_0") >= architect.MIN_DOOR_WALL_M
    assert wall("dining_0", "living_0") >= architect.MIN_DOOR_WALL_M


def test_hub_variation_stacks_dining_and_kitchen_beside_the_living_room():
    req, inner, specs = _inputs(_item("rect_20x15_north", TWO_BHK))
    result = architect.generate(inner, specs, random.Random(0), req.plot.facing, "rows_living_hub", req.plot.road_side)
    wall = _rect_walls(result["room_leaves"])
    assert wall("kitchen_0", "dining_0") >= architect.MIN_DOOR_WALL_M
    assert wall("kitchen_0", "living_0") >= 1.0, "the kitchen also touches the living room in the stacked layout"


def test_helpers_sit_beside_the_room_they_serve():
    rooms = TWO_BHK + [
        {"type": "utility", "count": 1, "min_area": 40},
        {"type": "pooja", "count": 1, "min_area": 30},
    ]
    req, inner, specs = _inputs(_item("rect_22x16_west", rooms))
    result = architect.generate(inner, specs, random.Random(0), req.plot.facing, "rows_public_front", req.plot.road_side)
    wall = _rect_walls(result["room_leaves"])
    assert wall("utility_0", "kitchen_0") > 0.5
    assert wall("pooja_0", "living_0") > 0.5


def test_generated_layouts_meet_every_required_adjacency_and_keep_toilets_off_the_kitchen():
    resp = client.post("/api/v1/layouts/generate", json={
        "plot": {"points": [{"x": 0, "y": 0}, {"x": 20, "y": 0}, {"x": 20, "y": 15}, {"x": 0, "y": 15}],
                 "facing": "south", "road_side": "front", "setback": 1.5},
        "rooms": TWO_BHK, "entrance": {"side": "front", "width": 1.2},
        "preferences": {"parking": True}, "candidate_count": 3,
    })
    assert resp.status_code == 200
    for cand in resp.json()["candidates"]:
        score = cand["score"]
        required = [i for i in score["adjacency_breakdown"] if i["kind"] == "required"]
        assert required and all(i["satisfied"] for i in required), required
        avoid = {tuple(i["pair"]): i for i in score["adjacency_breakdown"] if i["kind"] == "avoid"}
        for pair in (("kitchen", "toilet"), ("dining", "toilet")):
            assert avoid[pair]["satisfied"], f"{pair} share a wall"

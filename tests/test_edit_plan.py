"""Changing a plan: walls move, rooms swap, the rest is planned again, and nothing is trusted blindly."""
import copy

import pytest
from fastapi.testclient import TestClient
from shapely.geometry import Polygon
from shapely.ops import unary_union

from app.main import app
from app.services import edit_service
from benchmarks.irregular_benchmark import request_for
from benchmarks.layout_benchmark import _request

GENERATE, EDIT = "/api/v1/layouts/generate", "/api/v1/layouts/edit"


@pytest.fixture(scope="module")
def client():
    return TestClient(app)


@pytest.fixture(scope="module", params=[("rectangle", "2bhk"), ("pentagon", "3bhk")], ids=lambda p: p[0])
def made(client, request):
    asked = _request(*request.param)
    body = client.post(GENERATE, json=asked).json()
    return asked, body, body["candidates"][0]


def _plan(cand):
    return {
        "rooms": [{"id": r["id"], "type": r["type"], "polygon": r["polygon"]} for r in cand["rooms"]],
        "spaciousness": cand["spaciousness"], "added_rooms": cand["added_rooms"],
    }


def _edit(client, made, operation, **changes):
    asked, _, cand = made
    body = {k: asked[k] for k in ("plot", "rooms", "entrance", "preferences")}
    return client.post(EDIT, json={**body, "plan": _plan(cand), "operation": operation, **changes})


def _areas(cand):
    return {r["id"]: r["area_sqm"] for r in cand["rooms"]}


def _polys(cand):
    return {r["id"]: Polygon([(p["x"], p["y"]) for p in r["polygon"]]) for r in cand["rooms"]}


def _first(cand, kind):
    return next(r["id"] for r in cand["rooms"] if r["type"] == kind)


def test_a_plan_comes_back_unchanged(client, made):
    _, original, cand = made
    response = _edit(client, made, {"kind": "check"})
    assert response.status_code == 200
    assert response.json()["plot"] == original["plot"] and response.json()["buildable_area"] == original["buildable_area"]
    again = response.json()["candidates"][0]
    assert again["validation"]["valid"]
    assert again["score"]["overall"] == pytest.approx(cand["score"]["overall"], abs=0.002)
    assert _areas(again) == pytest.approx(_areas(cand), abs=0.01)
    assert len(again["movable_walls"]) == len(cand["movable_walls"]) > 5


def test_moving_a_wall_gives_to_one_side_what_it_takes_from_the_other(client, made):
    _, _, cand = made
    before = _areas(cand)
    tried = 0
    for wall in cand["movable_walls"]:
        types = {r.rsplit("_", 1)[0] for r in wall["rooms"]}
        if len(wall["rooms"]) != 2 or types & {"passage", "parking"} or wall["max"] < 0.1:
            continue
        response = _edit(client, made, {"kind": "move_wall", "start": wall["start"], "end": wall["end"], "distance": 0.1})
        assert response.status_code == 200
        moved = response.json()["candidates"][0]
        after = _areas(moved)
        change = {r: after[r] - before[r] for r in before if abs(after[r] - before[r]) > 0.01}
        assert set(change) == set(wall["rooms"])
        assert min(change.values()) < 0.0 < max(change.values())
        # the wall stays straight: where garden lies behind a part of it, the house grows or shrinks a little there
        assert sum(change.values()) == pytest.approx(moved["footprint"]["area_sqm"] - cand["footprint"]["area_sqm"], abs=0.02)
        assert abs(sum(change.values())) < 0.5 * max(map(abs, change.values()))
        tried += 1
        if tried == 3:
            break
    assert tried


def test_the_passage_keeps_its_width_when_its_wall_moves(client, made):
    _, _, cand = made
    passage = _first(cand, "passage")
    wall = max((w for w in cand["movable_walls"] if passage in w["rooms"]), key=lambda w: w["max"] - w["min"])
    distance = min(0.1, wall["max"]) or max(-0.1, wall["min"])
    assert distance
    response = _edit(client, made, {"kind": "move_wall", "start": wall["start"], "end": wall["end"], "distance": distance})
    after = response.json()["candidates"][0]
    width = lambda c: next(r["min_width_m"] for r in c["rooms"] if r["id"] == passage)  # noqa: E731
    assert width(after) == pytest.approx(width(cand), abs=0.01)


def test_the_house_has_no_gap_after_a_move(client, made):
    _, _, cand = made
    wall = cand["movable_walls"][0]
    distance = wall["max"] or wall["min"]
    after = _edit(client, made, {"kind": "move_wall", "start": wall["start"], "end": wall["end"], "distance": distance}).json()["candidates"][0]
    rooms = list(_polys(after).values())
    assert sum(p.area for p in rooms) == pytest.approx(unary_union([p.buffer(1e-4) for p in rooms]).area, abs=0.05)


def test_a_broken_result_is_shown_with_its_problem(client, made):
    _, _, cand = made
    response = _edit(client, made, {"kind": "swap_rooms", "room_a": _first(cand, "living"), "room_b": _first(cand, "toilet")})
    assert response.status_code == 200
    changed = response.json()["candidates"][0]
    assert not changed["validation"]["valid"] and changed["validation"]["errors"]
    assert changed["rooms"] and changed["wall_outlines"]


def test_swapped_rooms_keep_their_size(client, made):
    _, _, cand = made
    a, b = _first(cand, "kitchen"), _first(cand, "dining")
    changed = _edit(client, made, {"kind": "swap_rooms", "room_a": a, "room_b": b}).json()["candidates"][0]
    before, after = _polys(cand), _polys(changed)
    assert after[a].centroid.distance(before[a].centroid) > 0.5
    assert after[a].area == pytest.approx(before[a].area, rel=0.35)


def test_locked_rooms_stay_and_the_alternatives_are_valid(client, made):
    _, _, cand = made
    locked = [_first(cand, "living"), _first(cand, "staircase")]
    response = _edit(client, made, {"kind": "replan", "locked": locked})
    assert response.status_code == 200
    options = response.json()["candidates"]
    assert 1 <= len(options) <= 3
    before = _polys(cand)
    for option in options:
        assert option["validation"]["valid"]
        after = _polys(option)
        assert set(after) == set(before)
        for rid in (*locked, _first(cand, "passage"), _first(cand, "parking")):
            assert after[rid].symmetric_difference(before[rid]).area < 0.02, rid
        assert any(after[r].centroid.distance(before[r].centroid) > 0.5 for r in before)
    again = _edit(client, made, {"kind": "replan", "locked": locked}).json()["candidates"]
    assert [_areas(o) for o in again] == [_areas(o) for o in options]


@pytest.mark.parametrize("operation,code", [
    ({"kind": "swap_rooms", "room_a": "living_0", "room_b": "living_0"}, "EDIT_INVALID"),
    ({"kind": "swap_rooms", "room_a": "living_0", "room_b": "nowhere"}, "EDIT_INVALID"),
    ({"kind": "move_wall", "start": {"x": 900, "y": 900}, "end": {"x": 901, "y": 900}, "distance": 0.1}, "EDIT_INVALID"),
    ({"kind": "replan", "locked": ["nowhere"]}, "EDIT_INVALID"),
    ({"kind": "move_wall", "start": {"x": 0, "y": 0}, "end": {"x": 1, "y": 0}, "distance": 1e9}, "INVALID_REQUEST"),
    ({"kind": "replan", "locked": [], "attempt": -1}, "INVALID_REQUEST"),
    ({"kind": "delete_everything"}, "INVALID_REQUEST"),
])
def test_impossible_changes_are_refused(client, made, operation, code):
    response = _edit(client, made, operation)
    assert response.status_code == 422 and response.json()["error_code"] == code


def test_a_verandah_never_ends_up_inside_the_house(client):
    # Found in the browser: the west wall moved in, the living room locked, the rest planned again.
    asked = _request("rectangle", "2bhk")
    asked["rooms"] = [
        {"type": kind, "count": count, "min_area": area}
        for kind, count, area in (("living", 1, 160), ("dining", 1, 90), ("kitchen", 1, 80), ("bedroom", 2, 120), ("toilet", 2, 40), ("verandah", 1, 60))
    ]
    asked["entrance"] = {"side": "front", "width": 1.2}
    asked["preferences"] = {"parking": True, "ventilation_priority": True, "natural_light_priority": True, "vastu": True}
    asked["plot"].update(points=[{"x": x, "y": y} for x, y in ((0, 0), (18, 0), (22, 8), (10, 16), (-2, 8))], facing="south", setback=1.5)
    plans = client.post(GENERATE, json=asked).json()["candidates"]
    assert any(r["type"] == "verandah" for r in plans[0]["rooms"])
    # Not every plan can be planned again with the living room locked: take the first that can.
    moves = (
        (cand, {"kind": "move_wall", "start": w["start"], "end": w["end"], "distance": 1.05})
        for cand in plans for w in cand["movable_walls"]
        if len(w["rooms"]) == 1 and w["max"] >= 1.05 and not w["rooms"][0].startswith(("living", "staircase", "parking"))
    )
    options = []
    for cand, move in moves:
        moved = _edit(client, (asked, None, cand), move).json()["candidates"][0]
        for attempt in range(3):
            replan = {"kind": "replan", "locked": ["living_0"], "attempt": attempt}
            options += _edit(client, (asked, None, moved), replan).json().get("candidates", [])
        if options:
            break
    assert options, "nothing was planned again, so nothing was checked"
    for option in options:
        sitout = _first(option, "verandah")
        outside = [w["length"] for w in option["walls"] if w["type"] == "exterior" and sitout in (w["room_a"], w["room_b"])]
        assert max(outside, default=0.0) >= 0.95


def test_a_house_with_nothing_to_reshuffle_is_divided_afresh(client, monkeypatch):
    # On this notched plot no other arrangement exists inside the parts of the house as they are.
    asked = request_for("ui_notch", "3bhk")
    cand = client.post(GENERATE, json=asked).json()["candidates"][0]
    living = _first(cand, "living")
    operation = {"kind": "replan", "locked": [living]}
    with monkeypatch.context() as parts_only:
        parts_only.setattr(edit_service, "around_locked", lambda *args, **kwargs: [])
        assert _edit(client, (asked, None, cand), operation).status_code == 422

    response = _edit(client, (asked, None, cand), operation)
    assert response.status_code == 200, response.json()
    options = response.json()["candidates"]
    assert 1 <= len(options) <= 3
    before = _polys(cand)
    house = unary_union(list(before.values()))
    for option in options:
        assert option["validation"]["valid"], option["validation"]["errors"]
        after = _polys(option)
        assert set(before) <= set(after)                      # nothing asked for is lost
        for rid in (living, _first(cand, "parking")):
            assert after[rid].symmetric_difference(before[rid]).area < 0.02, rid
        assert unary_union(list(after.values())).symmetric_difference(house).area < 0.1
        assert any(after[r].centroid.distance(before[r].centroid) > 0.5 for r in before)
    again = _edit(client, (asked, None, cand), operation).json()["candidates"]
    assert [_areas(o) for o in again] == [_areas(o) for o in options]


def test_locking_everything_leaves_nothing_to_do(client, made):
    _, _, cand = made
    response = _edit(client, made, {"kind": "replan", "locked": [r["id"] for r in cand["rooms"]]})
    assert response.status_code == 422 and response.json()["error_code"] == "EDIT_INVALID"


def _tampered(cand, change):
    plan = copy.deepcopy(_plan(cand))
    change(plan)
    return plan


@pytest.mark.parametrize("change", [
    lambda p: p["rooms"][0].update(polygon=[{"x": q["x"] + 500, "y": q["y"]} for q in p["rooms"][0]["polygon"]]),     # off the plot
    lambda p: p["rooms"][0].update(polygon=p["rooms"][1]["polygon"]),                                                    # on top of another
    lambda p: p["rooms"][0].update(polygon=[{"x": 5, "y": 5}, {"x": 9, "y": 9}, {"x": 9, "y": 5}, {"x": 5, "y": 9}]),    # crosses itself
    lambda p: p["rooms"][0].update(polygon=[{"x": 5, "y": 5}] * 3),                                                      # a point
], ids=["outside", "overlap", "bow-tie", "point"])
def test_a_tampered_plan_is_refused(client, made, change):
    response = _edit(client, made, {"kind": "check"}, plan=_tampered(made[2], change))
    assert response.status_code == 422 and response.json()["error_code"] == "EDIT_INVALID"


@pytest.mark.parametrize("change", [
    lambda p: p["rooms"].append(p["rooms"][0]),
    lambda p: p["rooms"][0].update(id="<script>alert(1)</script>"),
    lambda p: p["rooms"][0].update(polygon=[{"x": i, "y": i * i} for i in range(200)]),
    lambda p: p.update(rooms=[{**p["rooms"][0], "id": f"r{i}"} for i in range(200)]),
], ids=["same id twice", "markup in id", "too many corners", "too many rooms"])
def test_malformed_plans_never_reach_the_planner_or_come_back(client, made, change):
    response = _edit(client, made, {"kind": "check"}, plan=_tampered(made[2], change))
    assert response.status_code == 422 and response.json()["error_code"] == "INVALID_REQUEST"
    assert "script" not in response.text

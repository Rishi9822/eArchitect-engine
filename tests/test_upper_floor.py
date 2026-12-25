"""A house of two floors: one stair, a first floor over the ground floor, and both can be changed."""
import copy

import pytest
from fastapi.testclient import TestClient
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

from app.layout.doors import generate_doors
from app.layout.strategies.infill import land_around
from app.main import app
from app.services.layout_service import expand_requirements
from app.services.upper_floor import terrace_doors, upper_request
from app.models.input_models import RoomRequirement

GENERATE, EDIT = "/api/v1/layouts/generate", "/api/v1/layouts/edit"
PENTAGON = [(0, 0), (18, 0), (22, 8), (10, 16), (-2, 8)]
GROUND = [("living", 1, 160), ("dining", 1, 90), ("kitchen", 1, 80), ("bedroom", 1, 120), ("toilet", 1, 40)]
UPPER = [("master_bedroom", 1, 140), ("bedroom", 1, 120), ("toilet", 2, 40), ("study", 1, 90)]


def _rooms(programme):
    return [{"type": t, "count": n, "min_area": a} for t, n, a in programme]


def _payload(points=PENTAGON, upper=UPPER, ground=GROUND, **extra):
    return {
        "plot": {"points": [{"x": x, "y": y} for x, y in points], "facing": "south", "setback": 1.0},
        "rooms": _rooms(ground), "upper_rooms": _rooms(upper), "entrance": {"side": "front", "width": 1.2},
        "preferences": {"parking": True}, "candidate_count": 2, "seed": 1, **extra,
    }


@pytest.fixture(scope="module")
def client():
    return TestClient(app)


@pytest.fixture(scope="module")
def made(client):
    asked = _payload()
    response = client.post(GENERATE, json=asked)
    assert response.status_code == 200, response.json()
    return asked, response.json()


def _poly(points):
    return Polygon([(p["x"], p["y"]) for p in points])


def _by_id(floor):
    return {r["id"]: _poly(r["polygon"]) for r in floor["rooms"]}


def _stair(floor):
    return next(r["id"] for r in floor["rooms"] if r["type"] == "staircase")


def _plan(candidate):
    def rooms(floor):
        return [{"id": r["id"], "type": r["type"], "polygon": r["polygon"]} for r in floor["rooms"]]

    plan = {"rooms": rooms(candidate), "spaciousness": candidate["spaciousness"], "added_rooms": candidate["added_rooms"]}
    above = candidate["upper_floors"][0]
    plan["upper"] = {"rooms": rooms(above), "added_rooms": above["added_rooms"]}
    return plan


def _edit(client, made, operation, plan=None):
    asked, body = made
    request = {k: asked[k] for k in ("plot", "rooms", "upper_rooms", "entrance", "preferences")}
    return client.post(EDIT, json={**request, "plan": plan or _plan(body["candidates"][0]), "operation": operation})


# ── what is generated ──

def test_both_floors_are_sound_and_share_the_stair(made):
    _, body = made
    for candidate in body["candidates"]:
        above = candidate["upper_floors"][0]
        assert candidate["level"] == 0 and above["level"] == 1 and above["name"] == "First floor"
        assert candidate["validation"]["valid"], candidate["validation"]["errors"]
        assert above["validation"]["valid"], above["validation"]["errors"]
        assert _stair(candidate) == _stair(above)
        below, over = _by_id(candidate)[_stair(candidate)], _by_id(above)[_stair(above)]
        assert below.symmetric_difference(over).area < 0.02


def test_the_first_floor_stands_on_the_ground_floor(made):
    _, body = made
    for candidate in body["candidates"]:
        above = candidate["upper_floors"][0]
        ground = unary_union(list(_by_id(candidate).values())).buffer(0.01)
        rooms = list(_by_id(above).values())
        assert all(room.difference(ground).area < 0.02 for room in rooms)
        assert not {r["type"] for r in above["rooms"]} & {"parking", "kitchen"}
        assert above["entrances"] == [] and above["parking"] == []
        # what no room stands on is terrace, and nothing is counted twice
        terraces = [_poly(t["polygon"]) for t in above["terraces"]]
        assert all(t.intersection(unary_union(rooms)).area < 0.05 for t in terraces)
        assert all(t.difference(ground).area < 0.02 for t in terraces)


def test_upstairs_every_bedroom_has_its_toilet_and_the_stair_an_opening(made):
    _, body = made
    for candidate in body["candidates"]:
        above = candidate["upper_floors"][0]
        types = {r["id"]: r["type"] for r in above["rooms"]}
        pairs = [{types.get(d["from_room"]), types.get(d["to_room"])} for d in above["doors"]]
        bedrooms = [r for r, t in types.items() if t in ("bedroom", "master_bedroom")]
        attached = [
            bed for bed in bedrooms
            if any(bed in (d["from_room"], d["to_room"]) and "toilet" in {types.get(d["from_room"]), types.get(d["to_room"])}
                   for d in above["doors"])
        ]
        assert len(attached) == len(bedrooms) == 2, pairs
        stair_doors = [d for d in above["doors"] if _stair(above) in (d["from_room"], d["to_room"])]
        assert [d["type"] for d in stair_doors] == ["opening"]


def test_terrace_doors_lead_out_of_a_room_onto_a_terrace(made):
    _, body = made
    found = 0
    for candidate in body["candidates"]:
        above = candidate["upper_floors"][0]
        types = {r["id"]: r["type"] for r in above["rooms"]}
        terraces = [_poly(t["polygon"]) for t in above["terraces"]]
        for door in (d for d in above["doors"] if d["type"] == "terrace"):
            found += 1
            at = Point(door["position"]["x"], door["position"]["y"])
            assert door["to_room"] is None and types[door["from_room"]] not in ("toilet", "staircase")
            assert min(t.exterior.distance(at) for t in terraces) < 0.02
    assert found


def test_the_stair_walls_are_not_offered_for_moving(made):
    _, body = made
    for candidate in body["candidates"]:
        for floor in (candidate, candidate["upper_floors"][0]):
            stair = _stair(floor)
            assert floor["movable_walls"]
            assert not any(stair in wall["rooms"] for wall in floor["movable_walls"])


def test_a_single_floor_answer_has_no_floor_fields(client):
    asked = _payload(upper=[])
    body = client.post(GENERATE, json=asked).json()
    assert all("upper_floors" not in c and "level" not in c for c in body["candidates"])


# ── what is refused ──

@pytest.mark.parametrize("kind", ["parking", "staircase"])
def test_no_parking_or_stair_can_be_asked_for_upstairs(client, kind):
    response = client.post(GENERATE, json=_payload(upper=[(kind, 1, 100)]))
    assert response.status_code == 422 and response.json()["error_code"] == "INVALID_REQUEST"
    assert "points" not in str(response.json()["details"])


def test_the_room_limit_covers_both_floors(client):
    many = [("bedroom", 20, 90)]
    response = client.post(GENERATE, json=_payload(upper=many, ground=[("living", 1, 100), *many]))
    assert response.status_code == 422 and response.json()["error_code"] == "INVALID_REQUEST"


def test_bedrooms_upstairs_need_a_toilet_upstairs(client):
    response = client.post(GENERATE, json=_payload(upper=[("bedroom", 2, 120)]))
    assert response.status_code == 422 and response.json()["error_code"] == "LAYOUT_INFEASIBLE"
    assert "toilet" in response.json()["message"]


def test_a_first_floor_too_big_for_the_plot_says_how_big(client):
    big = [("bedroom", 8, 400), ("toilet", 8, 60)]
    response = client.post(GENERATE, json=_payload(upper=big))
    assert response.status_code == 422 and response.json()["error_code"] == "LAYOUT_INFEASIBLE"
    details = response.json()["details"]
    assert details["required_area_sqft"] > details["available_area_sqft"] > 0


# ── changing it ──

def test_a_saved_house_reopens_with_both_floors(client, made):
    _, body = made
    cand = body["candidates"][0]
    response = _edit(client, made, {"kind": "check"})
    assert response.status_code == 200
    again = response.json()["candidates"][0]
    for before, after in ((cand, again), (cand["upper_floors"][0], again["upper_floors"][0])):
        assert after["validation"]["valid"], after["validation"]["errors"]
        assert {r["id"]: r["area_sqm"] for r in after["rooms"]} == pytest.approx(
            {r["id"]: r["area_sqm"] for r in before["rooms"]}, abs=0.01
        )


def test_moving_a_wall_upstairs_leaves_the_ground_floor_alone(client, made):
    _, body = made
    cand = body["candidates"][0]
    above = cand["upper_floors"][0]
    for wall in above["movable_walls"]:
        if len(wall["rooms"]) < 2 or wall["max"] < 0.1:
            continue
        response = _edit(client, made, {
            "kind": "move_wall", "floor": 1, "start": wall["start"], "end": wall["end"], "distance": 0.1,
        })
        if response.status_code != 200:
            continue
        moved = response.json()["candidates"][0]
        assert _by_id(moved["upper_floors"][0]) != _by_id(above)
        assert all(a.symmetric_difference(b).area < 0.01 for a, b in zip(_by_id(cand).values(), _by_id(moved).values()))
        return
    pytest.fail("no wall upstairs could be moved")


@pytest.mark.parametrize("floor", [0, 1])
def test_the_staircase_cannot_change_places(client, made, floor):
    _, body = made
    cand = body["candidates"][0]
    plan = cand if floor == 0 else cand["upper_floors"][0]
    other = next(r["id"] for r in plan["rooms"] if r["type"] in ("kitchen", "study", "bedroom", "master_bedroom"))
    response = _edit(client, made, {"kind": "swap_rooms", "floor": floor, "room_a": _stair(plan), "room_b": other})
    assert response.status_code == 422 and response.json()["error_code"] == "EDIT_INVALID"


def test_an_upstairs_room_may_not_hang_past_the_ground_floor(client, made):
    _, body = made
    plan = copy.deepcopy(_plan(body["candidates"][0]))
    room = next(r for r in plan["upper"]["rooms"] if r["type"] != "staircase")
    room["polygon"] = [{"x": p["x"] + 6.0, "y": p["y"]} for p in room["polygon"]]
    response = _edit(client, made, {"kind": "check"}, plan)
    assert response.status_code == 422 and response.json()["error_code"] == "EDIT_INVALID"


def test_a_floor_that_is_not_there_cannot_be_changed(client, made):
    _, body = made
    plan = _plan(body["candidates"][0])
    del plan["upper"]
    response = _edit(client, made, {"kind": "replan", "floor": 1, "locked": []}, plan)
    assert response.status_code == 422 and response.json()["error_code"] == "INVALID_REQUEST"


@pytest.mark.parametrize("floor", [0, 1])
def test_planning_a_floor_again_keeps_the_stair_and_the_other_floor(client, made, floor):
    _, body = made
    cand = body["candidates"][0]
    response = _edit(client, made, {"kind": "replan", "floor": floor, "locked": []})
    assert response.status_code == 200, response.json()
    stair = _by_id(cand)[_stair(cand)]
    kept = _by_id(cand if floor == 1 else cand["upper_floors"][0])
    wanted = sorted(r["type"] for r in (cand if floor == 0 else cand["upper_floors"][0])["rooms"] if r["type"] != "passage")
    for option in response.json()["candidates"]:
        floors = (option, option["upper_floors"][0])
        changed, other = floors[floor], floors[1 - floor]
        assert changed["validation"]["valid"], changed["validation"]["errors"]
        assert all(_by_id(f)[_stair(f)].symmetric_difference(stair).area < 0.02 for f in floors)
        assert sorted(r["type"] for r in changed["rooms"] if r["type"] in wanted) == wanted
        assert {k: v.area for k, v in _by_id(other).items()} == pytest.approx({k: v.area for k, v in kept.items()}, abs=0.02)


# ── the parts it is made of ──

def test_upper_rooms_get_their_own_ids_and_a_least_ground_floor():
    upper = upper_request(expand_requirements([RoomRequirement(**r) for r in _rooms(UPPER)]))
    assert all(s.id.startswith("f1_") for s in upper.specs)
    assert upper.min_ground_area_m2 > sum(s.min_area_sqm for s in upper.specs if s.type != "study")


def test_without_a_front_door_the_landing_opens_into_a_bedroom_first():
    rooms = {"passage": box(0, 0, 6, 1.2), "bed": box(0, 1.2, 4, 5), "bath": box(4, 1.2, 6, 5)}
    types = {"passage": "passage", "bed": "bedroom", "bath": "toilet"}

    def pairs(front_door):
        found = generate_doors(rooms, types, "passage", keep_common_toilet=False, front_door=front_door)
        return {frozenset((d["from_room"], d["to_room"])) for d in found}

    assert pairs(False) == {frozenset(("passage", "bed")), frozenset(("bed", "bath"))}


def test_a_terrace_door_is_put_in_the_passage_and_never_in_a_toilet():
    rooms = {"bed": box(0, 0, 4, 4), "bath": box(4, 2, 6, 4), "passage": box(4, 0, 6, 2)}
    types = {"bed": "bedroom", "bath": "toilet", "passage": "passage"}
    roof = [box(6, 0, 9, 4)]
    door, = terrace_doors(rooms, types, roof, 7)
    assert door["id"] == "D007" and door["from_room"] == "passage" and door["to_room"] is None
    assert LineString([(6, 0), (6, 2)]).distance(Point(door["position"]["x"], door["position"]["y"])) < 1e-6
    assert terrace_doors(rooms, types, [box(6, 0, 6.5, 4)], 1) == []          # too small to use
    assert terrace_doors({"bath": rooms["bath"]}, types, roof, 1) == []


def test_land_around_a_room_in_the_middle_has_no_holes():
    pieces = land_around(box(0, 0, 10, 8), [box(4, 3, 6, 5)])
    assert pieces and all(not p.interiors for p in pieces)
    assert sum(p.area for p in pieces) == pytest.approx(80 - 4, abs=0.01)
    assert land_around(box(0, 0, 4, 4), [box(0, 0, 4, 4)]) == []



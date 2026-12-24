"""Arriving through the parking, motorcycle parking on tight plots, living and dining as one, room sizes."""
import copy

import pytest
from fastapi.testclient import TestClient
from shapely.geometry import LineString, Point, Polygon

from app.config import LIVING_DINING, SIZE_CEILING_SQM, TWO_WHEELER, VARIANT_PROGRAM_SPECS
from app.layout.doors import classify_door_edge
from app.layout_audit import audit_candidate
from app.main import app
from app.services.layout_service import _combine_living_dining, _could_fit, _shortfall
from app.layout.bsp import RoomSpec, build_room_specs
from app.layout.strategies.plot_bsp import _Sizer

GENERATE, EDIT = "/api/v1/layouts/generate", "/api/v1/layouts/edit"

TWO_BHK = [("living", 1, 160), ("dining", 1, 90), ("kitchen", 1, 80), ("bedroom", 2, 120), ("toilet", 2, 40)]
# the programme a user reported: study and pooja on a 50 x 40 ft plot
FAMILY = [
    ("living", 1, 180), ("dining", 1, 100), ("kitchen", 1, 90), ("master_bedroom", 1, 150), ("bedroom", 2, 120),
    ("toilet", 2, 40), ("study", 1, 100), ("pooja", 1, 25),
]


def _body(width, depth, setback, road, rooms, **preferences):
    return {
        "plot": {
            "points": [{"x": x, "y": y} for x, y in ((0, 0), (width, 0), (width, depth), (0, depth))],
            "facing": road, "road_side": "front", "setback": setback,
        },
        "rooms": [{"type": t, "count": n, "min_area": a} for t, n, a in rooms],
        "entrance": {"side": "front", "width": 1.2},
        "preferences": {"parking": True, **preferences},
        "candidate_count": 3,
    }


@pytest.fixture(scope="module")
def client():
    return TestClient(app)


def _made(client, request):
    response = client.post(GENERATE, json=request)
    assert response.status_code == 200, response.text
    return request, response.json()


@pytest.fixture(scope="module")
def family(client):
    return _made(client, _body(15.24, 12.19, 0.5, "north", FAMILY))


@pytest.fixture(scope="module")
def narrow(client):
    return _made(client, _body(7.62, 12.19, 0.5, "south", TWO_BHK))      # 25 x 40 ft: no room for a car


@pytest.fixture(scope="module")
def combined(client):
    return _made(client, _body(12.19, 12.19, 0.5, "north", TWO_BHK, living_dining="combined"))


def _poly(shape):
    return Polygon([(p["x"], p["y"]) for p in shape["polygon"]])


def _rooms(candidate, kind):
    return [r for r in candidate["rooms"] if r["type"] == kind]


def _codes(candidate):
    return {w["code"] for w in candidate["validation"]["warnings"]}


def test_the_usual_most_of_a_room_is_a_preference_not_a_limit():
    """As a hard limit it cost rooms and layout options on uneven plots."""
    spec, = build_room_specs([{"type": "living", "min_area_sqm": 16.7}], {})
    leaf = _Sizer(1.6).leaf(spec)                          # a roomy plot: rooms may grow
    assert leaf.pref <= SIZE_CEILING_SQM["living"] < leaf.hi


def test_the_front_door_opens_from_the_parking_into_the_living_room(family):
    _, body = family
    for candidate in body["candidates"]:
        assert candidate["validation"]["valid"], candidate["validation"]["errors"]
        rooms = {r["id"]: r for r in candidate["rooms"]}
        entrance, = candidate["entrances"]
        bay, room = rooms[entrance["from_room"]], rooms[entrance["room_id"]]
        assert bay["type"] == "parking" and room["type"] in ("living", "foyer")
        at = Point(entrance["position"]["x"], entrance["position"]["y"])
        assert _poly(bay).exterior.distance(at) < 0.01 and _poly(room).exterior.distance(at) < 0.01
        # one door in that wall, not two
        assert not [d for d in candidate["doors"] if {d["from_room"], d["to_room"]} == {bay["id"], room["id"]}]
        assert candidate["score"]["adjacency_breakdown"]
        assert all(p["vehicle_type"] == "car" for p in candidate["parking"])


def test_rooms_keep_to_their_size_and_pooja_is_not_behind_a_bedroom(family):
    _, body = family
    for candidate in body["candidates"]:
        assert all(r["area_sqm"] <= 11.6 for r in _rooms(candidate, "study"))
        for kind, usual_most in SIZE_CEILING_SQM.items():       # a preference, so a little over is fine
            assert all(r["area_sqm"] <= 1.15 * usual_most for r in _rooms(candidate, kind)), kind
        rooms = {r["id"]: r["type"] for r in candidate["rooms"]}
        for door in candidate["doors"]:
            pair = {rooms.get(door["from_room"]), rooms.get(door["to_room"])}
            if "pooja" in pair:
                assert not pair & {"bedroom", "master_bedroom", "toilet"}


def test_a_front_door_that_is_not_in_the_parking_wall_fails_the_audit(family):
    _, body = family
    candidate = copy.deepcopy(body["candidates"][0])
    candidate["entrances"][0]["position"]["x"] += 1.0
    result = audit_candidate(candidate, body)
    assert any(e["code"] == "ENTRANCE" for e in result["errors"])


def test_a_front_door_cannot_claim_a_room_that_is_no_parking(family):
    _, body = family
    candidate = copy.deepcopy(body["candidates"][0])
    candidate["entrances"][0]["from_room"] = _rooms(candidate, "kitchen")[0]["id"]
    assert any("not a parking space" in e["message"] for e in audit_candidate(candidate, body)["errors"])


def test_without_room_for_a_car_there_is_parking_for_motorcycles(narrow):
    _, body = narrow
    for candidate in body["candidates"]:
        assert candidate["validation"]["valid"], candidate["validation"]["errors"]
        parking, = candidate["parking"]
        assert parking["vehicle_type"] == TWO_WHEELER
        assert VARIANT_PROGRAM_SPECS[TWO_WHEELER]["min"] <= parking["area_sqm"] <= VARIANT_PROGRAM_SPECS[TWO_WHEELER]["max"]
        space, = _rooms(candidate, "parking")
        assert space["variant"] == TWO_WHEELER
        pieces = [f["type"] for f in candidate["furniture"] if f["room_id"] == space["id"]]
        assert pieces and set(pieces) == {"bike"}
        assert "TWO_WHEELER_PARKING" in _codes(candidate)


def test_living_and_dining_as_one_room_when_asked(combined):
    _, body = combined
    for candidate in body["candidates"]:
        assert candidate["validation"]["valid"], candidate["validation"]["errors"]
        living, = _rooms(candidate, "living")
        assert living["variant"] == LIVING_DINING and not _rooms(candidate, "dining")
        rooms = {r["id"]: r["type"] for r in candidate["rooms"]}
        assert any({rooms.get(d["from_room"]), rooms.get(d["to_room"])} == {"kitchen", "living"} for d in candidate["doors"])
        assert any(f["type"] == "dining_table" and f["room_id"] == living["id"] for f in candidate["furniture"])
        assert "LIVING_DINING_COMBINED" not in _codes(candidate)      # the user chose it: nothing to explain


def test_separate_means_separate_even_when_things_are_left_out(client):
    _, body = _made(client, _body(7.62, 12.19, 0.5, "south", TWO_BHK, living_dining="separate"))
    for candidate in body["candidates"]:
        assert not any(r["variant"] == LIVING_DINING for r in candidate["rooms"])
        assert "LIVING_DINING_COMBINED" not in _codes(candidate)


@pytest.mark.parametrize("made", ["narrow", "combined", "family"])
def test_a_saved_plan_with_these_rooms_reopens_as_it_was(client, request, made):
    asked, body = request.getfixturevalue(made)
    cand = body["candidates"][0]
    plan = {
        "rooms": [{"id": r["id"], "type": r["type"], "variant": r["variant"], "polygon": r["polygon"]} for r in cand["rooms"]],
        "spaciousness": cand["spaciousness"], "added_rooms": cand["added_rooms"],
    }
    edit = {**{k: asked[k] for k in ("plot", "rooms", "entrance", "preferences")}, "plan": plan, "operation": {"kind": "check"}}
    response = client.post(EDIT, json=edit)
    assert response.status_code == 200, response.text
    again = response.json()["candidates"][0]
    assert again["validation"]["valid"], again["validation"]["errors"]
    assert [r["variant"] for r in again["rooms"]] == [r["variant"] for r in cand["rooms"]]
    assert [e.get("from_room") for e in again["entrances"]] == [e.get("from_room") for e in cand["entrances"]]


def test_a_variant_on_the_wrong_kind_of_room_is_refused(client, combined):
    asked, body = combined
    cand = body["candidates"][0]
    rooms = [{"id": r["id"], "type": r["type"], "polygon": r["polygon"]} for r in cand["rooms"]]
    next(r for r in rooms if r["type"] == "kitchen")["variant"] = TWO_WHEELER
    edit = {
        **{k: asked[k] for k in ("plot", "rooms", "entrance", "preferences")},
        "plan": {"rooms": rooms, "spaciousness": cand["spaciousness"]}, "operation": {"kind": "check"},
    }
    assert client.post(EDIT, json=edit).status_code == 422


@pytest.mark.parametrize("other,allowed", [("bedroom", False), ("toilet", False), ("living", True), ("passage", True)])
def test_which_rooms_a_pooja_room_may_open_from(other, allowed):
    assert (classify_door_edge("pooja", other, False) != float("inf")) == allowed


def test_a_study_opens_from_the_kitchen_only_as_a_last_resort():
    assert classify_door_edge("study", "kitchen", True) > classify_door_edge("study", "passage", True) + 10


def test_combining_keeps_every_other_room_and_needs_both():
    rooms = [{"id": f"{t}_0", "type": t, "min_area_sqm": a} for t, a in (("living", 16.0), ("dining", 9.0), ("kitchen", 8.0))]
    merged = _combine_living_dining(rooms)
    assert [r["type"] for r in merged] == ["living", "kitchen"]
    assert merged[0]["variant"] == LIVING_DINING and 18.0 <= merged[0]["min_area_sqm"] <= 25.0
    assert _combine_living_dining(rooms[:1]) == rooms[:1]
    assert rooms[0] == {"id": "living_0", "type": "living", "min_area_sqm": 16.0}      # input untouched


def _plan_with(*kinds, parking=None, valid=True):
    rooms = [{"type": k, "variant": None} for k in kinds]
    if parking is not None:
        rooms.append({"type": "parking", "variant": parking or None})
    return {"rooms": rooms, "parking": [] if parking is None else [{}], "validation": {"valid": valid}}


def test_what_a_plan_lacks_is_weighed():
    asked = {"living": 1, "bedroom": 2}
    full = _plan_with("living", "bedroom", "master_bedroom", parking="")
    bikes = _plan_with("living", "bedroom", "bedroom", parking=TWO_WHEELER)
    none = _plan_with("living", "bedroom", "bedroom")
    fewer = _plan_with("living", "bedroom", parking="")
    cost = lambda plan: _shortfall([plan], asked, True, False)
    assert cost(full) == 0.0 < cost(bikes) < cost(none) < cost(fewer)     # a bedroom counts more than parking
    assert _shortfall([_plan_with("living", valid=False)], asked, True, False) == float("inf")


def test_hopeless_programmes_are_not_tried():
    specs = [RoomSpec(id=f"r{i}", type="bedroom", zone="private", min_area_sqm=10.0) for i in range(5)]
    assert _could_fit(specs, 60.0) and not _could_fit(specs, 50.0)
    stair = RoomSpec(id="staircase_0", type="staircase", zone="service", min_area_sqm=20.0)
    assert _could_fit([*specs, stair], 60.0)          # the stair may be left out

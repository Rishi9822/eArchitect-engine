"""Staircase, furniture and wall outlines: what a plan must show to be believed."""
import math

import pytest
from fastapi.testclient import TestClient
from shapely.geometry import LineString, Polygon, box
from shapely.ops import unary_union

from app.geometry.polygon_utils import compute_inscribed_circle_diameter, contains_circle
from app.geometry.wall_outlines import wall_outlines
from app.layout.furniture import ESSENTIAL, furnish
from app.layout.stairs import MAX_RISER_M, STAIR_CLEAR_LENGTH_M, STAIR_CLEAR_WIDTH_M, place_flight
from app.layout_audit import ESSENTIAL_FURNITURE, audit_candidate
from app.main import app
from benchmarks.layout_benchmark import _request

URL = "/api/v1/layouts/generate"


def _poly(points):
    return Polygon([(p["x"], p["y"]) for p in points])


@pytest.fixture(scope="module")
def bodies():
    client = TestClient(app)
    out = {}
    for plot, programme in (("pentagon", "2bhk"), ("wedge", "1bhk"), ("skewed", "3bhk")):
        response = client.post(URL, json=_request(plot, programme))
        assert response.status_code == 200
        out[plot] = response.json()
    return out


@pytest.fixture(scope="module")
def candidates(bodies):
    return [c for body in bodies.values() for c in body["candidates"]]


# ── staircase ────────────────────────────────────────────────────────────

def test_a_ground_floor_house_gets_a_staircase_without_asking(candidates):
    for cand in candidates:
        stairs = [r for r in cand["rooms"] if r["type"] == "staircase"]
        assert len(stairs) == 1
        opening = [d for d in cand["doors"] if stairs[0]["id"] in (d["from_room"], d["to_room"])]
        assert [d["type"] for d in opening] == ["opening"]
        types = {r["id"]: r["type"] for r in cand["rooms"]}
        reached_from = next(types[i] for i in (opening[0]["from_room"], opening[0]["to_room"]) if i != stairs[0]["id"])
        assert reached_from in ("passage", "living", "foyer")
        flight = next(i for i in cand["furniture"] if i["type"] == "stairs")
        assert flight["details"]["riser_m"] <= MAX_RISER_M and flight["details"]["risers"] % 2 == 0


def test_the_staircase_can_be_switched_off():
    request = _request("rectangle", "1bhk")
    request["preferences"]["staircase"] = False
    body = TestClient(app).post(URL, json=request).json()
    assert all(r["type"] != "staircase" for c in body["candidates"] for r in c["rooms"])


def test_a_flight_needs_its_full_width_and_length():
    room = box(0, 0, STAIR_CLEAR_WIDTH_M, STAIR_CLEAR_LENGTH_M)
    way_in = LineString([(0, 0), (STAIR_CLEAR_WIDTH_M, 0)])
    assert place_flight(room, way_in) is not None
    assert place_flight(box(0, 0, STAIR_CLEAR_WIDTH_M - 0.05, STAIR_CLEAR_LENGTH_M), way_in) is None
    assert place_flight(box(0, 0, STAIR_CLEAR_WIDTH_M, STAIR_CLEAR_LENGTH_M - 0.05), way_in) is None


# ── furniture ────────────────────────────────────────────────────────────

def test_every_room_has_what_it_is_for(candidates):
    for cand in candidates:
        standing = {(i["room_id"], i["type"]) for i in cand["furniture"]}
        for room in cand["rooms"]:
            for needed in ESSENTIAL.get(room["type"], ()):
                assert (room["id"], needed) in standing, (cand["id"], room["id"], needed)


def test_furniture_stands_free_on_the_clear_floor(candidates):
    for cand in candidates:
        floors = {r["id"]: _poly(r["carpet_polygon"]) for r in cand["rooms"]}
        items = [(i, _poly(i["polygon"])) for i in cand["furniture"]]
        for item, shape in items:
            assert shape.area == pytest.approx(item["width_m"] * item["depth_m"], rel=0.01)
            assert shape.difference(floors[item["room_id"]].buffer(0.01)).area < 0.005, item["id"]
        for k, (a, shape) in enumerate(items):
            for b, other in items[k + 1:]:
                assert shape.intersection(other).area < 0.005, (a["id"], b["id"])


def test_the_car_and_the_bed_have_real_sizes(candidates):
    for cand in candidates:
        for item in cand["furniture"]:
            if item["type"] == "car":
                assert item["width_m"] >= 1.7 and item["depth_m"] >= 4.0
            if item["type"] == "bed":
                assert item["width_m"] >= 0.9 and item["depth_m"] >= 1.9


def test_a_bed_that_does_not_fit_is_reported_not_squeezed_in():
    floor = box(0, 0, 2.2, 1.4)
    items, missing = furnish({"bedroom_0": floor}, {"bedroom_0": "bedroom"}, [], [], [], [])
    assert not any(i["type"] == "bed" for i in items)
    assert {"room_id": "bedroom_0", "room_type": "bedroom", "type": "bed"} in missing


def test_furniture_keeps_out_of_the_door_swing():
    floor = box(0, 0, 4.0, 3.2)
    walls = [{"id": "W1", "start": {"x": 0, "y": 0}, "end": {"x": 4.0, "y": 0}}]
    door = {"id": "D1", "type": "internal", "width": 0.9, "wall_id": "W1", "position": {"x": 0.7, "y": 0.0},
            "from_room": "passage", "to_room": "bedroom_0"}
    items, missing = furnish({"bedroom_0": floor}, {"bedroom_0": "bedroom"}, walls, [door], [], [])
    assert not missing
    swing = box(0.25, 0, 1.15, 0.9)
    assert all(_poly(i["polygon"]).intersection(swing).area < 1e-3 for i in items)


def test_the_audit_checks_furniture_by_itself(bodies):
    body = bodies["pentagon"]
    cand = body["candidates"][0]

    def check(furniture):
        result = audit_candidate({**cand, "furniture": furniture}, body)
        return next(c for c in result["audit_checks"] if c["name"] == "FURNITURE_FIT"), result["errors"]

    good, _ = check(cand["furniture"])
    assert good["passed"]
    without_bed, errors = check([i for i in cand["furniture"] if i["type"] != "bed"])
    assert not without_bed["passed"] and without_bed["details"]["without"]
    assert not any(e["code"] == "FURNITURE_FIT" for e in errors)            # a warning, the plan stays usable
    moved = [{**i, "polygon": [{"x": p["x"] + 3.0, "y": p["y"]} for p in i["polygon"]]} for i in cand["furniture"]]
    _, errors = check(moved)
    assert any(e["code"] == "FURNITURE_FIT" for e in errors)


def test_the_audit_and_the_planner_agree_on_what_is_essential():
    assert {k: set(v) for k, v in ESSENTIAL_FURNITURE.items()} == {k: set(v) for k, v in ESSENTIAL.items() if v}


# ── walls as drawn ───────────────────────────────────────────────────────

def test_outside_walls_are_closed_except_for_openings(candidates):
    for cand in candidates:
        by_id = {w["id"]: w for w in cand["walls"]}
        openings = [o for o in (*cand["doors"], *cand["windows"], *cand["entrances"]) if o.get("wall_id")]
        drawn = unary_union([
            Polygon([(p["x"], p["y"]) for p in o["boundary"]], [[(p["x"], p["y"]) for p in h] for h in o["holes"]])
            for o in cand["wall_outlines"]
        ])
        assert drawn.is_valid
        for wall in cand["walls"]:
            line = LineString([(wall["start"]["x"], wall["start"]["y"]), (wall["end"]["x"], wall["end"]["y"])])
            cut = sum(o["width"] for o in openings if by_id[o["wall_id"]] is wall)
            assert line.difference(drawn.buffer(0.03)).length <= cut + 0.05, wall["id"]


def test_wall_pieces_a_rounding_error_apart_are_drawn_without_a_gap():
    def wall(i, a, b):
        return {"id": i, "type": "exterior", "thickness": 0.23, "start": {"x": a[0], "y": a[1]}, "end": {"x": b[0], "y": b[1]}}

    outline = wall_outlines([wall("a", (0, 0), (2.0, 1.0)), wall("b", (2.0012, 1.0011), (4.0, 2.0)), wall("c", (4.0, 2.0), (0, 0.0))], [])
    assert len(outline) == 1


# ── the fast measures behind the planner ─────────────────────────────────

def test_inscribed_circle_of_shapes_with_a_known_answer():
    assert compute_inscribed_circle_diameter(box(0, 0, 3, 5)) == pytest.approx(3.0, abs=0.011)
    side = 4.0
    triangle = Polygon([(0, 0), (side, 0), (side / 2, side * math.sqrt(3) / 2)])
    assert compute_inscribed_circle_diameter(triangle) == pytest.approx(side / math.sqrt(3), abs=0.011)
    corner = Polygon([(0, 0), (6, 0), (6, 2), (2, 2), (2, 6), (0, 6)])
    assert compute_inscribed_circle_diameter(corner) == pytest.approx(4 * (2 - math.sqrt(2)), abs=0.011)
    assert contains_circle(corner, 2.33) and not contains_circle(corner, 2.36)
    assert compute_inscribed_circle_diameter(Polygon()) == 0.0

"""
Entrance side, car bay position and the doors around them.

* the entrance sits on the side the user picked, also on skewed plots;
* the planner builds the house around that side, and the car bay sits next to
  the entrance;
* the entrance room never opens straight into a bedroom when there is another
  way in, and a parking bay never has a door into the passage or a bedroom.
"""
import math

import pytest
from fastapi.testclient import TestClient
from shapely.geometry import Point, Polygon, box
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

from app.layout.doors import classify_door_edge, generate_doors
from app.layout.entrance import _road_side_boundary, access_facing, generate_entrance
from app.main import app

client = TestClient(app)

FACING_BEARING = {"north": 0, "east": 90, "south": 180, "west": 270}
SIDE_OFFSET = {"front": 0, "right": 90, "back": 180, "left": 270}

TWO_BHK = [
    {"type": "living", "count": 1, "min_area": 160},
    {"type": "dining", "count": 1, "min_area": 90},
    {"type": "kitchen", "count": 1, "min_area": 80},
    {"type": "bedroom", "count": 2, "min_area": 120},
    {"type": "toilet", "count": 2, "min_area": 40},
]
RECTANGLE = [(0, 0), (20, 0), (20, 15), (0, 15)]
HEXAGON = [(6, 0), (16, 0), (22, 9), (16, 18), (6, 18), (0, 9)]


def _generate(points, facing, side, parking=True, rooms=TWO_BHK):
    body = {
        "plot": {"points": [{"x": x, "y": y} for x, y in points], "facing": facing, "road_side": "front", "setback": 1.5},
        "rooms": rooms,
        "entrance": {"side": side, "width": 1.2},
        "preferences": {"parking": parking},
        "candidate_count": 3,
    }
    resp = client.post("/api/v1/layouts/generate", json=body)
    assert resp.status_code == 200, resp.text
    return resp.json()["candidates"]


def _angle_between(a, b):
    d = abs(a - b) % 360
    return min(d, 360 - d)


def _entrance_bearing(candidate):
    return float(candidate["entrances"][0]["direction"].replace("deg", ""))


def _poly(points):
    return Polygon([(p["x"], p["y"]) for p in points])


def _ways(candidate):
    """Every way between two spaces: the doors and the front door out of a parking space."""
    ways = [(d["from_room"], d["to_room"]) for d in candidate["doors"]]
    return ways + [(e["from_room"], e["room_id"]) for e in candidate["entrances"] if e.get("from_room")]


def _bay_frontage(candidate, bearing, tolerance):
    """How much of the parking's outline is an outside wall of the house looking ``bearing``."""
    entrance = candidate["entrances"][0]
    outline = unary_union([_poly(r["polygon"]).buffer(0.01, join_style=2) for r in candidate["rooms"]]).exterior
    bay = orient(next(_poly(r["polygon"]) for r in candidate["rooms"] if r["id"] == entrance["from_room"]))
    total = 0.0
    for (x0, y0), (x1, y1) in zip(bay.exterior.coords, list(bay.exterior.coords)[1:]):
        outward = math.degrees(math.atan2(y1 - y0, x0 - x1)) % 360          # compass bearing: 0 = +y, 90 = +x
        if outline.distance(Point((x0 + x1) / 2, (y0 + y1) / 2)) < 0.03 and _angle_between(outward, bearing) <= tolerance:
            total += math.hypot(x1 - x0, y1 - y0)
    return total


# ─────────────────────────────────────────────
# Which edge is "the road"
# ─────────────────────────────────────────────

def test_access_facing_turns_with_the_entrance_side():
    assert access_facing("south", "front") == "south"
    assert access_facing("south", "left") == "east"
    assert access_facing("south", "right") == "west"
    assert access_facing("south", "back") == "north"
    assert access_facing("north", "right") == "east"
    assert access_facing("west", "left") == "south"


def test_flat_road_edge_beats_a_longer_slanted_neighbour():
    inner = Polygon(HEXAGON)
    road = _road_side_boundary(inner, "front", "south")
    ys = {round(y, 6) for _, y in road.coords}
    assert ys == {0.0}, "only the flat south edge should count as the road frontage"


def test_slanted_edges_still_count_when_nothing_faces_the_side_squarely():
    pentagon = Polygon([(0, 0), (18, 0), (22, 8), (10, 16), (-2, 8)])
    road = _road_side_boundary(pentagon, "front", "east")
    assert road is not None and road.length > 3.0


# ─────────────────────────────────────────────
# Entrance on the requested side
# ─────────────────────────────────────────────

# The hexagon's walls face 56, 124, 236 and 304 deg besides north and south, so
# for east/west the best wall available is 34 deg off the side asked for.
@pytest.mark.parametrize(
    "points, side, tolerance",
    [
        (RECTANGLE, "front", 5), (RECTANGLE, "left", 5), (RECTANGLE, "right", 5), (RECTANGLE, "back", 5),
        (HEXAGON, "front", 5), (HEXAGON, "back", 5), (HEXAGON, "left", 35), (HEXAGON, "right", 35),
    ],
)
def test_entrance_faces_the_requested_side(points, side, tolerance):
    for cand in _generate(points, "south", side):
        wanted = (FACING_BEARING["south"] + SIDE_OFFSET[side]) % 360
        if cand["entrances"][0].get("from_room"):
            # arrival through the parking: it is the parking that opens to the side asked for
            assert _bay_frontage(cand, wanted, tolerance) >= 1.0, f"the parking does not open towards {wanted}"
        else:
            assert _angle_between(_entrance_bearing(cand), wanted) <= tolerance, (
                f"entrance faces {_entrance_bearing(cand)} deg, wanted {wanted}"
            )


@pytest.mark.parametrize("side", ["left", "right", "back"])
def test_entrance_room_is_public_on_every_side(side):
    for cand in _generate(RECTANGLE, "north", side):
        types = {r["id"]: r["type"] for r in cand["rooms"]}
        assert types[cand["entrances"][0]["room_id"]] in ("living", "foyer", "passage", "corridor")


# ─────────────────────────────────────────────
# Car bay next to the entrance
# ─────────────────────────────────────────────

@pytest.mark.parametrize("side", ["front", "left", "right", "back"])
def test_car_bay_is_beside_the_entrance(side):
    checked = 0
    for cand in _generate(RECTANGLE, "south", side):
        if not cand["parking"]:
            continue
        ent = cand["entrances"][0]["position"]
        bay = _poly(cand["parking"][0]["polygon"])
        gap = bay.distance(Point(ent["x"], ent["y"]))
        assert gap <= 4.5, f"car bay is {gap:.1f} m from the entrance"
        checked += 1
    assert checked, "parking should fit on a 20 x 15 m plot"


def test_the_front_door_is_in_the_parking_wall_when_the_parking_reaches_the_road():
    inner = box(0, 0, 11, 10)
    rooms = {"living_0": box(0, 0, 8, 5), "parking_0": box(8, 0, 11, 5.5), "bedroom_0": box(0, 5, 8, 10)}
    types = {"living_0": "living", "parking_0": "parking", "bedroom_0": "bedroom"}
    ent = generate_entrance(inner, rooms, types, {"side": "front", "width": 1.2}, "south")
    assert (ent["room_id"], ent["from_room"]) == ("living_0", "parking_0")
    assert (ent["position"]["x"], ent["position"]["y"]) == pytest.approx((8.0, 0.5 + 0.6), abs=1e-3)   # near the road


def test_entrance_moves_towards_the_car_bay():
    inner = box(0, 0, 11, 10)
    rooms = {
        "living_0": box(0, 0, 8, 5),
        "parking_0": box(8, 5, 11, 10),          # behind: no wall shared with the living room
        "bedroom_0": box(0, 5, 8, 10),
    }
    types = {"living_0": "living", "parking_0": "parking", "bedroom_0": "bedroom"}
    ent = generate_entrance(inner, rooms, types, {"side": "front", "width": 1.2}, "south")
    assert ent["room_id"] == "living_0"
    # centre of the 8 m wall would be x = 4; next to the bay it is 0.5 m + half the door from x = 8
    assert ent["position"]["x"] == pytest.approx(8 - 0.5 - 0.6, abs=1e-3)

    without_bay = generate_entrance(
        inner, {k: v for k, v in rooms.items() if k != "parking_0"},
        {k: v for k, v in types.items() if k != "parking_0"}, {"side": "front", "width": 1.2}, "south",
    )
    assert without_bay["position"]["x"] == pytest.approx(4.0, abs=1e-3)


# ─────────────────────────────────────────────
# Doors
# ─────────────────────────────────────────────

@pytest.mark.parametrize("other", ["passage", "corridor", "bedroom", "master_bedroom", "toilet", "study", "pooja"])
def test_parking_never_opens_into_private_rooms(other):
    assert classify_door_edge("parking", other) == math.inf
    assert classify_door_edge(other, "parking") == math.inf


@pytest.mark.parametrize("other", ["living", "dining", "kitchen", "utility", "store"])
def test_parking_may_open_into_public_and_service_rooms(other):
    assert classify_door_edge("parking", other) < math.inf


def test_parking_next_to_the_passage_gets_no_door_into_it():
    rooms = {
        "living_0": box(0, 0, 5, 4),
        "passage_0": box(5, 0, 6.6, 8),
        "parking_0": box(6.6, 0, 9.6, 5.5),
        "bedroom_0": box(0, 4, 5, 8),
    }
    types = {"living_0": "living", "passage_0": "passage", "parking_0": "parking", "bedroom_0": "bedroom"}
    doors = generate_doors(rooms, types, "living_0")
    assert not [d for d in doors if "parking_0" in (d["from_room"], d["to_room"])]


def test_entrance_room_reaches_the_bedroom_through_the_passage():
    rooms = {
        "living_0": box(0, 0, 4, 4),
        "bedroom_0": box(0, 4, 4, 8),
        "passage_0": box(4, 0, 5.6, 8),
    }
    types = {"living_0": "living", "bedroom_0": "bedroom", "passage_0": "passage"}
    doors = generate_doors(rooms, types, "living_0")
    pairs = {frozenset((d["from_room"], d["to_room"])) for d in doors}
    assert frozenset(("living_0", "bedroom_0")) not in pairs
    assert frozenset(("passage_0", "bedroom_0")) in pairs


def test_no_candidate_opens_the_entrance_room_or_parking_into_a_bedroom():
    bedrooms = {"bedroom", "master_bedroom"}
    for side in ("front", "left"):
        for cand in _generate(RECTANGLE, "south", side):
            types = {r["id"]: r["type"] for r in cand["rooms"]}
            entrance_room = cand["entrances"][0]["room_id"]
            for door in cand["doors"]:
                ends = {types.get(door["from_room"]), types.get(door["to_room"])}
                if "parking" in ends:
                    assert not ends & (bedrooms | {"toilet", "passage"}), door
                if entrance_room in (door["from_room"], door["to_room"]):
                    assert not ends & bedrooms, door


# ── the bay always faces the road, and 3 BHK houses keep it ─────────────────

THREE_BHK = [
    {"type": "living", "count": 1, "min_area": 180},
    {"type": "dining", "count": 1, "min_area": 100},
    {"type": "kitchen", "count": 1, "min_area": 90},
    {"type": "master_bedroom", "count": 1, "min_area": 150},
    {"type": "bedroom", "count": 2, "min_area": 120},
    {"type": "toilet", "count": 3, "min_area": 40},
]
L_SHAPE = [(0, 0), (22, 0), (22, 10), (12, 10), (12, 18), (0, 18)]
PENTAGON = [(0, 0), (18, 0), (22, 8), (10, 16), (-2, 8)]


def _road_edges(points, facing, side):
    from app.geometry.normalization import normalize_polygon
    from app.geometry.setback import apply_setback

    inner = apply_setback(normalize_polygon(points), 1.5)
    return _road_side_boundary(inner, "front", access_facing(facing, side))


@pytest.mark.parametrize("points", [L_SHAPE, PENTAGON, HEXAGON])
@pytest.mark.parametrize("side", ["front", "left"])
def test_car_bay_always_touches_the_road(points, side):
    """A bay at the back of the plot, away from the street, is never produced."""
    road = _road_edges(points, "south", side)
    for cand in _generate(points, "south", side):
        for bay in cand["parking"]:
            gap = _poly(bay["polygon"]).distance(road)
            assert gap <= 0.3, f"car bay is {gap:.1f} m away from the road"


def test_candidates_without_a_bay_are_dropped_when_others_have_one():
    for cand in _generate(RECTANGLE, "south", "front"):
        assert cand["parking"], "a parked option exists, so no option may be shown without a bay"


def test_three_bhk_keeps_its_car_bay_on_a_rectangular_plot():
    cands = _generate(RECTANGLE, "south", "front", rooms=THREE_BHK)
    assert cands and all(c["parking"] for c in cands)
    road = _road_edges(RECTANGLE, "south", "front")
    assert all(_poly(c["parking"][0]["polygon"]).distance(road) <= 0.3 for c in cands)


def test_master_bedroom_gets_the_toilet_it_shares_with_a_guest_bedroom():
    rooms = {
        "living_0": box(0, 0, 4, 4),
        "passage_0": box(0, 4, 12, 5.2),
        "bedroom_0": box(0, 5.2, 4, 9),
        "store_0": box(4, 5.2, 6.6, 6.6),
        "toilet_0": box(4, 6.6, 6.6, 9),
        "master_bedroom_0": box(6.6, 5.2, 12, 9),
    }
    types = {r: r.rsplit("_", 1)[0] for r in rooms}
    doors = generate_doors(rooms, types, "living_0")
    pairs = {frozenset((d["from_room"], d["to_room"])) for d in doors}
    assert frozenset(("master_bedroom_0", "toilet_0")) in pairs


# ── drive in, step into the living room ─────────────────────────────────────

def _types(cand):
    return {r["id"]: r["type"] for r in cand["rooms"]}


@pytest.mark.parametrize("side", ["front", "left", "right"])
def test_car_bay_opens_into_the_living_room(side):
    """On a rectangular plot every option puts the bay against the living room, with a door."""
    cands = _generate(RECTANGLE, "south", side)
    assert cands
    for cand in cands:
        assert cand["parking"], "the bay fits a 20 x 15 m plot"
        types = _types(cand)
        living = next(_poly(r["polygon"]) for r in cand["rooms"] if r["type"] == "living")
        bay = _poly(cand["parking"][0]["polygon"])
        assert bay.buffer(0.02).intersection(living.boundary).length >= 1.4
        assert any(
            {types.get(a), types.get(b)} == {"parking", "living"} for a, b in _ways(cand)
        ), "no door between the car bay and the living room"


def test_door_joins_a_bay_to_the_living_room_it_touches():
    rooms = {
        "living_0": box(0, 0, 5, 4),
        "dining_0": box(5, 0, 8, 4),
        "kitchen_0": box(8, 0, 11, 4),
        "parking_0": box(-3, 0, 0, 5.5),
        "passage_0": box(0, 4, 11, 5.2),
    }
    types = {r: r.rsplit("_", 1)[0] for r in rooms}
    pairs = {frozenset((d["from_room"], d["to_room"])) for d in generate_doors(rooms, types, "living_0")}
    assert frozenset(("parking_0", "living_0")) in pairs


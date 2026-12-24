"""The searching planner: uneven plots and long wish lists, with the car bay at the entrance."""
import pytest
import shapely
from fastapi.testclient import TestClient
from shapely.affinity import rotate
from shapely.geometry import Polygon

from app.layout.bsp import RoomSpec
from app.layout.constraints import check_room_inside_boundary, check_room_no_overlap
from app.layout.doors import _own_toilets
from app.layout.strategies import plot_search
from app.layout.strategies.plot_bsp import BAY_CLEAR_WIDTH_M, MAX_BAY_AREA_M2, _Cell, _Shape, clear_way_in
from app.layout.strategies.plot_search import LEFT_OUT_COST, _halls, _pieces, _spread, _thinnest
from app.layout_audit import audit_candidate
from app.main import app
from benchmarks.irregular_benchmark import PROGRAMMES, measure, request_for

URL = "/api/v1/layouts/generate"
# the two plots a user reported: no parking, much unused land, extra rooms missing
REPORTED = [("ui_notch", "3bhk"), ("uneven_notch", "3bhk"), ("uneven_notch", "3bhk_study_pooja"), ("sharp_point", "3bhk"), ("sharp_point", "2bhk_study_utility")]


def _poly(points):
    return Polygon([(p["x"], p["y"]) for p in points])


@pytest.fixture(scope="module", params=REPORTED, ids="-".join)
def reported(request):
    response = TestClient(app).post(URL, json=request_for(*request.param))
    assert response.status_code == 200, response.text
    return request.param[1], response.json()


# ── what the user asked for ──────────────────────────────────────────────

def test_every_requested_room_is_in_every_option(reported):
    programme, body = reported
    for cand in body["candidates"]:
        types = [r["type"] for r in cand["rooms"]]
        for kind, count, _ in PROGRAMMES[programme]:
            assert types.count(kind) >= count, (cand["variation"], kind)
        assert "staircase" in types


def test_the_car_drives_in_from_the_road_and_you_walk_into_the_living_room(reported):
    _, body = reported
    buildable = _poly(body["buildable_area"]["polygon"])
    for cand in body["candidates"]:
        bay = next(r for r in cand["rooms"] if r["type"] == "parking")
        assert cand["parking"][0]["road_access"] is True
        shutter = next(d for d in cand["doors"] if d["type"] == "shutter")
        assert shutter["from_room"] == bay["id"]
        ways = [*cand["doors"], *({"from_room": e.get("from_room"), "to_room": e["room_id"]} for e in cand["entrances"])]
        assert any({w["from_room"], w["to_room"]} == {bay["id"], "living_0"} for w in ways)   # the front door counts
        assert _poly(bay["polygon"]).difference(buildable.buffer(0.02)).area < 0.01


def test_the_house_uses_the_uneven_land(reported):
    programme, body = reported
    best = measure(body, programme)
    assert body["candidates"][0]["strategy"] == "plot_bsp"
    assert body["candidates"][0]["footprint"]["area_sqm"] / body["buildable_area"]["area_sqm"] >= 0.72, best


def test_every_option_passes_the_independent_audit(reported):
    _, body = reported
    for cand in body["candidates"]:
        assert cand["validation"]["valid"] is True
        assert audit_candidate(cand, body)["passed"] is True


# ── the search itself ────────────────────────────────────────────────────

def _specs(rooms):
    from app.models.input_models import RoomRequirement
    from app.services.layout_service import build_room_specs, expand_requirements

    wanted = [RoomRequirement(type=t, count=n, min_area=a) for t, n, a in rooms]
    return build_room_specs(expand_requirements(wanted), {"parking": True, "staircase": True, "spaciousness": "standard"})


SMALL = [("living", 1, 140), ("kitchen", 1, 70), ("bedroom", 1, 110), ("toilet", 1, 40)]
SLANTED = Polygon([(0, 0), (13, 0), (11, 11), (1, 10)])


def _rooms(plans):
    return [{rid: leaf.polygon for rid, leaf in p["room_leaves"].items()} for p in plans]


def test_the_same_plot_gives_the_same_plans():
    first = _rooms(plot_search.generate(SLANTED, _specs(SMALL), facing="south"))
    again = _rooms(plot_search.generate(SLANTED, _specs(SMALL), facing="south"))
    assert first and [{k: v.wkt for k, v in p.items()} for p in first] == [{k: v.wkt for k, v in p.items()} for p in again]


def test_a_turned_plot_gives_the_same_house():
    south = _rooms(plot_search.generate(SLANTED, _specs(SMALL), facing="south"))
    east = _rooms(plot_search.generate(rotate(SLANTED, 90, origin=(0, 0)), _specs(SMALL), facing="east"))
    assert len(south) == len(east) > 0
    for a, b in zip(south, east):
        assert {r: round(p.area, 2) for r, p in a.items()} == {r: round(p.area, 2) for r, p in b.items()}


def test_the_car_bay_is_the_last_room_to_go(monkeypatch):
    tried = []

    class Fruitless(plot_search._Search):
        def run(self, effort=1.0):
            tried.append({self.specs[rid].type for rid in self.optional})
            self.unsolved = []
            return []

    monkeypatch.setattr(plot_search, "_Search", Fruitless)
    rooms = _specs([*SMALL, ("study", 1, 90), ("store", 1, 30)])
    assert plot_search.generate(SLANTED, rooms, facing="south") == []
    assert tried == [set(), set(), {"study", "store"}, {"study", "store", "staircase"}, {"study", "store", "staircase", "parking"}]
    assert LEFT_OUT_COST["parking"] == max(LEFT_OUT_COST.values())
    assert not {"living", "kitchen", "bedroom", "toilet"} & set(LEFT_OUT_COST)


def test_a_slow_computer_gets_fewer_options_instead_of_a_timeout(monkeypatch):
    from app.services import layout_service

    for limit in ("SEARCH_TIME_LIMIT_S", "FINISH_TIME_LIMIT_S"):
        monkeypatch.setattr(layout_service, limit, 0.0)
    response = TestClient(app).post(URL, json=request_for("ui_trapezoid", "2bhk"))
    assert response.status_code == 200
    best = response.json()["candidates"][0]
    assert best["validation"]["valid"] is True and best["parking"]


# ── the odd-shaped car bay ───────────────────────────────────────────────

def _cell(kind, points):
    return _Cell.of(RoomSpec(id=f"{kind}_0", type=kind, zone="service", min_area_sqm=1.0), _Shape(points))


def test_a_bay_may_be_irregular_when_a_car_can_drive_straight_in():
    straight = clear_way_in(_cell("parking", [(0, 0), (3, 0), (3, 5.5), (0, 5.5)]))
    slanted = clear_way_in(_cell("parking", [(0, 0), (4.4, 0), (3.2, 6), (0, 6)]))
    pointed = clear_way_in(_cell("parking", [(0, 0), (4, 0), (0.5, 6), (0, 6)]))
    short = clear_way_in(_cell("parking", [(0, 0), (6, 0), (6, 4), (0, 4)]))
    assert straight == pytest.approx(3.0, abs=0.01)
    assert BAY_CLEAR_WIDTH_M <= slanted < 4.4
    assert pointed < BAY_CLEAR_WIDTH_M and short < BAY_CLEAR_WIDTH_M
    assert MAX_BAY_AREA_M2 < 32.0             # the limit of the audit


# ── pieces of the cutter ─────────────────────────────────────────────────

def test_the_thinnest_part_of_an_l_shape_counts():
    assert _thinnest(_Shape([(0, 0), (5, 0), (5, 1), (0.6, 1), (0.6, 4), (0, 4)])) == pytest.approx(0.6, abs=0.05)


NOTCHED = _Shape([(0, 0), (10, 0), (10, 6), (7, 6), (7, 3), (4, 3), (4, 6), (0, 6)])


def test_a_strip_split_by_a_notch_gives_both_wings():
    left, right = _pieces(NOTCHED, "v", 4.0, 7.0)
    assert (left.bounds[0], left.bounds[2], left.area) == (0.0, 4.0, pytest.approx(8.0))
    assert (right.bounds[0], right.bounds[2], right.area) == (7.0, 10.0, pytest.approx(6.0))


def test_the_rooms_of_a_row_are_dealt_out_to_both_wings():
    """The second wing of a U-shaped plot used to stay empty."""
    wings = _pieces(NOTCHED, "v", 3.0, 7.0)
    areas = {"a": 6.0, "b": 6.0, "c": 9.0}
    assert [tree for tree, _ in _spread(["u", "a", "b", "c"], wings, areas)] == [["u", "a", "b"], "c"]
    alone = _spread("a", wings, areas)
    assert len(alone) == 1 and alone[0][1].area == pytest.approx(12.0)


def test_a_passage_can_run_along_the_notch():
    assert ("v", 3.0, False) in _halls(NOTCHED)              # just in front of it
    assert ("v", 3.0, True) not in _halls(NOTCHED)           # would be cut in two
    assert _halls(_Shape([(0, 0), (10, 0), (10, 6), (0, 6)])) == []


# ── who owns which toilet ────────────────────────────────────────────────

def _edge(a, type_a, b, type_b):
    return {"id_a": a, "type_a": type_a, "id_b": b, "type_b": type_b}


def test_the_master_gets_the_toilet_nobody_else_can_reach():
    edges = [
        _edge("master", "master_bedroom", "t0", "toilet"), _edge("master", "master_bedroom", "t1", "toilet"),
        _edge("t1", "toilet", "hall", "passage"), _edge("bed", "bedroom", "t1", "toilet"),
    ]
    assert _own_toilets(edges) == {"t0": "master"}


def test_one_toilet_always_stays_common():
    edges = [_edge("master", "master_bedroom", "t0", "toilet"), _edge("t0", "toilet", "hall", "passage")]
    assert _own_toilets(edges) == {}


# ── rooms that only touch do not overlap ─────────────────────────────────

def test_touching_rooms_are_no_overlap():
    """GEOS returned a whole room as the overlap of two rooms that share a wall (coordinates of real plans)."""
    dining = [(4.214079650820689, 1.5270517109172255), (0.7832638311978589, -2.203960492922602), (4.315872965392557, -5.452336708274048), (6.235947702299396, -0.3321373019367577)]
    store = [(3.133113127374156, 0.3515006166691208), (4.214079650820689, 1.5270517109172255), (2.346365986138314, 3.2444895634987194), (1.2653994626917813, 2.0689384692506145)]
    living = [(11.020664241512286, 0.6308342538658289), (5.757562286919172, 5.258125234078565), (1.9895892187596957, 0.97241540846206), (7.252691173352809, -3.6548755717506767)]
    plot = [(13.856113105704699, -1.8620771636456217), (1.0284308645343512, 9.415952189329648), (-5.86071863962193, 1.5802019899457864), (6.6340446154243535, -9.405126777913697)]
    assert check_room_no_overlap({"dining_0": Polygon(dining), "store_0": Polygon(store)}) == []
    assert check_room_inside_boundary({"living_0": Polygon(living)}, Polygon(plot)) == []


def test_real_overlaps_are_still_found():
    rooms = {"a": shapely.box(0, 0, 4, 4), "b": shapely.box(3, 0, 6, 4)}
    assert [e["code"] for e in check_room_no_overlap(rooms)] == ["ROOM_NO_OVERLAP"]
    assert [e["code"] for e in check_room_inside_boundary(rooms, shapely.box(0, 0, 4, 4))] == ["ROOM_INSIDE_BOUNDARY"]

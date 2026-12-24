"""
Larger programmes (3 BHK and up), the spine layout, graduated degradation and
the "generous" room-size preference.
"""
import copy
import random

import pytest

from app.config import SPACIOUSNESS_FACTORS, scaled_program_specs, size_factor, ROOM_PROGRAM_SPECS
from app.layout.strategies import architect
from app.services.layout_service import _degradation_ladder
from app.testing.corpus import CORPUS_20
from tests.test_architect_planner import _inputs

THREE_BHK = [
    {"type": "living", "count": 1, "min_area": 180},
    {"type": "dining", "count": 1, "min_area": 100},
    {"type": "kitchen", "count": 1, "min_area": 90},
    {"type": "master_bedroom", "count": 1, "min_area": 150},
    {"type": "bedroom", "count": 2, "min_area": 120},
    {"type": "toilet", "count": 3, "min_area": 40},
]


def _item(plot_id, rooms=THREE_BHK, **prefs):
    item = copy.deepcopy(next(i for i in CORPUS_20 if i["id"] == plot_id))
    item["request"]["rooms"] = copy.deepcopy(rooms)
    item["request"]["preferences"] = {"parking": False, **prefs}
    return item


@pytest.mark.parametrize("plot_id", ["rect_20x15_north", "rect_18x14_south", "rect_22x16_west"])
@pytest.mark.parametrize("variation", ["spine_hub", "spine_hub_mirror"])
def test_spine_plans_a_three_bhk_on_a_rectangle(plot_id, variation):
    req, inner, specs = _inputs(_item(plot_id))
    result = architect.generate(inner, specs, random.Random(0), req.plot.facing, variation, req.plot.road_side)
    leaves = result["room_leaves"]
    for spec in specs:
        assert spec.id in leaves, f"{spec.id} not placed"
    assert architect.PASSAGE_ID in leaves
    footprint = result["footprint_polygon"]
    assert footprint.is_valid and footprint.geom_type == "Polygon"
    assert sum(leaf.polygon.area for leaf in leaves.values()) == pytest.approx(footprint.area, abs=1e-3)
    # the hall is a wide, long strip between the bedroom columns
    hall = leaves[architect.PASSAGE_ID].polygon
    short = min(hall.bounds[2] - hall.bounds[0], hall.bounds[3] - hall.bounds[1])
    assert short == pytest.approx(architect.SPINE_WIDTH_M, abs=1e-2)


def test_spine_is_skipped_for_a_one_bedroom_programme():
    rooms = [
        {"type": "living", "count": 1, "min_area": 150},
        {"type": "kitchen", "count": 1, "min_area": 80},
        {"type": "bedroom", "count": 1, "min_area": 120},
        {"type": "toilet", "count": 1, "min_area": 40},
    ]
    req, inner, specs = _inputs(_item("rect_20x15_north", rooms))
    with pytest.raises(architect.PlanningError):
        architect.generate(inner, specs, random.Random(0), req.plot.facing, "spine_hub", req.plot.road_side)


@pytest.mark.parametrize("plot_id", ["rect_20x15_north", "l_shape_standard", "trapezoid_wide_front"])
def test_api_returns_valid_three_bhk_on_irregular_plots(client, plot_id):
    resp = client.post("/api/v1/layouts/generate", json=_item(plot_id)["request"])
    assert resp.status_code == 200, resp.text
    body = resp.json()
    best = body["candidates"][0]
    assert best["validation"]["valid"] is True
    types = [r["type"] for r in best["rooms"]]
    assert types.count("toilet") == 3 and types.count("bedroom") == 2 and "master_bedroom" in types
    assert not any(w["code"] == "PROGRAM_DEGRADED" for w in body["warnings"])


def test_programme_that_cannot_fit_is_reduced_not_rejected(client):
    request = _item("rect_15x12_east")["request"]
    request["plot"]["points"] = [{"x": x, "y": y} for x, y in ((0, 0), (13, 0), (13, 11), (0, 11))]
    resp = client.post("/api/v1/layouts/generate", json=request)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert any(w["code"] == "PROGRAM_DEGRADED" for w in body["warnings"])
    best = body["candidates"][0]
    assert best["validation"]["valid"] is True
    assert sum(r["type"] in ("bedroom", "master_bedroom", "toilet") for r in best["rooms"]) < 6


def test_three_bhk_fits_a_compact_plot(client):
    """15 x 12 m used to lose a bedroom."""
    body = client.post("/api/v1/layouts/generate", json=_item("rect_15x12_east")["request"]).json()
    types = [r["type"] for r in body["candidates"][0]["rooms"]]
    assert types.count("bedroom") == 2 and "master_bedroom" in types and types.count("toilet") == 3
    assert not any(w["code"] == "PROGRAM_DEGRADED" for w in body["warnings"])


def test_degradation_ladder_steps_down_gradually():
    reqs = [
        {"type": "living"}, {"type": "dining"}, {"type": "kitchen"},
        {"type": "master_bedroom"}, {"type": "bedroom"}, {"type": "bedroom"},
        {"type": "toilet"}, {"type": "toilet"}, {"type": "toilet"},
        {"type": "study"}, {"type": "pooja"},
    ]
    from shapely.geometry import box
    ladder = _degradation_ladder(reqs, box(0, 0, 15, 12))
    types = [[r["type"] for r in level] for level in ladder]
    assert "study" not in types[0] and "pooja" not in types[0]           # extras go first
    assert types[0].count("bedroom") == 2
    beds = [sum(t in ("bedroom", "master_bedroom") for t in level) for level in types]
    assert beds == sorted(beds, reverse=True)                             # a bedroom is only given up once
    assert min(beds) == 1
    assert any("master_bedroom" in level for level in types)
    for level in types:
        assert level.count("toilet") >= 1
        if "master_bedroom" in level:
            assert level.count("toilet") >= 2                             # a master needs a toilet of its own
            assert [t.replace("master_", "") for t in level] in types     # also tried as an ordinary bedroom


def test_generous_rooms_use_more_of_the_plot(client):
    base = _item("rect_20x15_north", rooms=[
        {"type": "living", "count": 1, "min_area": 160},
        {"type": "dining", "count": 1, "min_area": 90},
        {"type": "kitchen", "count": 1, "min_area": 80},
        {"type": "bedroom", "count": 2, "min_area": 120},
        {"type": "toilet", "count": 2, "min_area": 40},
    ])
    base["request"]["preferences"]["spaciousness"] = "standard"
    standard = client.post("/api/v1/layouts/generate", json=base["request"]).json()
    generous_req = copy.deepcopy(base["request"])
    generous_req["preferences"]["spaciousness"] = "generous"
    generous = client.post("/api/v1/layouts/generate", json=generous_req)
    assert generous.status_code == 200, generous.text
    g = generous.json()["candidates"][0]
    s = standard["candidates"][0]
    assert g["validation"]["valid"] is True
    assert g["measurements"]["built_up_area_sqm"] > s["measurements"]["built_up_area_sqm"] * 1.05
    # toilets keep their standard size
    toilets = [r["area_sqm"] for r in g["rooms"] if r["type"] == "toilet"]
    assert all(a <= ROOM_PROGRAM_SPECS["toilet"]["max"] + 0.2 for a in toilets)


def test_spaciousness_only_accepts_known_values(client):
    req = _item("rect_20x15_north")["request"]
    req["preferences"]["spaciousness"] = "enormous"
    resp = client.post("/api/v1/layouts/generate", json=req)
    assert resp.status_code == 422
    assert resp.json()["error_code"] == "INVALID_REQUEST"


def test_size_factor_only_enlarges_selected_room_types():
    assert size_factor("bedroom", "generous") == SPACIOUSNESS_FACTORS["generous"] > 1.0
    for fixed in ("toilet", "parking", "passage", "pooja"):
        assert size_factor(fixed, "generous") == 1.0
    assert size_factor("bedroom", None) == 1.0
    scaled = scaled_program_specs("generous")
    assert scaled["bedroom"]["max"] > ROOM_PROGRAM_SPECS["bedroom"]["max"]
    assert scaled["toilet"]["max"] == ROOM_PROGRAM_SPECS["toilet"]["max"]
    assert scaled["bedroom"]["min"] == ROOM_PROGRAM_SPECS["bedroom"]["min"]
    assert scaled_program_specs("standard") is ROOM_PROGRAM_SPECS
    assert ROOM_PROGRAM_SPECS["bedroom"]["max"] == 15.0          # the shared table is never mutated


def test_rotated_plot_gives_the_same_door_graph(client):
    """Door ordering must not depend on ~1e-12 coordinate noise."""
    import math

    def rotated(points, deg):
        cx = sum(x for x, _ in points) / len(points)
        cy = sum(y for _, y in points) / len(points)
        a = math.radians(deg)
        return [
            (round(cx + (x - cx) * math.cos(a) - (y - cy) * math.sin(a), 4),
             round(cy + (x - cx) * math.sin(a) + (y - cy) * math.cos(a), 4))
            for x, y in points
        ]

    base = _item("rect_20x15_north")["request"]
    pts = [(p["x"], p["y"]) for p in base["plot"]["points"]]
    graphs = []
    for deg in (0, 17, 143):
        req = copy.deepcopy(base)
        req["plot"]["points"] = [{"x": x, "y": y} for x, y in rotated(pts, deg)]
        req["candidate_count"] = 1
        best = client.post("/api/v1/layouts/generate", json=req).json()["candidates"][0]
        graphs.append(sorted((d["from_room"] or "", d["to_room"] or "", d["type"]) for d in best["doors"]))
    assert graphs[0] == graphs[1] == graphs[2]

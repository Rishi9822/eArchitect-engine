"""
Footprint-first architect planner: geometric invariants on irregular plots.

The planner works in a road-aligned frame and tiles an orthogonal footprint with
rooms.  These tests assert the properties the rest of the pipeline relies on.
"""
import math
import random

import pytest
from shapely.geometry import Polygon
from shapely.ops import unary_union

from app.config import SQ_FT_TO_SQ_M
from app.geometry.normalization import normalize_polygon
from app.geometry.setback import apply_setback
from app.layout.bsp import build_room_specs
from app.layout.frame import road_frame, to_uv, to_xy
from app.layout.strategies import architect
from app.models.input_models import GenerateLayoutRequest
from app.testing.corpus import CORPUS_20

VARIATIONS = [
    "rows_public_front", "cols_central_passage", "rows_living_hub",
    "rows_public_front_mirror", "cols_central_passage_mirror",
    "rows_living_hub_mirror", "strip_side_passage", "strip_side_passage_mirror",
]


def _inputs(item, stairs=True):
    req = GenerateLayoutRequest(**item["request"])
    plot = normalize_polygon([(p.x, p.y) for p in req.plot.points])
    inner = apply_setback(plot, req.plot.setback)
    reqs = [
        {
            "id": f"{rr.type}_{i}", "type": rr.type,
            "min_area_sqm": rr.min_area * SQ_FT_TO_SQ_M,
            "min_width_m": 2.0, "min_length_m": 2.0,
            "preferred_aspect_ratio": 2.0, "max_aspect_ratio": 3.5, "priority": 50,
        }
        for rr in req.rooms for i in range(rr.count)
    ]
    specs = build_room_specs(reqs, {**req.preferences.model_dump(), "staircase": stairs})
    return req, inner, specs


def _plan(item, variation, stairs=True):
    req, inner, specs = _inputs(item, stairs)
    return inner, specs, architect.generate(
        inner, specs, random.Random(0), req.plot.facing, variation, req.plot.road_side,
    )


@pytest.mark.parametrize("item", CORPUS_20, ids=[i["id"] for i in CORPUS_20])
def test_every_corpus_plot_has_a_plan(item):
    """At least one variation plans every corpus plot (convex, L/T, concave)."""
    planned = []
    for stairs in (True, False):         # the service leaves the staircase out last of all
        for variation in VARIATIONS:
            try:
                planned.append(_plan(item, variation, stairs))
            except architect.PlanningError:
                continue
        if planned:
            break
    assert planned, f"{item['id']}: no variation produced a plan"

    for inner, specs, result in planned:
        leaves = result["room_leaves"]
        polys = {rid: leaf.polygon for rid, leaf in leaves.items()}
        footprint = result["footprint_polygon"]

        # rooms tile the footprint exactly: no overlap, no gap
        assert isinstance(footprint, Polygon) and footprint.is_valid
        assert sum(p.area for p in polys.values()) == pytest.approx(footprint.area, abs=1e-3)
        assert unary_union(list(polys.values())).symmetric_difference(footprint).area < 1e-3
        # ... and the footprint lies inside the buildable polygon (mm tolerance)
        assert footprint.difference(inner.buffer(2e-3)).area < 1e-3
        # every requested room is placed, except an optional parking bay that was reported
        omitted = set(result["omitted_optional_rooms"])
        for spec in specs:
            assert spec.id in leaves or spec.id in omitted
        # orthogonal rooms with no slivers
        for poly in polys.values():
            assert len(poly.exterior.coords) - 1 == 4
        assert result["dead_polygons"] == []


def test_road_frame_round_trips_exactly():
    item = next(i for i in CORPUS_20 if i["id"] == "pentagon_standard")
    _, inner, _ = _inputs(item)
    origin, u_hat, v_hat = road_frame(inner, "north", "front")
    # orthonormal basis
    assert math.hypot(*u_hat) == pytest.approx(1.0)
    assert math.hypot(*v_hat) == pytest.approx(1.0)
    assert u_hat[0] * v_hat[0] + u_hat[1] * v_hat[1] == pytest.approx(0.0, abs=1e-12)
    back = to_xy(to_uv(inner, origin, u_hat, v_hat), origin, u_hat, v_hat)
    assert back.symmetric_difference(inner).area < 1e-9


def test_planner_is_deterministic():
    item = next(i for i in CORPUS_20 if i["id"] == "l_shape_stepped")
    a = _plan(item, "rows_public_front")[2]["room_leaves"]
    b = _plan(item, "rows_public_front")[2]["room_leaves"]
    assert {k: v.polygon.wkt for k, v in a.items()} == {k: v.polygon.wkt for k, v in b.items()}


def test_narrow_plot_uses_strip_template():
    plot = [(0, 0), (8, 0), (8, 30), (0, 30)]
    item = {"request": {
        "plot": {"points": [{"x": x, "y": y} for x, y in plot], "facing": "south", "road_side": "front", "setback": 1.0},
        "rooms": [
            {"type": "living", "count": 1, "min_area": 160}, {"type": "dining", "count": 1, "min_area": 100},
            {"type": "kitchen", "count": 1, "min_area": 90}, {"type": "bedroom", "count": 2, "min_area": 130},
            {"type": "toilet", "count": 2, "min_area": 40},
        ],
        "preferences": {"parking": False},
    }}
    _, _, result = _plan(item, "strip_side_passage")
    assert result["footprint_polygon"].bounds  # planned
    with pytest.raises(architect.PlanningError):
        _plan(item, "cols_central_passage")   # 6 m is too narrow for two columns


def test_unplannable_plot_raises_planning_error():
    item = {"request": {
        "plot": {"points": [{"x": 0, "y": 0}, {"x": 6, "y": 0}, {"x": 6, "y": 5}, {"x": 0, "y": 5}],
                 "facing": "north", "road_side": "front", "setback": 1.0},
        "rooms": [{"type": "living", "count": 1, "min_area": 150}, {"type": "bedroom", "count": 3, "min_area": 120}],
        "preferences": {},
    }}
    with pytest.raises(architect.PlanningError):
        _plan(item, "rows_public_front")

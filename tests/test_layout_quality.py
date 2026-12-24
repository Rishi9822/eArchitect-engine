"""Layout quality on irregular plots: rooms and car bay kept, repeatable results, sensible sizes."""
import random

import pytest
from shapely.geometry import Polygon, box

from app.config import resolve_spaciousness
from app.layout.entrance import _road_side_boundary
from app.layout.strategies import architect
from app.services.layout_service import _degradation_ladder
from benchmarks.layout_benchmark import PLOTS, _request

URL = "/api/v1/layouts/generate"


def _types(candidate):
    return [r["type"] for r in candidate["rooms"]]


@pytest.mark.parametrize("plot", ["skewed", "pentagon", "t_shape", "wedge", "deep_narrow", "l_shape"])
def test_three_bhk_keeps_every_room_and_the_car_bay_on_irregular_plots(client, plot):
    resp = client.post(URL, json=_request(plot, "3bhk"))
    assert resp.status_code == 200, resp.text
    body = resp.json()
    best = body["candidates"][0]
    assert best["validation"]["valid"] is True
    types = _types(best)
    assert types.count("bedroom") == 2 and "master_bedroom" in types and types.count("toilet") == 3
    assert best["parking"], "the car bay was asked for"
    assert not any(w["code"] == "PROGRAM_DEGRADED" for w in body["warnings"])


def test_two_bhk_on_a_notched_plot_has_a_car_bay(client):
    body = client.post(URL, json=_request("notch", "2bhk")).json()
    assert all(c["parking"] for c in body["candidates"])


def _capture_planner_input(client, monkeypatch, plot, programme):
    from app.optimization import candidates

    seen = {}
    real = candidates.dispatch_strategy

    def spy(**kwargs):
        seen.setdefault(kwargs["variation"], kwargs)
        return real(**kwargs)

    monkeypatch.setattr(candidates, "dispatch_strategy", spy)
    client.post(URL, json=_request(plot, programme))
    return seen


def test_plan_does_not_depend_on_machine_speed(client, monkeypatch):
    """The search is limited by work, not by the clock: a slow clock gives the same house."""
    kwargs = _capture_planner_input(client, monkeypatch, "skewed", "3bhk")
    kwargs = next(iter(kwargs.values()))         # the same plot and rooms go to every planner

    def plan():
        result = architect.generate(
            kwargs["inner_polygon"], kwargs["specs"], random.Random(0), facing=kwargs["facing"],
            variation="spine_hub", entrance_width=kwargs["entrance_width"], time_budget_s=1.0,
        )
        return {rid: leaf.polygon.wkt for rid, leaf in result["room_leaves"].items()}

    fast = plan()
    real_clock = architect.time.perf_counter
    start = real_clock()

    class SlowMachine:
        @staticmethod
        def perf_counter():      # every measured second looks like 2.5
            return start + 2.5 * (real_clock() - start)

    monkeypatch.setattr(architect, "time", SlowMachine)
    assert plan() == fast


def test_budget_share_never_exceeds_what_is_left():
    fitter = architect._Fitter(box(0, 0, 10, 10))
    budget = architect._Budget(fitter, 1.0)
    assert budget.share(10).limit == pytest.approx(0.2 * architect.WORK_PER_SECOND)
    assert budget.share(1).limit == pytest.approx(budget.limit)
    fitter.work = architect.WORK_PER_SECOND
    assert budget.spent() and budget.share(3).spent()


def test_cached_fit_matches_exact_containment():
    """The cached span lookup agrees with real polygon containment."""
    poly = Polygon(PLOTS["l_shape"])
    fitter = architect._Fitter(poly)
    rng = random.Random(3)
    for _ in range(400):
        u, v = round(rng.uniform(-1, 21), 3), round(rng.uniform(-1, 19), 3)
        rect = (u, v, round(u + rng.uniform(1, 9), 3), round(v + rng.uniform(1, 9), 3))
        exact = poly.buffer(0.004).contains(box(*rect))
        strict = poly.buffer(-0.004).contains(box(*rect))
        if exact == strict:           # skip rectangles within millimetres of the edge
            assert fitter.covers(rect) == exact, rect


def test_window_area_leaves_room_for_the_front_door():
    room = (0.0, 0.0, 3.44, 6.25)
    bay_and_house = [(-3.0, 0.0, 0.0, 6.25), (3.44, 0.0, 6.0, 6.25), (0.0, 6.25, 3.44, 9.0)]
    with_door = architect._window_area(room, bay_and_house, 1.2)
    without = architect._window_area(room, bay_and_house, 0.0)
    assert with_door == pytest.approx(1.14 * 2.1, abs=0.01)      # what the window placer achieves
    assert without == pytest.approx(0.6 * 3.44 * 2.1, abs=0.01)


def test_outside_segments_skip_shared_walls():
    segments = architect._outside_segments((0, 0, 4, 4), [(4, 1, 6, 3), (0, 4, 4, 6)])
    assert sorted(length for _, length in segments) == [1, 1, 4, 4]
    assert [length for front, length in segments if front] == [4]


@pytest.mark.parametrize("area,parking,expected", [(700.0, True, "generous"), (150.0, True, "standard"), (150.0, False, "standard")])
def test_auto_room_size_follows_the_plot(area, parking, expected):
    rooms = ["living", "dining", "kitchen", "bedroom", "bedroom", "toilet", "toilet"]
    assert resolve_spaciousness("auto", rooms, area, parking) == expected
    assert resolve_spaciousness("standard", rooms, area, parking) == "standard"
    assert resolve_spaciousness("generous", rooms, area, parking) == "generous"


def test_big_plot_gets_bigger_rooms_unless_standard_is_chosen(client):
    auto = _request("large_irregular", "2bhk")
    standard = _request("large_irregular", "2bhk")
    standard["preferences"]["spaciousness"] = "standard"
    bodies = [client.post(URL, json=r).json() for r in (auto, standard)]
    assert [b["layout"]["spaciousness"] for b in bodies] == ["generous", "standard"]
    big, small = (b["candidates"][0] for b in bodies)
    assert big["validation"]["valid"] and small["validation"]["valid"]
    assert big["measurements"]["built_up_area_sqm"] > 1.05 * small["measurements"]["built_up_area_sqm"]


def test_a_shared_toilet_is_tried_before_losing_a_bedroom():
    reqs = [{"type": t} for t in (
        "living", "kitchen", "master_bedroom", "bedroom", "bedroom", "toilet", "toilet", "toilet",
    )]
    first = [r["type"] for r in _degradation_ladder(reqs, box(0, 0, 15, 12))[0]]
    assert first.count("bedroom") == 2 and "master_bedroom" in first and first.count("toilet") == 2


def test_house_at_an_angle_has_its_entrance_on_the_front_wall_only():
    """Front turned 38 deg off north: its side wall is only 52 deg off and must not count."""
    from shapely.affinity import rotate

    house = rotate(box(0, 0, 12, 9), 38, origin=(0, 0))
    road = _road_side_boundary(house, "front", "north")
    assert road.length == pytest.approx(12.0, abs=1e-6)

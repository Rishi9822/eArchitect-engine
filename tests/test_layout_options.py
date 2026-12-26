"""Every option shown is a house that takes the shape of the plot, and looks different from the others."""
import itertools

import pytest
from fastapi.testclient import TestClient
from shapely.affinity import translate
from shapely.geometry import Polygon, box

from app.layout.ground import MIN_VISIBLE_CHANGE, ground_by_use, visible_change
from app.main import app
from benchmarks.layout_benchmark import _request

URL = "/api/v1/layouts/generate"


def _ground(candidate):
    return ground_by_use((r["type"], Polygon([(p["x"], p["y"]) for p in r["polygon"]])) for r in candidate["rooms"])


# These used to be filled up with rectangular houses, or to show fewer than three options.
@pytest.mark.parametrize("plot,programme", [
    ("hexagon", "2bhk"), ("t_shape", "3bhk"), ("notch", "2bhk"), ("rectangle", "1bhk"), ("trapezoid", "1bhk"),
])
def test_three_different_options_that_all_follow_the_plot(plot, programme):
    body = TestClient(app).post(URL, json=_request(plot, programme)).json()
    options = body["candidates"]
    assert [c["strategy"] for c in options] == ["plot_bsp"] * 3
    assert not any(w["code"] == "FEWER_THAN_3_DISTINCT_VALID" for w in body["warnings"])
    assert len({c["id"] for c in options}) == 3
    best = max(c["score"]["overall"] for c in options)
    for option in options:
        assert option["validation"]["valid"] and option["parking"] and option["movable_walls"]
        assert option["score"]["overall"] >= best - 0.1
    for a, b in itertools.combinations(options, 2):
        assert visible_change(_ground(a), _ground(b)) >= MIN_VISIBLE_CHANGE - 0.01


def test_near_copies_are_not_added_to_make_up_three():
    # Three bedrooms on a deep narrow plot: two clearly different houses keep every essential rule.
    # The other plans move a quarter of the floor or less, so the answer says there are only two.
    body = TestClient(app).post(URL, json=_request("deep_narrow", "3bhk")).json()
    options = body["candidates"]
    assert [c["strategy"] for c in options] == ["plot_bsp"] * 2
    assert any(w["code"] == "FEWER_THAN_3_DISTINCT_VALID" for w in body["warnings"])
    assert all(c["validation"]["valid"] and c["parking"] for c in options)
    assert visible_change(_ground(options[0]), _ground(options[1])) >= 0.2


def test_the_same_request_gives_the_same_options():
    client = TestClient(app)
    request = {**_request("t_shape", "2bhk"), "seed": 7}
    first, second = (client.post(URL, json=request).json()["candidates"] for _ in range(2))
    assert [(c["id"], c["variation"], c["rooms"]) for c in first] == [(c["id"], c["variation"], c["rooms"]) for c in second]


def test_no_more_options_than_asked_for():
    request = {**_request("notch", "2bhk"), "candidate_count": 1}
    options = TestClient(app).post(URL, json=request).json()["candidates"]
    assert options and all("_alt" not in c["variation"] for c in options)


def test_visible_change_counts_rooms_by_use():
    left, right = box(0, 0, 4, 4), box(4, 0, 8, 4)
    plan = ground_by_use([("bedroom", left), ("living", right)])
    assert visible_change(plan, plan) == 0.0
    assert visible_change(plan, ground_by_use([("living", left), ("bedroom", right)])) == pytest.approx(1.0)
    two_beds = ground_by_use([("bedroom", left), ("bedroom", right)])
    assert visible_change(two_beds, ground_by_use([("bedroom", right), ("bedroom", left)])) == pytest.approx(0.0, abs=1e-9)
    moved = {kind: translate(poly, 1.0, 0.0) for kind, poly in plan.items()}
    assert visible_change(plan, moved) == pytest.approx(0.25)
    assert visible_change({}, {}) == 0.0

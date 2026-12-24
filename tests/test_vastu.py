"""Vastu is a preference: it changes which sound plan comes first, never what is sound."""
import pytest
from fastapi.testclient import TestClient

from app.layout.vastu import VASTU_RULES, rate, vastu_report, vastu_score, zone_of
from app.main import app
from benchmarks.layout_benchmark import _request

URL = "/api/v1/layouts/generate"
HOUSE = (0.0, 0.0, 9.0, 9.0)


@pytest.mark.parametrize("point,zone", [
    ((1, 8), "NW"), ((4.5, 8), "N"), ((8, 8), "NE"), ((1, 4.5), "W"), ((4.5, 4.5), "C"),
    ((8, 4.5), "E"), ((1, 1), "SW"), ((4.5, 1), "S"), ((8, 1), "SE"), ((9, 9), "NE"), ((0, 0), "SW"),
])
def test_the_nine_zones(point, zone):
    assert zone_of(point, HOUSE) == zone


def test_the_best_known_rules():
    assert rate("kitchen", "SE") == "ideal" and rate("kitchen", "NE") == "avoid"
    assert rate("master_bedroom", "SW") == "ideal"
    assert rate("pooja", "NE") == "ideal"
    assert rate("toilet", "NE") == "avoid"
    assert rate("staircase", "NE") == "avoid"
    assert rate("passage", "NE") is None


def test_no_zone_is_both_ideal_and_to_be_avoided():
    for rule in VASTU_RULES.values():
        assert rule.ideal and not set(rule.ideal) & set(rule.avoid)


def test_score_and_report():
    good = [("k", "kitchen", (8, 1)), ("m", "master_bedroom", (1, 1))]
    bad = [("k", "kitchen", (8, 8)), ("m", "master_bedroom", (8, 8))]
    assert vastu_report(good, HOUSE)["score"] == 1.0
    report = vastu_report(bad, HOUSE)
    assert report["score"] == 0.0 and {r["rating"] for r in report["rules"]} == {"avoid"}
    assert vastu_score([], HOUSE) == 1.0


def test_only_reported_when_asked_and_it_improves_the_plan():
    client = TestClient(app)
    plain, asked = _request("rectangle", "2bhk"), _request("rectangle", "2bhk")
    asked["preferences"]["vastu"] = True
    without, with_vastu = client.post(URL, json=plain).json(), client.post(URL, json=asked).json()
    assert all(c.get("vastu") is None for c in without["candidates"])

    def score(cand):
        xs = [p["x"] for p in cand["footprint"]["boundary"]]
        ys = [p["y"] for p in cand["footprint"]["boundary"]]
        rooms = [(r["id"], r["type"], (r["centroid"]["x"], r["centroid"]["y"])) for r in cand["rooms"]]
        rooms += [(e["id"], "entrance", (e["position"]["x"], e["position"]["y"])) for e in cand["entrances"]]
        return vastu_report(rooms, (min(xs), min(ys), max(xs), max(ys)))["score"]

    best = with_vastu["candidates"][0]
    assert best["validation"]["valid"] and best["strategy"] == "plot_bsp"
    assert best["vastu"]["score"] == pytest.approx(score(best), abs=0.01)
    assert best["vastu"]["score"] > score(without["candidates"][0])

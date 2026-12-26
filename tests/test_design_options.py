"""The options offered are different ideas for the plot: where the garden is, where the bedrooms are."""
import time

import pytest
from fastapi.testclient import TestClient
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

from app.layout.design_options import Drawing, bedroom_place, essentials, select_options
from app.layout.open_space import open_space
from app.api import routes
from app.layout.strategies.concepts import CONCEPTS, garden_need_m2, generate_concept
from app.main import app
from app.services import layout_service
from app.services.layout_service import build_room_specs, expand_requirements
from app.models.input_models import RoomRequirement
from benchmarks.irregular_benchmark import request_for

GENERATE, EDIT = "/api/v1/layouts/generate", "/api/v1/layouts/edit"
LAND = box(0, 0, 20, 20)          # the road runs along the bottom edge


def _poly(points):
    return Polygon([(p["x"], p["y"]) for p in points])


# ── where the open land is ──

@pytest.mark.parametrize("house,place", [
    (box(0, 6, 20, 20), "front"),
    (box(0, 0, 20, 14), "back"),
    (box(0, 0, 13, 20), "side"),
    (Polygon([(0, 0), (20, 0), (20, 20), (12, 20), (12, 8), (0, 8)]), "court"),
    (box(0, 0, 19.9, 20), "none"),
], ids=["front", "back", "side", "court", "none"])
def test_open_land_is_named_by_where_it_lies(house, place):
    found = open_space(house, LAND)
    assert found["main"] == place
    assert found["area_sqm"] == pytest.approx(LAND.area - house.area, abs=2.5)
    if place != "none":
        assert found[f"{place}_sqm"] == pytest.approx(found["area_sqm"], rel=0.02)


def test_the_open_land_is_the_land_less_the_house():
    found = open_space(box(1, 1, 19, 19), LAND)         # the figure shown beside the plan's other measurements
    assert found["area_sqm"] == 400 - 324
    assert sum(found[f"{place}_sqm"] for place in ("front", "back", "side", "court")) == pytest.approx(76, abs=0.05)


def test_a_lawn_beside_the_car_porch_is_a_front_garden():
    house = unary_union([box(0, 0, 5, 20), box(5, 6, 20, 20)])       # porch column reaching the road, house behind the lawn
    found = open_space(house, LAND)
    assert found["main"] == "front" and found["court_sqm"] == 0.0


def test_land_in_several_places_has_no_leading_one():
    found = open_space(box(4, 4, 16, 16), LAND)
    assert found["main"] == "around"
    assert found["front_sqm"] > 40 and found["back_sqm"] > 40 and found["side_sqm"] > 40


def test_a_huge_plot_costs_no_more_to_look_at():
    land = box(0, 0, 5000, 5000)
    started = time.perf_counter()
    found = open_space(box(0, 0, 10, 10), land)
    assert time.perf_counter() - started < 5.0
    assert found["area_sqm"] == pytest.approx(land.area - 100)
    assert sum(found[f"{place}_sqm"] for place in ("front", "back", "side", "court")) == pytest.approx(found["area_sqm"])


# ── where the bedrooms are ──

LIVING = ("living", box(0, 0, 5, 5))


@pytest.mark.parametrize("beds,expected", [
    ([box(0, 5, 5, 9)], "behind"),
    ([box(0, -4, 5, 0)], "front"),
    ([box(5, 0, 9, 4), box(5, 5, 9, 9)], "wing"),
    ([box(-4, 0, 0, 4), box(5, 0, 9, 4)], "split"),
    ([box(0, 5, 5, 9), box(5, 0, 9, 4)], "mixed"),
])
def test_bedrooms_are_placed_in_relation_to_the_living_room(beds, expected):
    assert bedroom_place([LIVING, *(("bedroom", bed) for bed in beds)]) == expected


def test_no_bedroom_place_without_living_room_or_bedroom():
    assert bedroom_place([LIVING]) is None
    assert bedroom_place([("bedroom", box(0, 0, 3, 3))]) is None


# ── which plans are offered together ──

def test_a_mirrored_house_is_not_a_different_house():
    land = box(0, 0, 10, 10)
    plan = Drawing([("living", box(0, 0, 4, 10)), ("kitchen", box(4, 0, 10, 10))], land, "south")
    mirrored = Drawing([("living", box(6, 0, 10, 10)), ("kitchen", box(0, 0, 6, 10))], land, "south")
    turned = Drawing([("living", box(0, 0, 10, 4)), ("kitchen", box(0, 4, 10, 10))], land, "south")
    assert plan.change_from(mirrored) == pytest.approx(0.0, abs=1e-6)
    assert plan.change_from(turned) > 0.4


class _Fixed:
    """A drawing whose differences are given."""

    def __init__(self, name, changes):
        self.name, self.changes = name, changes

    def change_from(self, other):
        return self.changes.get(frozenset((self.name, other.name)), 0.6)


def _plan(name, score=0.95, concept=None, main="back"):
    return {"id": name, "score": {"overall": score}, "design": {"concept": concept, "open_space": {"main": main}}}


def _select(plans, changes=None, wanted=3):
    drawings = {p["id"]: _Fixed(p["id"], changes or {}) for p in plans}
    return [p["id"] for p in select_options(plans[0], plans[1:], wanted, drawings)]


def test_swapped_rooms_are_not_offered_as_an_option():
    assert _select([_plan("a"), _plan("b")], {frozenset("ab"): 0.18}) == ["a"]


def test_a_second_plan_may_differ_less_than_a_third():
    changes = {frozenset("ab"): 0.25, frozenset("ac"): 0.25, frozenset("bc"): 0.6}
    assert _select([_plan("a"), _plan("b"), _plan("c")], changes) == ["a", "b"]


def test_a_design_concept_comes_before_a_plan_that_only_differs_more():
    plans = [_plan("a"), _plan("b"), _plan("c", concept="front", main="front")]
    assert _select(plans, {frozenset("ab"): 0.9, frozenset("ac"): 0.4}, wanted=2) == ["a", "c"]


def test_an_idea_does_not_excuse_a_much_worse_plan():
    plans = [_plan("a", 0.95), _plan("b", 0.80, concept="front", main="front")]
    assert _select(plans) == ["a"]


def test_options_stay_close_in_quality_to_each_other():
    plans = [_plan("a", 0.90), _plan("b", 0.98, concept="side", main="side"), _plan("c", 0.83, concept="front", main="front")]
    assert _select(plans) == ["a", "b"]


def test_no_idea_is_worth_an_essential_adjacency():
    def rules(living_dining, toilet_off_kitchen):
        return {"overall": 0.95, "adjacency_breakdown": [
            {"kind": "required", "pair": ["living", "dining"], "weight": 3.0, "satisfied": living_dining},
            {"kind": "avoid", "pair": ["kitchen", "toilet"], "weight": 2.0, "satisfied": not toilet_off_kitchen},
            {"kind": "avoid", "pair": ["kitchen", "bedroom"], "weight": 1.5, "satisfied": False},
            {"kind": "preferred", "pair": ["living", "study"], "weight": 0.5, "satisfied": False},
        ]}
    first = {**_plan("a"), "score": rules(True, False)}
    apart = {**_plan("b", concept="front", main="front"), "score": rules(False, False)}
    smelly = {**_plan("c", concept="side", main="side"), "score": rules(True, True)}
    sound = {**_plan("d"), "score": rules(True, False)}
    assert _select([first, apart, smelly, sound]) == ["a", "d"]
    assert essentials(first, kept=True) == {("required", "living", "dining"), ("avoid", "kitchen", "toilet")}
    # what the recommendation itself cannot have is not asked of the others
    assert _select([{**first, "score": rules(False, False)}, apart], wanted=2) == ["a", "b"]


# ── the concept searches ──

def _pentagon_specs():
    rooms = [("living", 1, 180), ("dining", 1, 100), ("kitchen", 1, 90), ("bedroom", 2, 120), ("toilet", 2, 40)]
    requirements = [RoomRequirement(type=kind, count=count, min_area=area) for kind, count, area in rooms]
    return build_room_specs(expand_requirements(requirements), {"parking": True, "staircase": True})


def test_a_concept_search_stops_at_its_deadline_even_without_a_plan():
    pentagon = Polygon([(1, 1), (17, 1), (21, 8), (10, 15), (-1, 8)])
    started = time.perf_counter()
    for concept in CONCEPTS:
        generate_concept(concept, pentagon, _pentagon_specs(), facing="south", deadline=started - 1.0)
    assert time.perf_counter() - started < 15.0


def test_an_unknown_concept_is_refused():
    with pytest.raises(ValueError):
        generate_concept("roof_garden", box(0, 0, 15, 15), _pentagon_specs())


# ── what comes back from the engine ──

@pytest.fixture(scope="module")
def client():
    return TestClient(app)


def _unhurried(patch):
    """The time limits out of the way: what is tested is what the engine offers, not how fast this computer is."""
    for name in ("SEARCH_TIME_LIMIT_S", "RETRY_TIME_LIMIT_S", "FINISH_TIME_LIMIT_S", "ALTERNATIVES_TIME_LIMIT_S",
                 "CONCEPT_TIME_LIMIT_S", "CONCEPT_SEARCH_LIMIT_S", "CONCEPT_FINISH_LIMIT_S"):
        patch.setattr(layout_service, name, 900.0)
    patch.setattr(routes, "REQUEST_TIMEOUT_S", 900.0)


@pytest.fixture(scope="module")
def made(client):
    asked = request_for("ui_pentagon", "3bhk")
    with pytest.MonkeyPatch.context() as patch:
        _unhurried(patch)
        response = client.post(GENERATE, json=asked)
    assert response.status_code == 200, response.json()
    return asked, response.json()


def _drawings(body):
    land = _poly(body["buildable_area"]["polygon"])
    return [
        Drawing([(r["type"], _poly(r["polygon"])) for r in c["rooms"]], land, "south") for c in body["candidates"]
    ]


def test_the_options_are_different_ideas(made):
    _, body = made
    options = body["candidates"]
    assert len(options) == 3
    drawings = _drawings(body)
    for i in range(len(options)):
        for j in range(i + 1, len(options)):
            assert drawings[i].change_from(drawings[j]) >= 0.3
    ideas = [c["design"]["concept"] or c["design"]["open_space"]["main"] for c in options]
    assert len(set(ideas)) >= 2
    assert all(c["validation"]["valid"] and c["parking"] for c in options)


def test_no_option_gives_up_an_essential_adjacency(made):
    _, body = made
    first, *others = body["candidates"]
    for option in others:
        assert essentials(option, kept=False) <= essentials(first, kept=False)


def test_one_option_has_a_front_garden(made):
    _, body = made
    need = garden_need_m2(_poly(body["buildable_area"]["polygon"]).area)
    assert any(c["design"]["concept"] == "front" and c["design"]["open_space"]["front_sqm"] >= 0.8 * need for c in body["candidates"])


def test_no_option_claims_an_idea_it_does_not_show(made):
    _, body = made
    need = garden_need_m2(_poly(body["buildable_area"]["polygon"]).area)
    for option in body["candidates"]:
        design = option["design"]
        if design["concept"] == "wing":
            assert design["bedrooms"] == "wing"
        elif design["concept"]:
            assert design["open_space"][f"{design['concept']}_sqm"] >= 0.8 * need


def test_the_recommended_plan_is_the_one_a_single_option_request_gets(client, made, monkeypatch):
    asked, body = made
    _unhurried(monkeypatch)
    alone = client.post(GENERATE, json={**asked, "candidate_count": 1}).json()["candidates"][0]
    first = body["candidates"][0]
    assert first["design"]["concept"] is None
    assert [(r["id"], r["polygon"]) for r in first["rooms"]] == [(r["id"], r["polygon"]) for r in alone["rooms"]]


def test_a_better_arrangement_of_the_same_house_stays_the_recommended_plan(client, monkeypatch):
    """The ranking finds too few plans here, and a rearranged one scores highest: it leads, as it always has."""
    _unhurried(monkeypatch)
    response = client.post(GENERATE, json=request_for("random_3", "3bhk"))
    assert response.status_code == 200
    first, *others = response.json()["candidates"]
    assert "_alt" in first["variation"]
    assert first["id"] not in {option["id"] for option in others}


def test_a_slow_computer_spends_its_time_on_other_ideas(client, monkeypatch):
    """Past the limit for plans of one kind, the first fit one is enough and the other ideas are still looked for."""
    finished = []
    process = layout_service._process_single_candidate
    monkeypatch.setattr(
        layout_service, "_process_single_candidate",
        lambda *args, **kwargs: (finished.append(kwargs["candidate_id"]), process(*args, **kwargs))[1],
    )
    asked = request_for("ui_pentagon", "2bhk")
    _unhurried(monkeypatch)
    client.post(GENERATE, json=asked)
    unhurried = sum("_p" in name for name in finished)
    finished.clear()
    monkeypatch.setattr(layout_service, "ALTERNATIVES_TIME_LIMIT_S", 0.0)
    options = client.post(GENERATE, json=asked).json()["candidates"]
    assert sum("_p" in name for name in finished) < unhurried
    assert any(c["design"]["concept"] for c in options) and options[0]["parking"]


def test_no_idea_is_finished_once_the_answer_is_due(client, monkeypatch):
    _unhurried(monkeypatch)
    monkeypatch.setattr(layout_service, "CONCEPT_FINISH_LIMIT_S", 0.0)
    response = client.post("/api/v1/layouts/generate", json=request_for("ui_pentagon", "2bhk"))
    assert response.status_code == 200
    assert response.json()["candidates"] and not any(c["design"]["concept"] for c in response.json()["candidates"])


def test_a_reopened_plan_says_where_its_garden_is(client, made):
    asked, body = made
    option = body["candidates"][1]
    payload = {key: asked[key] for key in ("plot", "rooms", "entrance", "preferences")}
    payload["plan"] = {
        "rooms": [{"id": r["id"], "type": r["type"], "polygon": r["polygon"]} for r in option["rooms"]],
        "spaciousness": option["spaciousness"], "added_rooms": option["added_rooms"],
    }
    again = client.post(EDIT, json={**payload, "operation": {"kind": "check"}}).json()["candidates"][0]
    assert again["design"]["concept"] is None                    # read from the plan itself
    assert again["design"]["open_space"] == pytest.approx(option["design"]["open_space"], abs=0.5)
    assert again["design"]["bedrooms"] == option["design"]["bedrooms"]

"""The main planner divides the irregular plot itself into rooms: the house takes the plot's shape."""
import math
import random

import pytest
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

from app.layout.strategies import plot_bsp
from app.layout.strategies.architect import PlanningError
from app.layout.strategies.plot_bsp import MIN_WALL_PIECE_M, _Profile, _Shape
from app.layout_audit import audit_candidate
from app.walls.extractor import extract_wall_segments
from benchmarks.layout_benchmark import _request

URL = "/api/v1/layouts/generate"
L_SHAPE = [(0, 0), (10, 0), (10, 4), (4, 4), (4, 9), (0, 9)]


def _poly(points):
    return Polygon([(p["x"], p["y"]) for p in points])


def _slanted_outline_length(candidate):
    """Outside wall length that is neither parallel nor square to the longest inside wall."""
    inside = max((w for w in candidate["walls"] if w["type"] == "interior"), key=lambda w: w["length"])
    total = 0.0
    for wall in candidate["walls"]:
        if wall["type"] == "exterior":
            off = abs(wall["bearing_deg"] - inside["bearing_deg"]) % 90.0
            total += wall["length"] if min(off, 90.0 - off) > 3.0 else 0.0
    return total


# ── the idea of the product ──────────────────────────────────────────────

@pytest.fixture(scope="module")
def plans():
    """Best response per plot, computed once."""
    from fastapi.testclient import TestClient
    from app.main import app

    client = TestClient(app)
    out = {}
    for plot in ("trapezoid", "skewed", "pentagon", "l_shape"):
        resp = client.post(URL, json=_request(plot, "3bhk"))
        assert resp.status_code == 200, resp.text
        out[plot] = resp.json()
    return out


@pytest.mark.parametrize("plot,least", [("trapezoid", 0.70), ("skewed", 0.92), ("pentagon", 0.72), ("l_shape", 0.78)])
def test_house_fills_the_irregular_plot(plans, plot, least):
    body = plans[plot]
    best = body["candidates"][0]
    assert best["strategy"] == "plot_bsp"
    assert best["validation"]["valid"] is True
    assert best["footprint"]["area_sqm"] / body["buildable_area"]["area_sqm"] >= least


@pytest.mark.parametrize("plot", ["trapezoid", "skewed", "pentagon"])
def test_outer_walls_follow_the_slanted_plot_boundary(plans, plot):
    assert _slanted_outline_length(plans[plot]["candidates"][0]) > 5.0


@pytest.mark.parametrize("plot", ["trapezoid", "skewed", "pentagon", "l_shape"])
def test_rooms_tile_the_footprint_inside_the_buildable_area(plans, plot):
    body = plans[plot]
    buildable = _poly(body["buildable_area"]["polygon"])
    for cand in body["candidates"]:
        rooms = [_poly(r["polygon"]) for r in cand["rooms"]]
        merged = unary_union([r.buffer(1e-3) for r in rooms])
        assert merged.area == pytest.approx(cand["footprint"]["area_sqm"], rel=0.01)
        assert sum(r.area for r in rooms) == pytest.approx(cand["footprint"]["area_sqm"], rel=0.005)   # no overlap
        assert merged.difference(buildable.buffer(0.02)).area < 0.05


def test_plot_shaped_layouts_are_listed_before_rectangular_ones(plans):
    for body in plans.values():
        kinds = [c["strategy"] == "plot_bsp" for c in body["candidates"]]
        assert kinds == sorted(kinds, reverse=True)


def test_side_spaces_added_by_the_planner_are_reported(plans):
    for plot, body in plans.items():
        asked = {r["type"] for r in _request(plot, "3bhk")["rooms"]} | {"passage", "parking", "toilet", "staircase"}
        for cand in body["candidates"]:
            extra = {r["id"] for r in cand["rooms"] if r["type"] not in asked}
            assert extra <= set(cand["added_rooms"])


# ── cutting ──────────────────────────────────────────────────────────────

@pytest.mark.parametrize("points", [[(0, 0), (12, 0), (9, 7), (2, 8)], L_SHAPE])
@pytest.mark.parametrize("axis", ["u", "v"])
def test_cut_position_gives_the_asked_area(points, axis):
    shape = _Shape(points)
    profile = _Profile(shape, axis)
    assert profile.area == pytest.approx(shape.area)
    for share in (0.1, 0.37, 0.5, 0.83):
        cut = profile.position_of(share * shape.area)
        assert profile.area_to(cut) == pytest.approx(share * shape.area, rel=1e-6)
        lo, hi = shape.bounds[0 if axis == "u" else 1], cut
        window = box(lo - 1, -50, hi, 50) if axis == "u" else box(-50, lo - 1, 50, hi)
        assert Polygon(points).intersection(window).area == pytest.approx(share * shape.area, rel=1e-6)


@pytest.mark.parametrize("a,b", [(1.0, 3.0), (3.0, 6.5), (4.0, 10.0), (0.0, 4.0)])
def test_strip_of_a_non_convex_plot_equals_shapely(a, b):
    part = _Shape(L_SHAPE).strip("u", a, b)
    assert part.polygon().symmetric_difference(Polygon(L_SHAPE).intersection(box(a, -1, b, 20))).area < 1e-9


def test_strip_that_falls_apart_is_refused():
    u_shape = _Shape([(0, 0), (9, 0), (9, 8), (6, 8), (6, 3), (3, 3), (3, 8), (0, 8)])
    assert u_shape.strip("v", 4.0, 9.0) is None


# ── planner contract ─────────────────────────────────────────────────────

def _plan_inputs(client, monkeypatch, plot, programme):
    """What the service hands to the planners: buildable polygon, rooms, facing, ..."""
    from app.services import layout_service

    seen = []
    real = layout_service.generate_candidates

    def spy(**kwargs):
        seen.append(kwargs)
        return real(**kwargs)

    monkeypatch.setattr(layout_service, "generate_candidates", spy)
    client.post(URL, json=_request(plot, programme))
    return seen[0]


def test_planner_is_deterministic_and_leaves_no_wall_stubs(client, monkeypatch):
    kwargs = _plan_inputs(client, monkeypatch, "trapezoid", "2bhk")

    def plan(seed):
        return plot_bsp.generate(
            kwargs["inner_polygon"], kwargs["specs"], random.Random(seed), facing=kwargs["facing"],
            variation="fill_rows", entrance_width=kwargs["entrance_width"],
        )

    first, second = plan(1), plan(2)
    assert {k: v.polygon.wkt for k, v in first["room_leaves"].items()} == {k: v.polygon.wkt for k, v in second["room_leaves"].items()}
    for leaf in first["room_leaves"].values():
        pts = list(leaf.polygon.exterior.coords)
        assert min(math.dist(a, b) for a, b in zip(pts, pts[1:])) >= MIN_WALL_PIECE_M - 1e-3


def test_plot_too_small_raises_planning_error(client, monkeypatch):
    kwargs = _plan_inputs(client, monkeypatch, "trapezoid", "2bhk")
    with pytest.raises(PlanningError):
        plot_bsp.generate(box(0, 0, 5, 5), kwargs["specs"], random.Random(0))


# ── fixes the slanted walls needed elsewhere ─────────────────────────────

def test_outside_walls_are_split_at_room_corners_on_a_slanted_edge():
    """Rotated corners miss the perimeter by rounding noise and used to be ignored."""
    from shapely import affinity

    rooms = [box(0, 0, 4.1, 5), box(4.1, 0, 7.3, 5), box(7.3, 0, 12, 5)]
    for angle in (3.0, 17.3, 41.9, 77.7):
        turned = [affinity.rotate(r, angle, origin=(0, 0)) for r in rooms]
        outline = affinity.rotate(box(0, 0, 12, 5), angle, origin=(0, 0))
        walls = extract_wall_segments(turned, ["a", "b", "c"], outline, outline)
        long_side = sorted(w["length"] for w in walls if w["type"] == "exterior" and w["room_a"] == "b")
        assert long_side == pytest.approx([3.2, 3.2], abs=0.01), angle


def _orthogonality(points, outline):
    ring = [{"x": x, "y": y} for x, y in points]
    candidate = {
        "id": "c", "rooms": [{"id": "living_0", "type": "living", "polygon": ring, "area_sqm": Polygon(points).area}],
        "walls": [], "doors": [], "windows": [], "entrances": [], "parking": [], "corridors": [], "dead_spaces": [],
    }
    out = [{"x": x, "y": y} for x, y in outline]
    result = audit_candidate(candidate, {"plot": {}, "buildable_area": {"boundary": out, "area_sqm": Polygon(outline).area}})
    return next(c for c in result["audit_checks"] if c["name"] == "ORTHOGONALITY")["passed"]


def test_a_room_may_take_over_two_slanted_plot_walls_but_not_invent_them():
    room = [(0, 0), (6, 0), (4.6, 4), (1.4, 4)]
    assert _orthogonality(room, room)                                        # both slants are the plot's outline
    assert not _orthogonality(room, [(-5, -5), (11, -5), (11, 9), (-5, 9)])  # slants inside the house


# ── plots that used to fall back to a rectangular house ──────────────────

@pytest.mark.parametrize("plot,programme,least", [
    ("hexagon", "3bhk", 0.65),            # toilets in both pointed ends
    ("deep_narrow", "3bhk", 0.78),        # hall behind the living room
    ("notch", "3bhk", 0.70), ("notch", "2bhk", 0.70), ("notch", "1bhk", 0.45),
    ("large_irregular", "1bhk", 0.15), ("t_shape", "1bhk", 0.48),       # small home, big plot
])
def test_difficult_plots_get_a_plot_shaped_house_with_a_car_bay(client, plot, programme, least):
    body = client.post(URL, json=_request(plot, programme)).json()
    best = body["candidates"][0]
    assert best["strategy"] == "plot_bsp" and best["validation"]["valid"]
    assert best["footprint"]["area_sqm"] / body["buildable_area"]["area_sqm"] >= least
    bay = best["parking"][0]["room_id"]
    living = next(r["id"] for r in best["rooms"] if r["type"] == "living")
    ways = [*best["doors"], *({"from_room": e.get("from_room"), "to_room": e["room_id"]} for e in best["entrances"])]
    assert any({w["from_room"], w["to_room"]} == {bay, living} for w in ways)     # the front door counts
    assert any(r["type"] == "staircase" for r in best["rooms"])


def test_options_of_a_one_bedroom_home_are_not_the_same_drawing(client):
    body = client.post(URL, json=_request("rectangle", "1bhk")).json()
    drawings = [
        tuple(sorted((r["id"], tuple(sorted((round(p["x"], 2), round(p["y"], 2)) for p in r["polygon"]))) for r in c["rooms"]))
        for c in body["candidates"]
    ]
    assert len(set(drawings)) == len(drawings)


def _spec(rid, kind):
    return plot_bsp.RoomSpec(
        id=rid, type=kind, zone="private", min_area_sqm=3.0, max_area_sqm=20.0, min_width_m=1.2, min_length_m=1.2,
        preferred_aspect_ratio=1.3, max_aspect_ratio=2.5, priority=1,
    )


def test_winged_row_has_toilets_at_both_ends_next_to_their_bedrooms():
    master, bed, guest = _spec("m", "master_bedroom"), _spec("b", "bedroom"), _spec("g", "bedroom")
    own, common, second = _spec("t0", "toilet"), _spec("t1", "toilet"), _spec("t2", "toilet")
    row = plot_bsp._winged([[master], [common, own], [bed], [second], [guest]])
    ids = [[s.id for s in cell] for cell in row]
    assert ids == [["t2"], ["b"], ["g"], ["m"], ["t1", "t0"]]
    assert plot_bsp._winged([[master], [own]]) is None


@pytest.mark.parametrize("depth", [5.5, 6.61, 7.0, 7.4])
def test_car_bay_in_front_of_the_house_stays_under_its_area_limit(depth):
    plot, house = _Shape([(0, 0), (12, 0), (12, 16), (0, 16)]), _Shape([(0, depth), (12, depth), (12, 16), (0, 16)])
    living = _Shape([(0, depth), (5, depth), (5, 11), (0, 11)])
    style = plot_bsp._Style("rows", False, False, False, bay="front")
    bay = plot_bsp._place_bay(plot, house, living, style, plot_bsp._Land(front=depth))
    assert bay is not None and bay.area <= plot_bsp.MAX_BAY_AREA_M2


@pytest.mark.parametrize("bay_width,expected", [(3.0, 2.38), (3.4, 2.4), (2.83, 2.21), (2.5, 2.1)])
def test_shutter_fits_the_bay(bay_width, expected):
    from app.layout.parking import generate_parking_shutter_door

    bay = box(0, 0, bay_width, 5.5)
    door = generate_parking_shutter_door(bay, bay, "front", "south")
    assert door["width"] == pytest.approx(expected, abs=0.011)


def test_better_land_use_wins_between_equal_scores_only():
    from app.optimization.ranking import rank_candidates

    def cand(cid, score, open_land):
        return {
            "id": cid, "strategy": cid, "variation": cid, "score": {"overall": score}, "validation": {"valid": True}, "entrances": [1], "rooms": [],
            "measurements": {"site_buildable_area_sqm": 100.0, "open_land_area_sqm": open_land},
        }

    assert rank_candidates([cand("small", 0.964, 62.0), cand("large", 0.962, 49.0)], target_count=1)[0]["id"] == "large"
    assert rank_candidates([cand("good", 0.96, 50.0), cand("poor", 0.85, 0.0)], target_count=1)[0]["id"] == "good"


def _option(cid, variation, sizes):
    return {
        "id": cid, "strategy": "plot_bsp", "variation": variation, "validation": {"valid": True},
        "rooms": [{"id": f"r{i}", "type": "living" if i == 0 else "bedroom", "area_sqm": a} for i, a in enumerate(sizes)],
        "doors": [{"from_room": "r0", "to_room": "r1"}], "entrances": [{"room_id": "r0"}],
    }


def test_mirror_images_are_dropped_but_different_mirrored_houses_are_kept():
    from app.optimization.diversity import select_diverse_candidates

    first = _option("a", "fill_rows", [30.0, 15.0])
    image = _option("b", "fill_rows_mirror", [30.0, 15.0])
    other = _option("c", "fill_rows_mirror", [25.0, 18.0])
    assert [c["id"] for c in select_diverse_candidates([first, image], 3)] == ["a"]
    assert [c["id"] for c in select_diverse_candidates([first, image, other], 3)] == ["a", "c"]

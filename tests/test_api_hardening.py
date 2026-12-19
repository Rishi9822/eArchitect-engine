"""API hardening: input limits, CORS, error hygiene, infeasible layouts."""
import copy
import json

import pytest

from app.api import routes


def _payload():
    return {
        "plot": {
            "points": [{"x": 0, "y": 0}, {"x": 15, "y": 0}, {"x": 15, "y": 12}, {"x": 0, "y": 12}],
            "facing": "north", "road_side": "front", "setback": 1.5,
        },
        "rooms": [
            {"type": "living", "count": 1, "min_area": 150},
            {"type": "kitchen", "count": 1, "min_area": 80},
            {"type": "bedroom", "count": 1, "min_area": 120},
            {"type": "toilet", "count": 1, "min_area": 40},
        ],
        "entrance": {"side": "front", "width": 1.2},
        "preferences": {},
    }


def _post(client, payload=None, raw=None, url="/api/v1/layouts/generate"):
    if raw is not None:
        return client.post(url, content=raw, headers={"content-type": "application/json"})
    return client.post(url, json=payload)


@pytest.mark.parametrize("mutate,field", [
    (lambda p: p["rooms"][0].update(count=21), "count"),
    (lambda p: p["rooms"][0].update(type="x" * 41), "type"),
    (lambda p: p["rooms"][0].update(type="bed<script>"), "type"),
    (lambda p: p["rooms"][0].update(min_area=1e9), "min_area"),
    (lambda p: p["rooms"].extend(copy.deepcopy(p["rooms"]) * 8), "rooms"),
    (lambda p: p["plot"].update(setback=1000), "setback"),
    (lambda p: p["plot"].update(points=[{"x": i % 7, "y": i} for i in range(201)]), "points"),
    (lambda p: p["plot"]["points"][1].update(x=1e9), "x"),
    (lambda p: p["entrance"].update(width=50), "width"),
    (lambda p: p.update(candidate_count=11), "candidate_count"),
    (lambda p: p["rooms"][0].update(adjacency_preferred=["a"] * 21), "adjacency_preferred"),
    (lambda p: p["rooms"][0].update(zone="basement"), "zone"),
])
def test_oversized_or_malformed_input_is_rejected(client, mutate, field):
    payload = _payload()
    mutate(payload)
    resp = _post(client, payload)
    assert resp.status_code == 422
    body = resp.json()
    assert body["error_code"] == "INVALID_REQUEST"
    assert any(field in err["loc"] for err in body["details"]["errors"])


def test_total_room_count_is_bounded(client):
    payload = _payload()
    payload["rooms"] = [{"type": f"bedroom", "count": 20, "min_area": 100} for _ in range(3)]
    assert _post(client, payload).status_code == 422


def test_nan_and_infinity_are_rejected_cleanly(client):
    raw = json.dumps(_payload()).replace('"x": 15', '"x": NaN', 1)
    resp = _post(client, raw=raw)
    assert resp.status_code == 422
    assert resp.json()["error_code"] == "INVALID_REQUEST"


def test_validation_errors_do_not_echo_input(client):
    payload = _payload()
    payload["rooms"][0]["type"] = "x" * 100_000
    resp = _post(client, payload)
    assert resp.status_code == 422
    assert len(resp.content) < 2_000
    assert "xxxxxxxxxx" not in resp.text


def test_debug_param_is_restricted(client):
    assert client.post("/api/v1/layouts/generate?debug=../../etc", json=_payload()).status_code == 422
    assert client.post("/api/v1/layouts/generate?debug=full", json=_payload()).status_code == 200


def test_cors_does_not_reflect_unknown_origin(client):
    resp = client.options(
        "/api/v1/layouts/generate",
        headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"},
    )
    assert "access-control-allow-origin" not in {k.lower() for k in resp.headers}
    assert "access-control-allow-credentials" not in {k.lower() for k in resp.headers}


def test_cors_allows_configured_dev_origin(client):
    resp = client.options(
        "/api/v1/layouts/generate",
        headers={"Origin": "http://localhost:3000", "Access-Control-Request-Method": "POST"},
    )
    assert resp.headers.get("access-control-allow-origin") == "http://localhost:3000"
    assert "access-control-allow-credentials" not in {k.lower() for k in resp.headers}


def test_unexpected_error_is_generic_and_logged(client, monkeypatch, caplog):
    def boom(*args, **kwargs):
        raise RuntimeError("secret internal detail /srv/app/x.py")

    monkeypatch.setattr(routes, "generate_layout_response", boom)
    with caplog.at_level("ERROR"):
        resp = _post(client, _payload())
    assert resp.status_code == 500
    body = resp.json()
    assert body["error_code"] == "INTERNAL_ERROR"
    assert "secret" not in resp.text and "/srv/app" not in resp.text
    error_id = body["details"]["error_id"]
    assert any(error_id in rec.getMessage() for rec in caplog.records)


def test_request_timeout_returns_504(client, monkeypatch):
    import time
    monkeypatch.setattr(routes, "REQUEST_TIMEOUT_S", 0.2)
    monkeypatch.setattr(routes, "generate_layout_response", lambda *a, **k: time.sleep(1.0))
    resp = _post(client, _payload())
    assert resp.status_code == 504
    assert resp.json()["error_code"] == "REQUEST_TIMEOUT"


def test_infeasible_layout_is_an_error_not_an_empty_200(client):
    payload = _payload()
    payload["plot"]["points"] = [{"x": 0, "y": 0}, {"x": 6, "y": 0}, {"x": 6, "y": 5}, {"x": 0, "y": 5}]
    payload["plot"]["setback"] = 1.0
    payload["rooms"] = [
        {"type": "living", "count": 1, "min_area": 150},
        {"type": "bedroom", "count": 3, "min_area": 120},
        {"type": "toilet", "count": 3, "min_area": 40},
    ]
    resp = _post(client, payload)
    assert resp.status_code == 422
    assert resp.json()["error_code"] == "LAYOUT_INFEASIBLE"


def test_every_returned_candidate_is_valid(client):
    resp = _post(client, _payload())
    assert resp.status_code == 200
    for cand in resp.json()["candidates"]:
        assert cand["validation"]["valid"] is True
        assert len(cand["rooms"]) > 0


def test_oversized_entrance_is_clamped_with_warning(client):
    payload = _payload()
    payload["entrance"]["width"] = 5.0
    resp = _post(client, payload)
    assert resp.status_code == 200
    assert any(w["code"] == "ENTRANCE_WIDTH_CLAMPED" for w in resp.json()["warnings"])


def test_singular_alias_route_still_works(client):
    assert _post(client, _payload(), url="/api/v1/layout/generate").status_code == 200
    assert _post(client, _payload(), url="/generate-layout").status_code == 200

"""
STEP 5 Corpus Audit, Rotation Invariance, and Hexagon Definition of Done CI Tests.
"""
import copy
import math
import json
from pathlib import Path
from typing import List, Dict

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.models.input_models import GenerateLayoutRequest
from app.services.layout_service import generate_layout_response
from app.layout_audit import audit_candidate


def _rot(pts, deg):
    cx = sum(p[0] for p in pts) / len(pts)
    cy = sum(p[1] for p in pts) / len(pts)
    a = math.radians(deg)
    ca, sa = math.cos(a), math.sin(a)
    return [
        (round(cx + (x - cx) * ca - (y - cy) * sa, 4),
         round(cy + (x - cx) * sa + (y - cy) * ca, 4))
        for x, y in pts
    ]


RECT_20X15 = [(0, 0), (20, 0), (20, 15), (0, 15)]
CORPUS_PLOTS: Dict[str, dict] = {
    "rect_20x15": {"pts": RECT_20X15, "setback": 1.5, "facing": "north"},
    "rect_rot17": {"pts": _rot(RECT_20X15, 17.0), "setback": 1.5, "facing": "north"},
    "hexagon": {
        "pts": [(4, 0), (18, 0), (22, 8), (18, 16), (4, 16), (0, 8)],
        "setback": 1.5,
        "facing": "north",
    },
    "pentagon": {"pts": [(0, 0), (22, 0), (26, 10), (12, 18), (0, 12)], "setback": 1.5, "facing": "north"},
    "concave_L": {"pts": [(0, 0), (24, 0), (24, 9), (11, 9), (11, 18), (0, 18)], "setback": 1.5, "facing": "north"},
    "trapezoid": {"pts": [(0, 0), (24, 0), (18, 16), (4, 16)], "setback": 1.5, "facing": "north"},
    "wedge_50deg": {"pts": [(0, 0), (26, 0), (26, 5), (9, 16), (0, 12)], "setback": 1.5, "facing": "north"},
    "narrow_8x30": {"pts": [(0, 0), (8, 0), (8, 30), (0, 30)], "setback": 1.0, "facing": "south"},
    "small_9x12": {"pts": [(0, 0), (9, 0), (9, 12), (0, 12)], "setback": 1.0, "facing": "south"},
    "large_40x40": {"pts": [(0, 0), (40, 0), (40, 40), (0, 40)], "setback": 2.0, "facing": "north"},
}

BASE_ROOMS = [
    {"type": "living", "count": 1, "min_area": 160},
    {"type": "dining", "count": 1, "min_area": 100},
    {"type": "kitchen", "count": 1, "min_area": 90},
    {"type": "bedroom", "count": 2, "min_area": 130},
    {"type": "toilet", "count": 2, "min_area": 40},
]


def _make_req(pts, setback=1.5, facing="north", seed=101):
    return {
        "plot": {
            "points": [{"x": x, "y": y} for x, y in pts],
            "facing": facing,
            "road_side": "front",
            "setback": setback,
        },
        "rooms": copy.deepcopy(BASE_ROOMS),
        "entrance": {"side": "front", "width": 1.2},
        "preferences": {
            "parking": True,
            "ventilation_priority": True,
            "natural_light_priority": True,
        },
        "candidate_count": 3,
        "seed": seed,
    }


def test_step5_corpus_audit_and_summary():
    rows = []
    responses = {}
    for name, cfg in CORPUS_PLOTS.items():
        req_dict = _make_req(cfg["pts"], setback=cfg["setback"], facing=cfg["facing"])
        resp = generate_layout_response(GenerateLayoutRequest(**req_dict))
        responses[name] = resp

        assert resp["layout"]["engine_version"] == "2.1.0"
        assert resp["layout"]["rules_version"] == "2.1.0"
        assert resp["layout"]["engine_build"]

        cands = resp["candidates"]
        rej = resp["rejected_candidates"]
        gated = sum(1 for r in rej if "EARLY_GATED" in (r.get("rejection_reason") or ""))
        total_gen = len(cands) + len(rej)

        assert len(cands) >= 1, f"{name}: zero valid candidates returned (rejected reasons: {[r.get('rejection_reason') for r in rej]})"

        failed_codes = []
        for c in cands:
            res = audit_candidate(c, resp)
            assert res["passed"], f"{name} {c['id']} failed audit: {[(e['code'], e['message']) for e in res['errors']]}"
            assert abs(c["score"]["components"].get("constraint_compliance", 0.0) - 1.0) < 1e-6

            # Per-candidate stage timings within 5% of total_ms
            ct = c.get("timings", {})
            c_tot = ct.get("total_ms", 0.0)
            c_stages = sum(v for k, v in ct.items() if k != "total_ms")
            if c_tot > 0:
                assert abs(c_stages - c_tot) / c_tot <= 0.05

            # Ensure circulation_breakdown is NOT duplicated in circulation or score
            assert "circulation_breakdown" not in c.get("circulation", {})
            assert "breakdown" not in c.get("circulation", {})

        if name == "small_9x12":
            warn_codes = {w["code"] for w in resp.get("warnings", [])}
            assert "PROGRAM_DEGRADED" in warn_codes, f"Expected PROGRAM_DEGRADED warning for small_9x12, got {resp.get('warnings')}"

        if name == "large_40x40":
            for c in cands:
                assert c["measurements"].get("coverage_ok", False) is True

        # Check top-level timing dict
        t_dict = resp.get("timing", {})
        assert t_dict.get("total_ms", 0.0) > 0.0

        # Check slim rejected_candidates default
        for rc in rej:
            assert "rooms" not in rc
            assert "error_codes" in rc

        top_score = cands[0]["score"]["overall"]
        rows.append((name, total_gen, gated, len(cands), top_score, failed_codes or ["NONE"]))

    # Print STEP 5 audit summary table
    print("\n=== STEP 5 CORPUS AUDIT TABLE ===")
    print(f"{'Plot':<14} | {'Gen':>3} | {'Gated':>5} | {'Ret':>3} | {'TopOverall':>10} | FailedCodes")
    print("-" * 70)
    for r in rows:
        print(f"{r[0]:<14} | {r[1]:>3} | {r[2]:>5} | {r[3]:>3} | {r[4]:>10.4f} | {', '.join(r[5])}")

    # Verify rotation invariance: rect_20x15 vs rect_rot17
    c_orig = responses["rect_20x15"]["candidates"][0]
    c_rot = responses["rect_rot17"]["candidates"][0]
    assert abs(c_orig["score"]["overall"] - c_rot["score"]["overall"]) <= 0.01, (
        f"Rotation score diff: {c_orig['score']['overall']} vs {c_rot['score']['overall']}"
    )
    assert len(c_orig["doors"]) == len(c_rot["doors"]), (
        f"Rotation door count diff: {len(c_orig['doors'])} vs {len(c_rot['doors'])}"
    )
    areas_orig = sorted(round(r["area_sqm"], 2) for r in c_orig["rooms"])
    areas_rot = sorted(round(r["area_sqm"], 2) for r in c_rot["rooms"])
    assert len(areas_orig) == len(areas_rot)
    for a1, a2 in zip(areas_orig, areas_rot):
        assert abs(a1 - a2) <= 0.1, f"Rotation area diff: {areas_orig} vs {areas_rot}"

    # Verify Hexagon Definition of Done
    hex_cands = responses["hexagon"]["candidates"]
    assert len(hex_cands) >= 2, f"Hexagon needs >=2 distinct valid candidates, got {len(hex_cands)}"
    sigs = {c.get("topology_signature") for c in hex_cands}
    assert len(sigs) >= 2, f"Hexagon needs >=2 distinct topology signatures, got {sigs}"
    for hc in hex_cands:
        assert hc["validation"]["valid"] is True
        rooms_by_type = {}
        for r in hc["rooms"]:
            rooms_by_type.setdefault(r["type"], []).append(r)
        assert len(rooms_by_type.get("bedroom", [])) + len(rooms_by_type.get("master_bedroom", [])) == 2
        # the programme asks for two toilets; the engine must place every one of them
        assert len(rooms_by_type.get("toilet", [])) >= 2


def test_determinism_and_debug_full():
    req_dict = _make_req(CORPUS_PLOTS["hexagon"]["pts"], setback=1.5, facing="north", seed=101)
    r1 = generate_layout_response(GenerateLayoutRequest(**req_dict))
    r2 = generate_layout_response(GenerateLayoutRequest(**req_dict))
    assert r1["layout"]["id"] == r2["layout"]["id"]
    assert len(r1["candidates"]) == len(r2["candidates"])
    assert r1["candidates"][0]["fingerprint"] == r2["candidates"][0]["fingerprint"]

    with TestClient(app) as client:
        resp_default = client.post("/api/v1/layout/generate", json=req_dict)
        assert resp_default.status_code == 200
        d_def = resp_default.json()
        assert d_def["layout"]["engine_version"] == "2.1.0"
        if d_def["rejected_candidates"]:
            assert "rooms" not in d_def["rejected_candidates"][0]

        resp_full = client.post("/api/v1/layout/generate?debug=full", json=req_dict)
        assert resp_full.status_code == 200
        d_full = resp_full.json()
        assert d_full["layout"]["id"] == d_def["layout"]["id"]

import json
from pathlib import Path

from app.layout_audit import audit_candidate


FIXTURE_PATH = Path(__file__).parent / "fixtures" / "hexagon_v2.0.0.json"


def test_audit_catches_all_hexagon_v2_0_0_c12_failures():
    data = json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))
    c12 = data["candidates"][0]
    assert c12["id"].endswith("_c12")

    res = audit_candidate(c12, data)
    assert res["passed"] is False
    assert res["constraint_compliance"] < 1.0

    errors = res["errors"]
    codes = {e["code"] for e in errors}
    msgs = "\n".join(e["message"] for e in errors)

    # 1. BEDROOM_NO_TOILET (bedroom_0)
    assert "BEDROOM_NO_TOILET" in codes
    assert any(e["code"] == "BEDROOM_NO_TOILET" and e["details"].get("room_id") == "bedroom_0" for e in errors)

    # 2. NO_COMMON_TOILET
    assert "NO_COMMON_TOILET" in codes

    # 3. OPENING_OVERLAP on W012 (ENT001 x WIN002 0.66, ENT001 x WIN003 0.66, WIN002 x WIN003 0.11)
    assert "OPENING_OVERLAP" in codes
    w012_overlaps = [e for e in errors if e["code"] == "OPENING_OVERLAP" and e["details"].get("wall_id") == "W012"]
    pairs = {(frozenset([e["details"]["opening_a"], e["details"]["opening_b"]]), e["details"]["overlap_m"]) for e in w012_overlaps}
    assert (frozenset(["ENT001", "WIN002"]), 0.66) in pairs
    assert (frozenset(["ENT001", "WIN003"]), 0.66) in pairs
    assert (frozenset(["WIN002", "WIN003"]), 0.11) in pairs

    # 4. POLYGON_HYGIENE (kitchen_0 spike / invalid geometry at 4.2562, 2.8416)
    assert "POLYGON_HYGIENE" in codes
    assert any(
        e["code"] == "POLYGON_HYGIENE" and e["details"].get("id") == "kitchen_0" and "4.2562" in e["message"]
        for e in errors
    ), msgs

    # 5. ENVELOPE_CLOSED (DS001 uncovered edges)
    assert "ENVELOPE_CLOSED" in codes
    assert any(
        e["code"] == "ENVELOPE_CLOSED" and e["details"].get("id") == "DS001"
        for e in errors
    ), msgs

    # 6. ROOM_SIZE (kitchen 36.2, living 42.7, dining 28.0, bedrooms 27.2/30.2, toilets 10.0/8.9)
    assert "ROOM_SIZE" in codes
    size_rooms = {e["details"]["room_id"] for e in errors if e["code"] == "ROOM_SIZE"}
    assert {"kitchen_0", "living_0", "dining_0", "bedroom_0", "bedroom_1", "toilet_0", "toilet_1"}.issubset(size_rooms)

    # 7. LIGHT (kitchen 3.3%, living/dining/bedroom_0 10.0%)
    assert "LIGHT" in codes
    light_rooms = {e["details"]["room_id"] for e in errors if e["code"] == "LIGHT"}
    assert {"kitchen_0", "living_0", "dining_0", "bedroom_0"}.issubset(light_rooms)

    # 8. ENTRANCE (317deg wrong for W012 normal 180deg)
    assert "ENTRANCE" in codes
    assert any(
        e["code"] == "ENTRANCE"
        and e["details"].get("reported_direction") == "317deg"
        and round(e["details"].get("expected_normal_deg", -1)) == 180
        for e in errors
    ), msgs

    # 9. AREA_ACCOUNTING (wall footprint 12.076 vs 12.579)
    assert "AREA_ACCOUNTING" in codes
    assert any(
        e["code"] == "AREA_ACCOUNTING"
        and abs(e["details"].get("room_wf_sum", 0) - 12.076) < 0.01
        and abs(e["details"].get("measurements_wf", 0) - 12.579) < 0.01
        for e in errors
    ), msgs

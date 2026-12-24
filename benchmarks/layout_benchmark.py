"""
Layout quality benchmark over regular and irregular plots.

Runs a fixed set of plot shapes and room programmes through the public API and
measures what a user would notice: did we return a plan, did it keep the rooms
and the car bay they asked for, how much of the buildable land does it use, how
much is passage, how good the adjacencies are, and how long it took.

    python -m benchmarks.layout_benchmark --out after.json --compare before.json

The planner searches within a time budget, so run it on an otherwise idle machine.
"""
from __future__ import annotations

import argparse
import json
import logging
import statistics
import time
from pathlib import Path
from typing import Dict, List, Optional

from fastapi.testclient import TestClient

from app.main import app

SETBACK_M = 1.5

PLOTS: Dict[str, List[tuple]] = {
    "rectangle": [(0, 0), (20, 0), (20, 15), (0, 15)],
    "deep_narrow": [(0, 0), (11, 0), (11, 26), (0, 26)],
    "trapezoid": [(0, 0), (22, 0), (17, 16), (5, 16)],
    "skewed": [(0, 0), (19, 2), (21, 18), (2, 17)],
    "pentagon": [(0, 0), (20, 0), (24, 9), (11, 19), (-2, 9)],
    "hexagon": [(6, 0), (16, 0), (22, 9), (16, 18), (6, 18), (0, 9)],
    "l_shape": [(0, 0), (22, 0), (22, 11), (12, 11), (12, 20), (0, 20)],
    "l_back_left": [(0, 0), (22, 0), (22, 20), (10, 20), (10, 11), (0, 11)],
    "t_shape": [(0, 0), (24, 0), (24, 10), (18, 10), (18, 20), (6, 20), (6, 10), (0, 10)],
    "notch": [(0, 0), (22, 0), (22, 18), (14, 18), (14, 11), (8, 11), (8, 18), (0, 18)],
    "wedge": [(0, 0), (26, 0), (16, 22), (6, 22)],
    "large_irregular": [(0, 0), (28, 0), (32, 14), (24, 26), (4, 24), (-3, 11)],
}

# (type, count, minimum area in square feet)
PROGRAMMES: Dict[str, List[tuple]] = {
    "1bhk": [("living", 1, 150), ("kitchen", 1, 70), ("bedroom", 1, 120), ("toilet", 1, 40)],
    "2bhk": [("living", 1, 160), ("dining", 1, 90), ("kitchen", 1, 80), ("bedroom", 2, 120), ("toilet", 2, 40)],
    "3bhk": [
        ("living", 1, 180), ("dining", 1, 100), ("kitchen", 1, 90),
        ("master_bedroom", 1, 150), ("bedroom", 2, 120), ("toilet", 3, 40),
    ],
}


def _request(plot: str, programme: str) -> dict:
    return {
        "plot": {
            "points": [{"x": x, "y": y} for x, y in PLOTS[plot]],
            "facing": "north", "road_side": "front", "setback": SETBACK_M,
        },
        "rooms": [{"type": t, "count": n, "min_area": a} for t, n, a in PROGRAMMES[programme]],
        "entrance": {"side": "front", "width": 1.2},
        "preferences": {"parking": True},
        "candidate_count": 3,
    }


def _measure(response: dict, programme: str) -> dict:
    """Metrics of the best (first ranked) layout."""
    best = response["candidates"][0]
    rooms = best["rooms"]
    types = {r["id"]: r["type"] for r in rooms}
    wanted = sum(count for _, count, _ in PROGRAMMES[programme])
    extra = set(best.get("added_rooms", []))
    delivered = sum(1 for r in rooms if r["type"] not in ("parking", "passage", "corridor", "staircase") and r["id"] not in extra)
    delivered += any(r.get("variant") == "living_dining" for r in rooms)      # two rooms in one
    total_area = sum(r["area_sqm"] for r in rooms) or 1.0
    passage = sum(r["area_sqm"] for r in rooms if r["type"] in ("passage", "corridor"))
    buildable = response["buildable_area"]["area_sqm"] or 1.0
    footprint = best.get("footprint", {}).get("area_sqm") or total_area
    score = best.get("score", {})
    breakdown = score.get("breakdown", score)
    links = [(d.get("from_room"), d.get("to_room")) for d in best["doors"]]
    links += [(e.get("from_room"), e.get("room_id")) for e in best["entrances"]]
    bay_to_living = any(
        {types.get(a), types.get(b)} == {"parking", "living"}
        for a, b in links
    )
    return {
        "rooms_kept": min(1.0, delivered / wanted),
        "parking": bool(best["parking"]),
        "bay_to_living": bay_to_living,
        "staircase": any(r["type"] == "staircase" for r in rooms),
        "follows_plot": best["strategy"] == "plot_bsp",
        "coverage": footprint / buildable,
        "passage_share": passage / total_area,
        "adjacency": breakdown.get("adjacency_score", breakdown.get("adjacency")),
        "overall": score.get("overall", score.get("total")),
        "layouts": len(response["candidates"]),
    }


def run(plots: List[str], programmes: List[str]) -> Dict[str, dict]:
    logging.disable(logging.CRITICAL)
    client = TestClient(app)
    results: Dict[str, dict] = {}
    for plot in plots:
        for programme in programmes:
            start = time.perf_counter()
            response = client.post("/api/v1/layouts/generate", json=_request(plot, programme))
            row: dict = {"status": response.status_code, "seconds": time.perf_counter() - start}
            if response.status_code == 200:
                row.update(_measure(response.json(), programme))
            results[f"{plot}/{programme}"] = row
            print(f"{plot}/{programme}: {_row_text(row)}", flush=True)
    return results


def _row_text(row: dict) -> str:
    if row["status"] != 200:
        return f"HTTP {row['status']} ({row['seconds']:.1f}s)"
    return (
        f"rooms={row['rooms_kept']:.0%} parking={'y' if row['parking'] else 'n'} "
        f"bay-living={'y' if row['bay_to_living'] else 'n'} cover={row['coverage']:.0%} "
        f"stairs={'y' if row.get('staircase') else 'n'} plot-shaped={'y' if row.get('follows_plot') else 'n'} "
        f"passage={row['passage_share']:.0%} adj={row['adjacency']} n={row['layouts']} "
        f"{row['seconds']:.1f}s"
    )


def summarise(results: Dict[str, dict]) -> Dict[str, float]:
    ok = [r for r in results.values() if r["status"] == 200]

    def mean(key: str) -> Optional[float]:
        values = [float(r[key]) for r in ok if r.get(key) is not None]
        return statistics.fmean(values) if values else None

    summary = {
        "cases": float(len(results)),
        "planned": len(ok) / len(results),
        "all_rooms_kept": sum(r["rooms_kept"] >= 1.0 for r in ok) / len(results),
        "parking": sum(r["parking"] for r in ok) / len(results),
        "bay_to_living": sum(r["bay_to_living"] for r in ok) / len(results),
        "staircase": sum(bool(r.get("staircase")) for r in ok) / len(results),
        "follows_plot": sum(bool(r.get("follows_plot")) for r in ok) / len(results),
        "coverage": mean("coverage"),
        "passage_share": mean("passage_share"),
        "adjacency": mean("adjacency"),
        "layouts": mean("layouts"),
        "seconds_mean": statistics.fmean(r["seconds"] for r in results.values()),
        "seconds_max": max(r["seconds"] for r in results.values()),
    }
    return {k: (round(v, 3) if v is not None else None) for k, v in summary.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="write the results as JSON")
    parser.add_argument("--compare", type=Path, help="earlier JSON results to compare against")
    parser.add_argument("--plots", nargs="*", default=list(PLOTS), choices=list(PLOTS))
    parser.add_argument("--programmes", nargs="*", default=list(PROGRAMMES), choices=list(PROGRAMMES))
    args = parser.parse_args()

    results = run(args.plots, args.programmes)
    summary = summarise(results)
    before = None
    if args.compare:
        before = summarise(json.loads(args.compare.read_text(encoding="utf-8")))
    print("\nSummary")
    for key, value in summary.items():
        was = f"  (was {before.get(key)})" if before else ""
        print(f"  {key:16} {value}{was}")
    if args.out:
        args.out.write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

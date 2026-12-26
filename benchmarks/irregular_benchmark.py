"""
Second benchmark: plots and requests as people really enter them.

``layout_benchmark`` uses twelve tidy plots with the road always on the same side and
no extra rooms.  Here every plot is uneven, the road is on any side, the setback varies
and most programmes ask for extra rooms.  Measured is what the user would complain about:
a requested room or the car bay is missing, the house ignores the shape of the plot, or
much of the land is left unused.

    python -m benchmarks.irregular_benchmark --workers 6 --out after.json --compare before.json
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import statistics
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional, Tuple

Points = List[Tuple[float, float]]
SPACES_ADDED_BY_ENGINE = ("passage", "corridor", "staircase", "parking")

# (corner points, road side, setback)
NAMED_PLOTS: Dict[str, Tuple[Points, str, float]] = {
    # two plots a user reported
    "uneven_notch": ([(0, 0), (20.3, 0), (20.3, 16.2), (13.2, 16.2), (13.2, 9.1), (8.7, 10.7), (7.1, 16.2), (0, 16.2)], "east", 0.5),
    "sharp_point": ([(5.6, 15.4), (23.6, 7.2), (8.7, 0), (0, 0.5), (1.5, 7.7)], "north", 0.5),
    # plot shapes offered by the user interface
    "ui_l_shape": ([(0, 0), (22, 0), (22, 10), (12, 10), (12, 18), (0, 18)], "south", 1.5),
    "ui_l_shape_west": ([(0, 0), (22, 0), (22, 10), (12, 10), (12, 18), (0, 18)], "west", 1.5),
    "ui_t_shape": ([(0, 0), (24, 0), (24, 8), (16, 8), (16, 18), (8, 18), (8, 8), (0, 8)], "south", 1.0),
    "ui_pentagon": ([(0, 0), (18, 0), (22, 8), (10, 16), (-2, 8)], "south", 1.0),
    "ui_pentagon_east": ([(0, 0), (18, 0), (22, 8), (10, 16), (-2, 8)], "east", 1.0),
    "ui_trapezoid": ([(0, 0), (22, 0), (17, 14), (5, 14)], "north", 1.0),
    "ui_hexagon": ([(6, 0), (16, 0), (22, 9), (16, 18), (6, 18), (0, 9)], "east", 1.0),
    "ui_notch": ([(0, 0), (20, 0), (20, 16), (13, 16), (13, 9), (7, 9), (7, 16), (0, 16)], "south", 1.0),
    "triangle": ([(0, 0), (26, 0), (9, 20)], "south", 1.0),
    "kite": ([(0, 8), (9, 0), (24, 7), (10, 20)], "south", 1.0),
}

BASE_2 = [("living", 1, 160), ("dining", 1, 90), ("kitchen", 1, 80), ("bedroom", 2, 120), ("toilet", 2, 40)]
BASE_3 = [
    ("living", 1, 180), ("dining", 1, 100), ("kitchen", 1, 90),
    ("master_bedroom", 1, 150), ("bedroom", 2, 120), ("toilet", 3, 40),
]
STUDY, POOJA, STORE = ("study", 1, 100), ("pooja", 1, 25), ("store", 1, 30)
UTILITY, FOYER, VERANDAH = ("utility", 1, 40), ("foyer", 1, 40), ("verandah", 1, 60)
PROGRAMMES: Dict[str, List[tuple]] = {
    "2bhk": BASE_2,
    "3bhk": BASE_3,
    "2bhk_pooja_store": [*BASE_2, POOJA, STORE],
    "2bhk_study_utility": [*BASE_2, STUDY, UTILITY],
    "3bhk_study_pooja": [*BASE_3, STUDY, POOJA],
    "3bhk_foyer_verandah": [*BASE_3, FOYER, VERANDAH],
    "2bhk_all": [*BASE_2, STUDY, POOJA, STORE, UTILITY, FOYER, VERANDAH],
}
PROGRAMMES_PER_PLOT = 3


def random_plot(seed: int) -> Tuple[Points, str, float]:
    """An uneven convex or notched plot of 200 to 380 m2."""
    rng = random.Random(seed)
    corners = rng.choice((4, 4, 5, 5, 6, 7))
    angles = [2 * math.pi * (i + rng.uniform(-0.28, 0.28)) / corners for i in range(corners)]
    stretch = rng.uniform(0.75, 1.3)
    points = [(math.cos(a) * r * stretch, math.sin(a) * r / stretch) for a in angles for r in (rng.uniform(0.72, 1.12),)]
    area = 0.5 * abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(points, points[1:] + points[:1])))
    k = math.sqrt(rng.uniform(200, 380) / area)
    return [(round(x * k, 1), round(y * k, 1)) for x, y in points], rng.choice(("north", "east", "south", "west")), rng.choice((0.5, 1.0, 1.5))


def cases(random_plots: int) -> List[Tuple[str, str]]:
    plots = [*NAMED_PLOTS, *(f"random_{i}" for i in range(random_plots))]
    names = list(PROGRAMMES)
    out = []
    for i, plot in enumerate(plots):
        chosen = names if plot in ("uneven_notch", "sharp_point") else [names[(i + 3 * j) % len(names)] for j in range(PROGRAMMES_PER_PLOT)]
        out += [(plot, programme) for programme in chosen]
    return out


def request_for(plot: str, programme: str) -> dict:
    points, road, setback = random_plot(int(plot.split("_")[1])) if plot.startswith("random_") else NAMED_PLOTS[plot]
    return {
        "plot": {"points": [{"x": x, "y": y} for x, y in points], "facing": road, "road_side": "front", "setback": setback},
        "rooms": [{"type": t, "count": n, "min_area": a} for t, n, a in PROGRAMMES[programme]],
        "entrance": {"side": "front", "width": 1.2},
        "preferences": {"parking": True, "ventilation_priority": True, "natural_light_priority": True},
        "candidate_count": 3,
    }


def measure(response: dict, programme: str) -> dict:
    """What the user gets in the best (first) option."""
    best = response["candidates"][0]
    rooms = best["rooms"]
    given: Dict[str, int] = {}
    for room in rooms:
        given[room["type"]] = given.get(room["type"], 0) + 1
    if "master_bedroom" in given and not any(t == "master_bedroom" for t, _, _ in PROGRAMMES[programme]):
        given["bedroom"] = given.get("bedroom", 0) + given["master_bedroom"]
    missing = [t for t, n, _ in PROGRAMMES[programme] for _ in range(max(0, n - given.get(t, 0)))]
    if "master_bedroom" in missing and given.get("bedroom", 0) > dict((t, n) for t, n, _ in PROGRAMMES[programme]).get("bedroom", 0):
        missing.remove("master_bedroom")       # planned as an ordinary bedroom
    types = {r["id"]: r["type"] for r in rooms}
    combined = any(r.get("variant") == "living_dining" for r in rooms)
    if combined and "dining" in missing:
        missing.remove("dining")               # it is part of the living room
    links = [(d.get("from_room"), d.get("to_room")) for d in best["doors"]]
    links += [(e.get("from_room"), e.get("room_id")) for e in best["entrances"]]
    return {
        "missing": missing,
        "parking": bool(best["parking"]),
        "bay_to_living": any({types.get(a), types.get(b)} == {"parking", "living"} for a, b in links),
        "car": bool(best["parking"]) and not any(r.get("variant") == "two_wheeler" for r in rooms),
        "door_from_parking": any(e.get("from_room") for e in best["entrances"]),
        "combined": combined,
        "staircase": "staircase" in given,
        "follows_plot": best["strategy"] == "plot_bsp",
        "coverage": best["footprint"]["area_sqm"] / response["buildable_area"]["area_sqm"],
        "score": best["score"]["overall"],
        "layouts": len(response["candidates"]),
    }


def run_case(case: Tuple[str, str]) -> Tuple[str, dict]:
    from fastapi.testclient import TestClient

    from app.main import app
    logging.disable(logging.CRITICAL)
    start = time.perf_counter()
    response = TestClient(app).post("/api/v1/layouts/generate", json=request_for(*case))
    row: dict = {"status": response.status_code, "seconds": time.perf_counter() - start}
    if response.status_code == 200:
        row.update(measure(response.json(), case[1]))
    return "/".join(case), row


def row_text(row: dict) -> str:
    if row["status"] != 200:
        return f"HTTP {row['status']} ({row['seconds']:.1f}s)"
    flags = " ".join(f"{name}={'y' if row[key] else 'N'}" for name, key in (
        ("plot-shaped", "follows_plot"), ("parking", "parking"), ("bay-living", "bay_to_living"), ("stairs", "staircase"),
    ))
    return f"{flags} cover={row['coverage']:.0%} n={row['layouts']} {row['seconds']:.1f}s missing={','.join(row['missing']) or '-'}"


def summarise(results: Dict[str, dict]) -> Dict[str, Optional[float]]:
    ok = [r for r in results.values() if r["status"] == 200]
    count = len(results)

    def share(test) -> float:
        return round(sum(bool(test(r)) for r in ok) / count, 3)

    return {
        "cases": count,
        "planned": share(lambda r: True),
        "follows_plot": share(lambda r: r["follows_plot"]),
        "all_rooms_kept": share(lambda r: not r["missing"]),
        "rooms_missing": sum(len(r["missing"]) for r in ok),
        "parking": share(lambda r: r["parking"]),
        "bay_to_living": share(lambda r: r["bay_to_living"]),
        "car": share(lambda r: r.get("car", r["parking"])),
        "door_from_parking": share(lambda r: r.get("door_from_parking", False)),
        "combined": share(lambda r: r.get("combined", False)),
        "staircase": share(lambda r: r["staircase"]),
        "coverage": round(statistics.fmean(r["coverage"] for r in ok), 3) if ok else None,
        "layouts": round(statistics.fmean(r["layouts"] for r in ok), 2) if ok else None,
        "seconds_mean": round(statistics.fmean(r["seconds"] for r in results.values()), 1),
        "seconds_max": round(max(r["seconds"] for r in results.values()), 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--random-plots", type=int, default=16)
    parser.add_argument("--only", default="", help="only cases whose name contains this text")
    args = parser.parse_args()

    todo = [c for c in cases(args.random_plots) if args.only in "/".join(c)]
    results: Dict[str, dict] = {}
    # the cases already run side by side: no further processes inside each of them
    os.environ.setdefault("ENGINE_CONCEPT_WORKERS", "0")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for name, row in pool.map(run_case, todo):
            results[name] = row
            print(f"{name}: {row_text(row)}", flush=True)
    before = summarise(json.loads(args.compare.read_text(encoding="utf-8"))) if args.compare else {}
    print("\nSummary")
    for key, value in summarise(results).items():
        print(f"  {key:16} {value}" + (f"  (was {before.get(key)})" if before else ""))
    if args.out:
        args.out.write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

"""Where the open land of a plan lies, as seen from the road.

Everything here works in the road frame: ``u`` runs along the road and ``v`` into the plot, away
from it.  A point of open land is

* ``front``  when it is open to the road and the house stands behind it (a lawn beside the car
  porch is a front garden, even with the porch next to it),
* ``court``  when the house shuts it off from the road and also stands beside or beyond it,
* ``back``   when the house is only between it and the road,
* ``side``   when the house is only beside it.

Land diagonally off a corner of the house counts with the yard it runs into.
"""
from __future__ import annotations

import math
from typing import Dict, Union

import numpy as np
import shapely
from shapely.geometry import MultiPolygon, Polygon

PLACES = ("front", "back", "side", "court")
MIN_GARDEN_M2 = 8.0               # less open land than this is not a garden
MAIN_SHARE = 0.4                  # the leading place holds at least this much of the open land, else "around"
_STEP_M = 0.4
_MOST_SAMPLES = 20_000            # a huge plot is sampled coarser: the work must not grow with it

_Ground = Union[Polygon, MultiPolygon]


def open_space(house: _Ground, land: Polygon) -> Dict[str, object]:
    """Open land of ``land`` around ``house``: its area, the area in every place and the main one.

    ``main`` is one of ``PLACES``, ``"around"`` when no place leads, or ``"none"`` when there is
    too little open land to call it a garden.
    """
    area = land.difference(house).area
    open_land = land.difference(house.buffer(0.02))           # for the samples: no slivers along the walls
    empty = {f"{place}_sqm": 0.0 for place in PLACES}
    if open_land.is_empty or area < 0.05:
        return {"area_sqm": 0.0, "main": "none", **empty}

    u0, v0, u1, v1 = open_land.bounds
    step = max(_STEP_M, math.sqrt((u1 - u0) * (v1 - v0) / _MOST_SAMPLES))
    xs, ys = np.meshgrid(np.arange(u0 + step / 2, u1, step), np.arange(v0 + step / 2, v1, step))
    xs, ys = xs.ravel(), ys.ravel()
    keep = shapely.contains_xy(open_land, xs, ys)
    xs, ys = xs[keep], ys[keep]
    if not len(xs):                                   # only slivers thinner than the sampling step
        return {"area_sqm": round(area, 2), "main": "none", **empty}

    shapely.prepare(house)
    left, bottom, right, top = land.bounds
    reach = (right - left) + (top - bottom) + 1.0             # beyond any part of the house

    def house_towards(dx: float, dy: float) -> np.ndarray:
        ends = np.stack([np.stack([xs, ys], 1), np.stack([xs + dx, ys + dy], 1)], 1)
        return shapely.intersects(house, shapely.linestrings(ends))

    behind = house_towards(0.0, reach)                # the house lies further from the road
    before = house_towards(0.0, -reach)               # the house lies between this point and the road
    beside = house_towards(-reach, 0.0) | house_towards(reach, 0.0)

    front = behind & ~before
    court = before & (beside | behind)
    back = before & ~court
    side = beside & ~behind & ~before
    rest = ~(court | front | back | side)             # off a corner of the house
    _, low, _, high = house.bounds
    back |= rest & (ys >= high)
    front |= rest & (ys <= low)
    side |= rest & (ys > low) & (ys < high)

    each = area / len(xs)
    areas = {"front": front.sum() * each, "back": back.sum() * each, "side": side.sum() * each, "court": court.sum() * each}
    main = "none"
    if area >= MIN_GARDEN_M2:
        best = max(PLACES, key=lambda place: areas[place])
        main = best if areas[best] >= MAIN_SHARE * area else "around"
    return {
        "area_sqm": round(float(area), 2),
        "main": main,
        **{f"{place}_sqm": round(float(areas[place]), 2) for place in PLACES},
    }

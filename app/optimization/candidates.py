"""
Multi-candidate layout generation.

Generates candidate layouts using diverse architectural strategies and variations,
validates/scores each one, deduplicates geometrically, and returns top distinct candidates.
"""
from __future__ import annotations

import hashlib
import logging
import math
import random
import time
from typing import List, Dict, Optional

from shapely.geometry import Polygon

from ..config import (
    CANDIDATE_STRATEGY_VARIATION_PAIRS,
    DEFAULT_CANDIDATE_COUNT,
    MAX_CANDIDATE_COUNT,
    INTERNAL_CANDIDATE_COUNT,
)
from ..layout.bsp import RoomSpec
from ..layout.strategies import dispatch_strategy, plot_search

logger = logging.getLogger(__name__)

PLOT_STRATEGY = "plot_bsp"           # the house takes the shape of the plot
PRIMARY_STRATEGY = "architect"       # backup: a rectangular house inside the plot
# Planner effort per variation.  The planner turns it into a fixed amount of work, so
# results do not depend on how busy the machine is; most searches finish well under it.
PLANNING_BUDGET_S = 4.0
# Safety net for very slow machines: past this, variations are skipped once a plan exists.
PLANNING_CLOCK_LIMIT_S = 20.0


def _derive_seed(base_seed: int, strategy: str, variation: str, index: int) -> int:
    """
    Derive a deterministic per-candidate seed from base_seed, strategy, variation, and index.
    """
    raw = f"{base_seed}:{strategy}:{variation}:{index}".encode("utf-8")
    h = hashlib.sha256(raw).digest()
    return int.from_bytes(h[:4], "big")


def generate_candidates(
    inner_polygon: Polygon,
    specs: List[RoomSpec],
    candidate_count: int = DEFAULT_CANDIDATE_COUNT,
    seed: Optional[int] = None,
    facing: str = "north",
    road_side: str = "front",
    entrance_width: float = 1.2,
    planning_budget_s: float = PLANNING_BUDGET_S,
    allow_fallback: bool = True,
    planner: str = PRIMARY_STRATEGY,
    spaciousness: str = "standard",
    vastu: bool = False,
    deadline: float = math.inf,
    rescue: bool = False,
    keep: frozenset = frozenset(),
    min_footprint_m2: float = 0.0,
) -> List[Dict]:
    """
    Generate an internal pool of layout candidates using diverse strategy-variation pairs.

    - When `seed` is provided, execution is 100% deterministic.
    - When `seed` is None, a dynamic base seed is generated for controlled run-to-run diversity.
    - Internally over-generates candidates across multiple strategies and geometric variations.

    Args:
        inner_polygon:   buildable area polygon
        specs:           list of RoomSpec objects
        candidate_count: number of candidates requested by caller
        seed:            base random seed (optional)
        facing:          plot facing direction
        road_side:       plot road side ("front", "back", "left", "right")
        entrance_width:  requested main-entrance width (m); the planner reserves frontage for it
        planner:         PLOT_STRATEGY (no fallback) or PRIMARY_STRATEGY (falls back to the legacy families)
        spaciousness:    how far rooms may grow (plot-filling planner)
        vastu:           prefer rooms in their Vastu directions (plot-filling planner)
        keep:            kinds of rooms never left out (plot-filling planner)
        min_footprint_m2: least area the house covers (plot-filling planner)

    Returns:
        list of candidate dicts with BSP results, strategy, and variation
    """
    candidate_count = max(1, min(candidate_count, MAX_CANDIDATE_COUNT))

    if seed is not None:
        base_seed = seed
    else:
        # Controlled run-to-run randomness
        base_seed = random.randint(1, 1_000_000_000)

    # Determine internal pool size (at least candidate_count * 3, up to total pairs)
    total_pairs = len(CANDIDATE_STRATEGY_VARIATION_PAIRS)
    internal_count = min(total_pairs, max(candidate_count * 3, INTERNAL_CANDIDATE_COUNT))

    pairs = [(i, *CANDIDATE_STRATEGY_VARIATION_PAIRS[i % total_pairs]) for i in range(internal_count)]
    primary = [p for p in pairs if p[1] == PRIMARY_STRATEGY]
    fallback_pairs = [p for p in pairs if p[1] not in (PRIMARY_STRATEGY, PLOT_STRATEGY)]

    candidates: List[Dict] = []

    started = time.perf_counter()

    def run(batch, with_bay: bool = True):
        for i, strategy, variation in batch:
            if candidates and time.perf_counter() - started > PLANNING_CLOCK_LIMIT_S:
                logger.warning("Planning took over %.0f s; skipping the remaining variations", PLANNING_CLOCK_LIMIT_S)
                break
            candidate_seed = _derive_seed(base_seed, strategy, variation, i)
            logger.info(
                "Generating candidate %d/%d (strategy=%s, variation=%s, seed=%d)",
                i + 1, internal_count, strategy, variation, candidate_seed,
            )
            rng = random.Random(candidate_seed)
            try:
                result = dispatch_strategy(
                    strategy=strategy,
                    inner_polygon=inner_polygon,
                    specs=specs,
                    rng=rng,
                    facing=facing,
                    variation=variation,
                    road_side=road_side,
                    entrance_width=entrance_width,
                    time_budget_s=planning_budget_s if strategy == PRIMARY_STRATEGY else None,
                    spaciousness=spaciousness,
                    with_bay=with_bay,
                    effort=planning_budget_s / PLANNING_BUDGET_S,
                    vastu=vastu,
                )
                result["seed"] = candidate_seed
                result["candidate_index"] = i
                result["strategy"] = strategy
                result["variation"] = variation
                candidates.append(result)
            except Exception as exc:
                logger.warning(
                    "Candidate %d (strategy=%s, var=%s) failed: %s",
                    i + 1, strategy, variation, exc,
                )

    if planner == PLOT_STRATEGY:
        # The improving search copes with uneven plots and extra rooms; the fixed
        # arrangements are tried when it finds nothing.
        for i, result in enumerate(plot_search.generate(
            inner_polygon, specs, facing=facing, road_side=road_side, entrance_width=entrance_width,
            spaciousness=spaciousness, vastu=vastu, effort=planning_budget_s / PLANNING_BUDGET_S,
            deadline=deadline,
            attempts=plot_search.RESCUE_ATTEMPTS if rescue else plot_search.ATTEMPTS,
            keep=keep, min_footprint_m2=min_footprint_m2,
        )):
            result.update(seed=base_seed, candidate_index=i)
            candidates.append(result)
        if candidates or rescue:
            return candidates
        batch = [p for p in pairs if p[1] == PLOT_STRATEGY]
        run(batch)
        if not candidates and any(s.type == "parking" for s in specs):
            run(batch, with_bay=False)       # no arrangement at all has room for the car
        return candidates

    # The architect planner is the primary engine; the legacy BSP families are
    # only a fallback for plots it cannot plan (they rarely pass the audit).
    run(primary)
    if not candidates and not allow_fallback:
        return []     # caller will retry with a smaller programme
    if not candidates:
        run(fallback_pairs)

    if not candidates:
        logger.error("All candidates failed; generating fallback")
        fallback_rng = random.Random(base_seed)
        from ..layout.strategies.open_plan import generate as open_plan_gen
        result = open_plan_gen(inner_polygon, specs, fallback_rng, facing)
        result["strategy"] = "open_plan"
        result["variation"] = "standard"
        result["seed"] = base_seed
        result["candidate_index"] = 0
        candidates.append(result)

    return candidates

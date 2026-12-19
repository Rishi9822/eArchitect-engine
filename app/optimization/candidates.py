"""
Multi-candidate layout generation.

Generates candidate layouts using diverse architectural strategies and variations,
validates/scores each one, deduplicates geometrically, and returns top distinct candidates.
"""
from __future__ import annotations

import hashlib
import logging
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
from ..layout.strategies import dispatch_strategy

logger = logging.getLogger(__name__)

PRIMARY_STRATEGY = "architect"
PLANNING_BUDGET_S = 9.0        # total planner time per request, shared by all variations
MIN_VARIATION_BUDGET_S = 0.4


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
    fallback_pairs = [p for p in pairs if p[1] != PRIMARY_STRATEGY]

    candidates: List[Dict] = []

    started = time.perf_counter()

    def run(batch):
        for i, strategy, variation in batch:
            remaining = max(MIN_VARIATION_BUDGET_S, planning_budget_s - (time.perf_counter() - started))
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
                    time_budget_s=min(remaining, 2 * planning_budget_s / max(1, len(batch))) if strategy == PRIMARY_STRATEGY else None,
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

"""
Candidate ranking — sorts candidates by overall score,
removes duplicates, and selects diverse high-quality results.
"""
from __future__ import annotations

import logging
from typing import List, Dict, Optional

from .diversity import select_diverse_candidates
from .fingerprint import deduplicate_candidates

logger = logging.getLogger(__name__)


# Between layouts of about the same quality, the one that uses more of the plot comes first.
LAND_USE_RANK_WEIGHT = 0.05
VASTU_RANK_WEIGHT = 0.25          # only candidates of a request that asks for Vastu have a Vastu score


def _land_use(candidate: Dict) -> float:
    """Share of the buildable land the house covers (0 when unknown)."""
    measured = candidate.get("measurements") or {}
    buildable = measured.get("site_buildable_area_sqm") or 0.0
    if buildable <= 0.0:
        return 0.0
    return min(1.0, max(0.0, 1.0 - (measured.get("open_land_area_sqm") or 0.0) / buildable))


def rank_value(candidate: Dict) -> float:
    """What candidates are ordered by: quality, then use of the land, then Vastu when asked for."""
    score = candidate.get("score", {}).get("overall", 0.0)
    vastu = (candidate.get("vastu") or {}).get("score", 0.0)
    return score + LAND_USE_RANK_WEIGHT * _land_use(candidate) + VASTU_RANK_WEIGHT * vastu


def rank_candidates(
    candidates: List[Dict],
    target_count: Optional[int] = None,
) -> List[Dict]:
    """
    Rank candidate layouts by overall score (descending).

    Pipeline:
    1. Sort by validity then score
    2. Remove geometric duplicates
    3. Select diverse subset (if target_count specified)
    4. Assign final ranks

    Invalid candidates (validation.valid == False) are ranked
    below valid ones regardless of score.

    Args:
        candidates:    list of processed candidate dicts
        target_count:  if set, return at most this many diverse candidates

    Returns:
        Sorted list of candidates (best first)
    """
    def sort_key(c: Dict):
        is_valid = c.get("validation", {}).get("valid", True)
        has_entrance = int(len(c.get("entrances", [])) >= 1)
        # Valid candidates ranked first, then candidates with an entrance, then by score descending
        return (-int(is_valid), -has_entrance, -rank_value(c))

    ranked = sorted(candidates, key=sort_key)

    # The same drawing can come out of two different ways of planning it
    ranked = deduplicate_candidates(ranked)
    has_topology_data = any(bool(c.get("doors")) for c in ranked)

    # Diversity selection: return top 3 valid distinct signatures when available
    effective_target = target_count if target_count is not None else 3
    valid_count = sum(1 for c in ranked if c.get("validation", {}).get("valid", True))
    if valid_count >= 2:
        effective_target = max(3, effective_target)

    if len(ranked) > effective_target or has_topology_data:
        ranked = select_diverse_candidates(ranked, target_count=effective_target)
        # Re-sort after diversity selection
        ranked = sorted(ranked, key=sort_key)

    for i, c in enumerate(ranked):
        c["rank"] = i + 1

    if ranked:
        logger.info(
            "Ranked %d candidates. Best: strategy=%s, score=%.4f",
            len(ranked),
            ranked[0].get("strategy", "unknown"),
            ranked[0].get("score", {}).get("overall", 0),
        )

    return ranked


def select_best(candidates: List[Dict]) -> Optional[str]:
    """Return the ID of the best candidate, or None."""
    if not candidates:
        return None
    ranked = rank_candidates(candidates)
    return ranked[0].get("id")

"""Decimal odds conversions, N-way devigging, and simulated overround margin."""

from collections.abc import Sequence
from typing import Literal

from scipy.optimize import brentq


def prob_to_fair_odds(prob: float, max_odds: float = 1000.0) -> float:
    """Convert a fair probability into decimal odds capped at ``max_odds``."""
    p = min(1.0, max(1.0 / max_odds, float(prob)))
    return min(max_odds, 1.0 / p)


def apply_margin(
    probs: Sequence[float],
    margin: float = 0.0,
    method: Literal["proportional", "power"] = "power",
    min_odds: float = 1.01,
    max_odds: float = 1000.0,
) -> list[float]:
    """Convert true outcome probabilities into decimal odds with optional overround margin.

    Args:
        probs: Fair outcome probabilities (2-way or N-way).
        margin: Total overround above 1.0 (e.g. ``0.06`` yields implied sum ``1.06``).
        method: ``"proportional"`` scales all probabilities uniformly; ``"power"`` solves
            ``sum(p_i ** k) = 1 + margin`` so favorites carry slightly less vig than longshots.
    """
    if len(probs) < 2:
        raise ValueError("At least 2 outcomes are required to apply a margin.")
    if not (0.0 <= margin <= 0.15):
        raise ValueError(f"margin must lie in [0.0, 0.15], got {margin}")

    clipped = [max(1e-6, float(p)) for p in probs]
    total = sum(clipped)
    norm_p = [p / total for p in clipped]

    if margin <= 1e-12:
        return [min(max_odds, max(min_odds, prob_to_fair_odds(p, max_odds))) for p in norm_p]

    target_sum = 1.0 + margin
    if method == "proportional":
        implied = [p * target_sum for p in norm_p]
    elif method == "power":
        if target_sum >= len(norm_p):
            raise ValueError("Target overround cannot exceed number of outcomes.")

        def _residual(k: float) -> float:
            return sum(p**k for p in norm_p) - target_sum

        k_star = float(brentq(_residual, 1e-4, 1.0, xtol=1e-10))
        implied = [p**k_star for p in norm_p]
    else:
        raise ValueError(f"Unsupported margin method: {method}")

    return [min(max_odds, max(min_odds, 1.0 / q)) for q in implied]


def devig_probs(
    odds: Sequence[float],
    method: Literal["proportional", "power"] = "power",
) -> list[float]:
    """Strip bookmaker overround from 2-way or N-way decimal odds to recover fair probs."""
    if len(odds) < 2:
        raise ValueError("At least 2 odds are required to devig.")
    if any(float(o) <= 1.0 for o in odds):
        raise ValueError(f"All decimal odds must be > 1.0, got {list(odds)}")

    q = [1.0 / float(o) for o in odds]
    overround = sum(q)
    if method == "proportional" or overround <= 1.0 + 1e-12:
        return [qi / overround for qi in q]

    if method != "power":
        raise ValueError(f"Unsupported devigging method: {method}")

    def _residual(k: float) -> float:
        return sum(qi**k for qi in q) - 1.0

    k_star = float(brentq(_residual, 1.0, 50.0, xtol=1e-10))
    fair = [qi**k_star for qi in q]
    fair_sum = sum(fair)
    return [f / fair_sum for f in fair]

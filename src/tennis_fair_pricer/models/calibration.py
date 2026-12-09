"""Moneyline odds calibration (Brent root-finding) and Beta-Binomial overdispersion."""

import math
from typing import Literal

import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.special import betaln, gammaln
from scipy.stats import binom

from tennis_fair_pricer.models.simulator import prob_win_match_with_day_shock


def devig_two_way_odds(
    odds_a: float,
    odds_b: float,
    method: Literal["proportional", "power"] = "power",
) -> tuple[float, float]:
    """Convert two-way decimal odds into fair (no-vig) probabilities summing to 1.0."""
    if odds_a <= 1.0 or odds_b <= 1.0:
        raise ValueError(f"Decimal odds must be > 1.0, got ({odds_a}, {odds_b})")

    q_a = 1.0 / odds_a
    q_b = 1.0 / odds_b
    overround = q_a + q_b

    if method == "proportional" or overround <= 1.0 + 1e-12:
        return q_a / overround, q_b / overround

    if method != "power":
        raise ValueError(f"Unsupported devigging method: {method}")

    def _residual(k: float) -> float:
        return (q_a**k) + (q_b**k) - 1.0

    k_star = float(brentq(_residual, 1.0, 50.0, xtol=1e-10))
    p_a = float(q_a**k_star)
    p_b = float(q_b**k_star)
    total = p_a + p_b
    return p_a / total, p_b / total


def calibrate_spw_to_moneyline(
    p_spw_a: float,
    p_spw_b: float,
    target_win_prob_a: float,
    min_prob: float = 0.35,
    max_prob: float = 0.85,
    spw_day_std: float = 0.0,
    best_of: Literal[3, 5] = 3,
) -> tuple[float, float]:
    """Shift serve-point win probabilities symmetrically so Markov win prob matches market."""
    if not (0.001 < target_win_prob_a < 0.999):
        raise ValueError(f"target_win_prob_a must be in (0.001, 0.999), got {target_win_prob_a}")
    if not (0.0 < min_prob < max_prob < 1.0):
        raise ValueError(f"Invalid serve prob bounds: [{min_prob}, {max_prob}]")

    base_a = min(max_prob, max(min_prob, float(p_spw_a)))
    base_b = min(max_prob, max(min_prob, float(p_spw_b)))

    def _shifted(delta: float) -> tuple[float, float]:
        pa = min(max_prob, max(min_prob, base_a + delta))
        pb = min(max_prob, max(min_prob, base_b - delta))
        return pa, pb

    def _objective(delta: float) -> float:
        pa, pb = _shifted(delta)
        return (
            prob_win_match_with_day_shock(
                pa,
                pb,
                best_of=best_of,
                spw_day_std=spw_day_std,
                min_prob=min_prob,
                max_prob=max_prob,
            )
            - target_win_prob_a
        )

    delta_lo = min(min_prob - base_a, base_b - max_prob)
    delta_hi = max(max_prob - base_a, base_b - min_prob)

    f_lo = _objective(delta_lo)
    f_hi = _objective(delta_hi)
    if f_lo >= 0.0:
        return _shifted(delta_lo)
    if f_hi <= 0.0:
        return _shifted(delta_hi)

    delta_star = float(brentq(_objective, delta_lo, delta_hi, xtol=1e-9))
    return _shifted(delta_star)


def beta_binomial_logpmf(
    k: np.ndarray | int,
    n: np.ndarray | int,
    p_hat: np.ndarray | float,
    kappa: float,
) -> np.ndarray:
    """Compute exact vectorized Beta-Binomial log-PMF parameterized by (p_hat, kappa)."""
    if kappa <= 0.0:
        raise ValueError(f"kappa must be positive, got {kappa}")

    k_arr = np.asarray(k, dtype=np.float64)
    n_arr = np.asarray(n, dtype=np.float64)
    p_arr = np.clip(np.asarray(p_hat, dtype=np.float64), 1e-6, 1.0 - 1e-6)

    alpha = kappa * p_arr
    beta = kappa * (1.0 - p_arr)

    valid = (k_arr >= 0.0) & (k_arr <= n_arr) & (n_arr >= 0.0)
    k_safe = np.where(valid, k_arr, 0.0)
    n_safe = np.where(valid, n_arr, 0.0)

    comb_log = gammaln(n_safe + 1.0) - gammaln(k_safe + 1.0) - gammaln(n_safe - k_safe + 1.0)
    bb_log = (
        betaln(k_safe + alpha, n_safe - k_safe + beta)
        - betaln(alpha, beta)
    )
    return np.where(valid, comb_log + bb_log, -np.inf)


def beta_binomial_pmf(n: int, p_hat: float, kappa: float) -> np.ndarray:
    """Return full discrete Beta-Binomial PMF over ``k = 0..n``."""
    if n < 0:
        raise ValueError(f"n must be >= 0, got {n}")
    ks = np.arange(n + 1, dtype=np.int64)
    pmf = np.exp(beta_binomial_logpmf(ks, n, p_hat, kappa))
    total = float(pmf.sum())
    if total > 0.0:
        pmf /= total
    return pmf


def fit_beta_binomial_kappa(
    counts: np.ndarray,
    svpt: np.ndarray,
    p_hat: np.ndarray,
    min_kappa: float = 5.0,
    max_kappa: float = 5000.0,
) -> float:
    """Estimate Beta-Binomial concentration parameter ``kappa`` via Maximum Likelihood."""
    k_arr = np.asarray(counts, dtype=np.float64)
    n_arr = np.asarray(svpt, dtype=np.float64)
    p_arr = np.clip(np.asarray(p_hat, dtype=np.float64), 1e-6, 1.0 - 1e-6)

    valid = (n_arr > 0.0) & (k_arr >= 0.0) & (k_arr <= n_arr)
    k_v = k_arr[valid]
    n_v = n_arr[valid]
    p_v = p_arr[valid]
    if k_v.size == 0:
        raise ValueError("No valid (counts, svpt) observations to fit kappa.")

    def _neg_mean_ll(log_kappa: float) -> float:
        kappa = math.exp(log_kappa)
        return float(-np.mean(beta_binomial_logpmf(k_v, n_v, p_v, kappa)))

    res = minimize_scalar(
        _neg_mean_ll,
        bounds=(math.log(min_kappa), math.log(max_kappa)),
        method="bounded",
    )
    return float(math.exp(res.x))


def sample_beta_binomial(
    rng: np.random.Generator,
    svpt: np.ndarray,
    p_hat: float,
    kappa: float,
) -> np.ndarray:
    """Draw Beta-Binomial realizations conditioned on simulated ``svpt`` counts."""
    if kappa <= 0.0:
        raise ValueError(f"kappa must be positive, got {kappa}")
    p_clipped = min(1.0 - 1e-6, max(1e-6, float(p_hat)))
    svpt_int = np.maximum(0, np.asarray(svpt, dtype=np.int64))
    p_draws = rng.beta(kappa * p_clipped, kappa * (1.0 - p_clipped), size=svpt_int.shape)
    return rng.binomial(svpt_int, p_draws).astype(np.int32)


def compare_binomial_vs_betabinomial(
    counts: np.ndarray,
    svpt: np.ndarray,
    p_hat: np.ndarray,
    kappa: float,
) -> dict[str, float]:
    """Compare pure Binomial vs Beta-Binomial NLL and empirical overdispersion ratio."""
    k_int = np.asarray(counts, dtype=np.int64)
    n_int = np.asarray(svpt, dtype=np.int64)
    p_clipped = np.clip(np.asarray(p_hat, dtype=np.float64), 1e-6, 1.0 - 1e-6)

    binom_nll = float(-np.mean(binom.logpmf(k_int, n_int, p_clipped)))
    bb_nll = float(-np.mean(beta_binomial_logpmf(k_int, n_int, p_clipped, kappa)))
    expected = n_int * p_clipped
    binom_var = np.maximum(expected * (1.0 - p_clipped), 1e-9)
    dispersion_ratio = float(np.mean(((k_int - expected) ** 2) / binom_var))

    return {
        "binomial_nll": binom_nll,
        "beta_binomial_nll": bb_nll,
        "nll_improvement": binom_nll - bb_nll,
        "empirical_dispersion_ratio": dispersion_ratio,
    }

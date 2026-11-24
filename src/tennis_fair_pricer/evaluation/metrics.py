"""Proper scoring rules and probabilistic calibration diagnostics for discrete counts."""

import numpy as np
from scipy.stats import kstest


def _prepare_pmfs(y_true: np.ndarray, pmfs: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    pmf_arr = np.asarray(pmfs, dtype=np.float64)
    if pmf_arr.ndim != 2:
        raise ValueError(f"pmfs must be 2D (N, K+1), got shape {pmf_arr.shape}")
    y_arr = np.asarray(y_true, dtype=np.int64)
    if y_arr.shape[0] != pmf_arr.shape[0]:
        raise ValueError(
            f"Length mismatch: y_true has {y_arr.shape[0]} rows vs pmfs {pmf_arr.shape[0]}"
        )
    max_k = pmf_arr.shape[1] - 1
    pmf_safe = np.clip(pmf_arr, 0.0, None)
    row_sums = np.maximum(pmf_safe.sum(axis=1, keepdims=True), 1e-12)
    pmf_safe = pmf_safe / row_sums
    y_clipped = np.clip(y_arr, 0, max_k)
    return y_clipped, pmf_safe, max_k


def discrete_nll(y_true: np.ndarray, pmfs: np.ndarray) -> float:
    """Mean discrete negative log-likelihood ``-log P(Y = y_i)``."""
    y_clip, pmf_safe, _ = _prepare_pmfs(y_true, pmfs)
    idx = np.arange(y_clip.shape[0])
    p_obs = np.maximum(pmf_safe[idx, y_clip], 1e-12)
    return float(-np.mean(np.log(p_obs)))


def discrete_crps(y_true: np.ndarray, pmfs: np.ndarray) -> float:
    """Mean Continuous Ranked Probability Score (CRPS) for integer-valued distributions."""
    y_clip, pmf_safe, max_k = _prepare_pmfs(y_true, pmfs)
    cdf = np.cumsum(pmf_safe, axis=1)
    ks = np.arange(max_k + 1, dtype=np.int64)[None, :]
    heaviside = (ks >= y_clip[:, None]).astype(np.float64)
    return float(np.mean(np.sum((cdf - heaviside) ** 2, axis=1)))


def _extract_half_line_pairs(
    y_true: np.ndarray, pmfs: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract main half-line ``k* + 0.5`` and ``{k*-1, k*, k*+1}`` ladder pairs."""
    y_clip, pmf_safe, max_k = _prepare_pmfs(y_true, pmfs)
    cdf = np.cumsum(pmf_safe, axis=1)
    # P(Y > k + 0.5) = 1 - CDF(k) for k in 0..(max_k - 1)
    p_over_grid = 1.0 - cdf[:, :max_k]
    k_star = np.argmin(np.abs(p_over_grid - 0.5), axis=1)

    rows = np.arange(y_clip.shape[0])
    p_main = np.clip(p_over_grid[rows, k_star], 1e-6, 1.0 - 1e-6)
    y_main = (y_clip > k_star).astype(np.float64)

    p_ladder_list = []
    y_ladder_list = []
    for shift in (-1, 0, 1):
        k_shift = np.clip(k_star + shift, 0, max_k - 1)
        p_ladder_list.append(np.clip(p_over_grid[rows, k_shift], 1e-6, 1.0 - 1e-6))
        y_ladder_list.append((y_clip > k_shift).astype(np.float64))

    return (
        p_main,
        y_main,
        np.concatenate(p_ladder_list),
        np.concatenate(y_ladder_list),
    )


def half_line_metrics(y_true: np.ndarray, pmfs: np.ndarray) -> dict[str, float]:
    """Evaluate binary calibration & sharpness on main half-lines and ±1 ladders."""
    p_main, y_main, p_lad, y_lad = _extract_half_line_pairs(y_true, pmfs)

    hl_log_loss = float(-np.mean(y_main * np.log(p_main) + (1.0 - y_main) * np.log(1.0 - p_main)))
    hl_brier = float(np.mean((p_main - y_main) ** 2))
    ladder_brier = float(np.mean((p_lad - y_lad) ** 2))
    calibration_bias = float(np.mean(y_main) - np.mean(p_main))

    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    n_lad = float(p_lad.size)
    for b_idx in range(10):
        lo, hi = bins[b_idx], bins[b_idx + 1]
        mask = (p_lad >= lo) & (p_lad <= hi if b_idx == 9 else p_lad < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n_lad) * abs(float(np.mean(y_lad[mask])) - float(np.mean(p_lad[mask])))

    return {
        "hl_log_loss": hl_log_loss,
        "hl_brier": hl_brier,
        "ladder_brier": ladder_brier,
        "calibration_bias": calibration_bias,
        "ece": float(ece),
    }


def randomized_pit(y_true: np.ndarray, pmfs: np.ndarray, seed: int = 42) -> np.ndarray:
    """Compute Czado-Gneiting-Held randomized PIT values in ``[0, 1]`` for discrete counts."""
    y_clip, pmf_safe, _ = _prepare_pmfs(y_true, pmfs)
    cdf = np.cumsum(pmf_safe, axis=1)
    rows = np.arange(y_clip.shape[0])
    f_upper = cdf[rows, y_clip]
    f_lower = np.where(y_clip > 0, cdf[rows, np.maximum(0, y_clip - 1)], 0.0)
    rng = np.random.default_rng(seed)
    v = rng.random(y_clip.shape[0])
    return np.clip(f_lower + v * (f_upper - f_lower), 0.0, 1.0)


def pit_histogram(pit_values: np.ndarray, n_bins: int = 10) -> list[float]:
    """Return normalized PIT bin densities (ideal uniform value = 1.0 per bin)."""
    hist, _ = np.histogram(pit_values, bins=np.linspace(0.0, 1.0, n_bins + 1))
    mean_cnt = max(1.0, float(pit_values.size) / float(n_bins))
    return [float(c / mean_cnt) for c in hist]


def pit_ks_stat(pit_values: np.ndarray) -> float:
    """Return Kolmogorov-Smirnov distance against Uniform(0, 1) (smaller = better)."""
    res = kstest(pit_values, "uniform")
    return float(res.statistic)


def reliability_curve(
    y_true: np.ndarray, pmfs: np.ndarray, n_bins: int = 10
) -> dict[str, list[float]]:
    """Compute binned reliability curve over main + ±1 half-line probabilities."""
    _, _, p_lad, y_lad = _extract_half_line_pairs(y_true, pmfs)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    pred_mean: list[float] = []
    obs_freq: list[float] = []
    counts: list[int] = []

    for b_idx in range(n_bins):
        lo, hi = bins[b_idx], bins[b_idx + 1]
        mask = (p_lad >= lo) & (p_lad <= hi if b_idx == n_bins - 1 else p_lad < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            pred_mean.append(float(np.mean(p_lad[mask])))
            obs_freq.append(float(np.mean(y_lad[mask])))
            counts.append(cnt)

    return {"pred_prob": pred_mean, "obs_freq": obs_freq, "counts": counts}


def evaluate_predictions(y_true: np.ndarray, pmfs: np.ndarray, seed: int = 42) -> dict[str, float]:
    """Compute full suite of Proper Scoring Rules, MAE, and calibration diagnostics."""
    y_clip, pmf_safe, max_k = _prepare_pmfs(y_true, pmfs)
    ks = np.arange(max_k + 1, dtype=np.float64)[None, :]
    exp_val = np.sum(pmf_safe * ks, axis=1)
    mae = float(np.mean(np.abs(exp_val - y_clip)))

    hl = half_line_metrics(y_clip, pmf_safe)
    pit = randomized_pit(y_clip, pmf_safe, seed=seed)

    return {
        "nll": discrete_nll(y_clip, pmf_safe),
        "crps": discrete_crps(y_clip, pmf_safe),
        "mae": mae,
        "hl_log_loss": hl["hl_log_loss"],
        "hl_brier": hl["hl_brier"],
        "ladder_brier": hl["ladder_brier"],
        "calibration_bias": hl["calibration_bias"],
        "ece": hl["ece"],
        "pit_ks": pit_ks_stat(pit),
    }

"""Combined Structural Probabilistic Engine (Rate ML + BO3 Simulator + Beta-Binomial)."""

from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import betaln, gammaln

from tennis_fair_pricer.models.calibration import (
    calibrate_spw_to_moneyline,
    devig_two_way_odds,
    fit_beta_binomial_kappa,
    sample_beta_binomial,
)
from tennis_fair_pricer.models.rate_models import TourRateModelBundle
from tennis_fair_pricer.models.simulator import simulate_bo3_matches, simulate_matches


@dataclass
class MatchDistribution:
    """Coherent joint and marginal count distributions for a single BO3/BO5 match."""

    tour: str
    p_spw_a: float
    p_spw_b: float
    p_ace_a: float
    p_ace_b: float
    p_df_a: float
    p_df_b: float
    market_calibrated: bool
    win_prob_a: float
    prob_three_sets: float
    svpt_a: np.ndarray
    svpt_b: np.ndarray
    aces_a: np.ndarray
    aces_b: np.ndarray
    df_a: np.ndarray
    df_b: np.ndarray
    pmf_ace_a: np.ndarray
    pmf_ace_b: np.ndarray
    pmf_ace_total: np.ndarray
    pmf_df_a: np.ndarray
    pmf_df_b: np.ndarray
    pmf_df_total: np.ndarray
    best_of: int = 3
    prob_deciding_set: float = 0.0


@lru_cache(maxsize=16)
def _get_log_comb_table(max_k: int, max_n: int) -> np.ndarray:
    """Precompute ``log C(n, k)`` matrix of shape ``(max_k + 1, max_n + 1)``."""
    ks = np.arange(max_k + 1, dtype=np.float64)[:, None]
    ns = np.arange(max_n + 1, dtype=np.float64)[None, :]
    valid = ks <= ns
    k_safe = np.where(valid, ks, 0.0)
    table = gammaln(ns + 1.0) - gammaln(k_safe + 1.0) - gammaln(ns - k_safe + 1.0)
    return np.where(valid, table, -np.inf)


def _aggregate_svpt(svpt_samples: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    svpt_int = np.maximum(0, np.asarray(svpt_samples, dtype=np.int64))
    counts = np.bincount(svpt_int)
    unique_n = np.flatnonzero(counts > 0)
    weights = counts[unique_n].astype(np.float64) / float(svpt_int.size)
    return unique_n, weights


def rao_blackwell_bb_pmf(
    svpt_samples: np.ndarray,
    p_hat: float,
    kappa: float,
    max_k: int,
    unique_n: np.ndarray | None = None,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """Compute Rao-Blackwellized Beta-Binomial marginal PMF over ``0..max_k``."""
    if unique_n is None or weights is None:
        unique_n, weights = _aggregate_svpt(svpt_samples)

    p_clip = min(1.0 - 1e-6, max(1e-6, float(p_hat)))
    alpha = kappa * p_clip
    beta = kappa * (1.0 - p_clip)

    max_u = int(unique_n.max()) if unique_n.size > 0 else 0
    ks = np.arange(max_k + 1, dtype=np.float64)[:, None]
    ns = unique_n.astype(np.float64)[None, :]
    valid = ks <= ns
    k_safe = np.where(valid, ks, 0.0)
    if max_u <= 350:
        comb_slice = _get_log_comb_table(max_k, 350)[:, unique_n]
    else:
        comb_slice = np.where(
            valid,
            gammaln(ns + 1.0) - gammaln(k_safe + 1.0) - gammaln(ns - k_safe + 1.0),
            -np.inf,
        )

    log_pmf = (
        comb_slice
        + betaln(k_safe + alpha, np.maximum(0.0, ns - k_safe) + beta)
        - betaln(alpha, beta)
    )
    pmf_matrix = np.where(valid, np.exp(log_pmf), 0.0)
    marginal = pmf_matrix @ weights
    total = float(marginal.sum())
    if total > 0.0:
        marginal /= total
    return marginal


def _correlated_total_pmf(
    rng: np.random.Generator,
    svpt_a: np.ndarray,
    svpt_b: np.ndarray,
    p_a: float,
    p_b: float,
    kappa: float,
    max_k_total: int,
    draws_per_path: int = 2,
) -> np.ndarray:
    """Estimate correlated Match Total PMF by sampling counts over joint ``(svpt_a, svpt_b)``."""
    if draws_per_path > 1:
        sa_rep = np.repeat(svpt_a, draws_per_path)
        sb_rep = np.repeat(svpt_b, draws_per_path)
    else:
        sa_rep = svpt_a
        sb_rep = svpt_b
    tot_draws = (
        sample_beta_binomial(rng, sa_rep, p_a, kappa)
        + sample_beta_binomial(rng, sb_rep, p_b, kappa)
    )
    tot_clipped = np.clip(tot_draws, 0, max_k_total)
    hist = np.bincount(tot_clipped, minlength=max_k_total + 1)[: max_k_total + 1].astype(
        np.float64
    )
    pmf = hist / float(tot_clipped.size) + 1e-6
    pmf /= pmf.sum()
    return pmf


def _fit_spw_day_std(
    p_spw_a: np.ndarray,
    p_spw_b: np.ndarray,
    actual_total_svpt: np.ndarray,
    min_prob: float,
    max_prob: float,
    seed: int = 42,
) -> float:
    """Calibrate match-day serve form shock ``spw_day_std`` on validation BO3 matches."""
    target_mean = float(np.mean(actual_total_svpt))
    pair_counts = Counter(
        (round(float(a) * 100.0) / 100.0, round(float(b) * 100.0) / 100.0)
        for a, b in zip(p_spw_a, p_spw_b, strict=False)
    )
    unique_pairs = list(pair_counts.keys())
    weights = np.array([pair_counts[p] for p in unique_pairs], dtype=np.float64)
    weights /= float(weights.sum())

    def _sq_err(day_std: float) -> float:
        sim_means = np.empty(len(unique_pairs), dtype=np.float64)
        for idx, pair in enumerate(unique_pairs):
            sim = simulate_bo3_matches(
                pair[0],
                pair[1],
                n_paths=180,
                seed=seed + idx,
                spw_day_std=day_std,
                min_prob=min_prob,
                max_prob=max_prob,
            )
            sim_means[idx] = sim.mean_svpt_a + sim.mean_svpt_b
        return (float(np.dot(sim_means, weights)) - target_mean) ** 2

    res = minimize_scalar(
        _sq_err,
        bounds=(0.0, 0.10),
        method="bounded",
        options={"xatol": 2e-3},
    )
    return float(res.x)


@dataclass
class StructuralPricerModel:
    """End-to-end structural model: rate ML -> BO3 simulator -> Beta-Binomial counts."""

    rate_bundles: dict[str, TourRateModelBundle]
    kappas: dict[tuple[str, str], float]
    model_type: Literal["lightgbm", "ridge"]
    spw_day_stds: dict[str, float] = field(default_factory=dict)
    surface_kappas: dict[tuple[str, str, str], float] = field(default_factory=dict)
    surface_spw_day_stds: dict[tuple[str, str], float] = field(default_factory=dict)
    min_serve_prob: float = 0.35
    max_serve_prob: float = 0.85

    def _get_kappa(self, tour: str, surface: str, stat: str) -> float:
        return self.surface_kappas.get((tour, surface, stat), self.kappas[(tour, stat)])

    def _get_spw_day_std(self, tour: str, surface: str) -> float:
        return self.surface_spw_day_stds.get((tour, surface), self.spw_day_stds.get(tour, 0.0))

    @classmethod
    def fit(
        cls,
        train_rate_df: pd.DataFrame,
        val_bo3_df: pd.DataFrame,
        tours: list[str],
        model_type: Literal["lightgbm", "ridge"] = "lightgbm",
        min_serve_prob: float = 0.35,
        max_serve_prob: float = 0.85,
        recency_half_life_years: float | None = None,
        feature_cols: tuple[str, ...] | None = None,
        use_surface_calibration: bool = True,
        min_surface_matches: int = 80,
        surface_shrinkage_matches: float = 250.0,
    ) -> "StructuralPricerModel":
        """Train per-tour rate models and estimate Beta-Binomial ``kappa`` on validation."""
        bundles: dict[str, TourRateModelBundle] = {}
        kappas: dict[tuple[str, str], float] = {}
        spw_day_stds: dict[str, float] = {}
        surface_kappas: dict[tuple[str, str, str], float] = {}
        surface_spw_day_stds: dict[tuple[str, str], float] = {}

        stat_specs = (
            ("aces", "target_a_aces", "target_b_aces", "p_ace_a", "p_ace_b"),
            ("double_faults", "target_a_df", "target_b_df", "p_df_a", "p_df_b"),
        )

        for tour in tours:
            tr_tour = train_rate_df[train_rate_df["tour"] == tour]
            if tr_tour.empty:
                continue
            val_tour = val_bo3_df[val_bo3_df["tour"] == tour]
            bundle = TourRateModelBundle.fit(
                tour=tour,
                train_df=tr_tour,
                val_df=val_tour if not val_tour.empty else None,
                model_type=model_type,
                recency_half_life_years=recency_half_life_years,
                feature_cols=feature_cols,
            )
            bundles[tour] = bundle

            cal_df = val_tour if not val_tour.empty else tr_tour
            preds = bundle.predict_match_rates(
                cal_df, min_spw=min_serve_prob, max_spw=max_serve_prob
            )
            svpt = np.concatenate(
                [cal_df["target_a_svpt"].to_numpy(), cal_df["target_b_svpt"].to_numpy()]
            )
            for stat, ta, tb, pa_col, pb_col in stat_specs:
                counts = np.concatenate([cal_df[ta].to_numpy(), cal_df[tb].to_numpy()])
                p_hat = np.concatenate([preds[pa_col].to_numpy(), preds[pb_col].to_numpy()])
                kappas[(tour, stat)] = fit_beta_binomial_kappa(counts, svpt, p_hat)

            cal_bo3 = cal_df[cal_df["use_for_bo3_eval"]] if "use_for_bo3_eval" in cal_df else cal_df
            if not cal_bo3.empty:
                cal_preds = preds.loc[cal_bo3.index]
                act_total = (
                    cal_bo3["target_a_svpt"].to_numpy(dtype=np.float64)
                    + cal_bo3["target_b_svpt"].to_numpy(dtype=np.float64)
                )
                spw_day_stds[tour] = _fit_spw_day_std(
                    cal_preds["p_spw_a"].to_numpy(dtype=np.float64),
                    cal_preds["p_spw_b"].to_numpy(dtype=np.float64),
                    act_total,
                    min_prob=min_serve_prob,
                    max_prob=max_serve_prob,
                )
            else:
                spw_day_stds[tour] = 0.0

            if use_surface_calibration and "surface" in cal_df.columns:
                for surf in ("Hard", "Clay", "Grass"):
                    surf_cal = cal_df[cal_df["surface"] == surf]
                    if len(surf_cal) >= min_surface_matches:
                        surf_preds = preds.loc[surf_cal.index]
                        s_svpt = np.concatenate(
                            [
                                surf_cal["target_a_svpt"].to_numpy(),
                                surf_cal["target_b_svpt"].to_numpy(),
                            ]
                        )
                        w_s = float(len(surf_cal)) / (
                            float(len(surf_cal)) + float(surface_shrinkage_matches)
                        )
                        for stat, ta, tb, pa_col, pb_col in stat_specs:
                            s_counts = np.concatenate(
                                [surf_cal[ta].to_numpy(), surf_cal[tb].to_numpy()]
                            )
                            s_p_hat = np.concatenate(
                                [surf_preds[pa_col].to_numpy(), surf_preds[pb_col].to_numpy()]
                            )
                            k_raw = fit_beta_binomial_kappa(s_counts, s_svpt, s_p_hat)
                            k_tour = kappas[(tour, stat)]
                            k_shrunk = float(
                                np.exp(
                                    w_s * np.log(max(k_raw, 1e-6))
                                    + (1.0 - w_s) * np.log(max(k_tour, 1e-6))
                                )
                            )
                            surface_kappas[(tour, surf, stat)] = k_shrunk

                    if not cal_bo3.empty and "surface" in cal_bo3.columns:
                        surf_bo3 = cal_bo3[cal_bo3["surface"] == surf]
                        if len(surf_bo3) >= min_surface_matches:
                            sb_preds = preds.loc[surf_bo3.index]
                            sb_tot = (
                                surf_bo3["target_a_svpt"].to_numpy(dtype=np.float64)
                                + surf_bo3["target_b_svpt"].to_numpy(dtype=np.float64)
                            )
                            d_raw = _fit_spw_day_std(
                                sb_preds["p_spw_a"].to_numpy(dtype=np.float64),
                                sb_preds["p_spw_b"].to_numpy(dtype=np.float64),
                                sb_tot,
                                min_prob=min_serve_prob,
                                max_prob=max_serve_prob,
                            )
                            d_tour = spw_day_stds[tour]
                            w_b = float(len(surf_bo3)) / (
                                float(len(surf_bo3)) + float(surface_shrinkage_matches)
                            )
                            surface_spw_day_stds[(tour, surf)] = float(
                                w_b * d_raw + (1.0 - w_b) * d_tour
                            )

        return cls(
            rate_bundles=bundles,
            kappas=kappas,
            model_type=model_type,
            spw_day_stds=spw_day_stds,
            surface_kappas=surface_kappas,
            surface_spw_day_stds=surface_spw_day_stds,
            min_serve_prob=min_serve_prob,
            max_serve_prob=max_serve_prob,
        )

    def _maybe_calibrate_spw(
        self,
        p_spw_a: float,
        p_spw_b: float,
        ml_odds: tuple[float, float] | None,
        day_std: float,
        margin_method: Literal["proportional", "power"],
        best_of: Literal[3, 5] = 3,
    ) -> tuple[float, float, bool]:
        """Calibrate ``p_spw`` to Moneyline odds when valid ``(> 1.0)`` odds are supplied."""
        if ml_odds is None:
            return p_spw_a, p_spw_b, False
        o_a, o_b = ml_odds
        if not (np.isfinite(o_a) and np.isfinite(o_b) and o_a > 1.0 and o_b > 1.0):
            return p_spw_a, p_spw_b, False
        p_mkt_a, _ = devig_two_way_odds(o_a, o_b, method=margin_method)
        pa, pb = calibrate_spw_to_moneyline(
            p_spw_a,
            p_spw_b,
            target_win_prob_a=p_mkt_a,
            min_prob=self.min_serve_prob,
            max_prob=self.max_serve_prob,
            spw_day_std=day_std,
            best_of=best_of,
        )
        return pa, pb, True

    def predict_match_distribution(
        self,
        match_row: pd.DataFrame | pd.Series | dict[str, object],
        n_paths: int = 25_000,
        seed: int = 42,
        ml_odds: tuple[float, float] | None = None,
        margin_method: Literal["proportional", "power"] = "power",
        best_of: Literal[3, 5] = 3,
        max_k_player: int | None = None,
        max_k_total: int | None = None,
    ) -> MatchDistribution:
        """Predict full coherent joint and marginal distributions for one BO3 or BO5 match."""
        if best_of not in (3, 5):
            raise ValueError(f"best_of must be 3 or 5, got {best_of}")

        eff_max_k_player = (
            max_k_player if max_k_player is not None else (85 if best_of == 5 else 50)
        )
        eff_max_k_total = (
            max_k_total if max_k_total is not None else (140 if best_of == 5 else 85)
        )

        if isinstance(match_row, dict):
            row_df = pd.DataFrame([match_row])
        elif isinstance(match_row, pd.Series):
            row_df = match_row.to_frame().T
        else:
            row_df = match_row.iloc[[0]].copy()

        tour = str(row_df["tour"].iloc[0])
        surface = str(row_df["surface"].iloc[0]) if "surface" in row_df.columns else "Unknown"
        bundle = self.rate_bundles[tour]
        rates = bundle.predict_match_rates(
            row_df, min_spw=self.min_serve_prob, max_spw=self.max_serve_prob
        ).iloc[0]

        p_spw_a = float(rates["p_spw_a"])
        p_spw_b = float(rates["p_spw_b"])
        p_ace_a = float(rates["p_ace_a"])
        p_ace_b = float(rates["p_ace_b"])
        p_df_a = float(rates["p_df_a"])
        p_df_b = float(rates["p_df_b"])

        day_std = self._get_spw_day_std(tour, surface)
        p_spw_a, p_spw_b, market_calibrated = self._maybe_calibrate_spw(
            p_spw_a, p_spw_b, ml_odds, day_std=day_std, margin_method=margin_method, best_of=best_of
        )

        sim = simulate_matches(
            p_spw_a,
            p_spw_b,
            best_of=best_of,
            n_paths=n_paths,
            seed=seed,
            spw_day_std=day_std,
            min_prob=self.min_serve_prob,
            max_prob=self.max_serve_prob,
        )
        k_ace = self._get_kappa(tour, surface, "aces")
        k_df = self._get_kappa(tour, surface, "double_faults")

        rng = np.random.default_rng(seed + 101)
        aces_a = sample_beta_binomial(rng, sim.svpt_a, p_ace_a, k_ace)
        aces_b = sample_beta_binomial(rng, sim.svpt_b, p_ace_b, k_ace)
        df_a = sample_beta_binomial(rng, sim.svpt_a, p_df_a, k_df)
        df_b = sample_beta_binomial(rng, sim.svpt_b, p_df_b, k_df)

        pmf_ace_a = rao_blackwell_bb_pmf(sim.svpt_a, p_ace_a, k_ace, eff_max_k_player)
        pmf_ace_b = rao_blackwell_bb_pmf(sim.svpt_b, p_ace_b, k_ace, eff_max_k_player)
        pmf_df_a = rao_blackwell_bb_pmf(sim.svpt_a, p_df_a, k_df, eff_max_k_player)
        pmf_df_b = rao_blackwell_bb_pmf(sim.svpt_b, p_df_b, k_df, eff_max_k_player)

        pmf_ace_total = _correlated_total_pmf(
            rng, sim.svpt_a, sim.svpt_b, p_ace_a, p_ace_b, k_ace, eff_max_k_total, draws_per_path=4
        )
        pmf_df_total = _correlated_total_pmf(
            rng, sim.svpt_a, sim.svpt_b, p_df_a, p_df_b, k_df, eff_max_k_total, draws_per_path=4
        )

        return MatchDistribution(
            tour=tour,
            p_spw_a=p_spw_a,
            p_spw_b=p_spw_b,
            p_ace_a=p_ace_a,
            p_ace_b=p_ace_b,
            p_df_a=p_df_a,
            p_df_b=p_df_b,
            market_calibrated=market_calibrated,
            win_prob_a=sim.win_prob_a,
            prob_three_sets=sim.prob_three_sets,
            svpt_a=sim.svpt_a,
            svpt_b=sim.svpt_b,
            aces_a=aces_a,
            aces_b=aces_b,
            df_a=df_a,
            df_b=df_b,
            pmf_ace_a=pmf_ace_a,
            pmf_ace_b=pmf_ace_b,
            pmf_ace_total=pmf_ace_total,
            pmf_df_a=pmf_df_a,
            pmf_df_b=pmf_df_b,
            pmf_df_total=pmf_df_total,
            best_of=best_of,
            prob_deciding_set=sim.prob_deciding_set,
        )

    def predict_batch_pmfs(
        self,
        bo3_df: pd.DataFrame,
        max_k_player: int = 50,
        max_k_total: int = 85,
        n_paths: int = 1_500,
        seed: int = 42,
        use_market_odds: bool = False,
        margin_method: Literal["proportional", "power"] = "power",
    ) -> dict[str, np.ndarray]:
        """Predict PMF matrices for a batch of BO3 matches using fine-grid simulation cache."""
        n = len(bo3_df)
        out = {
            "ace_a": np.zeros((n, max_k_player + 1), dtype=np.float64),
            "ace_b": np.zeros((n, max_k_player + 1), dtype=np.float64),
            "ace_total": np.zeros((n, max_k_total + 1), dtype=np.float64),
            "df_a": np.zeros((n, max_k_player + 1), dtype=np.float64),
            "df_b": np.zeros((n, max_k_player + 1), dtype=np.float64),
            "df_total": np.zeros((n, max_k_total + 1), dtype=np.float64),
        }
        if n == 0:
            return out

        rng = np.random.default_rng(seed + 1000)
        sim_cache: dict[
            tuple[float, float, float],
            tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        ] = {}

        for tour, idx_labels in bo3_df.groupby("tour").groups.items():
            tour_str = str(tour)
            pos = bo3_df.index.get_indexer(idx_labels)
            sub = bo3_df.loc[idx_labels]
            bundle = self.rate_bundles[tour_str]
            rates = bundle.predict_match_rates(
                sub, min_spw=self.min_serve_prob, max_spw=self.max_serve_prob
            )
            surface_arr = (
                sub["surface"].astype(str).to_numpy()
                if "surface" in sub.columns
                else np.full(len(sub), "Unknown", dtype=object)
            )

            has_odds = (
                use_market_odds
                and "ml_odds_a" in sub.columns
                and "ml_odds_b" in sub.columns
            )
            ml_a_arr = sub["ml_odds_a"].to_numpy(dtype=np.float64) if has_odds else None
            ml_b_arr = sub["ml_odds_b"].to_numpy(dtype=np.float64) if has_odds else None

            spw_a_arr = rates["p_spw_a"].to_numpy(dtype=np.float64)
            spw_b_arr = rates["p_spw_b"].to_numpy(dtype=np.float64)
            ace_a_arr = rates["p_ace_a"].to_numpy(dtype=np.float64)
            ace_b_arr = rates["p_ace_b"].to_numpy(dtype=np.float64)
            df_a_arr = rates["p_df_a"].to_numpy(dtype=np.float64)
            df_b_arr = rates["p_df_b"].to_numpy(dtype=np.float64)

            for local_i, row_pos in enumerate(pos):
                surf = str(surface_arr[local_i])
                day_std = self._get_spw_day_std(tour_str, surf)
                k_ace = self._get_kappa(tour_str, surf, "aces")
                k_df = self._get_kappa(tour_str, surf, "double_faults")

                pa = float(spw_a_arr[local_i])
                pb = float(spw_b_arr[local_i])
                if has_odds and ml_a_arr is not None and ml_b_arr is not None:
                    pa, pb, _ = self._maybe_calibrate_spw(
                        pa,
                        pb,
                        (float(ml_a_arr[local_i]), float(ml_b_arr[local_i])),
                        day_std=day_std,
                        margin_method=margin_method,
                    )

                grid_key = (
                    round(pa * 200.0) / 200.0,
                    round(pb * 200.0) / 200.0,
                    round(day_std, 4),
                )
                cached = sim_cache.get(grid_key)
                if cached is None:
                    sim = simulate_bo3_matches(
                        grid_key[0],
                        grid_key[1],
                        n_paths=n_paths,
                        seed=seed + len(sim_cache),
                        spw_day_std=day_std,
                        min_prob=self.min_serve_prob,
                        max_prob=self.max_serve_prob,
                    )
                    un_a, w_a = _aggregate_svpt(sim.svpt_a)
                    un_b, w_b = _aggregate_svpt(sim.svpt_b)
                    cached = (sim.svpt_a, sim.svpt_b, un_a, w_a, un_b, w_b)
                    sim_cache[grid_key] = cached

                svpt_a, svpt_b, un_a, w_a, un_b, w_b = cached
                p_aa = float(ace_a_arr[local_i])
                p_ab = float(ace_b_arr[local_i])
                p_da = float(df_a_arr[local_i])
                p_db = float(df_b_arr[local_i])

                out["ace_a"][row_pos] = rao_blackwell_bb_pmf(
                    svpt_a, p_aa, k_ace, max_k_player, unique_n=un_a, weights=w_a
                )
                out["ace_b"][row_pos] = rao_blackwell_bb_pmf(
                    svpt_b, p_ab, k_ace, max_k_player, unique_n=un_b, weights=w_b
                )
                out["ace_total"][row_pos] = _correlated_total_pmf(
                    rng, svpt_a, svpt_b, p_aa, p_ab, k_ace, max_k_total, draws_per_path=2
                )
                out["df_a"][row_pos] = rao_blackwell_bb_pmf(
                    svpt_a, p_da, k_df, max_k_player, unique_n=un_a, weights=w_a
                )
                out["df_b"][row_pos] = rao_blackwell_bb_pmf(
                    svpt_b, p_db, k_df, max_k_player, unique_n=un_b, weights=w_b
                )
                out["df_total"][row_pos] = _correlated_total_pmf(
                    rng, svpt_a, svpt_b, p_da, p_db, k_df, max_k_total, draws_per_path=2
                )

        return out

    def save(self, path: Path) -> Path:
        """Serialize trained StructuralPricerModel artifact to disk via joblib."""
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path, compress=3)
        return path

    @classmethod
    def load(cls, path: Path | str) -> "StructuralPricerModel":
        """Load serialized StructuralPricerModel artifact from disk."""
        resolved = Path(path)
        if not resolved.is_file():
            raise FileNotFoundError(f"Model artifact not found at '{resolved}'.")
        loaded = joblib.load(resolved)
        if not isinstance(loaded, cls):
            raise TypeError(f"Expected StructuralPricerModel at '{resolved}', got {type(loaded)}")
        return loaded

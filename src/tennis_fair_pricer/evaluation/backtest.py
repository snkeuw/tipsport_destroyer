"""Walk-forward and frozen out-of-sample backtest engine (2015-2026)."""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from tennis_fair_pricer.config import AppConfig
from tennis_fair_pricer.evaluation.metrics import (
    evaluate_predictions,
    pit_histogram,
    randomized_pit,
    reliability_curve,
)
from tennis_fair_pricer.models.baselines import DirectLightGBMBaseline, HistoricalPoissonBaseline
from tennis_fair_pricer.models.structural import StructuralPricerModel

MODEL_ARTIFACT_NAME = "structural_pricer.joblib"
BACKTEST_SUMMARY_NAME = "backtest_summary.json"
BACKTEST_HOLDOUT_CSV = "backtest_holdout.csv"

_STAT_SPECS: tuple[tuple[str, str, str, str, str, str, str], ...] = (
    ("aces", "target_a_aces", "target_b_aces", "target_total_aces", "ace_a", "ace_b", "ace_total"),
    (
        "double_faults",
        "target_a_df",
        "target_b_df",
        "target_total_df",
        "df_a",
        "df_b",
        "df_total",
    ),
)


def _iter_stat_slices(
    df: pd.DataFrame,
    pmfs: dict[str, np.ndarray],
    mask: np.ndarray,
) -> Iterator[tuple[str, str, np.ndarray, np.ndarray]]:
    """Yield ``(stat, market_scope, y_true, pmf_matrix)`` slices for a boolean row mask."""
    sub = df.loc[mask]
    for stat, a_col, b_col, tot_col, k_a, k_b, k_tot in _STAT_SPECS:
        yield (
            stat,
            "player",
            np.concatenate([sub[a_col].to_numpy(), sub[b_col].to_numpy()]),
            np.vstack([pmfs[k_a][mask], pmfs[k_b][mask]]),
        )
        yield (
            stat,
            "match_total",
            sub[tot_col].to_numpy(),
            pmfs[k_tot][mask],
        )


def _evaluate_model_outputs(
    model_name: str,
    df: pd.DataFrame,
    pmfs: dict[str, np.ndarray],
    tours: list[str],
    seed: int = 42,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for tour in tours:
        mask = (df["tour"] == tour).to_numpy()
        if not np.any(mask):
            continue
        for stat, scope, y_true, p_mat in _iter_stat_slices(df, pmfs, mask):
            records.append(
                {
                    "model": model_name,
                    "tour": tour,
                    "stat": stat,
                    "market_scope": scope,
                    "obs": int(y_true.size),
                    **evaluate_predictions(y_true, p_mat, seed=seed),
                }
            )
    return records


def _surface_breakdown(
    df: pd.DataFrame,
    pmfs: dict[str, np.ndarray],
    tours: list[str],
    seed: int = 42,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for tour in tours:
        for surface in ("Hard", "Clay", "Grass"):
            mask = ((df["tour"] == tour) & (df["surface"] == surface)).to_numpy()
            if int(np.sum(mask)) < 20:
                continue
            for stat, scope, y_true, p_mat in _iter_stat_slices(df, pmfs, mask):
                records.append(
                    {
                        "tour": tour,
                        "surface": surface,
                        "stat": stat,
                        "market_scope": scope,
                        "obs": int(y_true.size),
                        **evaluate_predictions(y_true, p_mat, seed=seed),
                    }
                )
    return records


def _calibration_diagnostics(
    df: pd.DataFrame,
    pmfs: dict[str, np.ndarray],
    tours: list[str],
    seed: int = 42,
) -> dict[str, Any]:
    diag: dict[str, Any] = {}
    for tour in tours:
        mask = (df["tour"] == tour).to_numpy()
        if not np.any(mask):
            continue
        for stat, scope, y_true, p_mat in _iter_stat_slices(df, pmfs, mask):
            pit = randomized_pit(y_true, p_mat, seed=seed)
            diag[f"{tour}_{stat}_{scope}"] = {
                "reliability": reliability_curve(y_true, p_mat),
                "pit_hist": pit_histogram(pit),
            }
    return diag


def run_backtest_pipeline(
    features_df: pd.DataFrame,
    cfg: AppConfig,
    backtest_n_paths: int = 1_500,
    save_artifacts: bool = True,
) -> dict[str, Any]:
    """Run expanding walk-forward validation (2022-2024) and frozen holdout (2025-2026)."""
    tours = list(cfg.data.tours)
    seed = cfg.simulation.random_seed
    min_spw = cfg.simulation.min_serve_prob
    max_spw = cfg.simulation.max_serve_prob
    cal_split_year = cfg.data.train_val_end_year - 2

    # --- Part A: Frozen Holdout Evaluation (2025-2026) ---
    train_rate = features_df[
        (features_df["season_year"] > cfg.data.warmup_end_year)
        & (features_df["season_year"] <= cal_split_year)
        & features_df["use_for_rate_history"]
    ].reset_index(drop=True)
    train_bo3 = features_df[
        (features_df["season_year"] > cfg.data.warmup_end_year)
        & (features_df["season_year"] <= cal_split_year)
        & features_df["use_for_bo3_eval"]
    ].reset_index(drop=True)
    val_bo3 = features_df[
        (features_df["season_year"] > cal_split_year)
        & (features_df["season_year"] <= cfg.data.train_val_end_year)
        & features_df["use_for_bo3_eval"]
    ].reset_index(drop=True)
    holdout_bo3 = features_df[
        (features_df["season_year"] >= cfg.data.holdout_start_year)
        & (features_df["season_year"] <= cfg.data.holdout_end_year)
        & features_df["use_for_bo3_eval"]
    ].reset_index(drop=True)

    recency_hl = cfg.modeling.train_recency_half_life_years
    poisson_base = HistoricalPoissonBaseline.fit(pd.concat([train_bo3, val_bo3], ignore_index=True))
    direct_lgbm = DirectLightGBMBaseline.fit(train_bo3, val_bo3, tours=tours)
    struct_ridge = StructuralPricerModel.fit(
        train_rate, val_bo3, tours=tours, model_type="ridge",
        min_serve_prob=min_spw, max_serve_prob=max_spw,
        recency_half_life_years=recency_hl,
    )
    struct_lgbm = StructuralPricerModel.fit(
        train_rate, val_bo3, tours=tours, model_type="lightgbm",
        min_serve_prob=min_spw, max_serve_prob=max_spw,
        recency_half_life_years=recency_hl,
    )

    holdout_records: list[dict[str, Any]] = []
    pmfs_poisson = poisson_base.predict_batch_pmfs(holdout_bo3)
    holdout_records.extend(
        _evaluate_model_outputs("historical_poisson", holdout_bo3, pmfs_poisson, tours, seed=seed)
    )

    pmfs_direct = direct_lgbm.predict_batch_pmfs(holdout_bo3)
    holdout_records.extend(
        _evaluate_model_outputs("direct_lgbm_negbin", holdout_bo3, pmfs_direct, tours, seed=seed)
    )

    pmfs_ridge = struct_ridge.predict_batch_pmfs(
        holdout_bo3, n_paths=backtest_n_paths, seed=seed
    )
    holdout_records.extend(
        _evaluate_model_outputs("structural_ridge", holdout_bo3, pmfs_ridge, tours, seed=seed)
    )

    pmfs_lgbm = struct_lgbm.predict_batch_pmfs(
        holdout_bo3, n_paths=backtest_n_paths, seed=seed
    )
    holdout_records.extend(
        _evaluate_model_outputs("structural_lgbm", holdout_bo3, pmfs_lgbm, tours, seed=seed)
    )

    # Optional Market-Informed evaluation when Moneyline odds are present in holdout
    has_mkt = (
        holdout_bo3["ml_odds_a"].notna()
        & holdout_bo3["ml_odds_b"].notna()
        & (holdout_bo3["ml_odds_a"] > 1.0)
        & (holdout_bo3["ml_odds_b"] > 1.0)
    )
    if has_mkt.any():
        mkt_sub = holdout_bo3[has_mkt].reset_index(drop=True)
        pmfs_mkt = struct_lgbm.predict_batch_pmfs(
            mkt_sub,
            n_paths=backtest_n_paths,
            seed=seed,
            use_market_odds=True,
            margin_method=cfg.pricing.margin_method,
        )
        holdout_records.extend(
            _evaluate_model_outputs("structural_lgbm_market", mkt_sub, pmfs_mkt, tours, seed=seed)
        )

    surface_records = _surface_breakdown(holdout_bo3, pmfs_lgbm, tours=tours, seed=seed)
    diagnostics = _calibration_diagnostics(holdout_bo3, pmfs_lgbm, tours=tours, seed=seed)

    # --- Part B: Expanding Walk-Forward Stability (2022, 2023, 2024) ---
    wf_records: list[dict[str, Any]] = []
    for test_year in (2022, 2023, 2024):
        wf_tr_rate = features_df[
            (features_df["season_year"] > cfg.data.warmup_end_year)
            & (features_df["season_year"] <= test_year - 2)
            & features_df["use_for_rate_history"]
        ].reset_index(drop=True)
        wf_tr_bo3 = features_df[
            (features_df["season_year"] > cfg.data.warmup_end_year)
            & (features_df["season_year"] <= test_year - 2)
            & features_df["use_for_bo3_eval"]
        ].reset_index(drop=True)
        wf_val_bo3 = features_df[
            (features_df["season_year"] == test_year - 1) & features_df["use_for_bo3_eval"]
        ].reset_index(drop=True)
        wf_test_bo3 = features_df[
            (features_df["season_year"] == test_year) & features_df["use_for_bo3_eval"]
        ].reset_index(drop=True)
        if wf_tr_rate.empty or wf_val_bo3.empty or wf_test_bo3.empty:
            continue

        wf_pois = HistoricalPoissonBaseline.fit(
            pd.concat([wf_tr_bo3, wf_val_bo3], ignore_index=True)
        )
        wf_dir = DirectLightGBMBaseline.fit(wf_tr_bo3, wf_val_bo3, tours=tours)
        wf_str = StructuralPricerModel.fit(
            wf_tr_rate, wf_val_bo3, tours=tours, model_type="lightgbm",
            min_serve_prob=min_spw, max_serve_prob=max_spw,
            recency_half_life_years=recency_hl,
        )

        for name, pmf_map in (
            ("historical_poisson", wf_pois.predict_batch_pmfs(wf_test_bo3)),
            ("direct_lgbm_negbin", wf_dir.predict_batch_pmfs(wf_test_bo3)),
            (
                "structural_lgbm",
                wf_str.predict_batch_pmfs(wf_test_bo3, n_paths=backtest_n_paths, seed=seed),
            ),
        ):
            recs = _evaluate_model_outputs(name, wf_test_bo3, pmf_map, tours, seed=seed)
            for r in recs:
                r["test_year"] = test_year
            wf_records.extend(recs)

    summary: dict[str, Any] = {
        "holdout_years": f"{cfg.data.holdout_start_year}-{cfg.data.holdout_end_year}",
        "holdout_matches": int(len(holdout_bo3)),
        "kappas": {f"{t}_{s}": float(v) for (t, s), v in struct_lgbm.kappas.items()},
        "spw_day_stds": {t: float(v) for t, v in struct_lgbm.spw_day_stds.items()},
        "surface_kappas": {
            f"{t}_{sf}_{s}": float(v) for (t, sf, s), v in struct_lgbm.surface_kappas.items()
        },
        "surface_spw_day_stds": {
            f"{t}_{sf}": float(v) for (t, sf), v in struct_lgbm.surface_spw_day_stds.items()
        },
        "direct_lgbm_dispersions": {
            f"{t}_{s}": float(v) for (t, s), v in direct_lgbm.dispersions.items()
        },
        "holdout_metrics": holdout_records,
        "surface_metrics": surface_records,
        "walk_forward_metrics": wf_records,
        "diagnostics": diagnostics,
    }

    if save_artifacts:
        artifacts_dir = Path(cfg.paths.artifacts_dir)
        artifacts_dir.mkdir(parents=True, exist_ok=True)
        struct_lgbm.save(artifacts_dir / MODEL_ARTIFACT_NAME)
        pd.DataFrame(holdout_records).to_csv(artifacts_dir / BACKTEST_HOLDOUT_CSV, index=False)
        (artifacts_dir / BACKTEST_SUMMARY_NAME).write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )

    return summary


def fit_production_model(
    features_df: pd.DataFrame,
    cfg: AppConfig,
    val_years: int = 2,
    model_type: Literal["lightgbm", "ridge"] = "lightgbm",
    save_artifact: bool = True,
) -> tuple[StructuralPricerModel, dict[str, Any]]:
    """Fit a rolling-window production model on latest seasons without touching backtest files."""
    if val_years < 1:
        raise ValueError(f"val_years must be >= 1, got {val_years}")
    if features_df.empty:
        raise ValueError("Cannot fit production model on an empty feature DataFrame.")

    max_year = int(features_df["season_year"].max())
    val_start = max_year - val_years + 1
    if val_start <= cfg.data.warmup_end_year + 1:
        raise ValueError(
            f"Validation start year ({val_start}) leaves no post-warmup training seasons "
            f"(warmup_end_year={cfg.data.warmup_end_year})."
        )

    train_rate = features_df[
        (features_df["season_year"] > cfg.data.warmup_end_year)
        & (features_df["season_year"] < val_start)
        & features_df["use_for_rate_history"]
    ].reset_index(drop=True)
    val_bo3 = features_df[
        (features_df["season_year"] >= val_start)
        & (features_df["season_year"] <= max_year)
        & features_df["use_for_bo3_eval"]
    ].reset_index(drop=True)

    if train_rate.empty or val_bo3.empty:
        raise ValueError(
            f"Insufficient rows for production fit (train_rate={len(train_rate)}, "
            f"val_bo3={len(val_bo3)})."
        )

    model = StructuralPricerModel.fit(
        train_rate,
        val_bo3,
        tours=cfg.data.tours,
        model_type=model_type,
        min_serve_prob=cfg.simulation.min_serve_prob,
        max_serve_prob=cfg.simulation.max_serve_prob,
        recency_half_life_years=cfg.modeling.train_recency_half_life_years,
    )

    artifact_path = Path(cfg.paths.artifacts_dir) / MODEL_ARTIFACT_NAME
    if save_artifact:
        model.save(artifact_path)

    meta: dict[str, Any] = {
        "train_years": f"{cfg.data.warmup_end_year + 1}-{val_start - 1}",
        "val_years": f"{val_start}-{max_year}",
        "train_matches": int(len(train_rate)),
        "val_matches": int(len(val_bo3)),
        "kappas": {f"{t}_{s}": float(v) for (t, s), v in model.kappas.items()},
        "spw_day_stds": {t: float(v) for t, v in model.spw_day_stds.items()},
        "surface_kappas": {
            f"{t}_{sf}_{s}": float(v) for (t, sf, s), v in model.surface_kappas.items()
        },
        "surface_spw_day_stds": {
            f"{t}_{sf}": float(v) for (t, sf), v in model.surface_spw_day_stds.items()
        },
        "artifact_path": str(artifact_path),
    }
    return model, meta

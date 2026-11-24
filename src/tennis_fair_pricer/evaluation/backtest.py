"""Walk-forward and frozen out-of-sample backtest engine (2015-2026)."""

import json
from pathlib import Path
from typing import Any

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

        for stat, a_col, b_col, tot_col, k_a, k_b, k_tot in (
            (
                "aces",
                "target_a_aces",
                "target_b_aces",
                "target_total_aces",
                "ace_a",
                "ace_b",
                "ace_total",
            ),
            (
                "double_faults",
                "target_a_df",
                "target_b_df",
                "target_total_df",
                "df_a",
                "df_b",
                "df_total",
            ),
        ):
            y_player = np.concatenate(
                [df.loc[mask, a_col].to_numpy(), df.loc[mask, b_col].to_numpy()]
            )
            p_player = np.vstack([pmfs[k_a][mask], pmfs[k_b][mask]])
            m_player = evaluate_predictions(y_player, p_player, seed=seed)
            records.append(
                {
                    "model": model_name,
                    "tour": tour,
                    "stat": stat,
                    "market_scope": "player",
                    "obs": int(y_player.size),
                    **m_player,
                }
            )

            y_total = df.loc[mask, tot_col].to_numpy()
            p_total = pmfs[k_tot][mask]
            m_total = evaluate_predictions(y_total, p_total, seed=seed)
            records.append(
                {
                    "model": model_name,
                    "tour": tour,
                    "stat": stat,
                    "market_scope": "match_total",
                    "obs": int(y_total.size),
                    **m_total,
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
            for stat, a_col, b_col, tot_col, k_a, k_b, k_tot in (
                (
                    "aces",
                    "target_a_aces",
                    "target_b_aces",
                    "target_total_aces",
                    "ace_a",
                    "ace_b",
                    "ace_total",
                ),
                (
                    "double_faults",
                    "target_a_df",
                    "target_b_df",
                    "target_total_df",
                    "df_a",
                    "df_b",
                    "df_total",
                ),
            ):
                y_p = np.concatenate(
                    [df.loc[mask, a_col].to_numpy(), df.loc[mask, b_col].to_numpy()]
                )
                p_p = np.vstack([pmfs[k_a][mask], pmfs[k_b][mask]])
                records.append(
                    {
                        "tour": tour,
                        "surface": surface,
                        "stat": stat,
                        "market_scope": "player",
                        "obs": int(y_p.size),
                        **evaluate_predictions(y_p, p_p, seed=seed),
                    }
                )

                y_t = df.loc[mask, tot_col].to_numpy()
                p_t = pmfs[k_tot][mask]
                records.append(
                    {
                        "tour": tour,
                        "surface": surface,
                        "stat": stat,
                        "market_scope": "match_total",
                        "obs": int(y_t.size),
                        **evaluate_predictions(y_t, p_t, seed=seed),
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
        for stat, a_col, b_col, tot_col, k_a, k_b, k_tot in (
            (
                "aces",
                "target_a_aces",
                "target_b_aces",
                "target_total_aces",
                "ace_a",
                "ace_b",
                "ace_total",
            ),
            (
                "double_faults",
                "target_a_df",
                "target_b_df",
                "target_total_df",
                "df_a",
                "df_b",
                "df_total",
            ),
        ):
            y_p = np.concatenate(
                [df.loc[mask, a_col].to_numpy(), df.loc[mask, b_col].to_numpy()]
            )
            p_p = np.vstack([pmfs[k_a][mask], pmfs[k_b][mask]])
            pit_p = randomized_pit(y_p, p_p, seed=seed)
            diag[f"{tour}_{stat}_player"] = {
                "reliability": reliability_curve(y_p, p_p),
                "pit_hist": pit_histogram(pit_p),
            }

            y_t = df.loc[mask, tot_col].to_numpy()
            p_t = pmfs[k_tot][mask]
            pit_t = randomized_pit(y_t, p_t, seed=seed)
            diag[f"{tour}_{stat}_match_total"] = {
                "reliability": reliability_curve(y_t, p_t),
                "pit_hist": pit_histogram(pit_t),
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

    poisson_base = HistoricalPoissonBaseline.fit(pd.concat([train_bo3, val_bo3], ignore_index=True))
    direct_lgbm = DirectLightGBMBaseline.fit(train_bo3, val_bo3, tours=tours)
    struct_ridge = StructuralPricerModel.fit(
        train_rate, val_bo3, tours=tours, model_type="ridge",
        min_serve_prob=min_spw, max_serve_prob=max_spw,
    )
    struct_lgbm = StructuralPricerModel.fit(
        train_rate, val_bo3, tours=tours, model_type="lightgbm",
        min_serve_prob=min_spw, max_serve_prob=max_spw,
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

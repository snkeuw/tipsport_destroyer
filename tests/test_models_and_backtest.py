"""Synthetic end-to-end tests for stacked rate models, baselines, metrics, and backtest."""

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from tennis_fair_pricer.config import load_config
from tennis_fair_pricer.evaluation import (
    BACKTEST_SUMMARY_NAME,
    MODEL_ARTIFACT_NAME,
    discrete_crps,
    discrete_nll,
    evaluate_predictions,
    fit_production_model,
    randomized_pit,
)
from tennis_fair_pricer.models import (
    RATE_FEATURE_COLS,
    DirectLightGBMBaseline,
    HistoricalPoissonBaseline,
    StructuralPricerModel,
    beta_binomial_pmf,
    stack_server_returner,
)
from tennis_fair_pricer.models.rate_models import _compute_sample_weights


def test_stack_server_returner_exact_symmetry(
    synthetic_dataset_factory: Callable[..., tuple[pd.DataFrame, pd.DataFrame]],
) -> None:
    """Swapping Player A and Player B in a match mirrors stacked server/returner rows."""
    _, feat = synthetic_dataset_factory(n_matches=20, seed=123, n_players=12, tourney_group_size=8)
    row = feat.iloc[[15]].copy()

    swapped = row.copy()
    a_cols = [c for c in feat.columns if c.startswith("a_")]
    for col in a_cols:
        stem = col[2:]
        swapped[f"a_{stem}"], swapped[f"b_{stem}"] = (
            row[f"b_{stem}"].to_numpy(),
            row[f"a_{stem}"].to_numpy(),
        )
    swapped["ht_diff_a_minus_b"] = -row["ht_diff_a_minus_b"]
    swapped["log_rank_diff"] = -row["log_rank_diff"]
    swapped["elo_blended_diff"] = -row["elo_blended_diff"]
    swapped["elo_surface_diff"] = -row["elo_surface_diff"]
    swapped["elo_win_prob_a"] = 1.0 - row["elo_win_prob_a"]

    s_orig = stack_server_returner(row)[list(RATE_FEATURE_COLS)]
    s_swap = stack_server_returner(swapped)[list(RATE_FEATURE_COLS)]

    pd.testing.assert_frame_equal(
        s_orig.iloc[[0]].reset_index(drop=True),
        s_swap.iloc[[1]].reset_index(drop=True),
    )
    pd.testing.assert_frame_equal(
        s_orig.iloc[[1]].reset_index(drop=True),
        s_swap.iloc[[0]].reset_index(drop=True),
    )


def test_evaluation_metrics_proper_scoring_sanity() -> None:
    """True generating distribution beats shifted misspecified PMFs on NLL and CRPS."""
    rng = np.random.default_rng(9)
    true_pmf = beta_binomial_pmf(n=80, p_hat=0.08, kappa=60.0)[:41]
    true_pmf /= true_pmf.sum()
    bad_pmf = beta_binomial_pmf(n=80, p_hat=0.16, kappa=60.0)[:41]
    bad_pmf /= bad_pmf.sum()

    y = rng.choice(np.arange(41), size=1500, p=true_pmf)
    pmfs_true = np.tile(true_pmf, (1500, 1))
    pmfs_bad = np.tile(bad_pmf, (1500, 1))

    assert discrete_nll(y, pmfs_true) < discrete_nll(y, pmfs_bad)
    assert discrete_crps(y, pmfs_true) < discrete_crps(y, pmfs_bad)

    pit = randomized_pit(y, pmfs_true)
    assert np.all((pit >= 0.0) & (pit <= 1.0))

    summary = evaluate_predictions(y, pmfs_true)
    assert summary["pit_ks"] < 0.05
    assert summary["ece"] < 0.05


def test_structural_and_baselines_fit_predict_and_persist(
    tmp_path: Path,
    synthetic_dataset_factory: Callable[..., tuple[pd.DataFrame, pd.DataFrame]],
) -> None:
    """All models fit on synthetic features, output valid PMFs, and save/load cleanly."""
    _, feat = synthetic_dataset_factory(n_matches=160, seed=123, n_players=12, tourney_group_size=8)
    train_df = feat[feat["season_year"] == 2022].reset_index(drop=True)
    val_df = feat[feat["season_year"] == 2023].iloc[:24].reset_index(drop=True)
    test_df = feat[feat["season_year"] == 2023].iloc[24:].reset_index(drop=True)

    pois = HistoricalPoissonBaseline.fit(train_df)
    p_pois = pois.predict_batch_pmfs(test_df)
    np.testing.assert_allclose(p_pois["ace_a"].sum(axis=1), 1.0, atol=1e-6)

    direct = DirectLightGBMBaseline.fit(train_df, val_df, tours=["ATP", "WTA"])
    p_dir = direct.predict_batch_pmfs(test_df)
    np.testing.assert_allclose(p_dir["ace_total"].sum(axis=1), 1.0, atol=1e-6)

    struct_ridge = StructuralPricerModel.fit(
        train_df, val_df, tours=["ATP", "WTA"], model_type="ridge"
    )
    p_ridge = struct_ridge.predict_batch_pmfs(test_df, n_paths=300)
    np.testing.assert_allclose(p_ridge["df_a"].sum(axis=1), 1.0, atol=1e-6)

    struct_lgbm = StructuralPricerModel.fit(
        train_df, val_df, tours=["ATP", "WTA"], model_type="lightgbm"
    )
    dist_pure = struct_lgbm.predict_match_distribution(test_df.iloc[0], n_paths=400)
    dist_mkt = struct_lgbm.predict_match_distribution(
        test_df.iloc[0], n_paths=400, ml_odds=(1.55, 2.55)
    )
    assert not dist_pure.market_calibrated
    assert dist_mkt.market_calibrated
    assert np.isclose(dist_mkt.pmf_ace_a.sum(), 1.0, atol=1e-6)
    assert np.isclose(dist_mkt.pmf_ace_total.sum(), 1.0, atol=1e-6)

    artifact_path = tmp_path / "structural.joblib"
    struct_lgbm.save(artifact_path)
    reloaded = StructuralPricerModel.load(artifact_path)
    assert reloaded.kappas == struct_lgbm.kappas


def test_compute_sample_weights_recency_decay() -> None:
    """Training sample weights decay by 0.5x per half-life years from max train date."""
    df = pd.DataFrame(
        {
            "target_svpt": [100.0, 100.0, 80.0],
            "tourney_date": ["2020-01-01", "2022-01-01", "2024-01-01"],
            "season_year": [2020, 2022, 2024],
        }
    )
    flat_w = _compute_sample_weights(df, recency_half_life_years=None)
    np.testing.assert_allclose(flat_w, np.array([100.0, 100.0, 80.0]))

    decayed_w = _compute_sample_weights(df, recency_half_life_years=2.0)
    assert decayed_w[2] == 80.0  # newest row has age=0
    assert 48.0 < decayed_w[1] < 52.0  # ~2 years old -> ~0.5 * 100
    assert 24.0 < decayed_w[0] < 26.0  # ~4 years old -> ~0.25 * 100


def test_structural_surface_calibration_lookup_and_persistence(
    tmp_path: Path,
    synthetic_dataset_factory: Callable[..., tuple[pd.DataFrame, pd.DataFrame]],
) -> None:
    """Surface-specific kappas and spw_day_stds fall back cleanly and persist on disk."""
    _, feat = synthetic_dataset_factory(n_matches=160, seed=7, n_players=10, tourney_group_size=8)
    train_df = feat[feat["season_year"] == 2022].reset_index(drop=True)
    val_df = feat[feat["season_year"] == 2023].reset_index(drop=True)

    # Synthetic 2023 has ~80 matches across surfaces, so lowering min_surface_matches triggers fit
    model = StructuralPricerModel.fit(
        train_df,
        val_df,
        tours=["ATP", "WTA"],
        model_type="lightgbm",
        min_surface_matches=5,
        surface_shrinkage_matches=50.0,
    )
    assert len(model.surface_kappas) > 0
    assert len(model.surface_spw_day_stds) > 0

    # Inject distinct sentinel overrides to verify lookup + fallback + joblib roundtrip
    model.surface_kappas[("ATP", "Clay", "aces")] = 199.0
    model.surface_spw_day_stds[("ATP", "Grass")] = 0.031

    assert model._get_kappa("ATP", "Clay", "aces") == 199.0
    assert model._get_kappa("ATP", "Unknown", "aces") == model.kappas[("ATP", "aces")]
    assert model._get_spw_day_std("ATP", "Grass") == 0.031
    assert model._get_spw_day_std("ATP", "Carpet") == model.spw_day_stds["ATP"]

    path = tmp_path / "surf_model.joblib"
    model.save(path)
    reloaded = StructuralPricerModel.load(path)
    assert reloaded._get_kappa("ATP", "Clay", "aces") == 199.0
    assert reloaded._get_spw_day_std("ATP", "Grass") == 0.031


def test_fit_production_model_uses_latest_years_and_preserves_backtest_summary(
    tmp_path: Path,
    synthetic_dataset_factory: Callable[..., tuple[pd.DataFrame, pd.DataFrame]],
) -> None:
    """fit_production_model splits on latest val_years and leaves backtest_summary.json intact."""
    _, feat = synthetic_dataset_factory(n_matches=120, seed=42, n_players=10, tourney_group_size=6)
    # Remap synthetic 2022/2023 into 4 seasons spanning 2015-2018
    df = pd.concat([feat, feat.copy()], ignore_index=True)
    n = len(feat)
    half = n // 2
    df.loc[: half - 1, "season_year"] = 2015
    df.loc[half : n - 1, "season_year"] = 2016
    df.loc[n : n + half - 1, "season_year"] = 2017
    df.loc[n + half :, "season_year"] = 2018

    artifacts_dir = tmp_path / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    summary_path = artifacts_dir / BACKTEST_SUMMARY_NAME
    summary_sentinel = '{"frozen_holdout": "keep_me"}'
    summary_path.write_text(summary_sentinel, encoding="utf-8")

    base_cfg = load_config()
    cfg = base_cfg.model_copy(
        update={"paths": base_cfg.paths.model_copy(update={"artifacts_dir": artifacts_dir})}
    )

    _, meta = fit_production_model(
        df, cfg, val_years=2, model_type="ridge", save_artifact=True
    )

    assert meta["train_years"] == "2015-2016"
    assert meta["val_years"] == "2017-2018"
    assert (artifacts_dir / MODEL_ARTIFACT_NAME).is_file()
    assert summary_path.read_text(encoding="utf-8") == summary_sentinel

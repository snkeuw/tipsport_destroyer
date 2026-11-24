"""Synthetic end-to-end tests for stacked rate models, baselines, metrics, and backtest."""

from pathlib import Path

import numpy as np
import pandas as pd

from tennis_fair_pricer.config import FeaturesConfig
from tennis_fair_pricer.data import clean_matches
from tennis_fair_pricer.data.ingest import REQUIRED_RAW_COLUMNS
from tennis_fair_pricer.evaluation import (
    discrete_crps,
    discrete_nll,
    evaluate_predictions,
    randomized_pit,
)
from tennis_fair_pricer.features import build_feature_table
from tennis_fair_pricer.models import (
    RATE_FEATURE_COLS,
    DirectLightGBMBaseline,
    HistoricalPoissonBaseline,
    StructuralPricerModel,
    beta_binomial_pmf,
    stack_server_returner,
)


def _make_synthetic_features(n_matches: int = 160, seed: int = 123) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    players = [f"P{i}" for i in range(1, 13)]

    for idx in range(n_matches):
        w_idx, l_idx = rng.choice(len(players), size=2, replace=False)
        tour = "ATP" if idx % 2 == 0 else "WTA"
        year = 2022 if idx < n_matches * 0.7 else 2023
        surface = "Hard" if idx % 3 != 0 else "Clay"
        w_svpt = int(rng.integers(55, 95))
        l_svpt = int(rng.integers(55, 95))
        w_1st_in = int(0.62 * w_svpt)
        l_1st_in = int(0.60 * l_svpt)
        w_ace = int(rng.binomial(w_svpt, 0.08 if tour == "ATP" else 0.04))
        l_ace = int(rng.binomial(l_svpt, 0.07 if tour == "ATP" else 0.035))
        w_df = int(rng.binomial(w_svpt, 0.04))
        l_df = int(rng.binomial(l_svpt, 0.05))

        row = {col: None for col in REQUIRED_RAW_COLUMNS}
        row.update(
            {
                "tourney_id": f"{year}-{100 + idx // 8}",
                "tourney_name": f"Tourney_{idx // 8}",
                "surface": surface,
                "draw_size": 32,
                "tourney_level": "250",
                "indoor": "O",
                "tourney_date": year * 10000 + 101 + (idx // 8) * 7,
                "match_num": (idx % 8) + 1,
                "winner_id": players[w_idx],
                "winner_name": f"Player_{players[w_idx]}",
                "winner_hand": "R",
                "winner_ht": 188 if tour == "ATP" else 174,
                "winner_ioc": "USA",
                "winner_age": 24.0,
                "winner_rank": int(w_idx + 1),
                "winner_rank_points": 2000,
                "loser_id": players[l_idx],
                "loser_name": f"Player_{players[l_idx]}",
                "loser_hand": "L" if l_idx % 4 == 0 else "R",
                "loser_ht": 184 if tour == "ATP" else 172,
                "loser_ioc": "ESP",
                "loser_age": 25.0,
                "loser_rank": int(l_idx + 1),
                "loser_rank_points": 1800,
                "score": "6-4 6-4",
                "best_of": 3,
                "round": "R32",
                "minutes": 90,
                "w_ace": w_ace,
                "w_df": w_df,
                "w_svpt": w_svpt,
                "w_1stIn": w_1st_in,
                "w_1stWon": int(0.72 * w_1st_in),
                "w_2ndWon": int(0.50 * (w_svpt - w_1st_in)),
                "w_SvGms": 10,
                "w_bpSaved": 2,
                "w_bpFaced": 3,
                "l_ace": l_ace,
                "l_df": l_df,
                "l_svpt": l_svpt,
                "l_1stIn": l_1st_in,
                "l_1stWon": int(0.65 * l_1st_in),
                "l_2ndWon": int(0.45 * (l_svpt - l_1st_in)),
                "l_SvGms": 10,
                "l_bpSaved": 2,
                "l_bpFaced": 5,
                "tour": tour,
                "season_year": year,
                "source_file": "synth.csv",
            }
        )
        rows.append(row)

    silver = clean_matches(pd.DataFrame(rows))
    cfg = FeaturesConfig(
        elo_initial=1500.0,
        elo_k_base=32.0,
        elo_surface_weight=0.5,
        ewma_half_life_days=180.0,
        eb_prior_strength_svpt=300.0,
        court_speed_prior_matches=30,
    )
    return build_feature_table(silver, cfg)


def test_stack_server_returner_exact_symmetry() -> None:
    """Swapping Player A and Player B in a match mirrors stacked server/returner rows."""
    feat = _make_synthetic_features(n_matches=20)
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


def test_structural_and_baselines_fit_predict_and_persist(tmp_path: Path) -> None:
    """All models fit on synthetic features, output valid PMFs, and save/load cleanly."""
    feat = _make_synthetic_features(n_matches=160)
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

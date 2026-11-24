"""Contract tests for FastAPI REST endpoints and Plotly dashboard figure builders."""

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from tennis_fair_pricer.api import create_app
from tennis_fair_pricer.config import FeaturesConfig
from tennis_fair_pricer.data import clean_matches
from tennis_fair_pricer.data.ingest import REQUIRED_RAW_COLUMNS
from tennis_fair_pricer.features import LiveFeatureContext, build_feature_table
from tennis_fair_pricer.models import StructuralPricerModel, beta_binomial_pmf
from tennis_fair_pricer.pricing import price_count_pmf
from tennis_fair_pricer.ui import (
    build_model_comparison_figure,
    build_pit_figure,
    build_pmf_figure,
    build_reliability_figure,
)


def _build_api_test_fixture() -> tuple[TestClient, dict]:
    rng = np.random.default_rng(31)
    rows = []
    players = [f"P{i}" for i in range(1, 11)]

    for idx in range(120):
        w_idx, l_idx = rng.choice(len(players), size=2, replace=False)
        tour = "ATP" if idx % 2 == 0 else "WTA"
        year = 2022 if idx < 84 else 2023
        w_svpt = int(rng.integers(55, 90))
        l_svpt = int(rng.integers(55, 90))
        w_1st_in = int(0.62 * w_svpt)
        l_1st_in = int(0.60 * l_svpt)

        row = {col: None for col in REQUIRED_RAW_COLUMNS}
        row.update(
            {
                "tourney_id": f"{year}-{300 + idx // 6}",
                "tourney_name": "City Open",
                "surface": "Hard" if idx % 3 != 0 else "Clay",
                "draw_size": 32,
                "tourney_level": "250",
                "indoor": "O",
                "tourney_date": year * 10000 + 201 + (idx // 6) * 7,
                "match_num": (idx % 6) + 1,
                "winner_id": players[w_idx],
                "winner_name": f"Player {players[w_idx]}",
                "winner_hand": "R",
                "winner_ht": 188 if tour == "ATP" else 174,
                "winner_ioc": "USA",
                "winner_age": 24.0,
                "winner_rank": int(w_idx + 1),
                "winner_rank_points": 2000,
                "loser_id": players[l_idx],
                "loser_name": f"Player {players[l_idx]}",
                "loser_hand": "R",
                "loser_ht": 184 if tour == "ATP" else 172,
                "loser_ioc": "ESP",
                "loser_age": 25.0,
                "loser_rank": int(l_idx + 1),
                "loser_rank_points": 1800,
                "score": "6-4 6-4",
                "best_of": 3,
                "round": "R32",
                "minutes": 90,
                "w_ace": int(rng.binomial(w_svpt, 0.08 if tour == "ATP" else 0.04)),
                "w_df": int(rng.binomial(w_svpt, 0.04)),
                "w_svpt": w_svpt,
                "w_1stIn": w_1st_in,
                "w_1stWon": int(0.72 * w_1st_in),
                "w_2ndWon": int(0.50 * (w_svpt - w_1st_in)),
                "w_SvGms": 10,
                "w_bpSaved": 2,
                "w_bpFaced": 3,
                "l_ace": int(rng.binomial(l_svpt, 0.07 if tour == "ATP" else 0.035)),
                "l_df": int(rng.binomial(l_svpt, 0.05)),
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
    feat = build_feature_table(silver, cfg)
    live_ctx = LiveFeatureContext.from_silver_df(silver, cfg)
    model = StructuralPricerModel.fit(
        feat[feat["season_year"] == 2022].reset_index(drop=True),
        feat[feat["season_year"] == 2023].reset_index(drop=True),
        tours=["ATP", "WTA"],
        model_type="ridge",
    )
    summary = {
        "holdout_years": "2025-2026",
        "holdout_matches": 100,
        "kappas": {"ATP_aces": 100.0, "WTA_aces": 120.0},
        "spw_day_stds": {"ATP": 0.04, "WTA": 0.05},
        "holdout_metrics": [
            {
                "tour": "ATP",
                "stat": "aces",
                "market_scope": "player",
                "model": "structural_lgbm",
                "nll": 2.49,
                "crps": 1.84,
            }
        ],
        "surface_metrics": [],
        "walk_forward_metrics": [],
    }
    api_app = create_app(model=model, live_ctx=live_ctx, backtest_summary=summary)
    return TestClient(api_app), summary


def test_health_players_and_tournaments_endpoints() -> None:
    """System and metadata endpoints return expected schemas and reject invalid tours."""
    client, _ = _build_api_test_fixture()

    r_health = client.get("/health")
    assert r_health.status_code == 200
    body = r_health.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["live_context_loaded"] is True
    assert body["players_count"] > 0

    r_players = client.get("/players", params={"tour": "ATP", "q": "P1"})
    assert r_players.status_code == 200
    assert r_players.json()["count"] >= 1

    r_tourneys = client.get("/tournaments", params={"tour": "ATP"})
    assert r_tourneys.status_code == 200
    assert "City Open" in r_tourneys.json()["tournaments"]

    assert client.get("/players", params={"tour": "CHALLENGER"}).status_code == 422


def test_price_endpoint_pure_stats_and_market_informed() -> None:
    """POST /price serves coherent Pure-Stats and Market-Informed quotes."""
    client, _ = _build_api_test_fixture()

    r_pure = client.post(
        "/price",
        json={
            "tour": "ATP",
            "player_a": "Player P1",
            "player_b": "Player P2",
            "surface": "Hard",
            "tourney_name": "City Open",
            "n_paths": 800,
        },
    )
    assert r_pure.status_code == 200
    d_pure = r_pure.json()
    assert d_pure["market_calibrated"] is False
    assert d_pure["aces"]["player_a"]["main_line"]["prob_over"] + d_pure["aces"]["player_a"][
        "main_line"
    ]["prob_under"] == pytest.approx(1.0, abs=1e-9)

    r_mkt = client.post(
        "/price",
        json={
            "tour": "ATP",
            "player_a": "Player P1",
            "player_b": "Player P2",
            "surface": "Hard",
            "ml_odds_a": 1.65,
            "ml_odds_b": 2.30,
            "margin": 0.06,
            "n_paths": 800,
        },
    )
    assert r_mkt.status_code == 200
    d_mkt = r_mkt.json()
    assert d_mkt["market_calibrated"] is True
    main_q = d_mkt["aces"]["player_a"]["main_line"]
    assert main_q["odds_over"] < main_q["fair_odds_over"]


def test_price_endpoint_validation_and_not_found() -> None:
    """Invalid requests return 422 and unknown players return 404."""
    client, _ = _build_api_test_fixture()

    # Single ML odd without pair -> 422
    assert (
        client.post(
            "/price",
            json={
                "tour": "ATP",
                "player_a": "Player P1",
                "player_b": "Player P2",
                "ml_odds_a": 1.8,
            },
        ).status_code
        == 422
    )
    # Margin > 0.10 -> 422
    assert (
        client.post(
            "/price",
            json={"tour": "ATP", "player_a": "Player P1", "player_b": "Player P2", "margin": 0.15},
        ).status_code
        == 422
    )
    # Same player A and B -> 422
    assert (
        client.post(
            "/price",
            json={"tour": "ATP", "player_a": "Player P1", "player_b": "Player P1"},
        ).status_code
        == 422
    )
    # Nonexistent player -> 404
    assert (
        client.post(
            "/price",
            json={"tour": "ATP", "player_a": "Nonexistent Player", "player_b": "Player P2"},
        ).status_code
        == 404
    )


def test_backtest_summary_endpoint() -> None:
    """GET /backtest/summary returns holdout summary metrics."""
    client, _ = _build_api_test_fixture()
    res = client.get("/backtest/summary")
    assert res.status_code == 200
    assert res.json()["holdout_years"] == "2025-2026"


def test_plotly_figure_builders_produce_valid_figures() -> None:
    """Pure Plotly dashboard figure helpers produce valid traces without Streamlit server."""
    pmf = beta_binomial_pmf(n=80, p_hat=0.08, kappa=70.0)[:45]
    pmf /= pmf.sum()
    mkt = price_count_pmf(pmf, label="Test Aces")

    fig_pmf = build_pmf_figure(mkt, "PMF")
    fig_rel = build_reliability_figure(
        {"pred_prob": [0.3, 0.5, 0.7], "obs_freq": [0.31, 0.49, 0.71], "counts": [50, 80, 50]},
        "Reliability",
    )
    fig_pit = build_pit_figure([1.0] * 10, "PIT")
    fig_cmp = build_model_comparison_figure(
        pd.DataFrame(
            [
                {
                    "tour": "ATP",
                    "stat": "aces",
                    "market_scope": "player",
                    "model": "structural_lgbm",
                    "nll": 2.49,
                    "crps": 1.84,
                },
                {
                    "tour": "ATP",
                    "stat": "aces",
                    "market_scope": "player",
                    "model": "historical_poisson",
                    "nll": 2.85,
                    "crps": 2.15,
                },
            ]
        ),
        "ATP",
        "aces",
        "player",
    )

    for fig in (fig_pmf, fig_rel, fig_pit, fig_cmp):
        assert len(fig.data) >= 1

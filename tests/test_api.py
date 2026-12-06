"""Contract tests for FastAPI REST endpoints and Plotly dashboard figure builders."""

from collections.abc import Callable

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from tennis_fair_pricer.api import create_app
from tennis_fair_pricer.config import FeaturesConfig
from tennis_fair_pricer.features import LiveFeatureContext
from tennis_fair_pricer.models import StructuralPricerModel, beta_binomial_pmf
from tennis_fair_pricer.pricing import price_count_pmf
from tennis_fair_pricer.ui import (
    build_model_comparison_figure,
    build_pit_figure,
    build_pmf_figure,
    build_reliability_figure,
)


@pytest.fixture(scope="module")
def api_client(
    synthetic_dataset_factory: Callable[..., tuple[pd.DataFrame, pd.DataFrame]],
    features_cfg: FeaturesConfig,
) -> TestClient:
    silver, feat = synthetic_dataset_factory(n_matches=120, seed=31)
    live_ctx = LiveFeatureContext.from_silver_df(silver, features_cfg)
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
    return TestClient(api_app)


def test_health_players_and_tournaments_endpoints(api_client: TestClient) -> None:
    """System and metadata endpoints return expected schemas and reject invalid tours."""
    client = api_client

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


def test_price_endpoint_pure_stats_and_market_informed(api_client: TestClient) -> None:
    """POST /price serves coherent Pure-Stats and Market-Informed quotes."""
    client = api_client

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


def test_price_endpoint_validation_and_not_found(api_client: TestClient) -> None:
    """Invalid requests return 422 and unknown players return 404."""
    client = api_client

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


def test_backtest_summary_endpoint(api_client: TestClient) -> None:
    """GET /backtest/summary returns holdout summary metrics."""
    res = api_client.get("/backtest/summary")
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

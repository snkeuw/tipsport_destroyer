"""Contract tests for FastAPI REST endpoints and Plotly dashboard figure builders."""

import os
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from tennis_fair_pricer.api import create_app
from tennis_fair_pricer.api.app import _ServiceContainer
from tennis_fair_pricer.cli import app as cli_app
from tennis_fair_pricer.config import FeaturesConfig, load_config
from tennis_fair_pricer.data import clean_matches
from tennis_fair_pricer.data.ingest import REQUIRED_RAW_COLUMNS
from tennis_fair_pricer.evaluation.backtest import BACKTEST_SUMMARY_NAME, MODEL_ARTIFACT_NAME
from tennis_fair_pricer.features import LIVE_CONTEXT_ARTIFACT_NAME, LiveFeatureContext
from tennis_fair_pricer.models import StructuralPricerModel, beta_binomial_pmf
from tennis_fair_pricer.pricing import price_count_pmf
from tennis_fair_pricer.ui import (
    build_model_comparison_figure,
    build_pit_figure,
    build_pmf_figure,
    build_reliability_figure,
)
from tennis_fair_pricer.ui.dashboard import _sync_tournament_defaults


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


def test_price_endpoint_concurrent_requests_thread_safe(api_client: TestClient) -> None:
    """Concurrent POST /price requests execute safely and return identical deterministic quotes."""
    payload = {
        "tour": "ATP",
        "player_a": "Player P1",
        "player_b": "Player P2",
        "surface": "Hard",
        "tourney_name": "City Open",
        "n_paths": 600,
    }

    def _call() -> dict[str, object]:
        resp = api_client.post("/price", json=payload)
        assert resp.status_code == 200
        return resp.json()

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda _: _call(), range(8)))

    ref_win = results[0]["sim_win_prob_a"]
    ref_over = results[0]["aces"]["player_a"]["main_line"]["prob_over"]
    for res in results[1:]:
        assert res["sim_win_prob_a"] == pytest.approx(ref_win, abs=1e-12)
        assert res["aces"]["player_a"]["main_line"]["prob_over"] == pytest.approx(
            ref_over, abs=1e-12
        )


def test_service_container_lock_and_lifespan_preload(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Artifact loading is thread-safe and triggered eagerly during FastAPI lifespan startup."""
    artifacts_dir = tmp_path / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    (artifacts_dir / MODEL_ARTIFACT_NAME).write_bytes(b"stub-model")
    (artifacts_dir / LIVE_CONTEXT_ARTIFACT_NAME).write_bytes(b"stub-ctx")
    (artifacts_dir / BACKTEST_SUMMARY_NAME).write_text("{}", encoding="utf-8")

    base_cfg = load_config()
    patched_cfg = base_cfg.model_copy(
        update={"paths": base_cfg.paths.model_copy(update={"artifacts_dir": artifacts_dir})}
    )
    app_module = sys.modules["tennis_fair_pricer.api.app"]
    monkeypatch.setattr(app_module, "load_config", lambda _path=None: patched_cfg)

    model_loads = 0
    ctx_loads = 0

    def _fake_model_load(_path: Path) -> object:
        nonlocal model_loads
        time.sleep(0.02)
        model_loads += 1
        return SimpleNamespace(name="stub-model")

    def _fake_ctx_load(_path: Path) -> object:
        nonlocal ctx_loads
        time.sleep(0.02)
        ctx_loads += 1
        return SimpleNamespace(
            as_of_date=pd.Timestamp("2025-01-01"),
            player_meta={"p1": object()},
        )

    monkeypatch.setattr(StructuralPricerModel, "load", staticmethod(_fake_model_load))
    monkeypatch.setattr(LiveFeatureContext, "load", staticmethod(_fake_ctx_load))

    container = _ServiceContainer()
    barrier = threading.Barrier(4)

    def _get_model() -> object:
        barrier.wait()
        return container.get_model()

    with ThreadPoolExecutor(max_workers=4) as pool:
        loaded_models = list(pool.map(lambda _: _get_model(), range(4)))

    assert model_loads == 1
    assert len({id(m) for m in loaded_models}) == 1

    model_loads = 0
    ctx_loads = 0
    with TestClient(create_app()) as client:
        assert model_loads == 1
        assert ctx_loads == 1
        health = client.get("/health")
        assert health.status_code == 200
        body = health.json()
        assert body["model_loaded"] is True
        assert body["live_context_loaded"] is True
        assert body["players_count"] == 1


def test_serve_api_cli_workers_validation_and_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """CLI serve-api rejects --workers > 1 with --reload and guards thread env vars."""
    runner = CliRunner()

    bad = runner.invoke(cli_app, ["serve-api", "--workers", "2", "--reload"])
    assert bad.exit_code == 2
    assert "--reload" in bad.output

    thread_vars = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
    for var in thread_vars:
        monkeypatch.delenv(var, raising=False)

    with patch("uvicorn.run") as mock_run:
        ok = runner.invoke(cli_app, ["serve-api", "--workers", "4"])

    assert ok.exit_code == 0
    mock_run.assert_called_once_with(
        "tennis_fair_pricer.api.app:app",
        host="127.0.0.1",
        port=8000,
        workers=4,
        reload=False,
    )
    for var in thread_vars:
        assert os.environ.get(var) == "1"


def _make_raw_match_row(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {col: None for col in REQUIRED_RAW_COLUMNS}
    row.update(
        {
            "tourney_id": "2024-100",
            "tourney_name": "Switch Open",
            "surface": "Hard",
            "draw_size": 32,
            "tourney_level": "250",
            "indoor": "O",
            "tourney_date": 20240201,
            "match_num": 1,
            "winner_id": "P1",
            "winner_name": "Player P1",
            "winner_hand": "R",
            "winner_ht": 188,
            "winner_ioc": "USA",
            "winner_age": 24.0,
            "winner_rank": 10,
            "winner_rank_points": 2500,
            "loser_id": "P2",
            "loser_name": "Player P2",
            "loser_hand": "R",
            "loser_ht": 185,
            "loser_ioc": "ESP",
            "loser_age": 25.0,
            "loser_rank": 20,
            "loser_rank_points": 1800,
            "score": "6-4 6-4",
            "best_of": 3,
            "round": "R32",
            "minutes": 85,
            "w_ace": 7,
            "w_df": 2,
            "w_svpt": 60,
            "w_1stIn": 38,
            "w_1stWon": 28,
            "w_2ndWon": 12,
            "w_SvGms": 10,
            "w_bpSaved": 2,
            "w_bpFaced": 3,
            "l_ace": 4,
            "l_df": 3,
            "l_svpt": 62,
            "l_1stIn": 37,
            "l_1stWon": 24,
            "l_2ndWon": 11,
            "l_SvGms": 10,
            "l_bpSaved": 2,
            "l_bpFaced": 5,
            "tour": "ATP",
            "season_year": 2024,
            "source_file": "unit.csv",
        }
    )
    row.update(overrides)
    return row


def test_live_context_tournament_defaults_latest_edition_and_fallbacks(
    features_cfg: FeaturesConfig,
) -> None:
    """Latest tournament edition wins chronologically, with Carpet and unknown fallbacks."""
    raw_df = pd.DataFrame(
        [
            _make_raw_match_row(
                tourney_id="2021-100",
                tourney_name="Switch Open",
                surface="Clay",
                indoor="O",
                draw_size=32,
                tourney_level="250",
                tourney_date=20210201,
                season_year=2021,
            ),
            _make_raw_match_row(
                tourney_id="2024-100",
                tourney_name="Switch Open",
                surface="Hard",
                indoor="I",
                draw_size=56,
                tourney_level="M",
                tourney_date=20241101,
                season_year=2024,
            ),
            _make_raw_match_row(
                tourney_id="2023-200",
                tourney_name="Carpet Cup",
                surface="Carpet",
                indoor="Unknown",
                draw_size=28,
                tourney_level="250",
                tourney_date=20231001,
                season_year=2023,
            ),
            _make_raw_match_row(
                tour="WTA",
                tourney_id="2024-300",
                tourney_name="Clay Classic",
                surface="Clay",
                indoor="Unknown",
                draw_size=96,
                tourney_level="PM",
                tourney_date=20240501,
                season_year=2024,
                best_of=3,
            ),
            _make_raw_match_row(
                tour="ATP",
                tourney_id="2024-400",
                tourney_name="Major Open",
                surface="Grass",
                indoor="O",
                draw_size=128,
                tourney_level="G",
                tourney_date=20240701,
                season_year=2024,
                best_of=5,
            ),
            _make_raw_match_row(
                tour="WTA",
                tourney_id="2024-401",
                tourney_name="Major Open",
                surface="Grass",
                indoor="Unknown",
                draw_size=128,
                tourney_level="G",
                tourney_date=20240701,
                season_year=2024,
                best_of=5,
            ),
            _make_raw_match_row(
                tour="ATP",
                tourney_id="2024-500",
                tourney_name="Davis Cup Finals RR: ITA vs ARG",
                winner_id="DC_A",
                winner_name="Cup Player A",
                tourney_date=20241120,
                season_year=2024,
            ),
            _make_raw_match_row(
                tour="WTA",
                tourney_id="2024-501",
                tourney_name="Billie Jean King Cup play-offs: USA vs HUN",
                winner_id="BJK_A",
                winner_name="BJK Player A",
                tourney_date=20241121,
                season_year=2024,
            ),
        ]
    )
    silver_df = clean_matches(raw_df)
    ctx = LiveFeatureContext.from_silver_df(silver_df, features_cfg)

    assert ctx.get_tournament_defaults("ATP", "Switch Open") == ("Hard", "I", 56.0, "masters_1000")
    assert ctx.get_tournament_defaults("ATP", "Carpet Cup") == ("Hard", "I", 28.0, "tier_250")
    assert ctx.get_tournament_defaults("WTA", "Clay Classic") == ("Clay", "O", 96.0, "masters_1000")
    assert ctx.get_tournament_defaults("ATP", "Tour Event") == ("Hard", "O", 32.0, "tier_250")
    assert ctx.get_tournament_best_of("ATP", "Major Open") == 5
    assert ctx.get_tournament_best_of("WTA", "Major Open") == 3
    assert ctx.get_tournament_best_of("ATP", "Switch Open") == 3
    assert "Davis Cup Finals RR: ITA vs ARG" not in ctx.tourneys_by_tour["ATP"]
    assert "Billie Jean King Cup play-offs: USA vs HUN" not in ctx.tourneys_by_tour["WTA"]
    assert ("ATP", "DC_A") in ctx.player_meta
    assert ("WTA", "BJK_A") in ctx.player_meta


def test_dashboard_sync_tournament_defaults_allows_manual_override(
    features_cfg: FeaturesConfig,
) -> None:
    """Dashboard sync updates defaults on tournament change while keeping manual edits."""
    raw_df = pd.DataFrame(
        [
            _make_raw_match_row(
                tour="ATP",
                tourney_id="2024-101",
                tourney_name="Indoor Open",
                surface="Hard",
                indoor="I",
                draw_size=32,
                tourney_level="500",
            ),
            _make_raw_match_row(
                tour="WTA",
                tourney_id="2024-102",
                tourney_name="Clay Classic",
                surface="Clay",
                indoor="Unknown",
                draw_size=96,
                tourney_level="PM",
            ),
            _make_raw_match_row(
                tour="ATP",
                tourney_id="2024-103",
                tourney_name="Slam Cup",
                surface="Grass",
                indoor="O",
                draw_size=128,
                tourney_level="G",
                best_of=5,
            ),
        ]
    )
    ctx = LiveFeatureContext.from_silver_df(clean_matches(raw_df), features_cfg)
    state: dict[str, object] = {}

    draw1, tier1 = _sync_tournament_defaults(state, ctx, "ATP", "Indoor Open")
    assert (draw1, tier1) == (32.0, "tier_500")
    assert state["pricer_surface"] == "Hard"
    assert state["pricer_indoor"] == "I"
    assert state["pricer_best_of"] == 3

    # Simulate user manually overriding surface, environment, and format for the same tournament
    state["pricer_surface"] = "Clay"
    state["pricer_indoor"] = "O"
    state["pricer_best_of"] = 5
    _sync_tournament_defaults(state, ctx, "ATP", "Indoor Open")
    assert state["pricer_surface"] == "Clay"
    assert state["pricer_indoor"] == "O"
    assert state["pricer_best_of"] == 5

    # Switching to an ATP Grand Slam auto-sets BO5 format
    draw_slam, tier_slam = _sync_tournament_defaults(state, ctx, "ATP", "Slam Cup")
    assert (draw_slam, tier_slam) == (128.0, "grand_slam")
    assert state["pricer_surface"] == "Grass"
    assert state["pricer_indoor"] == "O"
    assert state["pricer_best_of"] == 5

    # Switching tournament resets surface, environment, and format to the new tournament's defaults
    draw2, tier2 = _sync_tournament_defaults(state, ctx, "WTA", "Clay Classic")
    assert (draw2, tier2) == (96.0, "masters_1000")
    assert state["pricer_surface"] == "Clay"
    assert state["pricer_indoor"] == "O"
    assert state["pricer_best_of"] == 3


def test_price_endpoint_bo5_scales_exposure_and_lines(api_client: TestClient) -> None:
    """POST /price with best_of=5 scales expected service points and ace totals vs best_of=3."""
    base_payload = {
        "tour": "ATP",
        "player_a": "Player P1",
        "player_b": "Player P2",
        "surface": "Grass",
        "tourney_name": "City Open",
        "n_paths": 2000,
    }
    r3 = api_client.post("/price", json={**base_payload, "best_of": 3})
    r5 = api_client.post("/price", json={**base_payload, "best_of": 5})
    assert r3.status_code == 200
    assert r5.status_code == 200
    d3 = r3.json()
    d5 = r5.json()
    assert d3["best_of"] == 3
    assert d5["best_of"] == 5
    assert d5["expected_svpt_a"] > d3["expected_svpt_a"] * 1.35
    assert d5["aces"]["match_total"]["mean"] > d3["aces"]["match_total"]["mean"] * 1.35

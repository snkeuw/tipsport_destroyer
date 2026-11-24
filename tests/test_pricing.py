"""Unit tests for fair-value odds, margin round-trip, coherent pricing, and benchmark."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tennis_fair_pricer.config import FeaturesConfig
from tennis_fair_pricer.data import clean_matches
from tennis_fair_pricer.data.ingest import REQUIRED_RAW_COLUMNS
from tennis_fair_pricer.evaluation import compare_to_benchmark_csv
from tennis_fair_pricer.features import LiveFeatureContext, build_feature_table
from tennis_fair_pricer.models import StructuralPricerModel, beta_binomial_pmf
from tennis_fair_pricer.pricing import (
    apply_margin,
    devig_probs,
    format_pricing_report,
    price_count_pmf,
    price_match_distribution,
)


def _build_synthetic_silver_and_features(
    n_matches: int = 120, seed: int = 77
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    rows = []
    players = [f"P{i}" for i in range(1, 11)]

    for idx in range(n_matches):
        w_idx, l_idx = rng.choice(len(players), size=2, replace=False)
        tour = "ATP" if idx % 2 == 0 else "WTA"
        year = 2022 if idx < n_matches * 0.7 else 2023
        w_svpt = int(rng.integers(55, 90))
        l_svpt = int(rng.integers(55, 90))
        w_1st_in = int(0.62 * w_svpt)
        l_1st_in = int(0.60 * l_svpt)

        row = {col: None for col in REQUIRED_RAW_COLUMNS}
        row.update(
            {
                "tourney_id": f"{year}-{200 + idx // 6}",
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
    return silver, build_feature_table(silver, cfg)


@pytest.mark.parametrize("method", ["proportional", "power"])
@pytest.mark.parametrize("margin", [0.0, 0.05, 0.08])
def test_odds_apply_margin_and_devig_roundtrip(method: str, margin: float) -> None:
    """Margin application and devigging invert cleanly for 2-way and 3-way markets."""
    for fair_probs in ([0.62, 0.38], [0.45, 0.15, 0.40]):
        odds = apply_margin(fair_probs, margin=margin, method=method)  # type: ignore[arg-type]
        implied_sum = sum(1.0 / o for o in odds)
        assert implied_sum == pytest.approx(1.0 + margin, abs=1e-4)

        recovered = devig_probs(odds, method=method)  # type: ignore[arg-type]
        np.testing.assert_allclose(recovered, fair_probs, atol=1e-4)


def test_count_market_pricing_axioms_and_monotonicity() -> None:
    """Half-line quotes sum to 1, decrease monotonically, and reflect margin."""
    pmf = beta_binomial_pmf(n=80, p_hat=0.09, kappa=80.0)[:51]
    pmf /= pmf.sum()

    priced = price_count_pmf(pmf, label="Player A Aces", ladder_steps=3, margin=0.06)

    assert len(priced.ladder) == 7
    p_overs = [q.prob_over for q in priced.ladder]
    assert p_overs == sorted(p_overs, reverse=True)

    for q in priced.ladder:
        assert q.prob_over + q.prob_under == pytest.approx(1.0, abs=1e-12)
        assert q.odds_over < q.fair_odds_over
        assert q.odds_under < q.fair_odds_under

    best_diff = abs(priced.main_line.prob_over - 0.5)
    for q in priced.ladder:
        assert best_diff <= abs(q.prob_over - 0.5) + 1e-12


def test_match_pricing_coherence_h2h_and_json_roundtrip() -> None:
    """Player, Total, and Head-to-Head quotes are coherent and JSON-serializable."""
    _, feat = _build_synthetic_silver_and_features(n_matches=120)
    train_df = feat[feat["season_year"] == 2022].reset_index(drop=True)
    val_df = feat[feat["season_year"] == 2023].reset_index(drop=True)
    model = StructuralPricerModel.fit(
        train_df, val_df, tours=["ATP", "WTA"], model_type="ridge"
    )
    dist = model.predict_match_distribution(val_df.iloc[0], n_paths=1500, seed=42)
    priced = price_match_distribution(
        dist=dist,
        player_a="Server A",
        player_b="Returner B",
        surface="Hard",
        tourney_name="Test Open",
        indoor="O",
        margin=0.05,
    )

    for block in (priced.aces, priced.double_faults):
        assert block.match_total.mean == pytest.approx(
            block.player_a.mean + block.player_b.mean, abs=0.45
        )
        h2h = block.head_to_head
        assert h2h.prob_a_most + h2h.prob_tie + h2h.prob_b_most == pytest.approx(1.0, abs=1e-9)
        assert h2h.prob_a_dnb + h2h.prob_b_dnb == pytest.approx(1.0, abs=1e-9)
        covers = [q.prob_a_covers for q in h2h.handicap_ladder]
        assert covers == sorted(covers)

    report_txt = format_pricing_report(priced)
    assert "FAIR-VALUE PRICING: Server A vs Returner B" in report_txt
    dumped = json.dumps(priced.to_dict())
    assert len(dumped) > 500


def test_live_context_and_benchmark_compare_synthetic_csv(tmp_path: Path) -> None:
    """LiveFeatureContext builds upcoming rows and benchmark_compare evaluates CSV quotes."""
    silver, feat = _build_synthetic_silver_and_features(n_matches=120)
    cfg = FeaturesConfig(
        elo_initial=1500.0,
        elo_k_base=32.0,
        elo_surface_weight=0.5,
        ewma_half_life_days=180.0,
        eb_prior_strength_svpt=300.0,
        court_speed_prior_matches=30,
    )
    live_ctx = LiveFeatureContext.from_silver_df(silver, cfg)
    ctx_path = live_ctx.save(tmp_path / "live_ctx.joblib")
    reloaded_ctx = LiveFeatureContext.load(ctx_path)

    train_df = feat[feat["season_year"] == 2022].reset_index(drop=True)
    val_df = feat[feat["season_year"] == 2023].reset_index(drop=True)
    model = StructuralPricerModel.fit(
        train_df, val_df, tours=["ATP", "WTA"], model_type="ridge"
    )

    bench_csv = tmp_path / "bench.csv"
    pd.DataFrame(
        [
            {
                "tour": "ATP",
                "player_a": "Player P1",
                "player_b": "Player P2",
                "surface": "Hard",
                "tourney_name": "City Open",
                "stat": "aces",
                "market_scope": "player_a",
                "line": 5.5,
                "market_odds_over": 1.85,
                "market_odds_under": 1.95,
            },
            {
                "tour": "ATP",
                "player_a": "Player P1",
                "player_b": "Player P2",
                "surface": "Hard",
                "tourney_name": "City Open",
                "stat": "double_faults",
                "market_scope": "match_total",
                "line": 5.5,
                "market_odds_over": 1.90,
                "market_odds_under": 1.90,
            },
        ]
    ).to_csv(bench_csv, index=False)

    res = compare_to_benchmark_csv(
        csv_path=bench_csv,
        live_ctx=reloaded_ctx,
        model=model,
        n_paths=400,
    )
    assert res.n_quotes == 2
    assert res.prob_mae >= 0.0
    assert res.mean_kl_divergence >= 0.0
    assert res.main_line_mae >= 0.0

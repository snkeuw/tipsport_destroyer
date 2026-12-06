"""Unit tests for fair-value odds, margin round-trip, coherent pricing, and benchmark."""

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tennis_fair_pricer.config import FeaturesConfig
from tennis_fair_pricer.evaluation import compare_to_benchmark_csv
from tennis_fair_pricer.features import LiveFeatureContext
from tennis_fair_pricer.models import StructuralPricerModel, beta_binomial_pmf
from tennis_fair_pricer.pricing import (
    apply_margin,
    devig_probs,
    format_pricing_report,
    price_count_pmf,
    price_match_distribution,
)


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


def test_match_pricing_coherence_h2h_and_json_roundtrip(
    synthetic_dataset_factory: Callable[..., tuple[pd.DataFrame, pd.DataFrame]],
) -> None:
    """Player, Total, and Head-to-Head quotes are coherent and JSON-serializable."""
    _, feat = synthetic_dataset_factory(n_matches=120, seed=77)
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


def test_live_context_and_benchmark_compare_synthetic_csv(
    tmp_path: Path,
    synthetic_dataset_factory: Callable[..., tuple[pd.DataFrame, pd.DataFrame]],
    features_cfg: FeaturesConfig,
) -> None:
    """LiveFeatureContext builds upcoming rows and benchmark_compare evaluates CSV quotes."""
    silver, feat = synthetic_dataset_factory(n_matches=120, seed=77)
    live_ctx = LiveFeatureContext.from_silver_df(silver, features_cfg)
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

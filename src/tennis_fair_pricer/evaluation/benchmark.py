"""Generic external market lines comparator (benchmark_compare)."""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from tennis_fair_pricer.features.live import LiveFeatureContext
from tennis_fair_pricer.models.structural import StructuralPricerModel
from tennis_fair_pricer.pricing.odds import devig_probs
from tennis_fair_pricer.pricing.pricer import price_match_distribution

REQUIRED_BENCHMARK_COLS: set[str] = {
    "tour",
    "player_a",
    "player_b",
    "surface",
    "stat",
    "market_scope",
    "line",
    "market_odds_over",
    "market_odds_under",
}


@dataclass(frozen=True)
class BenchmarkComparisonResult:
    """Summary metrics and quote-level comparison against external reference odds."""

    n_quotes: int
    prob_mae: float
    prob_rmse: float
    prob_bias: float
    mean_kl_divergence: float
    main_line_mae: float
    details: pd.DataFrame


def _binary_kl(p_ref: float, q_model: float, eps: float = 1e-6) -> float:
    p = min(1.0 - eps, max(eps, p_ref))
    q = min(1.0 - eps, max(eps, q_model))
    return float(p * np.log(p / q) + (1.0 - p) * np.log((1.0 - p) / (1.0 - q)))


def compare_to_benchmark_csv(
    csv_path: Path,
    live_ctx: LiveFeatureContext,
    model: StructuralPricerModel,
    devig_method: Literal["proportional", "power"] = "power",
    n_paths: int = 5_000,
    seed: int = 42,
    allow_unknown: bool = False,
) -> BenchmarkComparisonResult:
    """Compare model fair probabilities and main lines against an external benchmark CSV."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"Benchmark CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    missing = sorted(REQUIRED_BENCHMARK_COLS - set(df.columns))
    if missing:
        raise ValueError(f"Benchmark CSV is missing required columns: {missing}")
    if df.empty:
        raise ValueError("Benchmark CSV contains zero rows.")

    records: list[dict[str, Any]] = []
    match_cache: dict[tuple[Any, ...], Any] = {}

    for idx, row in enumerate(df.itertuples(index=False)):
        tour = str(row.tour).upper()
        player_a = str(row.player_a)
        player_b = str(row.player_b)
        surface = str(row.surface)
        stat = str(row.stat).lower()
        scope = str(row.market_scope).lower()
        line = float(row.line)
        tourney_name = str(getattr(row, "tourney_name", "Tour Event"))
        indoor = str(getattr(row, "indoor", "O"))
        match_date_raw = getattr(row, "match_date", None)
        match_date = pd.Timestamp(match_date_raw) if pd.notna(match_date_raw) else None

        ml_a = getattr(row, "ml_odds_a", float("nan"))
        ml_b = getattr(row, "ml_odds_b", float("nan"))
        ml_odds = (
            (float(ml_a), float(ml_b))
            if pd.notna(ml_a) and pd.notna(ml_b) and float(ml_a) > 1.0 and float(ml_b) > 1.0
            else None
        )

        cache_key = (tour, player_a, player_b, surface, tourney_name, indoor, match_date, ml_odds)
        cached = match_cache.get(cache_key)
        if cached is None:
            feat_row, meta_a, meta_b = live_ctx.build_upcoming_match_row(
                tour=tour,
                player_a=player_a,
                player_b=player_b,
                surface=surface,
                tourney_name=tourney_name,
                indoor=indoor,
                match_date=match_date,
                allow_unknown=allow_unknown,
            )
            dist = model.predict_match_distribution(
                feat_row, n_paths=n_paths, seed=seed + idx, ml_odds=ml_odds
            )
            priced = price_match_distribution(
                dist=dist,
                player_a=meta_a.name,
                player_b=meta_b.name,
                surface=surface,
                tourney_name=tourney_name,
                indoor=indoor,
            )
            cached = (dist, priced)
            match_cache[cache_key] = cached

        dist, priced = cached
        if stat == "aces":
            block = priced.aces
            samples_a, samples_b = dist.aces_a, dist.aces_b
        elif stat == "double_faults":
            block = priced.double_faults
            samples_a, samples_b = dist.df_a, dist.df_b
        else:
            raise ValueError(f"Unsupported stat '{stat}'; expected 'aces' or 'double_faults'.")

        if scope in {"player_a", "player_b", "match_total"}:
            mkt_block = getattr(block, scope)
            k_cut = int(np.floor(line))
            pmf = np.asarray(mkt_block.pmf, dtype=np.float64)
            model_prob_over = (
                1.0
                if k_cut < 0
                else (0.0 if k_cut >= pmf.size - 1 else float(1.0 - np.sum(pmf[: k_cut + 1])))
            )
            model_main_line = float(mkt_block.main_line.line)
        elif scope == "handicap_a":
            diff = samples_a.astype(np.int64) - samples_b.astype(np.int64)
            model_prob_over = float(np.mean((diff + line) > 0.0))
            model_main_line = float(block.head_to_head.main_handicap.line_a)
        else:
            raise ValueError(f"Unsupported market_scope: {scope}")

        mkt_fair_over, _ = devig_probs(
            [float(row.market_odds_over), float(row.market_odds_under)],
            method=devig_method,
        )
        kl = _binary_kl(mkt_fair_over, model_prob_over)
        records.append(
            {
                "tour": tour,
                "player_a": priced.player_a,
                "player_b": priced.player_b,
                "stat": stat,
                "market_scope": scope,
                "line": line,
                "model_main_line": model_main_line,
                "market_fair_prob": round(mkt_fair_over, 4),
                "model_fair_prob": round(model_prob_over, 4),
                "prob_diff": round(model_prob_over - mkt_fair_over, 4),
                "abs_line_diff": abs(model_main_line - line),
                "kl_divergence": round(kl, 6),
            }
        )

    details = pd.DataFrame(records)
    diffs = details["model_fair_prob"].to_numpy() - details["market_fair_prob"].to_numpy()
    return BenchmarkComparisonResult(
        n_quotes=len(details),
        prob_mae=float(np.mean(np.abs(diffs))),
        prob_rmse=float(np.sqrt(np.mean(diffs**2))),
        prob_bias=float(np.mean(diffs)),
        mean_kl_divergence=float(details["kl_divergence"].mean()),
        main_line_mae=float(details["abs_line_diff"].mean()),
        details=details,
    )

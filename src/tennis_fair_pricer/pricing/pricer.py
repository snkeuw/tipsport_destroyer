"""Coherent fair-value pricing objects for Player, Match Total, and Handicap markets."""

from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

from tennis_fair_pricer.features.live import LiveFeatureContext
from tennis_fair_pricer.models.structural import MatchDistribution, StructuralPricerModel
from tennis_fair_pricer.pricing.odds import apply_margin, prob_to_fair_odds


@dataclass(frozen=True)
class LineQuote:
    """Single half-line Over/Under quote."""

    line: float
    prob_over: float
    prob_under: float
    fair_odds_over: float
    fair_odds_under: float
    odds_over: float
    odds_under: float


@dataclass(frozen=True)
class CountMarketPricing:
    """Summary statistics, main half-line, alternative ladder, and PMF for a count market."""

    label: str
    mean: float
    median: int
    std: float
    q05: int
    q10: int
    q90: int
    q95: int
    main_line: LineQuote
    ladder: list[LineQuote]
    pmf: list[float]


@dataclass(frozen=True)
class HandicapQuote:
    """Half-line handicap quote for Player A (covers iff ``A + line_a > B``)."""

    line_a: float
    prob_a_covers: float
    prob_b_covers: float
    fair_odds_a: float
    fair_odds_b: float
    odds_a: float
    odds_b: float


@dataclass(frozen=True)
class HeadToHeadPricing:
    """Coherent Most (3-way / Draw-No-Bet) and Handicap quotes for ``A - B``."""

    stat: str
    prob_a_most: float
    prob_tie: float
    prob_b_most: float
    fair_odds_3way: list[float]
    odds_3way: list[float]
    prob_a_dnb: float
    prob_b_dnb: float
    fair_odds_dnb: list[float]
    odds_dnb: list[float]
    main_handicap: HandicapQuote
    handicap_ladder: list[HandicapQuote]


@dataclass(frozen=True)
class StatPricingBlock:
    """Complete coherent pricing block for one statistic (Aces or Double Faults)."""

    stat: str
    player_a: CountMarketPricing
    player_b: CountMarketPricing
    match_total: CountMarketPricing
    head_to_head: HeadToHeadPricing


@dataclass(frozen=True)
class MatchPricingResult:
    """End-to-end coherent fair-value pricing output for a BO3 ATP/WTA match."""

    tour: str
    player_a: str
    player_b: str
    surface: str
    tourney_name: str
    indoor: str
    market_calibrated: bool
    margin: float
    margin_method: str
    p_spw_a: float
    p_spw_b: float
    p_ace_a: float
    p_ace_b: float
    p_df_a: float
    p_df_b: float
    expected_svpt_a: float
    expected_svpt_b: float
    sim_win_prob_a: float
    prob_three_sets: float
    aces: StatPricingBlock
    double_faults: StatPricingBlock
    best_of: int = 3

    def to_dict(self) -> dict[str, Any]:
        """Serialize full match pricing result into a JSON-friendly dictionary."""
        return asdict(self)


def _quote_half_line(
    cdf: np.ndarray,
    k_int: int,
    margin: float,
    margin_method: Literal["proportional", "power"],
) -> LineQuote:
    line = k_int + 0.5
    p_over = float(np.clip(1.0 - cdf[k_int], 0.0, 1.0))
    p_under = float(1.0 - p_over)
    fair_o = prob_to_fair_odds(p_over)
    fair_u = prob_to_fair_odds(p_under)
    odds_o, odds_u = apply_margin([p_over, p_under], margin=margin, method=margin_method)
    return LineQuote(
        line=line,
        prob_over=p_over,
        prob_under=p_under,
        fair_odds_over=fair_o,
        fair_odds_under=fair_u,
        odds_over=odds_o,
        odds_under=odds_u,
    )


def price_count_pmf(
    pmf: np.ndarray,
    label: str,
    ladder_steps: int = 3,
    margin: float = 0.0,
    margin_method: Literal["proportional", "power"] = "power",
) -> CountMarketPricing:
    """Convert a discrete PMF over ``0..K`` into main line, ladder, odds, and stats."""
    pmf_arr = np.clip(np.asarray(pmf, dtype=np.float64), 0.0, None)
    total = float(pmf_arr.sum())
    if total <= 0.0:
        raise ValueError(f"PMF for '{label}' has zero total mass.")
    pmf_arr = pmf_arr / total
    cdf = np.cumsum(pmf_arr)

    ks = np.arange(pmf_arr.size, dtype=np.float64)
    mean = float(np.sum(ks * pmf_arr))
    var = float(np.sum(((ks - mean) ** 2) * pmf_arr))
    std = float(np.sqrt(max(0.0, var)))

    q05 = int(np.searchsorted(cdf, 0.05))
    q10 = int(np.searchsorted(cdf, 0.10))
    median = int(np.searchsorted(cdf, 0.50))
    q90 = int(np.searchsorted(cdf, 0.90))
    q95 = int(np.searchsorted(cdf, 0.95))

    max_idx = pmf_arr.size - 2
    p_over_grid = 1.0 - cdf[:-1]
    k_star = int(np.argmin(np.abs(p_over_grid - 0.5)))

    main_quote = _quote_half_line(cdf, k_star, margin=margin, margin_method=margin_method)
    k_values = sorted(
        {max(0, min(max_idx, k_star + step)) for step in range(-ladder_steps, ladder_steps + 1)}
    )
    ladder = [
        _quote_half_line(cdf, k_val, margin=margin, margin_method=margin_method)
        for k_val in k_values
    ]

    return CountMarketPricing(
        label=label,
        mean=mean,
        median=median,
        std=std,
        q05=q05,
        q10=q10,
        q90=q90,
        q95=q95,
        main_line=main_quote,
        ladder=ladder,
        pmf=[float(x) for x in pmf_arr],
    )


def _quote_handicap(
    diff: np.ndarray,
    line_a: float,
    margin: float,
    margin_method: Literal["proportional", "power"],
) -> HandicapQuote:
    p_a = float(np.mean((diff + line_a) > 0.0))
    p_b = float(1.0 - p_a)
    fair_a = prob_to_fair_odds(p_a)
    fair_b = prob_to_fair_odds(p_b)
    odds_a, odds_b = apply_margin([p_a, p_b], margin=margin, method=margin_method)
    return HandicapQuote(
        line_a=line_a,
        prob_a_covers=p_a,
        prob_b_covers=p_b,
        fair_odds_a=fair_a,
        fair_odds_b=fair_b,
        odds_a=odds_a,
        odds_b=odds_b,
    )


def price_head_to_head(
    samples_a: np.ndarray,
    samples_b: np.ndarray,
    stat: str,
    ladder_steps: int = 3,
    margin: float = 0.0,
    margin_method: Literal["proportional", "power"] = "power",
) -> HeadToHeadPricing:
    """Price coherent 3-way Most, 2-way DNB, and half-line handicaps from joint draws."""
    diff = np.asarray(samples_a, dtype=np.int64) - np.asarray(samples_b, dtype=np.int64)
    p_a = float(np.mean(diff > 0))
    p_tie = float(np.mean(diff == 0))
    p_b = float(np.mean(diff < 0))

    fair_3way = [prob_to_fair_odds(p) for p in (p_a, p_tie, p_b)]
    odds_3way = apply_margin([p_a, p_tie, p_b], margin=margin, method=margin_method)

    dnb_den = max(1e-9, p_a + p_b)
    p_a_dnb = p_a / dnb_den
    p_b_dnb = 1.0 - p_a_dnb
    fair_dnb = [prob_to_fair_odds(p_a_dnb), prob_to_fair_odds(p_b_dnb)]
    odds_dnb = apply_margin([p_a_dnb, p_b_dnb], margin=margin, method=margin_method)

    candidate_h = list(range(-60, 61))
    probs_cover = [float(np.mean((diff + (h + 0.5)) > 0.0)) for h in candidate_h]
    best_idx = int(np.argmin(np.abs(np.asarray(probs_cover) - 0.5)))
    h_star = candidate_h[best_idx]

    main_hcp = _quote_handicap(diff, h_star + 0.5, margin=margin, margin_method=margin_method)
    hcp_ladder = [
        _quote_handicap(diff, (h_star + s) + 0.5, margin=margin, margin_method=margin_method)
        for s in range(-ladder_steps, ladder_steps + 1)
    ]

    return HeadToHeadPricing(
        stat=stat,
        prob_a_most=p_a,
        prob_tie=p_tie,
        prob_b_most=p_b,
        fair_odds_3way=fair_3way,
        odds_3way=odds_3way,
        prob_a_dnb=p_a_dnb,
        prob_b_dnb=p_b_dnb,
        fair_odds_dnb=fair_dnb,
        odds_dnb=odds_dnb,
        main_handicap=main_hcp,
        handicap_ladder=hcp_ladder,
    )


def price_match_distribution(
    dist: MatchDistribution,
    player_a: str,
    player_b: str,
    surface: str,
    tourney_name: str,
    indoor: str,
    ladder_steps: int = 3,
    margin: float = 0.0,
    margin_method: Literal["proportional", "power"] = "power",
) -> MatchPricingResult:
    """Produce full coherent fair-value pricing for Aces and Double Faults in a BO3 match."""
    aces_block = StatPricingBlock(
        stat="aces",
        player_a=price_count_pmf(
            dist.pmf_ace_a, f"{player_a} Aces", ladder_steps, margin, margin_method
        ),
        player_b=price_count_pmf(
            dist.pmf_ace_b, f"{player_b} Aces", ladder_steps, margin, margin_method
        ),
        match_total=price_count_pmf(
            dist.pmf_ace_total, "Match Total Aces", ladder_steps, margin, margin_method
        ),
        head_to_head=price_head_to_head(
            dist.aces_a, dist.aces_b, "aces", ladder_steps, margin, margin_method
        ),
    )
    df_block = StatPricingBlock(
        stat="double_faults",
        player_a=price_count_pmf(
            dist.pmf_df_a, f"{player_a} Double Faults", ladder_steps, margin, margin_method
        ),
        player_b=price_count_pmf(
            dist.pmf_df_b, f"{player_b} Double Faults", ladder_steps, margin, margin_method
        ),
        match_total=price_count_pmf(
            dist.pmf_df_total, "Match Total Double Faults", ladder_steps, margin, margin_method
        ),
        head_to_head=price_head_to_head(
            dist.df_a, dist.df_b, "double_faults", ladder_steps, margin, margin_method
        ),
    )

    return MatchPricingResult(
        tour=dist.tour,
        player_a=player_a,
        player_b=player_b,
        surface=surface,
        tourney_name=tourney_name,
        indoor=indoor,
        market_calibrated=dist.market_calibrated,
        margin=margin,
        margin_method=margin_method,
        p_spw_a=dist.p_spw_a,
        p_spw_b=dist.p_spw_b,
        p_ace_a=dist.p_ace_a,
        p_ace_b=dist.p_ace_b,
        p_df_a=dist.p_df_a,
        p_df_b=dist.p_df_b,
        expected_svpt_a=float(np.mean(dist.svpt_a)),
        expected_svpt_b=float(np.mean(dist.svpt_b)),
        sim_win_prob_a=dist.win_prob_a,
        prob_three_sets=dist.prob_three_sets,
        aces=aces_block,
        double_faults=df_block,
        best_of=dist.best_of,
    )


def price_upcoming_match(
    model: StructuralPricerModel,
    live_ctx: LiveFeatureContext,
    tour: str,
    player_a: str,
    player_b: str,
    surface: str = "Hard",
    tourney_name: str = "Tour Event",
    indoor: str = "O",
    tourney_tier: str = "tier_250",
    round_name: str = "R32",
    draw_size: float = 32.0,
    match_date: pd.Timestamp | None = None,
    allow_unknown: bool = False,
    ml_odds: tuple[float, float] | None = None,
    best_of: Literal[3, 5] = 3,
    ladder_steps: int = 3,
    margin: float = 0.0,
    margin_method: Literal["proportional", "power"] = "power",
    n_paths: int = 25_000,
    seed: int = 42,
) -> tuple[MatchDistribution, MatchPricingResult]:
    """End-to-end helper: build live features, simulate BO3/BO5 match, and price all markets."""
    feat_row, meta_a, meta_b = live_ctx.build_upcoming_match_row(
        tour=tour,
        player_a=player_a,
        player_b=player_b,
        surface=surface,
        tourney_name=tourney_name,
        indoor=indoor,
        tourney_tier=tourney_tier,
        round_name=round_name,
        draw_size=draw_size,
        match_date=match_date,
        allow_unknown=allow_unknown,
    )
    dist = model.predict_match_distribution(
        feat_row,
        n_paths=n_paths,
        seed=seed,
        ml_odds=ml_odds,
        margin_method=margin_method,
        best_of=best_of,
    )
    priced = price_match_distribution(
        dist=dist,
        player_a=meta_a.name,
        player_b=meta_b.name,
        surface=surface,
        tourney_name=tourney_name,
        indoor=indoor,
        ladder_steps=ladder_steps,
        margin=margin,
        margin_method=margin_method,
    )
    return dist, priced


def _format_count_section(mkt: CountMarketPricing, margin: float) -> list[str]:
    lines = [
        f"  {mkt.label}: mean={mkt.mean:.2f}, med={mkt.median}, std={mkt.std:.2f}, "
        f"80%=[{mkt.q10}-{mkt.q90}] | MAIN LINE {mkt.main_line.line:.1f}"
    ]
    header = "    Line   P(Over)  P(Under)   Fair(O/U)" + (
        f"      Odds({margin:.0%})" if margin > 0 else ""
    )
    lines.append(header)
    for q in mkt.ladder:
        marker = "*" if q.line == mkt.main_line.line else " "
        base = (
            f"   {marker}{q.line:4.1f}   {q.prob_over:6.1%}   {q.prob_under:6.1%}   "
            f"{q.fair_odds_over:5.2f} / {q.fair_odds_under:5.2f}"
        )
        if margin > 0:
            base += f"   {q.odds_over:5.2f} / {q.odds_under:5.2f}"
        lines.append(base)
    return lines


def format_pricing_report(result: MatchPricingResult) -> str:
    """Format a human-readable CLI pricing report for Aces and Double Faults."""
    mode = "Market-Informed" if result.market_calibrated else "Pure-Stats"
    margin_txt = (
        f"{result.margin:.1%} ({result.margin_method})" if result.margin > 0 else "0% (Fair)"
    )
    out: list[str] = [
        "=" * 78,
        (
            f" {result.tour} BO{result.best_of} FAIR-VALUE PRICING: "
            f"{result.player_a} vs {result.player_b}"
        ),
        f" Context: {result.tourney_name} | {result.surface} ({result.indoor}) | "
        f"Mode: {mode} | Margin: {margin_txt}",
        f" Rates: spw=({result.p_spw_a:.3f}, {result.p_spw_b:.3f}) | "
        f"ace=({result.p_ace_a:.3%}, {result.p_ace_b:.3%}) | "
        f"df=({result.p_df_a:.3%}, {result.p_df_b:.3%})",
        f" Exposure: E[svpt]=({result.expected_svpt_a:.1f}, {result.expected_svpt_b:.1f}) | "
        f"P(A wins)={result.sim_win_prob_a:.1%}",
        "=" * 78,
    ]

    for title, block in [("ACES", result.aces), ("DOUBLE FAULTS", result.double_faults)]:
        out.append(f"\n--- {title} ---")
        out.extend(_format_count_section(block.player_a, result.margin))
        out.extend(_format_count_section(block.player_b, result.margin))
        out.extend(_format_count_section(block.match_total, result.margin))
        h2h = block.head_to_head
        out.append(
            f"  Most {title} (3-way A/Tie/B): "
            f"{h2h.prob_a_most:.1%} / {h2h.prob_tie:.1%} / {h2h.prob_b_most:.1%} | "
            f"Odds: {h2h.odds_3way[0]:.2f} / {h2h.odds_3way[1]:.2f} / {h2h.odds_3way[2]:.2f}"
        )
        out.append(
            f"  Most {title} (2-way DNB A/B): "
            f"{h2h.prob_a_dnb:.1%} / {h2h.prob_b_dnb:.1%} | "
            f"Odds: {h2h.odds_dnb[0]:.2f} / {h2h.odds_dnb[1]:.2f}"
        )
        out.append(
            f"  Main Handicap (A {h2h.main_handicap.line_a:+.1f}): "
            f"P(A)={h2h.main_handicap.prob_a_covers:.1%} ({h2h.main_handicap.odds_a:.2f}) / "
            f"P(B)={h2h.main_handicap.prob_b_covers:.1%} ({h2h.main_handicap.odds_b:.2f})"
        )

    return "\n".join(out)

"""Streamlit + Plotly interactive dashboard for Fair-Value Pricing & Backtest Diagnostics."""

import json
from collections.abc import MutableMapping
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from tennis_fair_pricer.config import AppConfig, load_config
from tennis_fair_pricer.evaluation.backtest import BACKTEST_SUMMARY_NAME, MODEL_ARTIFACT_NAME
from tennis_fair_pricer.features import LIVE_CONTEXT_ARTIFACT_NAME, LiveFeatureContext
from tennis_fair_pricer.models import StructuralPricerModel
from tennis_fair_pricer.pricing import CountMarketPricing, price_upcoming_match


def build_pmf_figure(mkt: CountMarketPricing, title: str) -> go.Figure:
    """Build a discrete PMF bar chart trimmed to active probability support."""
    pmf = np.asarray(mkt.pmf, dtype=np.float64)
    active = np.flatnonzero(pmf >= 5e-4)
    lo = max(0, int(active.min()) - 1) if active.size else 0
    hi = min(pmf.size - 1, int(active.max()) + 1) if active.size else min(20, pmf.size - 1)

    ks = np.arange(lo, hi + 1)
    probs = pmf[lo : hi + 1]
    cdf = np.cumsum(pmf)
    p_over_prev = [1.0 if k == 0 else float(1.0 - cdf[k - 1]) for k in ks]

    fig = go.Figure(
        data=[
            go.Bar(
                x=ks,
                y=probs,
                marker_color="#1f77b4",
                customdata=np.column_stack([probs * 100.0, np.array(p_over_prev) * 100.0]),
                hovertemplate=(
                    "Count = %{x}<br>P(Y = %{x}) = %{customdata[0]:.1f}%<br>"
                    "P(Y >= %{x}) = %{customdata[1]:.1f}%<extra></extra>"
                ),
            )
        ]
    )
    fig.add_vline(
        x=mkt.main_line.line,
        line_dash="dash",
        line_color="#d62728",
        annotation_text=f"Main {mkt.main_line.line:.1f}",
        annotation_position="top right",
    )
    fig.update_layout(
        title=title,
        xaxis_title="Count",
        yaxis_title="Probability",
        height=310,
        margin={"l": 35, "r": 20, "t": 45, "b": 35},
    )
    return fig


def build_reliability_figure(rel_data: dict[str, list[float]], title: str) -> go.Figure:
    """Build predicted probability vs empirical frequency reliability diagram."""
    pred = rel_data.get("pred_prob", [])
    obs = rel_data.get("obs_freq", [])
    counts = rel_data.get("counts", [])

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[0.0, 1.0],
            y=[0.0, 1.0],
            mode="lines",
            line={"dash": "dash", "color": "#7f7f7f"},
            name="Ideal Calibration",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=pred,
            y=obs,
            mode="lines+markers",
            name="Model",
            marker={"size": 9, "color": "#1f77b4"},
            text=[f"n={c}" for c in counts],
            hovertemplate="Pred=%{x:.3f}<br>Obs=%{y:.3f}<br>%{text}<extra></extra>",
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="Predicted P(Over)",
        yaxis_title="Observed Frequency",
        xaxis={"range": [0.0, 1.0]},
        yaxis={"range": [0.0, 1.0]},
        height=340,
        margin={"l": 40, "r": 20, "t": 45, "b": 40},
    )
    return fig


def build_pit_figure(pit_hist: list[float], title: str) -> go.Figure:
    """Build 10-bin randomized PIT density bar chart (uniform target = 1.0)."""
    n_bins = max(1, len(pit_hist))
    centers = [(i + 0.5) / n_bins for i in range(n_bins)]
    fig = go.Figure(
        data=[
            go.Bar(
                x=centers,
                y=pit_hist,
                width=0.85 / n_bins,
                marker_color="#2ca02c",
                name="PIT Density",
            )
        ]
    )
    fig.add_hline(y=1.0, line_dash="dash", line_color="#d62728", annotation_text="Uniform (1.0)")
    fig.update_layout(
        title=title,
        xaxis_title="Randomized PIT Quantile",
        yaxis_title="Relative Density",
        height=340,
        margin={"l": 40, "r": 20, "t": 45, "b": 40},
    )
    return fig


def build_model_comparison_figure(
    holdout_df: pd.DataFrame, tour: str, stat: str, scope: str
) -> go.Figure:
    """Build side-by-side NLL and CRPS comparison bars for a chosen holdout slice."""
    sub = holdout_df[
        (holdout_df["tour"] == tour)
        & (holdout_df["stat"] == stat)
        & (holdout_df["market_scope"] == scope)
    ].sort_values("nll")

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Discrete NLL (lower = better)", "CRPS (lower = better)"),
    )
    fig.add_trace(
        go.Bar(x=sub["model"], y=sub["nll"], marker_color="#1f77b4", name="NLL"),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Bar(x=sub["model"], y=sub["crps"], marker_color="#ff7f0e", name="CRPS"),
        row=1,
        col=2,
    )
    fig.update_layout(
        title=f"Holdout 2025-2026 Comparison: {tour} | {stat} | {scope}",
        showlegend=False,
        height=340,
        margin={"l": 40, "r": 20, "t": 60, "b": 40},
    )
    return fig


@st.cache_resource
def _load_resources() -> tuple[
    AppConfig,
    StructuralPricerModel | None,
    LiveFeatureContext | None,
    dict[str, Any] | None,
]:
    cfg = load_config()
    model_path = cfg.paths.artifacts_dir / MODEL_ARTIFACT_NAME
    ctx_path = cfg.paths.artifacts_dir / LIVE_CONTEXT_ARTIFACT_NAME
    summary_path = cfg.paths.artifacts_dir / BACKTEST_SUMMARY_NAME

    model = StructuralPricerModel.load(model_path) if model_path.is_file() else None
    ctx = LiveFeatureContext.load(ctx_path) if ctx_path.is_file() else None
    summary = (
        json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else None
    )
    return cfg, model, ctx, summary


def _ladder_dataframe(mkt: CountMarketPricing, show_margin: bool) -> pd.DataFrame:
    rows = []
    for q in mkt.ladder:
        row: dict[str, Any] = {
            "Line": f"{q.line:.1f}" + (" *" if q.line == mkt.main_line.line else ""),
            "P(Over)": f"{q.prob_over:.1%}",
            "P(Under)": f"{q.prob_under:.1%}",
            "Fair Over": round(q.fair_odds_over, 2),
            "Fair Under": round(q.fair_odds_under, 2),
        }
        if show_margin:
            row["Margin Over"] = round(q.odds_over, 2)
            row["Margin Under"] = round(q.odds_under, 2)
        rows.append(row)
    return pd.DataFrame(rows)


def _render_stat_block(block: Any, margin: float, title: str) -> None:
    show_margin = margin > 0.0
    st.subheader(title)

    c1, c2, c3 = st.columns(3)
    for col, mkt in zip(
        (c1, c2, c3), (block.player_a, block.player_b, block.match_total), strict=True
    ):
        with col:
            st.markdown(f"**{mkt.label}** — Main Line **`{mkt.main_line.line:.1f}`**")
            st.caption(
                f"Mean {mkt.mean:.2f} | Median {mkt.median} | Std {mkt.std:.2f} | "
                f"80% [{mkt.q10}–{mkt.q90}]"
            )
            st.dataframe(
                _ladder_dataframe(mkt, show_margin), hide_index=True, use_container_width=True
            )
            st.plotly_chart(build_pmf_figure(mkt, mkt.label), use_container_width=True)

    h2h = block.head_to_head
    with st.expander(f"Head-to-Head & Handicap ({title})", expanded=True):
        hc1, hc2, hc3 = st.columns(3)
        hc1.metric(
            "3-Way Most (A / Tie / B)",
            f"{h2h.prob_a_most:.1%} / {h2h.prob_tie:.1%} / {h2h.prob_b_most:.1%}",
            f"Odds: {h2h.odds_3way[0]:.2f} / {h2h.odds_3way[1]:.2f} / {h2h.odds_3way[2]:.2f}",
        )
        hc2.metric(
            "2-Way Draw-No-Bet (A / B)",
            f"{h2h.prob_a_dnb:.1%} / {h2h.prob_b_dnb:.1%}",
            f"Odds: {h2h.odds_dnb[0]:.2f} / {h2h.odds_dnb[1]:.2f}",
        )
        hc3.metric(
            f"Main Handicap (A {h2h.main_handicap.line_a:+.1f})",
            f"{h2h.main_handicap.prob_a_covers:.1%} / {h2h.main_handicap.prob_b_covers:.1%}",
            f"Odds: {h2h.main_handicap.odds_a:.2f} / {h2h.main_handicap.odds_b:.2f}",
        )
        hcp_rows = [
            {
                "Handicap A": f"{q.line_a:+.1f}"
                + (" *" if q.line_a == h2h.main_handicap.line_a else ""),
                "P(A covers)": f"{q.prob_a_covers:.1%}",
                "P(B covers)": f"{q.prob_b_covers:.1%}",
                "Fair A / B": f"{q.fair_odds_a:.2f} / {q.fair_odds_b:.2f}",
                "Margin A / B": f"{q.odds_a:.2f} / {q.odds_b:.2f}",
            }
            for q in h2h.handicap_ladder
        ]
        st.dataframe(pd.DataFrame(hcp_rows), hide_index=True, use_container_width=True)


def _sync_tournament_defaults(
    state: MutableMapping[str, Any],
    ctx: LiveFeatureContext,
    tour: str,
    tourney_name: str,
) -> tuple[float, str]:
    """Auto-populate surface, environment, and format on tournament change, keeping edits."""
    default_surf, default_ind, default_draw, default_tier = ctx.get_tournament_defaults(
        tour, tourney_name
    )
    default_best_of = ctx.get_tournament_best_of(tour, tourney_name)
    selection_key = (tour.upper(), tourney_name)
    if (
        state.get("_pricer_last_tourney_key") != selection_key
        or "pricer_surface" not in state
        or "pricer_indoor" not in state
        or "pricer_best_of" not in state
    ):
        state["pricer_surface"] = default_surf
        state["pricer_indoor"] = default_ind
        state["pricer_best_of"] = default_best_of
        state["_pricer_last_tourney_key"] = selection_key
    return default_draw, default_tier


def _render_pricer_tab(
    cfg: AppConfig,
    model: StructuralPricerModel,
    ctx: LiveFeatureContext,
) -> None:
    st.markdown(
        f"Latest player/court history snapshot: **`{ctx.as_of_date.date()}`** "
        f"(`{len(ctx.player_meta):,}` players)"
    )

    col_tour, col_pa, col_pb = st.columns([1, 2, 2])
    tour = col_tour.selectbox("Tour", ["ATP", "WTA"], index=0)

    players = ctx.search_players(tour, limit=400)
    names = [p.name for p in players]
    default_a = "Jannik Sinner" if tour == "ATP" else "Iga Swiatek"
    default_b = "Carlos Alcaraz" if tour == "ATP" else "Aryna Sabalenka"
    idx_a = names.index(default_a) if default_a in names else 0
    idx_b = names.index(default_b) if default_b in names else min(1, len(names) - 1)

    player_a = col_pa.selectbox("Player A", names, index=idx_a)
    player_b = col_pb.selectbox("Player B", names, index=idx_b)

    col_trn, col_surf, col_ind, col_bo, col_rnd = st.columns([2, 1, 0.9, 0.9, 0.9])
    tourney_choices = ["Tour Event"] + ctx.tourneys_by_tour.get(tour, [])
    default_trn = "Miami Masters" if tour == "ATP" else "Madrid"
    idx_trn = tourney_choices.index(default_trn) if default_trn in tourney_choices else 0
    tourney_name = col_trn.selectbox(
        "Tournament", tourney_choices, index=idx_trn, key=f"pricer_tourney_{tour}"
    )
    default_draw, default_tier = _sync_tournament_defaults(
        st.session_state, ctx, tour, tourney_name
    )
    surface = col_surf.selectbox("Surface", ["Hard", "Clay", "Grass"], key="pricer_surface")
    indoor = col_ind.selectbox("Environment", ["O", "I"], key="pricer_indoor")
    if tour == "WTA":
        col_ind.caption("WTA uses 3-surface mode")
    best_of = col_bo.selectbox(
        "Format", [3, 5], format_func=lambda b: f"BO{b}", key="pricer_best_of"
    )
    round_name = col_rnd.selectbox(
        "Round", ["R128", "R64", "R32", "R16", "QF", "SF", "F", "RR"], index=2
    )

    col_mkt, col_mla, col_mlb, col_mrg, col_meth = st.columns([1.3, 1, 1, 1.5, 1])
    use_mkt = col_mkt.checkbox("Market-Informed ML", value=False)
    ml_a = col_mla.number_input("ML Odds A", min_value=1.02, max_value=50.0, value=1.80, step=0.05)
    ml_b = col_mlb.number_input("ML Odds B", min_value=1.02, max_value=50.0, value=2.10, step=0.05)
    margin_pct = col_mrg.slider("Simulated Margin (%)", 0.0, 10.0, 0.0, step=0.5)
    margin_method = col_meth.selectbox("Margin Method", ["power", "proportional"], index=0)

    if player_a == player_b:
        st.warning("Please select two different players.")
        return

    ml_odds = (float(ml_a), float(ml_b)) if use_mkt else None
    margin = float(margin_pct) / 100.0
    _, priced = price_upcoming_match(
        model=model,
        live_ctx=ctx,
        tour=tour,
        player_a=player_a,
        player_b=player_b,
        surface=surface,
        tourney_name=tourney_name,
        indoor=indoor,
        tourney_tier=default_tier,
        round_name=round_name,
        draw_size=default_draw,
        ml_odds=ml_odds,
        best_of=best_of,
        ladder_steps=cfg.pricing.ladder_steps,
        margin=margin,
        margin_method=margin_method,  # type: ignore[arg-type]
        n_paths=cfg.simulation.n_paths,
        seed=cfg.simulation.random_seed,
    )

    st.divider()
    k1, k2, k3, k4, k5 = st.columns(5)
    mode_label = "Market-Informed" if priced.market_calibrated else "Pure-Stats"
    k1.metric("Pricing Mode", f"BO{priced.best_of} | {mode_label}")
    k2.metric(f"P({priced.player_a} wins)", f"{priced.sim_win_prob_a:.1%}")
    k3.metric("E[Service Points]", f"{priced.expected_svpt_a:.1f} / {priced.expected_svpt_b:.1f}")
    k4.metric("Main Total Aces", f"{priced.aces.match_total.main_line.line:.1f}")
    k5.metric("Main Total DF", f"{priced.double_faults.match_total.main_line.line:.1f}")

    _render_stat_block(priced.aces, margin, "Aces Markets")
    st.divider()
    _render_stat_block(priced.double_faults, margin, "Double Faults Markets")


def _render_diagnostics_tab(summary: dict[str, Any]) -> None:
    st.subheader(f"Frozen Out-of-Sample Holdout ({summary['holdout_years']})")
    k1, k2, k3 = st.columns(3)
    k1.metric("Holdout BO3 Matches", f"{summary['holdout_matches']:,}")
    k2.metric(
        "Fitted Beta-Binomial Kappa (ATP / WTA Aces)",
        f"{summary['kappas'].get('ATP_aces', 0):.1f} / {summary['kappas'].get('WTA_aces', 0):.1f}",
    )
    k3.metric(
        "Match-Day Form Shock spw_day_std (ATP / WTA)",
        f"{summary.get('spw_day_stds', {}).get('ATP', 0):.3f} / "
        f"{summary.get('spw_day_stds', {}).get('WTA', 0):.3f}",
    )

    hold_df = pd.DataFrame(summary["holdout_metrics"])
    c1, c2, c3 = st.columns(3)
    sel_tour = c1.selectbox("Diagnostic Tour", ["ATP", "WTA"], key="diag_tour")
    sel_stat = c2.selectbox("Statistic", ["aces", "double_faults"], key="diag_stat")
    sel_scope = c3.selectbox("Scope", ["player", "match_total"], key="diag_scope")

    st.plotly_chart(
        build_model_comparison_figure(hold_df, sel_tour, sel_stat, sel_scope),
        use_container_width=True,
    )

    diag_key = f"{sel_tour}_{sel_stat}_{sel_scope}"
    diag_entry = summary.get("diagnostics", {}).get(diag_key)
    if diag_entry:
        d1, d2 = st.columns(2)
        d1.plotly_chart(
            build_reliability_figure(diag_entry["reliability"], f"Reliability ({diag_key})"),
            use_container_width=True,
        )
        d2.plotly_chart(
            build_pit_figure(diag_entry["pit_hist"], f"Randomized PIT Histogram ({diag_key})"),
            use_container_width=True,
        )

    st.markdown("**Full Holdout Metrics Table**")
    st.dataframe(hold_df.round(4), hide_index=True, use_container_width=True)

    st.markdown("**Surface Breakdown (`structural_lgbm`)**")
    st.dataframe(
        pd.DataFrame(summary["surface_metrics"]).round(4),
        hide_index=True,
        use_container_width=True,
    )

    st.markdown("**Expanding Walk-Forward Stability (`2022–2024`)**")
    st.dataframe(
        pd.DataFrame(summary["walk_forward_metrics"]).round(4),
        hide_index=True,
        use_container_width=True,
    )


def main() -> None:
    """Entrypoint for the Streamlit application."""
    st.set_page_config(page_title="Tennis Fair-Value Pricer", layout="wide")
    st.title("Tennis Fair-Value Pricing Engine (ATP & WTA BO3 / BO5)")

    cfg, model, ctx, summary = _load_resources()
    tab_pricer, tab_diag = st.tabs(
        ["Match Fair-Value Pricer", "Backtest & Calibration Diagnostics"]
    )

    with tab_pricer:
        if model is None or ctx is None:
            st.error(
                "Trained artifacts not found. Run `tennis-pricer ingest`, `tennis-pricer "
                "build-features`, `tennis-pricer backtest`, and `tennis-pricer build-live-context`."
            )
        else:
            _render_pricer_tab(cfg, model, ctx)

    with tab_diag:
        if summary is None:
            st.info("No backtest summary found yet. Run `tennis-pricer backtest` to generate it.")
        else:
            _render_diagnostics_tab(summary)


if __name__ == "__main__":
    main()

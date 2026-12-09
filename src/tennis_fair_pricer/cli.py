"""Command-line interface for tennis-fair-pricer."""

import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter
from typing import Annotated, Literal

import numpy as np
import pandas as pd
import typer

from tennis_fair_pricer.config import AppConfig, load_config
from tennis_fair_pricer.data import (
    build_duckdb_views,
    clean_matches,
    load_optional_ml_odds,
    load_raw_matches,
    load_silver_parquet,
    run_eda_summary,
    save_silver_parquet,
    sync_tml_data,
)
from tennis_fair_pricer.evaluation import (
    MODEL_ARTIFACT_NAME,
    compare_to_benchmark_csv,
    fit_production_model,
    run_backtest_pipeline,
)
from tennis_fair_pricer.features import (
    LIVE_CONTEXT_ARTIFACT_NAME,
    LiveFeatureContext,
    build_feature_table,
    load_features_parquet,
    save_features_parquet,
)
from tennis_fair_pricer.models import (
    StructuralPricerModel,
    compare_binomial_vs_betabinomial,
    fit_beta_binomial_kappa,
    prob_win_bo3,
    simulate_bo3_matches,
)
from tennis_fair_pricer.pricing import format_pricing_report, price_upcoming_match

ConfigOption = Annotated[
    Path | None,
    typer.Option("--config", "-c", help="Path to a YAML configuration file."),
]

app = typer.Typer(
    name="tennis-pricer",
    help="Probabilistic Fair-Value Pricing Engine for ATP/WTA BO3 Aces & Double Faults.",
    no_args_is_help=True,
)


def _load_or_exit(config: Path | None) -> AppConfig:
    try:
        return load_config(config)
    except FileNotFoundError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc


def _print_eda_tables(summary: dict) -> None:
    typer.echo("\n=== Overview (Silver Matches, Walkovers Dropped) ===")
    typer.echo(summary["overview"].to_string(index=False))
    typer.echo("\n=== Surface Summary (BO3 Completed Eval Matches) ===")
    typer.echo(summary["surface"].to_string(index=False))
    typer.echo("\n=== Yearly Completeness (ATP & WTA) ===")
    typer.echo(summary["yearly"].to_string(index=False))


@app.command()
def version() -> None:
    """Print the installed package name and version."""
    from tennis_fair_pricer import __version__

    typer.echo(f"tennis-fair-pricer {__version__}")


@app.command("show-config")
def show_config(config: ConfigOption = None) -> None:
    """Load, validate, and print the active configuration as formatted JSON."""
    cfg = _load_or_exit(config)
    typer.echo(cfg.model_dump_json(indent=2))


@app.command()
def ingest(config: ConfigOption = None) -> None:
    """Ingest raw CSVs, clean to Silver Parquet, build DuckDB views, and print EDA."""
    cfg = _load_or_exit(config)

    raw_df = load_raw_matches(
        raw_dir=cfg.paths.raw_dir,
        tours=cfg.data.tours,
        start_year=cfg.data.start_year,
        end_year=cfg.data.end_year,
    )
    odds_df = load_optional_ml_odds(
        odds_dir=cfg.paths.raw_dir / "odds",
        tours=cfg.data.tours,
        start_year=cfg.data.start_year,
        end_year=cfg.data.end_year,
    )
    cleaned_df = clean_matches(raw_df=raw_df, odds_df=odds_df)
    parquet_path = save_silver_parquet(cleaned_df, cfg.paths.processed_dir)
    duckdb_path = build_duckdb_views(parquet_path=parquet_path, duckdb_path=cfg.paths.duckdb_path)

    typer.echo(f"Saved {len(cleaned_df):,} cleaned matches -> {parquet_path}")
    typer.echo(f"Built DuckDB analytical views -> {duckdb_path}")

    summary = run_eda_summary(duckdb_path)
    _print_eda_tables(summary)


@app.command()
def eda(config: ConfigOption = None) -> None:
    """Print EDA summary tables from existing DuckDB analytical views."""
    cfg = _load_or_exit(config)
    try:
        summary = run_eda_summary(cfg.paths.duckdb_path)
    except FileNotFoundError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc
    _print_eda_tables(summary)


def _snapshot_silver_stats(processed_dir: Path) -> tuple[int, dict[str, tuple[int, str]]]:
    try:
        prev_df = load_silver_parquet(processed_dir)
    except FileNotFoundError:
        return 0, {}
    per_tour: dict[str, tuple[int, str]] = {}
    for tour, grp in prev_df.groupby("tour"):
        per_tour[str(tour)] = (len(grp), str(grp["tourney_date"].max().date()))
    return len(prev_df), per_tour


@app.command("sync-data")
def sync_data(
    year: Annotated[
        int | None,
        typer.Option("--year", help="Season year to sync (defaults to config end_year)."),
    ] = None,
    include_ongoing: Annotated[
        bool,
        typer.Option("--include-ongoing/--no-ongoing", help="Also sync ongoing tournament CSVs."),
    ] = True,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Validate remote updates without modifying local files."),
    ] = False,
    force: Annotated[
        bool,
        typer.Option("--force", help="Re-download even when Content-Length matches."),
    ] = False,
    rebuild_features: Annotated[
        bool,
        typer.Option("--rebuild-features", help="Also rebuild features_match.parquet."),
    ] = False,
    config: ConfigOption = None,
) -> None:
    """Synchronize latest TML yearly & ongoing CSVs, Silver/DuckDB, and live context."""
    cfg = _load_or_exit(config)
    sync_year = cfg.data.end_year if year is None else year
    effective_end_year = max(cfg.data.end_year, sync_year)

    prev_total, prev_by_tour = (
        (0, {}) if dry_run else _snapshot_silver_stats(cfg.paths.processed_dir)
    )

    t0 = perf_counter()
    try:
        results = sync_tml_data(
            raw_dir=cfg.paths.raw_dir,
            tours=cfg.data.tours,
            year=sync_year,
            include_ongoing=include_ongoing,
            dry_run=dry_run,
            force=force,
        )
    except Exception as exc:
        typer.echo(f"Sync failed: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    sync_rows = [
        {
            "tour": r.tour,
            "kind": r.kind,
            "status": r.status,
            "old_rows": r.old_rows,
            "new_rows": r.new_rows,
            "delta": r.new_rows - r.old_rows,
        }
        for r in results
    ]
    typer.echo(f"\n=== TML Sync Summary (year={sync_year}, dry_run={dry_run}) ===")
    typer.echo(pd.DataFrame(sync_rows).to_string(index=False))

    if dry_run:
        typer.echo("\nDry run complete; local files and artifacts were not modified.")
        return

    raw_df = load_raw_matches(
        raw_dir=cfg.paths.raw_dir,
        tours=cfg.data.tours,
        start_year=cfg.data.start_year,
        end_year=effective_end_year,
        include_ongoing=include_ongoing,
    )
    odds_df = load_optional_ml_odds(
        odds_dir=cfg.paths.raw_dir / "odds",
        tours=cfg.data.tours,
        start_year=cfg.data.start_year,
        end_year=effective_end_year,
    )
    cleaned_df = clean_matches(raw_df=raw_df, odds_df=odds_df)
    non_wo_raw = raw_df[
        ~raw_df["score"].fillna("").str.contains(r"W/O|Walkover", case=False, regex=True)
    ]
    dedup_dropped = len(non_wo_raw) - len(cleaned_df)
    parquet_path = save_silver_parquet(cleaned_df, cfg.paths.processed_dir)
    build_duckdb_views(parquet_path=parquet_path, duckdb_path=cfg.paths.duckdb_path)

    ctx = LiveFeatureContext.from_silver_df(cleaned_df, cfg.features)
    ctx_path = ctx.save(cfg.paths.artifacts_dir / LIVE_CONTEXT_ARTIFACT_NAME)

    if rebuild_features:
        features_df = build_feature_table(cleaned_df, cfg.features)
        feat_path = save_features_parquet(features_df, cfg.paths.processed_dir)
        typer.echo(f"Rebuilt feature table ({len(features_df):,} rows) -> {feat_path}")

    elapsed = perf_counter() - t0
    new_total = len(cleaned_df)
    typer.echo(
        f"\nSilver matches: {prev_total:,} -> {new_total:,} (net {new_total - prev_total:+,}, "
        f"dedup_dropped={max(0, dedup_dropped):,})"
    )
    for tour, grp in cleaned_df.groupby("tour"):
        t_str = str(tour)
        old_n, old_date = prev_by_tour.get(t_str, (0, "n/a"))
        new_n = len(grp)
        new_date = str(grp["tourney_date"].max().date())
        typer.echo(
            f"  {t_str}: {old_n:,} -> {new_n:,} ({new_n - old_n:+,}) | "
            f"max_date: {old_date} -> {new_date}"
        )
    typer.echo(
        f"Updated live context ({len(ctx.player_meta):,} players, as_of={ctx.as_of_date.date()}) "
        f"in {elapsed:.1f}s -> {ctx_path}"
    )


@app.command("build-features")
def build_features(config: ConfigOption = None) -> None:
    """Build leak-free chronological match features and print train/val sanity checks."""
    cfg = _load_or_exit(config)
    try:
        silver_df = load_silver_parquet(cfg.paths.processed_dir)
    except FileNotFoundError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    features_df = build_feature_table(silver_df, cfg.features)
    out_path = save_features_parquet(features_df, cfg.paths.processed_dir)
    typer.echo(
        f"Saved {len(features_df):,} feature rows ({features_df.shape[1]} cols) -> {out_path}"
    )

    # Strict train/val sanity check (excludes frozen 2025-2026 holdout)
    warmup = features_df["season_year"] <= cfg.data.warmup_end_year
    train_val = (
        (features_df["season_year"] > cfg.data.warmup_end_year)
        & (features_df["season_year"] <= cfg.data.train_val_end_year)
    )
    holdout = features_df["season_year"] >= cfg.data.holdout_start_year

    typer.echo(
        f"Splits (all matches ex-W/O): warmup={int(warmup.sum()):,}, "
        f"train_val={int(train_val.sum()):,}, holdout={int(holdout.sum()):,}"
    )

    tv_eval = features_df[train_val & features_df["use_for_bo3_eval"]]
    typer.echo(
        f"Train/Val BO3 eval matches: {len(tv_eval):,} | "
        f"target_a_won mean={tv_eval['target_a_won'].mean():.4f}"
    )

    candidate_cols = [
        "a_ace_matchup_logodds",
        "a_ace_last_n_matchup_logodds",
        "a_ace_matchup_mult",
        "a_ace_rate_surf",
        "a_ace_rate_last_n",
        "a_ace_rate_med",
        "a_ace_rate_short",
        "b_ret_ace_against_surf",
        "a_ht",
        "tourney_hist_ace_rate",
        "same_tourney_ace_rate",
        "a_df_matchup_logodds",
        "a_df_last_n_matchup_logodds",
        "a_df_short_matchup_logodds",
        "a_df_rate_short",
        "a_df_rate_last_n",
        "a_df_rate_med",
        "a_df_per_2nd_serve_short",
        "a_df_per_2nd_serve_med",
        "a_df_recent_momentum",
        "b_ret_df_against_surf",
        "a_spw_matchup_logodds",
        "a_spw_rate_last_n",
        "a_spw_rate_surf",
        "elo_win_prob_a",
        "elo_blended_diff",
        "b_ret_spw_against_surf",
    ]
    targets = [
        ("target_a_ace_rate", "Ace Rate (A)"),
        ("target_a_df_rate", "DF Rate (A)"),
        ("target_a_spw_rate", "SPW Rate (A)"),
    ]

    for tour in cfg.data.tours:
        sub = tv_eval[tv_eval["tour"] == tour]
        typer.echo(f"\n=== Top Train/Val Correlations ({tour}, BO3 Eval 2015-2024) ===")
        for target_col, label in targets:
            corrs: list[tuple[str, float]] = []
            for col in candidate_cols:
                val = pd.to_numeric(sub[col], errors="coerce").corr(sub[target_col])
                if pd.notna(val):
                    corrs.append((col, float(val)))
            corrs.sort(key=lambda item: abs(item[1]), reverse=True)
            top_str = ", ".join(f"{name}={val:+.3f}" for name, val in corrs[:6])
            typer.echo(f"  {label:12s}: {top_str}")


@app.command("check-simulator")
def check_simulator(config: ConfigOption = None) -> None:
    """Benchmark BO3 simulator speed/accuracy and fit Train/Val Beta-Binomial kappa."""
    cfg = _load_or_exit(config)
    n_paths = cfg.simulation.n_paths

    t0 = perf_counter()
    sim = simulate_bo3_matches(0.65, 0.65, n_paths=n_paths, seed=cfg.simulation.random_seed)
    elapsed_ms = (perf_counter() - t0) * 1000.0
    exact_p = prob_win_bo3(0.65, 0.65)

    typer.echo(
        f"Simulator benchmark (p_a=0.65, p_b=0.65, n_paths={n_paths:,}): "
        f"{elapsed_ms:.1f} ms"
    )
    typer.echo(
        f"  MC win_prob_a={sim.win_prob_a:.4f} (exact Markov={exact_p:.4f}) | "
        f"mean_svpt=({sim.mean_svpt_a:.1f}, {sim.mean_svpt_b:.1f}) | "
        f"mean_games={sim.mean_total_games:.1f} | P(3 sets)={sim.prob_three_sets:.3f}"
    )

    try:
        feat_df = load_features_parquet(cfg.paths.processed_dir)
    except FileNotFoundError:
        typer.echo("features_match.parquet not found; skipping empirical kappa fit.")
        return

    tv = feat_df[
        (feat_df["season_year"] > cfg.data.warmup_end_year)
        & (feat_df["season_year"] <= cfg.data.train_val_end_year)
        & feat_df["use_for_bo3_eval"]
    ]

    rows: list[dict[str, object]] = []
    for tour in cfg.data.tours:
        sub = tv[tv["tour"] == tour]
        svpt = np.concatenate(
            [sub["target_a_svpt"].to_numpy(), sub["target_b_svpt"].to_numpy()]
        )
        for stat, target_a, target_b, rate_a, rate_b in (
            ("aces", "target_a_aces", "target_b_aces", "a_ace_matchup_mult", "b_ace_matchup_mult"),
            ("double_faults", "target_a_df", "target_b_df", "a_df_rate_med", "b_df_rate_med"),
        ):
            counts = np.concatenate([sub[target_a].to_numpy(), sub[target_b].to_numpy()])
            p_hat = np.concatenate([sub[rate_a].to_numpy(), sub[rate_b].to_numpy()])
            kappa = fit_beta_binomial_kappa(counts, svpt, p_hat)
            cmp = compare_binomial_vs_betabinomial(counts, svpt, p_hat, kappa)
            rows.append(
                {
                    "tour": tour,
                    "stat": stat,
                    "obs": len(counts),
                    "kappa_mle": round(kappa, 2),
                    "binom_nll": round(cmp["binomial_nll"], 4),
                    "bb_nll": round(cmp["beta_binomial_nll"], 4),
                    "nll_gain": round(cmp["nll_improvement"], 4),
                    "disp_ratio": round(cmp["empirical_dispersion_ratio"], 3),
                }
            )

    typer.echo("\n=== Beta-Binomial Overdispersion Check (Train/Val 2015-2024, Prior Rates) ===")
    typer.echo(pd.DataFrame(rows).to_string(index=False))


@app.command()
def backtest(
    config: ConfigOption = None,
    n_paths: Annotated[
        int,
        typer.Option("--n-paths", help="Monte Carlo paths per match during batch evaluation."),
    ] = 1500,
) -> None:
    """Train rate models, run walk-forward & frozen holdout backtests, and save artifacts."""
    cfg = _load_or_exit(config)
    try:
        feat_df = load_features_parquet(cfg.paths.processed_dir)
    except FileNotFoundError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    t0 = perf_counter()
    summary = run_backtest_pipeline(
        features_df=feat_df,
        cfg=cfg,
        backtest_n_paths=n_paths,
        save_artifacts=True,
    )
    elapsed = perf_counter() - t0

    typer.echo(
        f"Backtest finished in {elapsed:.1f}s | Holdout ({summary['holdout_years']}) "
        f"matches={summary['holdout_matches']:,}"
    )
    typer.echo(f"Fitted Beta-Binomial kappas: {summary['kappas']}")
    typer.echo(f"Fitted match-day spw_day_std: {summary['spw_day_stds']}")

    hold_df = pd.DataFrame(summary["holdout_metrics"])
    display_cols = [
        "tour",
        "stat",
        "market_scope",
        "model",
        "nll",
        "crps",
        "mae",
        "hl_log_loss",
        "hl_brier",
        "ece",
        "pit_ks",
    ]
    for col in ("nll", "crps", "mae", "hl_log_loss", "hl_brier", "ece", "pit_ks"):
        hold_df[col] = hold_df[col].round(4)

    typer.echo("\n=== Frozen Out-of-Sample Holdout Results (2025-2026) ===")
    typer.echo(
        hold_df[display_cols]
        .sort_values(["tour", "stat", "market_scope", "nll"])
        .to_string(index=False)
    )

    wf_df = pd.DataFrame(summary["walk_forward_metrics"])
    if not wf_df.empty:
        wf_agg = (
            wf_df[wf_df["market_scope"] == "player"]
            .groupby(["test_year", "model"], as_index=False)[["nll", "crps", "hl_brier"]]
            .mean()
        )
        for col in ("nll", "crps", "hl_brier"):
            wf_agg[col] = wf_agg[col].round(4)
        typer.echo("\n=== Expanding Walk-Forward Mean Player Metrics (2022-2024) ===")
        typer.echo(wf_agg.to_string(index=False))


@app.command("train-prod")
def train_prod(
    val_years: Annotated[
        int,
        typer.Option(
            "--val-years",
            min=1,
            max=4,
            help="Number of most recent seasons used for validation and calibration.",
        ),
    ] = 2,
    config: ConfigOption = None,
) -> None:
    """Fit rolling production model on latest seasons without touching backtest artifacts."""
    cfg = _load_or_exit(config)
    try:
        feat_df = load_features_parquet(cfg.paths.processed_dir)
    except FileNotFoundError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    t0 = perf_counter()
    try:
        _, meta = fit_production_model(
            features_df=feat_df,
            cfg=cfg,
            val_years=val_years,
            save_artifact=True,
        )
    except ValueError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    elapsed = perf_counter() - t0
    typer.echo(
        f"Production model fitted in {elapsed:.1f}s | "
        f"Train ({meta['train_years']})={meta['train_matches']:,} | "
        f"Val/Cal ({meta['val_years']})={meta['val_matches']:,}"
    )
    typer.echo(f"Global kappas: {meta['kappas']}")
    typer.echo(f"Global spw_day_stds: {meta['spw_day_stds']}")
    if meta["surface_kappas"]:
        typer.echo(f"Surface kappas: {meta['surface_kappas']}")
    if meta["surface_spw_day_stds"]:
        typer.echo(f"Surface spw_day_stds: {meta['surface_spw_day_stds']}")
    typer.echo(f"Saved production model -> {meta['artifact_path']}")


def _load_or_build_live_context(cfg: AppConfig) -> LiveFeatureContext:
    ctx_path = cfg.paths.artifacts_dir / LIVE_CONTEXT_ARTIFACT_NAME
    if ctx_path.is_file():
        return LiveFeatureContext.load(ctx_path)
    silver_df = load_silver_parquet(cfg.paths.processed_dir)
    ctx = LiveFeatureContext.from_silver_df(silver_df, cfg.features)
    ctx.save(ctx_path)
    return ctx


@app.command("build-live-context")
def build_live_context(config: ConfigOption = None) -> None:
    """Build and save end-of-history live player/court trackers for upcoming pricing."""
    cfg = _load_or_exit(config)
    try:
        silver_df = load_silver_parquet(cfg.paths.processed_dir)
    except FileNotFoundError as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    t0 = perf_counter()
    ctx = LiveFeatureContext.from_silver_df(silver_df, cfg.features)
    out_path = ctx.save(cfg.paths.artifacts_dir / LIVE_CONTEXT_ARTIFACT_NAME)
    elapsed = perf_counter() - t0
    typer.echo(
        f"Built live context ({len(ctx.player_meta):,} players, as_of={ctx.as_of_date.date()}) "
        f"in {elapsed:.1f}s -> {out_path}"
    )


@app.command()
def price(
    tour: Annotated[str, typer.Option("--tour", help="Tour: ATP or WTA.")],
    player_a: Annotated[str, typer.Option("--player-a", help="Player A name (exact or partial).")],
    player_b: Annotated[str, typer.Option("--player-b", help="Player B name (exact or partial).")],
    surface: Annotated[str, typer.Option("--surface", help="Surface: Hard, Clay, Grass.")] = "Hard",
    tourney: Annotated[str, typer.Option("--tourney", help="Tournament name.")] = "Tour Event",
    indoor: Annotated[str, typer.Option("--indoor", help="Indoor flag: O or I.")] = "O",
    best_of: Annotated[
        int | None,
        typer.Option(
            "--best-of",
            help="Match format: 3 or 5 (auto-detected from tournament if omitted).",
        ),
    ] = None,
    round_name: Annotated[str, typer.Option("--round", help="Round (R128..F).")] = "R32",
    ml_a: Annotated[float | None, typer.Option("--ml-a", help="Optional ML odds A.")] = None,
    ml_b: Annotated[float | None, typer.Option("--ml-b", help="Optional ML odds B.")] = None,
    margin: Annotated[
        float, typer.Option("--margin", help="Simulated margin (0.00 to 0.10).")
    ] = 0.0,
    margin_method: Annotated[
        str, typer.Option("--margin-method", help="Margin method: power or proportional.")
    ] = "power",
    n_paths: Annotated[int, typer.Option("--n-paths", help="Monte Carlo paths.")] = 25_000,
    config: ConfigOption = None,
) -> None:
    """Price Aces and Double Faults for an upcoming ATP/WTA BO3 or BO5 match."""
    cfg = _load_or_exit(config)
    if not (0.0 <= margin <= cfg.pricing.max_margin):
        typer.echo(
            f"Error: margin must be between 0.0 and {cfg.pricing.max_margin:.2f}.", err=True
        )
        raise typer.Exit(code=1)
    if best_of is not None and best_of not in (3, 5):
        typer.echo("Error: --best-of must be 3 or 5.", err=True)
        raise typer.Exit(code=1)

    model_path = cfg.paths.artifacts_dir / MODEL_ARTIFACT_NAME
    ml_odds = (ml_a, ml_b) if (ml_a is not None and ml_b is not None) else None
    method = "proportional" if margin_method == "proportional" else "power"
    try:
        model = StructuralPricerModel.load(model_path)
        live_ctx = _load_or_build_live_context(cfg)
        eff_best_of: Literal[3, 5] = (
            live_ctx.get_tournament_best_of(tour, tourney)
            if best_of is None
            else (5 if best_of == 5 else 3)
        )
        _, priced = price_upcoming_match(
            model=model,
            live_ctx=live_ctx,
            tour=tour,
            player_a=player_a,
            player_b=player_b,
            surface=surface,
            tourney_name=tourney,
            indoor=indoor,
            round_name=round_name,
            ml_odds=ml_odds,
            best_of=eff_best_of,
            ladder_steps=cfg.pricing.ladder_steps,
            margin=margin,
            margin_method=method,
            n_paths=n_paths,
            seed=cfg.simulation.random_seed,
        )
    except (FileNotFoundError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(format_pricing_report(priced))


@app.command("benchmark-compare")
def benchmark_compare(
    csv_path: Annotated[Path, typer.Option("--csv", help="Path to external market quotes CSV.")],
    devig_method: Annotated[
        str, typer.Option("--devig-method", help="Devigging method: power or proportional.")
    ] = "power",
    n_paths: Annotated[int, typer.Option("--n-paths", help="Monte Carlo paths.")] = 5000,
    config: ConfigOption = None,
) -> None:
    """Compare model fair probabilities and main lines against an external benchmark CSV."""
    cfg = _load_or_exit(config)
    method = "proportional" if devig_method == "proportional" else "power"
    try:
        model = StructuralPricerModel.load(cfg.paths.artifacts_dir / MODEL_ARTIFACT_NAME)
        live_ctx = _load_or_build_live_context(cfg)
        res = compare_to_benchmark_csv(
            csv_path=csv_path,
            live_ctx=live_ctx,
            model=model,
            devig_method=method,
            n_paths=n_paths,
            seed=cfg.simulation.random_seed,
        )
    except (FileNotFoundError, ValueError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(
        f"Benchmark quotes={res.n_quotes} | prob_MAE={res.prob_mae:.4f} | "
        f"prob_RMSE={res.prob_rmse:.4f} | prob_bias={res.prob_bias:+.4f} | "
        f"mean_KL={res.mean_kl_divergence:.5f} | main_line_MAE={res.main_line_mae:.2f}"
    )
    typer.echo(res.details.to_string(index=False))


@app.command("serve-api")
def serve_api(
    host: Annotated[str, typer.Option("--host", help="Bind host.")] = "127.0.0.1",
    port: Annotated[int, typer.Option("--port", help="Bind port.")] = 8000,
    workers: Annotated[
        int,
        typer.Option("--workers", "-w", min=1, help="Number of Uvicorn worker processes."),
    ] = 1,
    reload: Annotated[bool, typer.Option("--reload", help="Enable auto-reload.")] = False,
) -> None:
    """Launch the FastAPI REST service with interactive Swagger docs at /docs."""
    if reload and workers > 1:
        typer.echo("Error: --reload cannot be combined with --workers > 1.", err=True)
        raise typer.Exit(code=2)

    if workers > 1:
        for env_var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ.setdefault(env_var, "1")

    import uvicorn

    uvicorn.run(
        "tennis_fair_pricer.api.app:app",
        host=host,
        port=port,
        workers=workers if workers > 1 else None,
        reload=reload,
    )


@app.command("serve-ui")
def serve_ui(
    port: Annotated[int, typer.Option("--port", help="Streamlit server port.")] = 8501,
) -> None:
    """Launch the interactive Streamlit + Plotly pricing & diagnostics dashboard."""
    dashboard_path = Path(__file__).resolve().parent / "ui" / "dashboard.py"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(dashboard_path),
            "--server.port",
            str(port),
        ],
        check=False,
    )

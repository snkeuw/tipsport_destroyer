"""Evaluation metrics (Proper Scoring Rules), walk-forward backtest, and benchmarking."""

from tennis_fair_pricer.evaluation.backtest import (
    BACKTEST_HOLDOUT_CSV,
    BACKTEST_SUMMARY_NAME,
    MODEL_ARTIFACT_NAME,
    fit_production_model,
    run_backtest_pipeline,
)
from tennis_fair_pricer.evaluation.benchmark import (
    BenchmarkComparisonResult,
    compare_to_benchmark_csv,
)
from tennis_fair_pricer.evaluation.metrics import (
    discrete_crps,
    discrete_nll,
    evaluate_predictions,
    half_line_metrics,
    pit_histogram,
    pit_ks_stat,
    randomized_pit,
    reliability_curve,
)

__all__ = [
    "BACKTEST_HOLDOUT_CSV",
    "BACKTEST_SUMMARY_NAME",
    "BenchmarkComparisonResult",
    "MODEL_ARTIFACT_NAME",
    "compare_to_benchmark_csv",
    "discrete_crps",
    "discrete_nll",
    "evaluate_predictions",
    "fit_production_model",
    "half_line_metrics",
    "pit_histogram",
    "pit_ks_stat",
    "randomized_pit",
    "reliability_curve",
    "run_backtest_pipeline",
]

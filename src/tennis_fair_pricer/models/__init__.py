"""Probabilistic tennis match simulation, calibration, rate ML, and baselines."""

from tennis_fair_pricer.models.baselines import (
    DirectLightGBMBaseline,
    HistoricalPoissonBaseline,
    fit_negbin_dispersion,
    negbin_pmf_matrix,
    poisson_pmf_matrix,
)
from tennis_fair_pricer.models.calibration import (
    beta_binomial_logpmf,
    beta_binomial_pmf,
    calibrate_spw_to_moneyline,
    compare_binomial_vs_betabinomial,
    devig_two_way_odds,
    fit_beta_binomial_kappa,
    sample_beta_binomial,
)
from tennis_fair_pricer.models.rate_models import (
    RATE_FEATURE_COLS,
    TourRateModelBundle,
    stack_server_returner,
)
from tennis_fair_pricer.models.simulator import (
    Bo3SimulationResult,
    MatchSimulationResult,
    prob_hold_game,
    prob_tiebreak,
    prob_win_bo3,
    prob_win_bo3_with_day_shock,
    prob_win_bo5,
    prob_win_match,
    prob_win_match_with_day_shock,
    prob_win_set,
    simulate_bo3_matches,
    simulate_matches,
)
from tennis_fair_pricer.models.structural import (
    MatchDistribution,
    StructuralPricerModel,
    rao_blackwell_bb_pmf,
)

__all__ = [
    "Bo3SimulationResult",
    "DirectLightGBMBaseline",
    "HistoricalPoissonBaseline",
    "MatchDistribution",
    "MatchSimulationResult",
    "RATE_FEATURE_COLS",
    "StructuralPricerModel",
    "TourRateModelBundle",
    "beta_binomial_logpmf",
    "beta_binomial_pmf",
    "calibrate_spw_to_moneyline",
    "compare_binomial_vs_betabinomial",
    "devig_two_way_odds",
    "fit_beta_binomial_kappa",
    "fit_negbin_dispersion",
    "negbin_pmf_matrix",
    "poisson_pmf_matrix",
    "prob_hold_game",
    "prob_tiebreak",
    "prob_win_bo3",
    "prob_win_bo3_with_day_shock",
    "prob_win_bo5",
    "prob_win_match",
    "prob_win_match_with_day_shock",
    "prob_win_set",
    "rao_blackwell_bb_pmf",
    "sample_beta_binomial",
    "simulate_bo3_matches",
    "simulate_matches",
    "stack_server_returner",
]

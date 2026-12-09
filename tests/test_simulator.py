"""Unit tests for BO3 Markov/MC simulator, Moneyline calibration, and Beta-Binomial."""

from time import perf_counter

import numpy as np
import pytest

from tennis_fair_pricer.models import (
    beta_binomial_pmf,
    calibrate_spw_to_moneyline,
    compare_binomial_vs_betabinomial,
    devig_two_way_odds,
    fit_beta_binomial_kappa,
    prob_hold_game,
    prob_tiebreak,
    prob_win_bo3,
    prob_win_bo5,
    prob_win_set,
    sample_beta_binomial,
    simulate_bo3_matches,
    simulate_matches,
)


def test_prob_hold_game_known_values_and_monotonicity() -> None:
    """Standard game hold probability satisfies edge cases, symmetry, and benchmark value."""
    assert prob_hold_game(0.0) == 0.0
    assert prob_hold_game(1.0) == 1.0
    assert prob_hold_game(0.5) == pytest.approx(0.5, abs=1e-12)
    assert prob_hold_game(0.65) == pytest.approx(0.829643, abs=1e-5)
    assert prob_hold_game(0.60) < prob_hold_game(0.65) < prob_hold_game(0.70)


def test_markov_set_and_bo3_symmetry_and_server_invariance() -> None:
    """Analytical Markov set/BO3 formulas obey server invariance and complement rules."""
    assert prob_tiebreak(0.62, 0.62, first_server=0) == pytest.approx(0.5, abs=1e-12)
    assert prob_win_set(0.68, 0.61, first_server=0) == pytest.approx(
        prob_win_set(0.68, 0.61, first_server=1), abs=1e-12
    )
    assert prob_win_bo3(0.64, 0.64) == pytest.approx(0.5, abs=1e-12)

    p_ab = prob_win_bo3(0.68, 0.60)
    p_ba = prob_win_bo3(0.60, 0.68)
    assert p_ab + p_ba == pytest.approx(1.0, abs=1e-12)
    assert p_ab > 0.5


def test_mc_simulator_converges_to_exact_markov_and_is_fast() -> None:
    """Vectorized BO3 Monte Carlo converges to analytical Markov probability and is fast."""
    t0 = perf_counter()
    sim_fast = simulate_bo3_matches(0.65, 0.63, n_paths=10_000, seed=42)
    elapsed = perf_counter() - t0
    assert elapsed < 0.5
    assert sim_fast.n_paths == 10_000
    assert np.all(sim_fast.n_sets >= 2)
    assert np.all(sim_fast.n_sets <= 3)

    sim_repeat = simulate_bo3_matches(0.65, 0.63, n_paths=10_000, seed=42)
    np.testing.assert_array_equal(sim_fast.svpt_a, sim_repeat.svpt_a)
    np.testing.assert_array_equal(sim_fast.svpt_b, sim_repeat.svpt_b)

    for pa, pb in [(0.64, 0.64), (0.68, 0.60)]:
        sim = simulate_bo3_matches(pa, pb, n_paths=80_000, seed=123)
        exact = prob_win_bo3(pa, pb)
        assert abs(sim.win_prob_a - exact) < 0.005


def test_devig_two_way_odds_proportional_and_power() -> None:
    """Devigged fair probabilities sum to 1 and power method reduces longshot bias."""
    p_a_prop, p_b_prop = devig_two_way_odds(1.30, 3.60, method="proportional")
    p_a_pow, p_b_pow = devig_two_way_odds(1.30, 3.60, method="power")

    assert p_a_prop + p_b_prop == pytest.approx(1.0, abs=1e-12)
    assert p_a_pow + p_b_pow == pytest.approx(1.0, abs=1e-12)
    assert p_a_pow > p_a_prop


@pytest.mark.parametrize("target_prob", [0.20, 0.50, 0.80])
def test_calibrate_spw_to_moneyline_exact_root(target_prob: float) -> None:
    """Brent calibration matches target BO3 win probability while preserving match pace."""
    p_a, p_b = 0.65, 0.63
    cal_a, cal_b = calibrate_spw_to_moneyline(p_a, p_b, target_prob)

    assert prob_win_bo3(cal_a, cal_b) == pytest.approx(target_prob, abs=1e-6)
    assert (cal_a + cal_b) / 2.0 == pytest.approx((p_a + p_b) / 2.0, abs=1e-6)


def test_beta_binomial_pmf_and_mle_recovery() -> None:
    """Beta-Binomial PMF sums to 1 and MLE recovers overdispersion over Binomial."""
    pmf = beta_binomial_pmf(n=80, p_hat=0.08, kappa=50.0)
    assert pmf.shape == (81,)
    assert np.sum(pmf) == pytest.approx(1.0, abs=1e-12)

    rng = np.random.default_rng(7)
    svpt = rng.integers(55, 110, size=5000)
    true_p = 0.09
    true_kappa = 60.0
    counts = sample_beta_binomial(rng, svpt, p_hat=true_p, kappa=true_kappa)
    p_hat_arr = np.full(svpt.shape, true_p, dtype=np.float64)

    fitted_kappa = fit_beta_binomial_kappa(counts, svpt, p_hat_arr)
    assert 35.0 < fitted_kappa < 100.0

    cmp = compare_binomial_vs_betabinomial(counts, svpt, p_hat_arr, fitted_kappa)
    assert cmp["nll_improvement"] > 0.0
    assert cmp["empirical_dispersion_ratio"] > 1.2


def test_day_shock_reduces_three_set_rate_while_preserving_symmetry() -> None:
    """Match-day form shock lowers 3-set frequency and mean svpt while preserving symmetry."""
    sim_iid = simulate_bo3_matches(0.64, 0.64, n_paths=18_000, seed=7, spw_day_std=0.0)
    sim_shock = simulate_bo3_matches(0.64, 0.64, n_paths=18_000, seed=7, spw_day_std=0.055)

    assert abs(sim_shock.win_prob_a - 0.5) < 0.015
    assert sim_shock.prob_three_sets < sim_iid.prob_three_sets
    assert (sim_shock.mean_svpt_a + sim_shock.mean_svpt_b) < (
        sim_iid.mean_svpt_a + sim_iid.mean_svpt_b
    )


def test_markov_and_mc_bo5_convergence_symmetry_and_moneyline_calibration() -> None:
    """BO5 Markov/MC agrees, boosts favorite edge over BO3, and calibrates Moneyline."""
    assert prob_win_bo5(0.64, 0.64) == pytest.approx(0.5, abs=1e-12)
    p_ab = prob_win_bo5(0.68, 0.60)
    p_ba = prob_win_bo5(0.60, 0.68)
    assert p_ab + p_ba == pytest.approx(1.0, abs=1e-12)
    assert p_ab > prob_win_bo3(0.68, 0.60)

    sim_bo3 = simulate_matches(0.65, 0.62, best_of=3, n_paths=30_000, seed=99)
    sim_bo5 = simulate_matches(0.65, 0.62, best_of=5, n_paths=60_000, seed=99)
    assert sim_bo5.best_of == 5
    assert np.all(sim_bo5.n_sets >= 3)
    assert np.all(sim_bo5.n_sets <= 5)

    exact_bo5 = prob_win_bo5(0.65, 0.62)
    assert abs(sim_bo5.win_prob_a - exact_bo5) < 0.006

    ratio = (sim_bo5.mean_svpt_a + sim_bo5.mean_svpt_b) / (
        sim_bo3.mean_svpt_a + sim_bo3.mean_svpt_b
    )
    assert 1.4 <= ratio <= 1.7

    cal_bo3_a, cal_bo3_b = calibrate_spw_to_moneyline(0.65, 0.63, 0.75, best_of=3)
    cal_bo5_a, cal_bo5_b = calibrate_spw_to_moneyline(0.65, 0.63, 0.75, best_of=5)
    assert prob_win_bo5(cal_bo5_a, cal_bo5_b) == pytest.approx(0.75, abs=1e-6)
    assert abs(cal_bo5_a - cal_bo5_b) < abs(cal_bo3_a - cal_bo3_b)

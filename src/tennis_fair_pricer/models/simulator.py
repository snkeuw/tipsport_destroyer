"""Analytical Markov chain and vectorized Monte Carlo Best-of-3 tennis simulator."""

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

_DAY_SHOCK_QUANTILES: np.ndarray = norm.ppf((np.arange(9) + 0.5) / 9.0)


@dataclass(frozen=True)
class Bo3SimulationResult:
    """Joint simulated match exposure and outcomes across Best-of-3 Monte Carlo paths."""

    svpt_a: np.ndarray
    svpt_b: np.ndarray
    a_won: np.ndarray
    n_sets: np.ndarray
    total_games: np.ndarray

    @property
    def n_paths(self) -> int:
        return int(self.svpt_a.shape[0])

    @property
    def win_prob_a(self) -> float:
        return float(np.mean(self.a_won))

    @property
    def mean_svpt_a(self) -> float:
        return float(np.mean(self.svpt_a))

    @property
    def mean_svpt_b(self) -> float:
        return float(np.mean(self.svpt_b))

    @property
    def mean_total_games(self) -> float:
        return float(np.mean(self.total_games))

    @property
    def prob_three_sets(self) -> float:
        return float(np.mean(self.n_sets == 3))


def _validate_prob(prob: float, name: str) -> None:
    if not (0.0 <= prob <= 1.0):
        raise ValueError(f"{name} must be in [0, 1], got {prob}")


def prob_hold_game(p_spw: float) -> float:
    """Exact Markov probability that the server holds a standard deuce/advantage game."""
    _validate_prob(p_spw, "p_spw")
    if p_spw == 0.0:
        return 0.0
    if p_spw == 1.0:
        return 1.0
    q = 1.0 - p_spw
    deuce_reach = 20.0 * (p_spw**3) * (q**3)
    deuce_win = (p_spw**2) / (p_spw**2 + q**2)
    return (p_spw**4) * (1.0 + 4.0 * q + 10.0 * (q**2)) + deuce_reach * deuce_win


def prob_tiebreak(p_spw_a: float, p_spw_b: float, first_server: int = 0) -> float:
    """Exact Markov DP probability that Player A wins a 7-point tiebreak (win by 2)."""
    _validate_prob(p_spw_a, "p_spw_a")
    _validate_prob(p_spw_b, "p_spw_b")
    if first_server not in (0, 1):
        raise ValueError(f"first_server must be 0 or 1, got {first_server}")

    v = np.zeros((7, 7), dtype=np.float64)
    w2 = p_spw_a * (1.0 - p_spw_b)
    l2 = (1.0 - p_spw_a) * p_spw_b
    v[6, 6] = 0.5 if (w2 + l2) == 0.0 else w2 / (w2 + l2)

    for pts_a in range(6, -1, -1):
        for pts_b in range(6, -1, -1):
            if pts_a == 6 and pts_b == 6:
                continue
            server = (first_server + ((pts_a + pts_b + 1) // 2)) & 1
            p_point_a = p_spw_a if server == 0 else (1.0 - p_spw_b)
            next_a = 1.0 if pts_a == 6 else v[pts_a + 1, pts_b]
            next_b = 0.0 if pts_b == 6 else v[pts_a, pts_b + 1]
            v[pts_a, pts_b] = p_point_a * next_a + (1.0 - p_point_a) * next_b

    return float(v[0, 0])


def prob_win_set(p_spw_a: float, p_spw_b: float, first_server: int = 0) -> float:
    """Exact Markov DP probability that Player A wins a standard tiebreak set."""
    _validate_prob(p_spw_a, "p_spw_a")
    _validate_prob(p_spw_b, "p_spw_b")
    if first_server not in (0, 1):
        raise ValueError(f"first_server must be 0 or 1, got {first_server}")

    h_a = prob_hold_game(p_spw_a)
    h_b = prob_hold_game(p_spw_b)

    v = np.zeros((7, 7), dtype=np.float64)
    v[6, 6] = prob_tiebreak(p_spw_a, p_spw_b, first_server=first_server)

    srv_11 = (first_server + 11) & 1
    p_game_11 = h_a if srv_11 == 0 else (1.0 - h_b)
    v[6, 5] = p_game_11 * 1.0 + (1.0 - p_game_11) * v[6, 6]
    v[5, 6] = p_game_11 * v[6, 6] + (1.0 - p_game_11) * 0.0

    for g_a in range(5, -1, -1):
        for g_b in range(5, -1, -1):
            srv = (first_server + g_a + g_b) & 1
            p_game_a = h_a if srv == 0 else (1.0 - h_b)
            next_a = 1.0 if (g_a + 1 == 6 and g_b <= 4) else v[g_a + 1, g_b]
            next_b = 0.0 if (g_b + 1 == 6 and g_a <= 4) else v[g_a, g_b + 1]
            v[g_a, g_b] = p_game_a * next_a + (1.0 - p_game_a) * next_b

    return float(v[0, 0])


def prob_win_bo3(p_spw_a: float, p_spw_b: float) -> float:
    """Exact Markov probability that Player A wins a Best-of-3 match."""
    s = prob_win_set(p_spw_a, p_spw_b, first_server=0)
    return float((s**2) * (3.0 - 2.0 * s))


def prob_win_bo3_with_day_shock(
    p_spw_a: float,
    p_spw_b: float,
    spw_day_std: float = 0.0,
    min_prob: float = 0.35,
    max_prob: float = 0.85,
) -> float:
    """Expected BO3 win probability integrating over symmetric match-day form shocks."""
    if spw_day_std <= 0.0:
        return prob_win_bo3(p_spw_a, p_spw_b)
    probs = [
        prob_win_bo3(
            min(max_prob, max(min_prob, p_spw_a + float(z) * spw_day_std)),
            min(max_prob, max(min_prob, p_spw_b - float(z) * spw_day_std)),
        )
        for z in _DAY_SHOCK_QUANTILES
    ]
    return float(np.mean(probs))


def _game_outcome_cdf(
    p_spw: float, max_deuce_rounds: int = 25
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build exact discrete joint distribution of (server_held, points_played) for one game."""
    q = 1.0 - p_spw
    probs: list[float] = [
        p_spw**4,
        4.0 * (p_spw**4) * q,
        10.0 * (p_spw**4) * (q**2),
        q**4,
        4.0 * (q**4) * p_spw,
        10.0 * (q**4) * (p_spw**2),
    ]
    won: list[bool] = [True, True, True, False, False, False]
    pts: list[int] = [4, 5, 6, 4, 5, 6]

    deuce_base = 20.0 * (p_spw**3) * (q**3)
    deuce_step = 2.0 * p_spw * q
    for k in range(max_deuce_rounds + 1):
        reach = deuce_base * (deuce_step**k)
        n_pts = 8 + 2 * k
        probs.append(reach * (p_spw**2))
        won.append(True)
        pts.append(n_pts)
        probs.append(reach * (q**2))
        won.append(False)
        pts.append(n_pts)

    prob_arr = np.asarray(probs, dtype=np.float64)
    prob_arr /= prob_arr.sum()
    cdf = np.cumsum(prob_arr)
    cdf[-1] = 1.0
    return cdf, np.asarray(won, dtype=bool), np.asarray(pts, dtype=np.int16)


def _simulate_bo3_fixed(
    p_spw_a: float,
    p_spw_b: float,
    n_paths: int = 25_000,
    seed: int = 42,
) -> Bo3SimulationResult:
    """Simulate ``n_paths`` Best-of-3 matches with fixed point-win probabilities."""
    if not (0.0 < p_spw_a < 1.0) or not (0.0 < p_spw_b < 1.0):
        raise ValueError(
            f"p_spw_a and p_spw_b must lie strictly in (0, 1), got ({p_spw_a}, {p_spw_b})"
        )
    if n_paths < 1:
        raise ValueError(f"n_paths must be >= 1, got {n_paths}")

    rng = np.random.default_rng(seed)
    cdf_a, won_a, pts_a = _game_outcome_cdf(p_spw_a)
    cdf_b, won_b, pts_b = _game_outcome_cdf(p_spw_b)

    svpt_a = np.zeros(n_paths, dtype=np.int32)
    svpt_b = np.zeros(n_paths, dtype=np.int32)
    sets_a = np.zeros(n_paths, dtype=np.int8)
    sets_b = np.zeros(n_paths, dtype=np.int8)
    total_games = np.zeros(n_paths, dtype=np.int16)
    cur_server = rng.integers(0, 2, size=n_paths, dtype=np.int8)

    for _ in range(3):
        active_match = (sets_a < 2) & (sets_b < 2)
        if not np.any(active_match):
            break

        g_a = np.zeros(n_paths, dtype=np.int8)
        g_b = np.zeros(n_paths, dtype=np.int8)
        set_done = ~active_match

        # Up to 12 regular games before 6-6 tiebreak
        for _ in range(12):
            need_game = ~set_done
            if not np.any(need_game):
                break

            idx = np.flatnonzero(need_game)
            srv = cur_server[idx]
            u = rng.random(idx.size)

            mask_a = srv == 0
            if np.any(mask_a):
                ia = idx[mask_a]
                choice_a = np.searchsorted(cdf_a, u[mask_a], side="right")
                choice_a = np.minimum(choice_a, cdf_a.size - 1)
                svpt_a[ia] += pts_a[choice_a]
                held_a = won_a[choice_a]
                g_a[ia] += held_a
                g_b[ia] += ~held_a

            mask_b = ~mask_a
            if np.any(mask_b):
                ib = idx[mask_b]
                choice_b = np.searchsorted(cdf_b, u[mask_b], side="right")
                choice_b = np.minimum(choice_b, cdf_b.size - 1)
                svpt_b[ib] += pts_b[choice_b]
                held_b = won_b[choice_b]
                g_b[ib] += held_b
                g_a[ib] += ~held_b

            total_games[idx] += 1
            cur_server[idx] ^= 1

            won_set_a = (g_a[idx] >= 6) & ((g_a[idx] - g_b[idx]) >= 2)
            won_set_b = (g_b[idx] >= 6) & ((g_b[idx] - g_a[idx]) >= 2)
            tiebreak_ready = (g_a[idx] == 6) & (g_b[idx] == 6)
            set_done[idx[won_set_a | won_set_b | tiebreak_ready]] = True

        # Resolve 6-6 tiebreaks point-by-point with 1-2-2-2 rotation
        tb_idx = np.flatnonzero(active_match & (g_a == 6) & (g_b == 6))
        if tb_idx.size > 0:
            m = tb_idx.size
            tb_a = np.zeros(m, dtype=np.int16)
            tb_b = np.zeros(m, dtype=np.int16)
            tb_first = cur_server[tb_idx].copy()
            pt_num = 0

            while True:
                tb_active = ~((np.maximum(tb_a, tb_b) >= 7) & (np.abs(tb_a - tb_b) >= 2))
                if not np.any(tb_active):
                    break
                act_local = np.flatnonzero(tb_active)
                act_global = tb_idx[act_local]
                pt_srv = (tb_first[act_local] + ((pt_num + 1) // 2)) & 1

                is_a_srv = pt_srv == 0
                if np.any(is_a_srv):
                    svpt_a[act_global[is_a_srv]] += 1
                if np.any(~is_a_srv):
                    svpt_b[act_global[~is_a_srv]] += 1

                p_pt = np.where(is_a_srv, p_spw_a, 1.0 - p_spw_b)
                a_wins_pt = rng.random(act_local.size) < p_pt
                tb_a[act_local] += a_wins_pt
                tb_b[act_local] += ~a_wins_pt
                pt_num += 1

            tb_a_won = tb_a > tb_b
            g_a[tb_idx] += tb_a_won
            g_b[tb_idx] += ~tb_a_won
            total_games[tb_idx] += 1
            # Player who received first in the tiebreak serves first in the next set
            cur_server[tb_idx] = 1 - tb_first

        sets_a[active_match] += (g_a[active_match] > g_b[active_match]).astype(np.int8)
        sets_b[active_match] += (g_b[active_match] > g_a[active_match]).astype(np.int8)

    return Bo3SimulationResult(
        svpt_a=svpt_a,
        svpt_b=svpt_b,
        a_won=(sets_a > sets_b),
        n_sets=(sets_a + sets_b).astype(np.int8),
        total_games=total_games,
    )


def simulate_bo3_matches(
    p_spw_a: float,
    p_spw_b: float,
    n_paths: int = 25_000,
    seed: int = 42,
    spw_day_std: float = 0.0,
    min_prob: float = 0.35,
    max_prob: float = 0.85,
) -> Bo3SimulationResult:
    """Simulate ``n_paths`` Best-of-3 matches in vectorized NumPy.

    When ``spw_day_std > 0``, integrates over 9 stratified normal match-day form shocks
    ``(+z * spw_day_std, -z * spw_day_std)`` so simulated 3-set rates and total service
    points reflect real-world day-to-day match dispersion.
    """
    if spw_day_std <= 0.0:
        return _simulate_bo3_fixed(p_spw_a, p_spw_b, n_paths=n_paths, seed=seed)
    if n_paths < 1:
        raise ValueError(f"n_paths must be >= 1, got {n_paths}")

    n_strata = len(_DAY_SHOCK_QUANTILES)
    base_count = n_paths // n_strata
    remainder = n_paths % n_strata

    parts: list[Bo3SimulationResult] = []
    for idx_q, z in enumerate(_DAY_SHOCK_QUANTILES):
        k_paths = base_count + (1 if idx_q < remainder else 0)
        if k_paths <= 0:
            continue
        pa_q = min(max_prob, max(min_prob, float(p_spw_a) + float(z) * spw_day_std))
        pb_q = min(max_prob, max(min_prob, float(p_spw_b) - float(z) * spw_day_std))
        parts.append(_simulate_bo3_fixed(pa_q, pb_q, n_paths=k_paths, seed=seed + idx_q * 7919))

    return Bo3SimulationResult(
        svpt_a=np.concatenate([p.svpt_a for p in parts]),
        svpt_b=np.concatenate([p.svpt_b for p in parts]),
        a_won=np.concatenate([p.a_won for p in parts]),
        n_sets=np.concatenate([p.n_sets for p in parts]),
        total_games=np.concatenate([p.total_games for p in parts]),
    )

"""Out-of-time multi-year and same-tournament Court/Tournament Speed Index tracker."""

import re

from tennis_fair_pricer.features.rates import _DecayedAccumulator

_DEFAULT_COURT_SPEED: dict[tuple[str, str], tuple[float, float, float]] = {
    ("ATP", "Hard"): (0.085, 0.037, 0.650),
    ("ATP", "Clay"): (0.054, 0.034, 0.625),
    ("ATP", "Grass"): (0.100, 0.039, 0.668),
    ("WTA", "Hard"): (0.041, 0.053, 0.581),
    ("WTA", "Clay"): (0.030, 0.049, 0.563),
    ("WTA", "Grass"): (0.048, 0.049, 0.596),
}


def _normalize_tourney_name(name: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")
    return cleaned or "unknown"


class CourtSpeedTracker:
    """Tracks out-of-time tournament speed across prior editions and earlier current rounds.

    Historical tournament averages are keyed by ``(tour, norm_tourney_name, surface)`` so a
    tournament switching surface never leaks old-surface speed. Prior seasons are weighted
    exponentially by ``year_decay ** (current_year - prior_year)`` using strictly earlier
    seasons (``yr < current_year``), while earlier rounds of the active edition are tracked
    separately via ``(tour, tourney_id)``.
    """

    def __init__(
        self,
        prior_matches: int = 30,
        year_decay: float = 0.65,
        same_tourney_prior_matches: int = 15,
        env_half_life_days: float = 365.0,
    ) -> None:
        self.prior_matches = prior_matches
        self.year_decay = year_decay
        self.same_tourney_prior_matches = same_tourney_prior_matches
        self.env_half_life_days = env_half_life_days

        # (tour, surface, indoor) -> (ace_acc, df_acc, spw_acc)
        self._env_totals: dict[
            tuple[str, str, str],
            tuple[_DecayedAccumulator, _DecayedAccumulator, _DecayedAccumulator],
        ] = {}
        # (tour, norm_tourney_name, surface) -> {season_year: [ace, df, spw, resid, n]}
        self._hist_buckets: dict[tuple[str, str, str], dict[int, list[float]]] = {}
        # (tour, tourney_id) -> [ace_sum, df_sum, spw_sum, resid_sum, count]
        self._same_tourney: dict[tuple[str, str], list[float]] = {}

    def _get_env_baseline(
        self, tour: str, surface: str, indoor: str, match_ordinal: int
    ) -> tuple[float, float, float]:
        ace0, df0, spw0 = _DEFAULT_COURT_SPEED.get(
            (tour, surface),
            _DEFAULT_COURT_SPEED.get((tour, "Hard"), (0.065, 0.045, 0.615)),
        )
        bucket = self._env_totals.get((tour, surface, indoor))
        if bucket is None:
            return ace0, df0, spw0

        w = 5.0
        hl = self.env_half_life_days
        d_ace, n_ace = bucket[0].decayed_totals(match_ordinal, hl)
        d_df, n_df = bucket[1].decayed_totals(match_ordinal, hl)
        d_spw, n_spw = bucket[2].decayed_totals(match_ordinal, hl)
        return (
            (d_ace + w * ace0) / (n_ace + w),
            (d_df + w * df0) / (n_df + w),
            (d_spw + w * spw0) / (n_spw + w),
        )

    def get_pre_match(
        self,
        tour: str,
        tourney_id: str,
        tourney_name: str,
        surface: str,
        indoor: str,
        season_year: int,
        match_ordinal: int | None = None,
    ) -> dict[str, float]:
        """Return pre-match historical and same-tournament court speed indicators."""
        eff_ord = match_ordinal if match_ordinal is not None else int(season_year * 365.25)
        base_ace, base_df, base_spw = self._get_env_baseline(tour, surface, indoor, eff_ord)
        hist_key = (tour, _normalize_tourney_name(tourney_name), surface)
        year_map = self._hist_buckets.get(hist_key)

        w_ace = 0.0
        w_df = 0.0
        w_spw = 0.0
        w_resid = 0.0
        w_n = 0.0

        if year_map is not None:
            for yr, vals in year_map.items():
                if yr >= season_year:
                    continue
                weight = self.year_decay ** (season_year - yr)
                w_ace += weight * vals[0]
                w_df += weight * vals[1]
                w_spw += weight * vals[2]
                w_resid += weight * vals[3]
                w_n += weight * vals[4]

        p_m = float(self.prior_matches)
        hist_ace = (w_ace + p_m * base_ace) / (w_n + p_m)
        hist_df = (w_df + p_m * base_df) / (w_n + p_m)
        hist_spw = (w_spw + p_m * base_spw) / (w_n + p_m)
        hist_ace_resid = w_resid / (w_n + p_m)

        same_vals = self._same_tourney.get((tour, tourney_id))
        s_p = float(self.same_tourney_prior_matches)
        if same_vals is None or same_vals[4] <= 0.0:
            same_n = 0.0
            same_ace = hist_ace
            same_df = hist_df
            same_spw = hist_spw
            same_resid = hist_ace_resid
        else:
            same_n = same_vals[4]
            same_ace = (same_vals[0] + s_p * hist_ace) / (same_n + s_p)
            same_df = (same_vals[1] + s_p * hist_df) / (same_n + s_p)
            same_spw = (same_vals[2] + s_p * hist_spw) / (same_n + s_p)
            same_resid = (same_vals[3] + s_p * hist_ace_resid) / (same_n + s_p)

        return {
            "tourney_hist_ace_rate": hist_ace,
            "tourney_hist_df_rate": hist_df,
            "tourney_hist_spw_rate": hist_spw,
            "tourney_hist_ace_residual": hist_ace_resid,
            "tourney_hist_eff_matches": w_n,
            "same_tourney_prior_matches": same_n,
            "same_tourney_ace_rate": same_ace,
            "same_tourney_df_rate": same_df,
            "same_tourney_spw_rate": same_spw,
            "same_tourney_ace_residual": same_resid,
        }

    def update(
        self,
        tour: str,
        tourney_id: str,
        tourney_name: str,
        surface: str,
        indoor: str,
        season_year: int,
        match_ace_rate: float,
        match_df_rate: float,
        match_spw_rate: float,
        expected_match_ace_rate: float,
        match_ordinal: int | None = None,
    ) -> None:
        """Update online environment baseline, season bucket, and same-tournament state."""
        eff_ord = match_ordinal if match_ordinal is not None else int(season_year * 365.25)
        env_key = (tour, surface, indoor)
        env_bucket = self._env_totals.get(env_key)
        if env_bucket is None:
            env_bucket = (_DecayedAccumulator(), _DecayedAccumulator(), _DecayedAccumulator())
            self._env_totals[env_key] = env_bucket
        hl = self.env_half_life_days
        env_bucket[0].update(eff_ord, hl, match_ace_rate, 1.0)
        env_bucket[1].update(eff_ord, hl, match_df_rate, 1.0)
        env_bucket[2].update(eff_ord, hl, match_spw_rate, 1.0)

        ace_resid = match_ace_rate - expected_match_ace_rate

        hist_key = (tour, _normalize_tourney_name(tourney_name), surface)
        year_map = self._hist_buckets.setdefault(hist_key, {})
        yr_bucket = year_map.get(season_year)
        if yr_bucket is None:
            yr_bucket = [0.0, 0.0, 0.0, 0.0, 0.0]
            year_map[season_year] = yr_bucket
        yr_bucket[0] += match_ace_rate
        yr_bucket[1] += match_df_rate
        yr_bucket[2] += match_spw_rate
        yr_bucket[3] += ace_resid
        yr_bucket[4] += 1.0

        same_key = (tour, tourney_id)
        same_bucket = self._same_tourney.get(same_key)
        if same_bucket is None:
            same_bucket = [0.0, 0.0, 0.0, 0.0, 0.0]
            self._same_tourney[same_key] = same_bucket
        same_bucket[0] += match_ace_rate
        same_bucket[1] += match_df_rate
        same_bucket[2] += match_spw_rate
        same_bucket[3] += ace_resid
        same_bucket[4] += 1.0

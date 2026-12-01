"""Online multi-horizon EWMA serve/return rate tracker with Empirical Bayes shrinkage."""

import math
from collections import deque

_LN2 = math.log(2.0)

# Cold-start fallback priors per (tour, surface) used only as mild initial weight (300 svpt)
# before online match counts accumulate. Never uses future data.
_COLD_START_PRIORS: dict[tuple[str, str], dict[str, float]] = {
    ("ATP", "Hard"): {
        "ace_rate": 0.085,
        "df_rate": 0.037,
        "first_in_rate": 0.620,
        "first_won_rate": 0.730,
        "second_won_rate": 0.520,
        "df_per_2nd_serve": 0.097,
        "spw_rate": 0.650,
    },
    ("ATP", "Clay"): {
        "ace_rate": 0.054,
        "df_rate": 0.034,
        "first_in_rate": 0.630,
        "first_won_rate": 0.695,
        "second_won_rate": 0.505,
        "df_per_2nd_serve": 0.092,
        "spw_rate": 0.625,
    },
    ("ATP", "Grass"): {
        "ace_rate": 0.100,
        "df_rate": 0.039,
        "first_in_rate": 0.625,
        "first_won_rate": 0.750,
        "second_won_rate": 0.530,
        "df_per_2nd_serve": 0.104,
        "spw_rate": 0.668,
    },
    ("WTA", "Hard"): {
        "ace_rate": 0.041,
        "df_rate": 0.053,
        "first_in_rate": 0.620,
        "first_won_rate": 0.655,
        "second_won_rate": 0.460,
        "df_per_2nd_serve": 0.139,
        "spw_rate": 0.581,
    },
    ("WTA", "Clay"): {
        "ace_rate": 0.030,
        "df_rate": 0.049,
        "first_in_rate": 0.635,
        "first_won_rate": 0.625,
        "second_won_rate": 0.455,
        "df_per_2nd_serve": 0.134,
        "spw_rate": 0.563,
    },
    ("WTA", "Grass"): {
        "ace_rate": 0.048,
        "df_rate": 0.049,
        "first_in_rate": 0.625,
        "first_won_rate": 0.675,
        "second_won_rate": 0.465,
        "df_per_2nd_serve": 0.131,
        "spw_rate": 0.596,
    },
}

_DEFAULT_TOUR_PRIOR: dict[str, dict[str, float]] = {
    "ATP": _COLD_START_PRIORS[("ATP", "Hard")],
    "WTA": _COLD_START_PRIORS[("WTA", "Hard")],
}


class _DecayedAccumulator:
    """Memory-efficient continuous-time exponentially decayed ratio accumulator."""

    __slots__ = ("den", "last_ord", "num")

    def __init__(self) -> None:
        self.num: float = 0.0
        self.den: float = 0.0
        self.last_ord: int = -1

    def decayed_totals(self, cur_ord: int, half_life_days: float) -> tuple[float, float]:
        if self.last_ord < 0 or self.den <= 0.0:
            return 0.0, 0.0
        dt = cur_ord - self.last_ord
        if dt <= 0:
            return self.num, self.den
        decay = math.exp(-_LN2 * dt / half_life_days)
        return self.num * decay, self.den * decay

    def update(self, cur_ord: int, half_life_days: float, add_num: float, add_den: float) -> None:
        if add_den <= 0.0:
            return
        d_num, d_den = self.decayed_totals(cur_ord, half_life_days)
        self.num = d_num + add_num
        self.den = d_den + add_den
        self.last_ord = cur_ord


class _RateBank:
    """Collection of serve and return ratio accumulators for one horizon."""

    __slots__ = (
        "ace",
        "df",
        "df_2nd",
        "first_in",
        "first_won",
        "ret_2nd_won",
        "ret_ace",
        "ret_df",
        "ret_spw",
        "second_won",
        "spw",
    )

    def __init__(self) -> None:
        self.ace = _DecayedAccumulator()
        self.df = _DecayedAccumulator()
        self.first_in = _DecayedAccumulator()
        self.first_won = _DecayedAccumulator()
        self.second_won = _DecayedAccumulator()
        self.df_2nd = _DecayedAccumulator()
        self.spw = _DecayedAccumulator()
        self.ret_ace = _DecayedAccumulator()
        self.ret_df = _DecayedAccumulator()
        self.ret_spw = _DecayedAccumulator()
        self.ret_2nd_won = _DecayedAccumulator()

    def update(
        self,
        cur_ord: int,
        half_life_days: float,
        svpt: float,
        ace: float,
        df: float,
        first_in: float,
        first_won: float,
        second_won: float,
        opp_svpt: float,
        opp_ace: float,
        opp_df: float,
        opp_first_in: float,
        opp_first_won: float,
        opp_second_won: float,
    ) -> None:
        second_svpt = max(0.0, svpt - first_in)
        spw_pts = first_won + second_won
        self.ace.update(cur_ord, half_life_days, ace, svpt)
        self.df.update(cur_ord, half_life_days, df, svpt)
        self.first_in.update(cur_ord, half_life_days, first_in, svpt)
        self.first_won.update(cur_ord, half_life_days, first_won, first_in)
        self.second_won.update(cur_ord, half_life_days, second_won, second_svpt)
        self.df_2nd.update(cur_ord, half_life_days, df, second_svpt)
        self.spw.update(cur_ord, half_life_days, spw_pts, svpt)

        opp_second_svpt = max(0.0, opp_svpt - opp_first_in)
        opp_spw_pts = opp_first_won + opp_second_won
        ret_2nd_won_pts = max(0.0, opp_second_svpt - opp_second_won)
        self.ret_ace.update(cur_ord, half_life_days, opp_ace, opp_svpt)
        self.ret_df.update(cur_ord, half_life_days, opp_df, opp_svpt)
        self.ret_spw.update(cur_ord, half_life_days, opp_spw_pts, opp_svpt)
        self.ret_2nd_won.update(cur_ord, half_life_days, ret_2nd_won_pts, opp_second_svpt)


class _PlayerHistory:
    __slots__ = ("long", "med", "recent_matches", "short", "surf_med", "workload")

    def __init__(self, recent_window: int = 8) -> None:
        self.short = _RateBank()
        self.med = _RateBank()
        self.long = _RateBank()
        self.surf_med: dict[str, _RateBank] = {}
        self.workload: deque[tuple[int, float]] = deque()
        # Rolling buffer of last N matches:
        # (svpt, ace, df, first_in, second_svpt, spw_pts, opp_svpt, opp_ace, opp_df, opp_spw_pts)
        self.recent_matches: deque[
            tuple[float, float, float, float, float, float, float, float, float, float]
        ] = deque(maxlen=recent_window)


class PlayerRateTracker:
    """Tracks multi-horizon serve/return rates and Empirical Bayes shrunk priors."""

    def __init__(
        self,
        short_half_life_days: float = 28.0,
        med_half_life_days: float = 180.0,
        long_half_life_days: float = 540.0,
        prior_strength_svpt: float = 300.0,
        short_prior_strength_svpt: float = 120.0,
        recent_matches_window: int = 8,
        recent_prior_strength_svpt: float = 100.0,
    ) -> None:
        self.short_half_life_days = short_half_life_days
        self.med_half_life_days = med_half_life_days
        self.long_half_life_days = long_half_life_days
        self.prior_strength_svpt = prior_strength_svpt
        self.short_prior_strength_svpt = short_prior_strength_svpt
        self.recent_matches_window = recent_matches_window
        self.recent_prior_strength_svpt = recent_prior_strength_svpt

        self._players: dict[tuple[str, str], _PlayerHistory] = {}
        # Online (tour, surface) running sums [num, den] for zero-leakage priors
        self._tour_surf_totals: dict[tuple[str, str], dict[str, list[float]]] = {}

    def _init_baseline_bucket(self, tour: str, surface: str) -> dict[str, list[float]]:
        seed = _COLD_START_PRIORS.get(
            (tour, surface), _DEFAULT_TOUR_PRIOR.get(tour, _DEFAULT_TOUR_PRIOR["ATP"])
        )
        w = self.prior_strength_svpt
        first_in_w = w * seed["first_in_rate"]
        second_svpt_w = w * (1.0 - seed["first_in_rate"])
        return {
            "ace_rate": [w * seed["ace_rate"], w],
            "df_rate": [w * seed["df_rate"], w],
            "first_in_rate": [first_in_w, w],
            "first_won_rate": [first_in_w * seed["first_won_rate"], first_in_w],
            "second_won_rate": [second_svpt_w * seed["second_won_rate"], second_svpt_w],
            "df_per_2nd_serve": [second_svpt_w * seed["df_per_2nd_serve"], second_svpt_w],
            "spw_rate": [w * seed["spw_rate"], w],
            "ret_ace_against_rate": [w * seed["ace_rate"], w],
            "ret_df_against_rate": [w * seed["df_rate"], w],
            "ret_spw_against_rate": [w * seed["spw_rate"], w],
            "ret_2nd_won_rate": [second_svpt_w * (1.0 - seed["second_won_rate"]), second_svpt_w],
        }

    def get_tour_surface_baseline(self, tour: str, surface: str) -> dict[str, float]:
        """Return strictly online (tour, surface) empirical baseline rates."""
        bucket = self._tour_surf_totals.get((tour, surface))
        if bucket is None:
            bucket = self._init_baseline_bucket(tour, surface)
            self._tour_surf_totals[(tour, surface)] = bucket
        return {k: num / den for k, (num, den) in bucket.items()}

    @staticmethod
    def _shrink(
        acc: _DecayedAccumulator | None,
        cur_ord: int,
        half_life_days: float,
        prior_rate: float,
        prior_strength: float,
    ) -> tuple[float, float]:
        if acc is None:
            return prior_rate, 0.0
        d_num, d_den = acc.decayed_totals(cur_ord, half_life_days)
        shrunk = (d_num + prior_strength * prior_rate) / (d_den + prior_strength)
        return shrunk, d_den

    def _get_player(self, tour: str, player_id: str) -> _PlayerHistory:
        key = (tour, player_id)
        hist = self._players.get(key)
        if hist is None:
            hist = _PlayerHistory(self.recent_matches_window)
            self._players[key] = hist
        return hist

    def get_pre_match(
        self,
        tour: str,
        player_id: str,
        surface: str,
        match_ordinal: int,
    ) -> dict[str, float]:
        """Extract all multi-horizon, surface-shrunk, and momentum serve/return features."""
        base = self.get_tour_surface_baseline(tour, surface)
        hist = self._players.get((tour, player_id))

        if hist is None:
            return {
                "ace_rate_short": base["ace_rate"],
                "ace_rate_med": base["ace_rate"],
                "ace_rate_long": base["ace_rate"],
                "ace_rate_surf": base["ace_rate"],
                "df_rate_short": base["df_rate"],
                "df_rate_med": base["df_rate"],
                "df_rate_long": base["df_rate"],
                "df_rate_surf": base["df_rate"],
                "df_per_2nd_serve_short": base["df_per_2nd_serve"],
                "df_per_2nd_serve_med": base["df_per_2nd_serve"],
                "first_in_rate_short": base["first_in_rate"],
                "first_in_rate_med": base["first_in_rate"],
                "first_in_rate_surf": base["first_in_rate"],
                "first_won_rate_med": base["first_won_rate"],
                "first_won_rate_surf": base["first_won_rate"],
                "second_won_rate_med": base["second_won_rate"],
                "second_won_rate_surf": base["second_won_rate"],
                "spw_rate_short": base["spw_rate"],
                "spw_rate_med": base["spw_rate"],
                "spw_rate_long": base["spw_rate"],
                "spw_rate_surf": base["spw_rate"],
                "ret_ace_against_short": base["ret_ace_against_rate"],
                "ret_ace_against_med": base["ret_ace_against_rate"],
                "ret_ace_against_long": base["ret_ace_against_rate"],
                "ret_ace_against_surf": base["ret_ace_against_rate"],
                "ret_df_against_short": base["ret_df_against_rate"],
                "ret_df_against_med": base["ret_df_against_rate"],
                "ret_df_against_surf": base["ret_df_against_rate"],
                "ret_spw_against_short": base["ret_spw_against_rate"],
                "ret_spw_against_med": base["ret_spw_against_rate"],
                "ret_spw_against_long": base["ret_spw_against_rate"],
                "ret_spw_against_surf": base["ret_spw_against_rate"],
                "ret_2nd_won_med": base["ret_2nd_won_rate"],
                "ace_rate_last_n": base["ace_rate"],
                "df_rate_last_n": base["df_rate"],
                "df_per_2nd_serve_last_n": base["df_per_2nd_serve"],
                "first_in_rate_last_n": base["first_in_rate"],
                "spw_rate_last_n": base["spw_rate"],
                "ret_ace_against_last_n": base["ret_ace_against_rate"],
                "ret_df_against_last_n": base["ret_df_against_rate"],
                "ret_spw_against_last_n": base["ret_spw_against_rate"],
                "ace_recent_momentum": 0.0,
                "df_recent_momentum": 0.0,
                "spw_recent_momentum": 0.0,
                "first_in_recent_momentum": 0.0,
                "ace_last_n_momentum": 0.0,
                "df_last_n_momentum": 0.0,
                "spw_last_n_momentum": 0.0,
                "serve_svpt_eff_med": 0.0,
                "ret_svpt_eff_med": 0.0,
                "matches_last_14d": 0.0,
                "svpt_last_7d": 0.0,
            }

        p_str = self.prior_strength_svpt
        p_short = self.short_prior_strength_svpt
        hl_s = self.short_half_life_days
        hl_m = self.med_half_life_days
        hl_l = self.long_half_life_days
        surf_bank = hist.surf_med.get(surface)

        def s_long(acc: _DecayedAccumulator, prior: float) -> float:
            return self._shrink(acc, match_ordinal, hl_l, prior, p_str)[0]

        def s_med(
            acc: _DecayedAccumulator, prior: float, strength: float = p_str
        ) -> tuple[float, float]:
            return self._shrink(acc, match_ordinal, hl_m, prior, strength)

        def s_surf(acc: _DecayedAccumulator | None, prior: float, strength: float = p_str) -> float:
            return self._shrink(acc, match_ordinal, hl_m, prior, strength)[0]

        def s_short(acc: _DecayedAccumulator, prior: float, strength: float = p_short) -> float:
            return self._shrink(acc, match_ordinal, hl_s, prior, strength)[0]

        # Level 1: Shrink medium & long overall rates toward online (tour, surface) baseline
        ace_long = s_long(hist.long.ace, base["ace_rate"])
        ace_med, svpt_eff_med = s_med(hist.med.ace, base["ace_rate"])

        df_long = s_long(hist.long.df, base["df_rate"])
        df_med, _ = s_med(hist.med.df, base["df_rate"])

        first_in_med, _ = s_med(hist.med.first_in, base["first_in_rate"])
        first_won_med, _ = s_med(hist.med.first_won, base["first_won_rate"], p_str * 0.62)
        second_won_med, _ = s_med(hist.med.second_won, base["second_won_rate"], p_str * 0.38)
        df_2nd_med, _ = s_med(hist.med.df_2nd, base["df_per_2nd_serve"], p_str * 0.38)

        spw_long = s_long(hist.long.spw, base["spw_rate"])
        spw_med, _ = s_med(hist.med.spw, base["spw_rate"])

        ret_ace_long = s_long(hist.long.ret_ace, base["ret_ace_against_rate"])
        ret_ace_med, ret_eff_med = s_med(hist.med.ret_ace, base["ret_ace_against_rate"])

        ret_df_med, _ = s_med(hist.med.ret_df, base["ret_df_against_rate"])
        ret_spw_long = s_long(hist.long.ret_spw, base["ret_spw_against_rate"])
        ret_spw_med, _ = s_med(hist.med.ret_spw, base["ret_spw_against_rate"])
        ret_2nd_won_med, _ = s_med(hist.med.ret_2nd_won, base["ret_2nd_won_rate"], p_str * 0.38)

        # Level 2a: Shrink surface-specific medium rates toward the player's own shrunk overall rate
        ace_surf = s_surf(surf_bank.ace if surf_bank else None, ace_med)
        df_surf = s_surf(surf_bank.df if surf_bank else None, df_med)
        first_in_surf = s_surf(surf_bank.first_in if surf_bank else None, first_in_med)
        first_won_surf = s_surf(
            surf_bank.first_won if surf_bank else None, first_won_med, p_str * 0.62
        )
        second_won_surf = s_surf(
            surf_bank.second_won if surf_bank else None, second_won_med, p_str * 0.38
        )
        spw_surf = s_surf(surf_bank.spw if surf_bank else None, spw_med)
        ret_ace_surf = s_surf(surf_bank.ret_ace if surf_bank else None, ret_ace_med)
        ret_df_surf = s_surf(surf_bank.ret_df if surf_bank else None, ret_df_med)
        ret_spw_surf = s_surf(surf_bank.ret_spw if surf_bank else None, ret_spw_med)

        # Level 2b: Shrink short-term (28d) rates toward the player's own shrunk medium rate
        ace_short = s_short(hist.short.ace, ace_med)
        df_short = s_short(hist.short.df, df_med)
        df_2nd_short = s_short(hist.short.df_2nd, df_2nd_med, p_short * 0.38)
        first_in_short = s_short(hist.short.first_in, first_in_med)
        spw_short = s_short(hist.short.spw, spw_med)
        ret_ace_short = s_short(hist.short.ret_ace, ret_ace_med)
        ret_df_short = s_short(hist.short.ret_df, ret_df_med)
        ret_spw_short = s_short(hist.short.ret_spw, ret_spw_med)

        # Level 2c: Calendar-gap-invariant rolling last-N-matches form shrunk toward medium rate
        rec_svpt = 0.0
        rec_ace = 0.0
        rec_df = 0.0
        rec_first_in = 0.0
        rec_second_svpt = 0.0
        rec_spw_pts = 0.0
        rec_opp_svpt = 0.0
        rec_opp_ace = 0.0
        rec_opp_df = 0.0
        rec_opp_spw_pts = 0.0
        for row in hist.recent_matches:
            rec_svpt += row[0]
            rec_ace += row[1]
            rec_df += row[2]
            rec_first_in += row[3]
            rec_second_svpt += row[4]
            rec_spw_pts += row[5]
            rec_opp_svpt += row[6]
            rec_opp_ace += row[7]
            rec_opp_df += row[8]
            rec_opp_spw_pts += row[9]

        p_rec = self.recent_prior_strength_svpt
        p_rec_2nd = p_rec * 0.38
        ace_last_n = (rec_ace + p_rec * ace_med) / (rec_svpt + p_rec)
        df_last_n = (rec_df + p_rec * df_med) / (rec_svpt + p_rec)
        df_2nd_last_n = (rec_df + p_rec_2nd * df_2nd_med) / (rec_second_svpt + p_rec_2nd)
        first_in_last_n = (rec_first_in + p_rec * first_in_med) / (rec_svpt + p_rec)
        spw_last_n = (rec_spw_pts + p_rec * spw_med) / (rec_svpt + p_rec)
        ret_ace_last_n = (rec_opp_ace + p_rec * ret_ace_med) / (rec_opp_svpt + p_rec)
        ret_df_last_n = (rec_opp_df + p_rec * ret_df_med) / (rec_opp_svpt + p_rec)
        ret_spw_last_n = (rec_opp_spw_pts + p_rec * ret_spw_med) / (rec_opp_svpt + p_rec)

        # Workload / fatigue strictly prior to match_ordinal
        while hist.workload and (match_ordinal - hist.workload[0][0]) > 14:
            hist.workload.popleft()
        matches_14d = float(len(hist.workload))
        svpt_7d = float(sum(s for d, s in hist.workload if (match_ordinal - d) <= 7))

        return {
            "ace_rate_short": ace_short,
            "ace_rate_med": ace_med,
            "ace_rate_long": ace_long,
            "ace_rate_surf": ace_surf,
            "df_rate_short": df_short,
            "df_rate_med": df_med,
            "df_rate_long": df_long,
            "df_rate_surf": df_surf,
            "df_per_2nd_serve_short": df_2nd_short,
            "df_per_2nd_serve_med": df_2nd_med,
            "first_in_rate_short": first_in_short,
            "first_in_rate_med": first_in_med,
            "first_in_rate_surf": first_in_surf,
            "first_won_rate_med": first_won_med,
            "first_won_rate_surf": first_won_surf,
            "second_won_rate_med": second_won_med,
            "second_won_rate_surf": second_won_surf,
            "spw_rate_short": spw_short,
            "spw_rate_med": spw_med,
            "spw_rate_long": spw_long,
            "spw_rate_surf": spw_surf,
            "ret_ace_against_short": ret_ace_short,
            "ret_ace_against_med": ret_ace_med,
            "ret_ace_against_long": ret_ace_long,
            "ret_ace_against_surf": ret_ace_surf,
            "ret_df_against_short": ret_df_short,
            "ret_df_against_med": ret_df_med,
            "ret_df_against_surf": ret_df_surf,
            "ret_spw_against_short": ret_spw_short,
            "ret_spw_against_med": ret_spw_med,
            "ret_spw_against_long": ret_spw_long,
            "ret_spw_against_surf": ret_spw_surf,
            "ret_2nd_won_med": ret_2nd_won_med,
            "ace_rate_last_n": ace_last_n,
            "df_rate_last_n": df_last_n,
            "df_per_2nd_serve_last_n": df_2nd_last_n,
            "first_in_rate_last_n": first_in_last_n,
            "spw_rate_last_n": spw_last_n,
            "ret_ace_against_last_n": ret_ace_last_n,
            "ret_df_against_last_n": ret_df_last_n,
            "ret_spw_against_last_n": ret_spw_last_n,
            "ace_recent_momentum": ace_short - ace_med,
            "df_recent_momentum": df_short - df_med,
            "spw_recent_momentum": spw_short - spw_med,
            "first_in_recent_momentum": first_in_short - first_in_med,
            "ace_last_n_momentum": ace_last_n - ace_med,
            "df_last_n_momentum": df_last_n - df_med,
            "spw_last_n_momentum": spw_last_n - spw_med,
            "serve_svpt_eff_med": svpt_eff_med,
            "ret_svpt_eff_med": ret_eff_med,
            "matches_last_14d": matches_14d,
            "svpt_last_7d": svpt_7d,
        }

    def _update_single_side(
        self,
        tour: str,
        player_id: str,
        surface: str,
        match_ordinal: int,
        svpt: float,
        ace: float,
        df: float,
        first_in: float,
        first_won: float,
        second_won: float,
        opp_svpt: float,
        opp_ace: float,
        opp_df: float,
        opp_first_in: float,
        opp_first_won: float,
        opp_second_won: float,
    ) -> None:
        hist = self._get_player(tour, player_id)
        for bank, hl in (
            (hist.short, self.short_half_life_days),
            (hist.med, self.med_half_life_days),
            (hist.long, self.long_half_life_days),
        ):
            bank.update(
                cur_ord=match_ordinal,
                half_life_days=hl,
                svpt=svpt,
                ace=ace,
                df=df,
                first_in=first_in,
                first_won=first_won,
                second_won=second_won,
                opp_svpt=opp_svpt,
                opp_ace=opp_ace,
                opp_df=opp_df,
                opp_first_in=opp_first_in,
                opp_first_won=opp_first_won,
                opp_second_won=opp_second_won,
            )

        if surface and surface != "Unknown":
            s_bank = hist.surf_med.get(surface)
            if s_bank is None:
                s_bank = _RateBank()
                hist.surf_med[surface] = s_bank
            s_bank.update(
                cur_ord=match_ordinal,
                half_life_days=self.med_half_life_days,
                svpt=svpt,
                ace=ace,
                df=df,
                first_in=first_in,
                first_won=first_won,
                second_won=second_won,
                opp_svpt=opp_svpt,
                opp_ace=opp_ace,
                opp_df=opp_df,
                opp_first_in=opp_first_in,
                opp_first_won=opp_first_won,
                opp_second_won=opp_second_won,
            )

        second_svpt = max(0.0, svpt - first_in)
        opp_second_svpt = max(0.0, opp_svpt - opp_first_in)
        spw_pts = first_won + second_won
        opp_spw_pts = opp_first_won + opp_second_won

        hist.workload.append((match_ordinal, svpt))
        if svpt > 0.0:
            hist.recent_matches.append(
                (
                    svpt,
                    ace,
                    df,
                    first_in,
                    second_svpt,
                    spw_pts,
                    opp_svpt,
                    opp_ace,
                    opp_df,
                    opp_spw_pts,
                )
            )

        bucket = self._tour_surf_totals.get((tour, surface))
        if bucket is None:
            bucket = self._init_baseline_bucket(tour, surface)
            self._tour_surf_totals[(tour, surface)] = bucket

        bucket["ace_rate"][0] += ace
        bucket["ace_rate"][1] += svpt
        bucket["df_rate"][0] += df
        bucket["df_rate"][1] += svpt
        bucket["first_in_rate"][0] += first_in
        bucket["first_in_rate"][1] += svpt
        bucket["first_won_rate"][0] += first_won
        bucket["first_won_rate"][1] += first_in
        bucket["second_won_rate"][0] += second_won
        bucket["second_won_rate"][1] += second_svpt
        bucket["df_per_2nd_serve"][0] += df
        bucket["df_per_2nd_serve"][1] += second_svpt
        bucket["spw_rate"][0] += spw_pts
        bucket["spw_rate"][1] += svpt

        bucket["ret_ace_against_rate"][0] += opp_ace
        bucket["ret_ace_against_rate"][1] += opp_svpt
        bucket["ret_df_against_rate"][0] += opp_df
        bucket["ret_df_against_rate"][1] += opp_svpt
        bucket["ret_spw_against_rate"][0] += opp_spw_pts
        bucket["ret_spw_against_rate"][1] += opp_svpt
        bucket["ret_2nd_won_rate"][0] += max(0.0, opp_second_svpt - opp_second_won)
        bucket["ret_2nd_won_rate"][1] += opp_second_svpt

    def update_match(
        self,
        tour: str,
        surface: str,
        match_ordinal: int,
        w_id: str,
        l_id: str,
        w_svpt: float,
        w_ace: float,
        w_df: float,
        w_1st_in: float,
        w_1st_won: float,
        w_2nd_won: float,
        l_svpt: float,
        l_ace: float,
        l_df: float,
        l_1st_in: float,
        l_1st_won: float,
        l_2nd_won: float,
    ) -> None:
        """Update both players' serve/return histories and online baseline after a match."""
        self._update_single_side(
            tour=tour,
            player_id=w_id,
            surface=surface,
            match_ordinal=match_ordinal,
            svpt=w_svpt,
            ace=w_ace,
            df=w_df,
            first_in=w_1st_in,
            first_won=w_1st_won,
            second_won=w_2nd_won,
            opp_svpt=l_svpt,
            opp_ace=l_ace,
            opp_df=l_df,
            opp_first_in=l_1st_in,
            opp_first_won=l_1st_won,
            opp_second_won=l_2nd_won,
        )
        self._update_single_side(
            tour=tour,
            player_id=l_id,
            surface=surface,
            match_ordinal=match_ordinal,
            svpt=l_svpt,
            ace=l_ace,
            df=l_df,
            first_in=l_1st_in,
            first_won=l_1st_won,
            second_won=l_2nd_won,
            opp_svpt=w_svpt,
            opp_ace=w_ace,
            opp_df=w_df,
            opp_first_in=w_1st_in,
            opp_first_won=w_1st_won,
            opp_second_won=w_2nd_won,
        )

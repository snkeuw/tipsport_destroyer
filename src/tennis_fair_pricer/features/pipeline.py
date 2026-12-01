"""Chronological leak-free feature pipeline with deterministic A/B target symmetrization."""

import hashlib
import math
from pathlib import Path
from typing import Any

import pandas as pd

from tennis_fair_pricer.config import FeaturesConfig
from tennis_fair_pricer.features.court_speed import CourtSpeedTracker
from tennis_fair_pricer.features.elo import EloTracker
from tennis_fair_pricer.features.rates import PlayerRateTracker

FEATURES_PARQUET_NAME = "features_match.parquet"


def _logit(prob: float, eps: float = 1e-4) -> float:
    p = min(1.0 - eps, max(eps, float(prob)))
    return math.log(p / (1.0 - p))


def _inv_logit(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _deterministic_swap(match_id: str) -> bool:
    """Return a deterministic 50/50 side orientation derived solely from ``match_id``."""
    digest = hashlib.blake2b(match_id.encode("utf-8"), digest_size=8).digest()
    return (int.from_bytes(digest, "big") & 1) == 1


def _safe_float(val: object) -> float:
    if val is None or pd.isna(val):
        return float("nan")
    return float(val)


def _safe_log_rank(val: object) -> float:
    num = _safe_float(val)
    if math.isnan(num) or num <= 0.0:
        return float("nan")
    return math.log1p(num)


def _matchup_interaction(
    srv_rates: dict[str, float],
    ret_rates: dict[str, float],
    base: dict[str, float],
) -> dict[str, float]:
    base_ace = max(base["ace_rate"], 1e-4)
    base_df = max(base["df_rate"], 1e-4)
    base_spw = max(base["spw_rate"], 1e-4)

    ace_mult = (srv_rates["ace_rate_surf"] * ret_rates["ret_ace_against_surf"]) / base_ace
    ace_logodds = (
        _logit(srv_rates["ace_rate_surf"])
        + _logit(ret_rates["ret_ace_against_surf"])
        - _logit(base_ace)
    )
    ace_short_logodds = (
        _logit(srv_rates["ace_rate_short"])
        + _logit(ret_rates["ret_ace_against_short"])
        - _logit(base_ace)
    )
    ace_last_n_logodds = (
        _logit(srv_rates["ace_rate_last_n"])
        + _logit(ret_rates["ret_ace_against_last_n"])
        - _logit(base_ace)
    )

    df_mult = (srv_rates["df_rate_surf"] * ret_rates["ret_df_against_surf"]) / base_df
    df_logodds = (
        _logit(srv_rates["df_rate_surf"])
        + _logit(ret_rates["ret_df_against_surf"])
        - _logit(base_df)
    )
    df_short_logodds = (
        _logit(srv_rates["df_rate_short"])
        + _logit(ret_rates["ret_df_against_short"])
        - _logit(base_df)
    )
    df_last_n_logodds = (
        _logit(srv_rates["df_rate_last_n"])
        + _logit(ret_rates["ret_df_against_last_n"])
        - _logit(base_df)
    )

    spw_logodds = (
        _logit(srv_rates["spw_rate_surf"])
        + _logit(ret_rates["ret_spw_against_surf"])
        - _logit(base_spw)
    )
    spw_last_n_logodds = (
        _logit(srv_rates["spw_rate_last_n"])
        + _logit(ret_rates["ret_spw_against_last_n"])
        - _logit(base_spw)
    )

    return {
        "ace_matchup_mult": ace_mult,
        "ace_matchup_logodds": ace_logodds,
        "ace_short_matchup_logodds": ace_short_logodds,
        "ace_last_n_matchup_logodds": ace_last_n_logodds,
        "df_matchup_mult": df_mult,
        "df_matchup_logodds": df_logodds,
        "df_short_matchup_logodds": df_short_logodds,
        "df_last_n_matchup_logodds": df_last_n_logodds,
        "spw_matchup_logodds": spw_logodds,
        "spw_last_n_matchup_logodds": spw_last_n_logodds,
        "expected_ace_rate_prior": _inv_logit(ace_logodds),
    }


def build_feature_table(
    silver_df: pd.DataFrame,
    cfg: FeaturesConfig,
) -> pd.DataFrame:
    """Build a strictly chronological, target-symmetrized match feature table.

    Every pre-match feature for row ``i`` is extracted strictly before online Elo,
    player rate, and court speed states are updated with row ``i``.
    """
    if silver_df.empty:
        return pd.DataFrame()

    ordered = silver_df.sort_values(
        ["tourney_date", "tourney_id", "round_order", "match_num", "tour"],
        kind="mergesort",
    ).reset_index(drop=True)

    elo_tracker = EloTracker(
        initial_elo=cfg.elo_initial,
        k_base=cfg.elo_k_base,
        surface_weight=cfg.elo_surface_weight,
    )
    rate_tracker = PlayerRateTracker(
        short_half_life_days=cfg.ewma_short_half_life_days,
        med_half_life_days=cfg.ewma_half_life_days,
        long_half_life_days=cfg.ewma_long_half_life_days,
        prior_strength_svpt=cfg.eb_prior_strength_svpt,
        short_prior_strength_svpt=cfg.eb_short_prior_strength_svpt,
        recent_matches_window=cfg.recent_matches_window,
        recent_prior_strength_svpt=cfg.eb_recent_prior_strength_svpt,
    )
    court_tracker = CourtSpeedTracker(
        prior_matches=cfg.court_speed_prior_matches,
        year_decay=cfg.court_speed_year_decay,
        same_tourney_prior_matches=cfg.same_tourney_prior_matches,
    )

    rows: list[dict[str, Any]] = []

    for rec in ordered.itertuples(index=False):
        match_id = str(rec.match_id)
        tour = str(rec.tour)
        tourney_id = str(rec.tourney_id)
        tourney_name = str(rec.tourney_name)
        surface = str(rec.surface)
        indoor = str(rec.indoor)
        season_year = int(rec.season_year)
        match_ordinal = rec.tourney_date.toordinal()
        w_id = str(rec.winner_id)
        l_id = str(rec.loser_id)

        # 1. Extract strictly pre-match state before any update
        w_elo = elo_tracker.get_pre_match(tour, w_id, surface, match_ordinal)
        l_elo = elo_tracker.get_pre_match(tour, l_id, surface, match_ordinal)

        w_rates = rate_tracker.get_pre_match(tour, w_id, surface, match_ordinal)
        l_rates = rate_tracker.get_pre_match(tour, l_id, surface, match_ordinal)
        base = rate_tracker.get_tour_surface_baseline(tour, surface)

        court = court_tracker.get_pre_match(
            tour=tour,
            tourney_id=tourney_id,
            tourney_name=tourney_name,
            surface=surface,
            indoor=indoor,
            season_year=season_year,
        )

        w_vs_l = _matchup_interaction(w_rates, l_rates, base)
        l_vs_w = _matchup_interaction(l_rates, w_rates, base)

        # 2. Symmetrize winner/loser into Player A vs Player B
        swap = _deterministic_swap(match_id)
        if not swap:
            a_id, b_id = w_id, l_id
            a_name, b_name = str(rec.winner_name), str(rec.loser_name)
            a_hand, b_hand = str(rec.winner_hand), str(rec.loser_hand)
            a_ht, b_ht = _safe_float(rec.winner_ht), _safe_float(rec.loser_ht)
            a_age, b_age = _safe_float(rec.winner_age), _safe_float(rec.loser_age)
            a_rank, b_rank = _safe_float(rec.winner_rank), _safe_float(rec.loser_rank)
            a_elo, b_elo = w_elo, l_elo
            a_rates, b_rates = w_rates, l_rates
            a_inter, b_inter = w_vs_l, l_vs_w
            a_won = 1
            t_a_ace, t_b_ace = _safe_float(rec.w_ace), _safe_float(rec.l_ace)
            t_a_df, t_b_df = _safe_float(rec.w_df), _safe_float(rec.l_df)
            t_a_svpt, t_b_svpt = _safe_float(rec.w_svpt), _safe_float(rec.l_svpt)
            t_a_ace_r, t_b_ace_r = _safe_float(rec.w_ace_rate), _safe_float(rec.l_ace_rate)
            t_a_df_r, t_b_df_r = _safe_float(rec.w_df_rate), _safe_float(rec.l_df_rate)
            t_a_spw_r, t_b_spw_r = _safe_float(rec.w_spw_rate), _safe_float(rec.l_spw_rate)
            ml_a, ml_b = _safe_float(rec.ml_odds_winner), _safe_float(rec.ml_odds_loser)
        else:
            a_id, b_id = l_id, w_id
            a_name, b_name = str(rec.loser_name), str(rec.winner_name)
            a_hand, b_hand = str(rec.loser_hand), str(rec.winner_hand)
            a_ht, b_ht = _safe_float(rec.loser_ht), _safe_float(rec.winner_ht)
            a_age, b_age = _safe_float(rec.loser_age), _safe_float(rec.winner_age)
            a_rank, b_rank = _safe_float(rec.loser_rank), _safe_float(rec.winner_rank)
            a_elo, b_elo = l_elo, w_elo
            a_rates, b_rates = l_rates, w_rates
            a_inter, b_inter = l_vs_w, w_vs_l
            a_won = 0
            t_a_ace, t_b_ace = _safe_float(rec.l_ace), _safe_float(rec.w_ace)
            t_a_df, t_b_df = _safe_float(rec.l_df), _safe_float(rec.w_df)
            t_a_svpt, t_b_svpt = _safe_float(rec.l_svpt), _safe_float(rec.w_svpt)
            t_a_ace_r, t_b_ace_r = _safe_float(rec.l_ace_rate), _safe_float(rec.w_ace_rate)
            t_a_df_r, t_b_df_r = _safe_float(rec.l_df_rate), _safe_float(rec.w_df_rate)
            t_a_spw_r, t_b_spw_r = _safe_float(rec.l_spw_rate), _safe_float(rec.w_spw_rate)
            ml_a, ml_b = _safe_float(rec.ml_odds_loser), _safe_float(rec.ml_odds_winner)

        a_log_rank = _safe_log_rank(a_rank)
        b_log_rank = _safe_log_rank(b_rank)
        elo_diff = a_elo["elo_blended"] - b_elo["elo_blended"]

        row: dict[str, Any] = {
            "match_id": match_id,
            "tour": tour,
            "season_year": season_year,
            "tourney_date": rec.tourney_date,
            "tourney_id": tourney_id,
            "tourney_name": tourney_name,
            "surface": surface,
            "indoor": indoor,
            "is_indoor": 1 if indoor == "I" else 0,
            "tourney_tier": str(rec.tourney_tier),
            "round": str(rec.round),
            "round_order": int(rec.round_order),
            "draw_size": _safe_float(rec.draw_size),
            "is_bo3": bool(rec.is_bo3),
            "is_completed": bool(rec.is_completed),
            "use_for_rate_history": bool(rec.use_for_rate_history),
            "use_for_bo3_eval": bool(rec.use_for_bo3_eval),
            "player_a_id": a_id,
            "player_b_id": b_id,
            "player_a_name": a_name,
            "player_b_name": b_name,
            "a_is_lefty": 1 if a_hand == "L" else 0,
            "b_is_lefty": 1 if b_hand == "L" else 0,
            "same_hand": 1 if (a_hand in {"R", "L"} and a_hand == b_hand) else 0,
            "a_ht": a_ht,
            "b_ht": b_ht,
            "ht_diff_a_minus_b": a_ht - b_ht,
            "a_age": a_age,
            "b_age": b_age,
            "a_log_rank": a_log_rank,
            "b_log_rank": b_log_rank,
            "log_rank_diff": a_log_rank - b_log_rank,
            "elo_blended_diff": elo_diff,
            "abs_elo_blended_diff": abs(elo_diff),
            "elo_surface_diff": a_elo["elo_surface"] - b_elo["elo_surface"],
            "elo_win_prob_a": EloTracker.expected_win_prob(
                a_elo["elo_blended"], b_elo["elo_blended"]
            ),
            "base_tour_surf_ace_rate": base["ace_rate"],
            "base_tour_surf_df_rate": base["df_rate"],
            "base_tour_surf_spw_rate": base["spw_rate"],
        }

        for k, v in a_elo.items():
            row[f"a_{k}"] = v
        for k, v in b_elo.items():
            row[f"b_{k}"] = v
        for k, v in a_rates.items():
            row[f"a_{k}"] = v
        for k, v in b_rates.items():
            row[f"b_{k}"] = v
        for k, v in a_inter.items():
            row[f"a_{k}"] = v
        for k, v in b_inter.items():
            row[f"b_{k}"] = v
        for k, v in court.items():
            row[k] = v

        row.update(
            {
                "ml_odds_a": ml_a,
                "ml_odds_b": ml_b,
                "ml_odds_source": rec.ml_odds_source,
                "target_a_won": a_won,
                "target_a_aces": t_a_ace,
                "target_b_aces": t_b_ace,
                "target_total_aces": t_a_ace + t_b_ace,
                "target_a_df": t_a_df,
                "target_b_df": t_b_df,
                "target_total_df": t_a_df + t_b_df,
                "target_a_svpt": t_a_svpt,
                "target_b_svpt": t_b_svpt,
                "target_a_ace_rate": t_a_ace_r,
                "target_b_ace_rate": t_b_ace_r,
                "target_a_df_rate": t_a_df_r,
                "target_b_df_rate": t_b_df_r,
                "target_a_spw_rate": t_a_spw_r,
                "target_b_spw_rate": t_b_spw_r,
            }
        )
        rows.append(row)

        # 3. Update online state strictly AFTER feature extraction
        elo_tracker.update(tour, w_id, l_id, surface, match_ordinal)

        if bool(rec.use_for_rate_history):
            rate_tracker.update_match(
                tour=tour,
                surface=surface,
                match_ordinal=match_ordinal,
                w_id=w_id,
                l_id=l_id,
                w_svpt=float(rec.w_svpt),
                w_ace=float(rec.w_ace),
                w_df=float(rec.w_df),
                w_1st_in=float(rec.w_1stIn),
                w_1st_won=float(rec.w_1stWon),
                w_2nd_won=float(rec.w_2ndWon),
                l_svpt=float(rec.l_svpt),
                l_ace=float(rec.l_ace),
                l_df=float(rec.l_df),
                l_1st_in=float(rec.l_1stIn),
                l_1st_won=float(rec.l_1stWon),
                l_2nd_won=float(rec.l_2ndWon),
            )
            match_ace_rate = 0.5 * (float(rec.w_ace_rate) + float(rec.l_ace_rate))
            match_df_rate = 0.5 * (float(rec.w_df_rate) + float(rec.l_df_rate))
            match_spw_rate = 0.5 * (float(rec.w_spw_rate) + float(rec.l_spw_rate))
            expected_match_ace = 0.5 * (
                w_vs_l["expected_ace_rate_prior"] + l_vs_w["expected_ace_rate_prior"]
            )
            court_tracker.update(
                tour=tour,
                tourney_id=tourney_id,
                tourney_name=tourney_name,
                surface=surface,
                indoor=indoor,
                season_year=season_year,
                match_ace_rate=match_ace_rate,
                match_df_rate=match_df_rate,
                match_spw_rate=match_spw_rate,
                expected_match_ace_rate=expected_match_ace,
            )

    return pd.DataFrame(rows)


def save_features_parquet(df: pd.DataFrame, processed_dir: Path) -> Path:
    """Persist engineered feature table to Parquet."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    path = processed_dir / FEATURES_PARQUET_NAME
    df.to_parquet(path, engine="pyarrow", index=False)
    return path


def load_features_parquet(processed_dir: Path) -> pd.DataFrame:
    """Load engineered feature table from Parquet."""
    path = processed_dir / FEATURES_PARQUET_NAME
    if not path.is_file():
        raise FileNotFoundError(
            f"Feature Parquet file not found at '{path}'. "
            "Run `tennis-pricer build-features` first."
        )
    return pd.read_parquet(path, engine="pyarrow")

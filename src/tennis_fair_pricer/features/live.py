"""Live pre-match feature context for pricing upcoming ATP & WTA BO3 matches."""

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from tennis_fair_pricer.config import FeaturesConfig
from tennis_fair_pricer.data.clean import ROUND_ORDER
from tennis_fair_pricer.features.court_speed import CourtSpeedTracker
from tennis_fair_pricer.features.elo import EloTracker
from tennis_fair_pricer.features.pipeline import _matchup_interaction, _safe_float, _safe_log_rank
from tennis_fair_pricer.features.rates import PlayerRateTracker

LIVE_CONTEXT_ARTIFACT_NAME = "live_context.joblib"


@dataclass
class PlayerMeta:
    """Latest known player metadata from historical tour-level matches."""

    player_id: str
    name: str
    hand: str
    ht: float
    age: float
    last_rank: float
    last_match_date: pd.Timestamp
    matches_played: int


class LiveFeatureContext:
    """Stateful pre-match feature builder for upcoming matches using end-of-history state."""

    def __init__(
        self,
        elo_tracker: EloTracker,
        rate_tracker: PlayerRateTracker,
        court_tracker: CourtSpeedTracker,
        player_meta: dict[tuple[str, str], PlayerMeta],
        tourneys_by_tour: dict[str, list[str]],
        as_of_date: pd.Timestamp,
        features_cfg: FeaturesConfig,
    ) -> None:
        self.elo_tracker = elo_tracker
        self.rate_tracker = rate_tracker
        self.court_tracker = court_tracker
        self.player_meta = player_meta
        self.tourneys_by_tour = tourneys_by_tour
        self.as_of_date = as_of_date
        self.features_cfg = features_cfg

    @classmethod
    def from_silver_df(
        cls,
        silver_df: pd.DataFrame,
        cfg: FeaturesConfig,
    ) -> "LiveFeatureContext":
        """Build end-of-history live trackers from a cleaned Silver DataFrame."""
        if silver_df.empty:
            raise ValueError("Cannot build LiveFeatureContext from an empty Silver DataFrame.")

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

        player_meta: dict[tuple[str, str], PlayerMeta] = {}
        tourney_sets: dict[str, set[str]] = {}

        for rec in ordered.itertuples(index=False):
            tour = str(rec.tour)
            surface = str(rec.surface)
            indoor = str(rec.indoor)
            tourney_id = str(rec.tourney_id)
            tourney_name = str(rec.tourney_name)
            season_year = int(rec.season_year)
            match_ordinal = rec.tourney_date.toordinal()
            w_id = str(rec.winner_id)
            l_id = str(rec.loser_id)

            if tourney_name:
                tourney_sets.setdefault(tour, set()).add(tourney_name)

            for pid, pname, phand, pht, page, prank in (
                (
                    w_id,
                    str(rec.winner_name),
                    str(rec.winner_hand),
                    _safe_float(rec.winner_ht),
                    _safe_float(rec.winner_age),
                    _safe_float(rec.winner_rank),
                ),
                (
                    l_id,
                    str(rec.loser_name),
                    str(rec.loser_hand),
                    _safe_float(rec.loser_ht),
                    _safe_float(rec.loser_age),
                    _safe_float(rec.loser_rank),
                ),
            ):
                prev = player_meta.get((tour, pid))
                prev_cnt = prev.matches_played if prev else 0
                best_ht = (
                    pht
                    if not math.isnan(pht)
                    else (prev.ht if prev else float("nan"))
                )
                best_rank = (
                    prank
                    if not math.isnan(prank)
                    else (prev.last_rank if prev else float("nan"))
                )
                player_meta[(tour, pid)] = PlayerMeta(
                    player_id=pid,
                    name=pname,
                    hand=phand if phand in {"R", "L"} else (prev.hand if prev else "U"),
                    ht=best_ht,
                    age=page if not math.isnan(page) else (prev.age if prev else float("nan")),
                    last_rank=best_rank,
                    last_match_date=rec.tourney_date,
                    matches_played=prev_cnt + 1,
                )

            if bool(rec.use_for_rate_history):
                w_rates = rate_tracker.get_pre_match(tour, w_id, surface, match_ordinal)
                l_rates = rate_tracker.get_pre_match(tour, l_id, surface, match_ordinal)
                base = rate_tracker.get_tour_surface_baseline(tour, surface)
                w_vs_l = _matchup_interaction(w_rates, l_rates, base)
                l_vs_w = _matchup_interaction(l_rates, w_rates, base)
                expected_match_ace = 0.5 * (
                    w_vs_l["expected_ace_rate_prior"] + l_vs_w["expected_ace_rate_prior"]
                )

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
                court_tracker.update(
                    tour=tour,
                    tourney_id=tourney_id,
                    tourney_name=tourney_name,
                    surface=surface,
                    indoor=indoor,
                    season_year=season_year,
                    match_ace_rate=0.5 * (float(rec.w_ace_rate) + float(rec.l_ace_rate)),
                    match_df_rate=0.5 * (float(rec.w_df_rate) + float(rec.l_df_rate)),
                    match_spw_rate=0.5 * (float(rec.w_spw_rate) + float(rec.l_spw_rate)),
                    expected_match_ace_rate=expected_match_ace,
                )

            elo_tracker.update(tour, w_id, l_id, surface, match_ordinal)

        as_of_date = ordered["tourney_date"].max()
        tourneys_by_tour = {t: sorted(names) for t, names in tourney_sets.items()}
        return cls(
            elo_tracker=elo_tracker,
            rate_tracker=rate_tracker,
            court_tracker=court_tracker,
            player_meta=player_meta,
            tourneys_by_tour=tourneys_by_tour,
            as_of_date=as_of_date,
            features_cfg=cfg,
        )

    def search_players(self, tour: str, query: str = "", limit: int = 20) -> list[PlayerMeta]:
        """Search known players for a tour sorted by recency and matches played."""
        tour_u = tour.upper()
        q = query.strip().lower()
        candidates = [
            meta
            for (t, _), meta in self.player_meta.items()
            if t == tour_u and (not q or q in meta.name.lower())
        ]
        candidates.sort(
            key=lambda m: (m.last_match_date, m.matches_played, m.name),
            reverse=True,
        )
        return candidates[:limit]

    def resolve_player(self, tour: str, query: str, allow_unknown: bool = False) -> PlayerMeta:
        """Resolve a player name (exact first, then substring) to latest ``PlayerMeta``."""
        tour_u = tour.upper()
        q = query.strip().lower()
        exact = [
            meta
            for (t, _), meta in self.player_meta.items()
            if t == tour_u and meta.name.lower() == q
        ]
        if exact:
            exact.sort(key=lambda m: (m.last_match_date, m.matches_played), reverse=True)
            return exact[0]

        subs = self.search_players(tour_u, query=query, limit=5)
        if subs:
            return subs[0]

        if allow_unknown:
            return PlayerMeta(
                player_id=f"UNK_{query.strip()}",
                name=query.strip(),
                hand="U",
                ht=float("nan"),
                age=float("nan"),
                last_rank=float("nan"),
                last_match_date=self.as_of_date,
                matches_played=0,
            )

        raise ValueError(f"Player '{query}' not found in {tour_u} history.")

    def build_upcoming_match_row(
        self,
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
    ) -> tuple[pd.DataFrame, PlayerMeta, PlayerMeta]:
        """Construct a 1-row feature DataFrame ready for ``StructuralPricerModel``."""
        tour_u = tour.upper()
        meta_a = self.resolve_player(tour_u, player_a, allow_unknown=allow_unknown)
        meta_b = self.resolve_player(tour_u, player_b, allow_unknown=allow_unknown)

        target_date = (
            self.as_of_date + pd.Timedelta(days=1)
            if match_date is None
            else pd.Timestamp(match_date)
        )
        match_ordinal = target_date.toordinal()
        season_year = int(target_date.year)

        a_elo = self.elo_tracker.get_pre_match(tour_u, meta_a.player_id, surface, match_ordinal)
        b_elo = self.elo_tracker.get_pre_match(tour_u, meta_b.player_id, surface, match_ordinal)

        a_rates = self.rate_tracker.get_pre_match(tour_u, meta_a.player_id, surface, match_ordinal)
        b_rates = self.rate_tracker.get_pre_match(tour_u, meta_b.player_id, surface, match_ordinal)
        base = self.rate_tracker.get_tour_surface_baseline(tour_u, surface)

        court = self.court_tracker.get_pre_match(
            tour=tour_u,
            tourney_id=f"UPCOMING_{season_year}",
            tourney_name=tourney_name,
            surface=surface,
            indoor=indoor,
            season_year=season_year,
        )

        a_inter = _matchup_interaction(a_rates, b_rates, base)
        b_inter = _matchup_interaction(b_rates, a_rates, base)

        a_log_rank = _safe_log_rank(meta_a.last_rank)
        b_log_rank = _safe_log_rank(meta_b.last_rank)
        elo_diff = a_elo["elo_blended"] - b_elo["elo_blended"]

        row: dict[str, Any] = {
            "tour": tour_u,
            "season_year": season_year,
            "tourney_date": target_date,
            "tourney_name": tourney_name,
            "surface": surface,
            "indoor": indoor,
            "is_indoor": 1 if indoor == "I" else 0,
            "tourney_tier": tourney_tier,
            "round": round_name,
            "round_order": ROUND_ORDER.get(round_name, 3),
            "draw_size": float(draw_size),
            "player_a_id": meta_a.player_id,
            "player_b_id": meta_b.player_id,
            "player_a_name": meta_a.name,
            "player_b_name": meta_b.name,
            "a_is_lefty": 1 if meta_a.hand == "L" else 0,
            "b_is_lefty": 1 if meta_b.hand == "L" else 0,
            "same_hand": 1 if (meta_a.hand in {"R", "L"} and meta_a.hand == meta_b.hand) else 0,
            "a_ht": meta_a.ht,
            "b_ht": meta_b.ht,
            "ht_diff_a_minus_b": meta_a.ht - meta_b.ht,
            "a_age": meta_a.age,
            "b_age": meta_b.age,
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

        return pd.DataFrame([row]), meta_a, meta_b

    def save(self, path: Path | str) -> Path:
        """Persist LiveFeatureContext artifact to disk."""
        resolved = Path(path)
        resolved.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, resolved, compress=3)
        return resolved

    @classmethod
    def load(cls, path: Path | str) -> "LiveFeatureContext":
        """Load serialized LiveFeatureContext artifact from disk."""
        resolved = Path(path)
        if not resolved.is_file():
            raise FileNotFoundError(
                f"Live feature context not found at '{resolved}'. "
                "Run `tennis-pricer build-live-context` first."
            )
        loaded = joblib.load(resolved)
        if not isinstance(loaded, cls):
            raise TypeError(f"Expected LiveFeatureContext at '{resolved}', got {type(loaded)}")
        return loaded

"""Live pre-match feature context for pricing upcoming ATP & WTA BO3 matches."""

import math
from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd

from tennis_fair_pricer.config import FeaturesConfig
from tennis_fair_pricer.data.clean import ROUND_ORDER
from tennis_fair_pricer.features.court_speed import CourtSpeedTracker
from tennis_fair_pricer.features.elo import EloTracker
from tennis_fair_pricer.features.pipeline import (
    _assemble_match_feature_row,
    _init_trackers,
    _matchup_interaction,
    _safe_float,
    _update_trackers_from_record,
)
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

        elo_tracker, rate_tracker, court_tracker = _init_trackers(cfg)
        player_meta: dict[tuple[str, str], PlayerMeta] = {}
        tourney_sets: dict[str, set[str]] = {}

        for rec in ordered.itertuples(index=False):
            tour = str(rec.tour)
            tourney_name = str(rec.tourney_name)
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

            _update_trackers_from_record(rec, elo_tracker, rate_tracker, court_tracker)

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

        a_rates = self.rate_tracker.get_pre_match(
            tour_u, meta_a.player_id, surface, match_ordinal, indoor=indoor
        )
        b_rates = self.rate_tracker.get_pre_match(
            tour_u, meta_b.player_id, surface, match_ordinal, indoor=indoor
        )
        base = self.rate_tracker.get_tour_surface_baseline(
            tour_u, surface, match_ordinal, indoor=indoor
        )

        court = self.court_tracker.get_pre_match(
            tour=tour_u,
            tourney_id=f"UPCOMING_{season_year}",
            tourney_name=tourney_name,
            surface=surface,
            indoor=indoor,
            season_year=season_year,
            match_ordinal=match_ordinal,
        )

        a_inter = _matchup_interaction(a_rates, b_rates, base)
        b_inter = _matchup_interaction(b_rates, a_rates, base)

        row = _assemble_match_feature_row(
            tour=tour_u,
            season_year=season_year,
            tourney_date=target_date,
            tourney_name=tourney_name,
            surface=surface,
            indoor=indoor,
            tourney_tier=tourney_tier,
            round_name=round_name,
            round_order=ROUND_ORDER.get(round_name, 3),
            draw_size=float(draw_size),
            a_id=meta_a.player_id,
            b_id=meta_b.player_id,
            a_name=meta_a.name,
            b_name=meta_b.name,
            a_hand=meta_a.hand,
            b_hand=meta_b.hand,
            a_ht=meta_a.ht,
            b_ht=meta_b.ht,
            a_age=meta_a.age,
            b_age=meta_b.age,
            a_rank=meta_a.last_rank,
            b_rank=meta_b.last_rank,
            a_elo=a_elo,
            b_elo=b_elo,
            a_rates=a_rates,
            b_rates=b_rates,
            a_inter=a_inter,
            b_inter=b_inter,
            base=base,
            court=court,
        )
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

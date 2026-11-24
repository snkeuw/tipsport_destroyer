"""Online overall and surface-specific Elo rating tracker."""

import math
from dataclasses import dataclass, field


@dataclass
class _PlayerEloState:
    overall_elo: float
    overall_matches: int = 0
    surface_elo: dict[str, float] = field(default_factory=dict)
    surface_matches: dict[str, int] = field(default_factory=dict)
    last_match_ordinal: int | None = None


class EloTracker:
    """Strictly chronological overall and surface-specific Elo tracker.

    Pre-match ratings must always be queried via ``get_pre_match`` before calling
    ``update`` for the same match.
    """

    def __init__(
        self,
        initial_elo: float = 1500.0,
        k_base: float = 32.0,
        surface_weight: float = 0.5,
    ) -> None:
        self.initial_elo = initial_elo
        self.k_base = k_base
        self.surface_weight = surface_weight
        self._players: dict[tuple[str, str], _PlayerEloState] = {}

    def _get_state(self, tour: str, player_id: str) -> _PlayerEloState:
        key = (tour, player_id)
        state = self._players.get(key)
        if state is None:
            state = _PlayerEloState(overall_elo=self.initial_elo)
            self._players[key] = state
        return state

    @staticmethod
    def expected_win_prob(elo_a: float, elo_b: float) -> float:
        """Return logistic win probability for Player A against Player B."""
        diff = max(-1000.0, min(1000.0, elo_a - elo_b))
        return 1.0 / (1.0 + 10.0 ** (-diff / 400.0))

    def _effective_k(self, matches_played: int) -> float:
        return self.k_base * (1.0 + 0.5 / math.sqrt(1.0 + matches_played / 10.0))

    def get_pre_match(
        self,
        tour: str,
        player_id: str,
        surface: str,
        match_ordinal: int,
    ) -> dict[str, float]:
        """Return pre-match overall, surface, blended Elo, and inactivity days."""
        state = self._players.get((tour, player_id))
        if state is None:
            return {
                "elo_overall": self.initial_elo,
                "elo_surface": self.initial_elo,
                "elo_blended": self.initial_elo,
                "elo_matches": 0.0,
                "elo_surface_matches": 0.0,
                "days_since_last_match": 90.0,
            }

        surf_elo = state.surface_elo.get(surface, self.initial_elo)
        surf_matches = state.surface_matches.get(surface, 0)
        # Weight surface rating progressively as player gains surface experience
        surf_reliability = surf_matches / (surf_matches + 10.0) if surf_matches > 0 else 0.0
        eff_surf_weight = self.surface_weight * surf_reliability
        blended = (1.0 - eff_surf_weight) * state.overall_elo + eff_surf_weight * surf_elo

        if state.last_match_ordinal is None:
            days_inactive = 90.0
        else:
            days_inactive = float(min(365, max(0, match_ordinal - state.last_match_ordinal)))

        return {
            "elo_overall": state.overall_elo,
            "elo_surface": surf_elo,
            "elo_blended": blended,
            "elo_matches": float(state.overall_matches),
            "elo_surface_matches": float(surf_matches),
            "days_since_last_match": days_inactive,
        }

    def update(
        self,
        tour: str,
        winner_id: str,
        loser_id: str,
        surface: str,
        match_ordinal: int,
    ) -> None:
        """Update overall and surface Elo after a match completes."""
        w_state = self._get_state(tour, winner_id)
        l_state = self._get_state(tour, loser_id)

        exp_w = self.expected_win_prob(w_state.overall_elo, l_state.overall_elo)
        k_w = self._effective_k(w_state.overall_matches)
        k_l = self._effective_k(l_state.overall_matches)

        w_state.overall_elo += k_w * (1.0 - exp_w)
        l_state.overall_elo -= k_l * (1.0 - exp_w)
        w_state.overall_matches += 1
        l_state.overall_matches += 1

        if surface and surface != "Unknown":
            w_surf = w_state.surface_elo.get(surface, self.initial_elo)
            l_surf = l_state.surface_elo.get(surface, self.initial_elo)
            w_sm = w_state.surface_matches.get(surface, 0)
            l_sm = l_state.surface_matches.get(surface, 0)
            exp_surf_w = self.expected_win_prob(w_surf, l_surf)
            ks_w = self._effective_k(w_sm)
            ks_l = self._effective_k(l_sm)

            w_state.surface_elo[surface] = w_surf + ks_w * (1.0 - exp_surf_w)
            l_state.surface_elo[surface] = l_surf - ks_l * (1.0 - exp_surf_w)
            w_state.surface_matches[surface] = w_sm + 1
            l_state.surface_matches[surface] = l_sm + 1

        w_state.last_match_ordinal = match_ordinal
        l_state.last_match_ordinal = match_ordinal

"""Pydantic v2 request and response contracts for the FastAPI pricing service."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from tennis_fair_pricer.pricing.pricer import MatchPricingResult


class HealthResponse(BaseModel):
    """Service readiness and loaded artifact status."""

    status: str
    version: str
    model_loaded: bool
    live_context_loaded: bool
    as_of_date: str | None
    players_count: int


class PlayerInfo(BaseModel):
    """Summary metadata for a known tour-level player."""

    player_id: str
    name: str
    hand: str
    ht: float | None
    last_rank: float | None
    matches_played: int
    last_match_date: str


class PlayersResponse(BaseModel):
    """Search response containing matching tour players."""

    tour: Literal["ATP", "WTA"]
    count: int
    players: list[PlayerInfo]


class TournamentsResponse(BaseModel):
    """Response listing known historical tournaments for a tour."""

    tour: Literal["ATP", "WTA"]
    count: int
    tournaments: list[str]


class PriceRequest(BaseModel):
    """Input payload for pricing an upcoming ATP/WTA Best-of-3 match."""

    model_config = ConfigDict(extra="forbid")

    tour: Literal["ATP", "WTA"] = "ATP"
    player_a: str = Field(min_length=1)
    player_b: str = Field(min_length=1)
    surface: Literal["Hard", "Clay", "Grass"] = "Hard"
    tourney_name: str = "Tour Event"
    indoor: Literal["O", "I"] = "O"
    best_of: Literal[3, 5] = 3
    round_name: Literal["R128", "R64", "R32", "R16", "QF", "SF", "F", "RR"] = "R32"
    ml_odds_a: float | None = Field(default=None, gt=1.0)
    ml_odds_b: float | None = Field(default=None, gt=1.0)
    margin: float = Field(default=0.0, ge=0.0, le=0.10)
    margin_method: Literal["power", "proportional"] = "power"
    n_paths: int = Field(default=25_000, ge=500, le=50_000)

    @model_validator(mode="after")
    def validate_request(self) -> "PriceRequest":
        """Ensure Moneyline odds are provided as a pair and players differ."""
        if (self.ml_odds_a is None) != (self.ml_odds_b is None):
            raise ValueError(
                "ml_odds_a and ml_odds_b must either both be provided or both omitted."
            )
        if self.player_a.strip().lower() == self.player_b.strip().lower():
            raise ValueError("player_a and player_b must be different players.")
        return self


PriceResponse = MatchPricingResult


class BacktestSummaryResponse(BaseModel):
    """Walk-forward and frozen out-of-sample holdout backtest summary."""

    holdout_years: str
    holdout_matches: int
    kappas: dict[str, float]
    spw_day_stds: dict[str, float] = Field(default_factory=dict)
    surface_kappas: dict[str, float] = Field(default_factory=dict)
    surface_spw_day_stds: dict[str, float] = Field(default_factory=dict)
    holdout_metrics: list[dict[str, Any]]
    surface_metrics: list[dict[str, Any]]
    walk_forward_metrics: list[dict[str, Any]]

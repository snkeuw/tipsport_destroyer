"""Pydantic v2 request and response contracts for the FastAPI pricing service."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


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
    round_name: Literal["R128", "R64", "R32", "R16", "QF", "SF", "F", "RR"] = "R32"
    ml_odds_a: float | None = Field(default=None, gt=1.0)
    ml_odds_b: float | None = Field(default=None, gt=1.0)
    margin: float = Field(default=0.0, ge=0.0, le=0.10)
    margin_method: Literal["power", "proportional"] = "power"
    n_paths: int = Field(default=10_000, ge=500, le=50_000)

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


class LineQuoteSchema(BaseModel):
    """Half-line Over/Under quote."""

    line: float
    prob_over: float
    prob_under: float
    fair_odds_over: float
    fair_odds_under: float
    odds_over: float
    odds_under: float


class CountMarketSchema(BaseModel):
    """Distribution summaries, main half-line, ladder, and discrete PMF."""

    label: str
    mean: float
    median: int
    std: float
    q05: int
    q10: int
    q90: int
    q95: int
    main_line: LineQuoteSchema
    ladder: list[LineQuoteSchema]
    pmf: list[float]


class HandicapQuoteSchema(BaseModel):
    """Half-line handicap quote for Player A."""

    line_a: float
    prob_a_covers: float
    prob_b_covers: float
    fair_odds_a: float
    fair_odds_b: float
    odds_a: float
    odds_b: float


class HeadToHeadSchema(BaseModel):
    """Coherent 3-way Most, 2-way DNB, and Handicap quotes."""

    stat: str
    prob_a_most: float
    prob_tie: float
    prob_b_most: float
    fair_odds_3way: list[float]
    odds_3way: list[float]
    prob_a_dnb: float
    prob_b_dnb: float
    fair_odds_dnb: list[float]
    odds_dnb: list[float]
    main_handicap: HandicapQuoteSchema
    handicap_ladder: list[HandicapQuoteSchema]


class StatPricingBlockSchema(BaseModel):
    """Full pricing block for one statistic (Aces or Double Faults)."""

    stat: str
    player_a: CountMarketSchema
    player_b: CountMarketSchema
    match_total: CountMarketSchema
    head_to_head: HeadToHeadSchema


class PriceResponse(BaseModel):
    """Complete coherent fair-value pricing output for an upcoming BO3 match."""

    tour: str
    player_a: str
    player_b: str
    surface: str
    tourney_name: str
    indoor: str
    market_calibrated: bool
    margin: float
    margin_method: str
    p_spw_a: float
    p_spw_b: float
    p_ace_a: float
    p_ace_b: float
    p_df_a: float
    p_df_b: float
    expected_svpt_a: float
    expected_svpt_b: float
    sim_win_prob_a: float
    prob_three_sets: float
    aces: StatPricingBlockSchema
    double_faults: StatPricingBlockSchema


class BacktestSummaryResponse(BaseModel):
    """Walk-forward and frozen out-of-sample holdout backtest summary."""

    holdout_years: str
    holdout_matches: int
    kappas: dict[str, float]
    spw_day_stds: dict[str, float] = Field(default_factory=dict)
    holdout_metrics: list[dict[str, Any]]
    surface_metrics: list[dict[str, Any]]
    walk_forward_metrics: list[dict[str, Any]]

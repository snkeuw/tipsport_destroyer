"""FastAPI application serving probabilistic fair-value tennis pricing."""

import json
import math
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query

from tennis_fair_pricer import __version__
from tennis_fair_pricer.api.schemas import (
    BacktestSummaryResponse,
    HealthResponse,
    PlayerInfo,
    PlayersResponse,
    PriceRequest,
    PriceResponse,
    TournamentsResponse,
)
from tennis_fair_pricer.config import AppConfig, load_config
from tennis_fair_pricer.evaluation.backtest import BACKTEST_SUMMARY_NAME, MODEL_ARTIFACT_NAME
from tennis_fair_pricer.features import LIVE_CONTEXT_ARTIFACT_NAME, LiveFeatureContext
from tennis_fair_pricer.models import StructuralPricerModel
from tennis_fair_pricer.pricing import price_upcoming_match


def _clean_opt_float(val: float) -> float | None:
    return None if math.isnan(val) else float(val)


class _ServiceContainer:
    """Lazy artifact holder allowing clean dependency injection in tests."""

    def __init__(
        self,
        model: StructuralPricerModel | None = None,
        live_ctx: LiveFeatureContext | None = None,
        backtest_summary: dict[str, Any] | None = None,
        config_path: Path | None = None,
    ) -> None:
        self._cfg: AppConfig | None = None
        self._config_path = config_path
        self._model = model
        self._live_ctx = live_ctx
        self._backtest_summary = backtest_summary
        self._loaded_from_disk = model is not None and live_ctx is not None
        self._lock = threading.Lock()

    @property
    def cfg(self) -> AppConfig:
        if self._cfg is None:
            self._cfg = load_config(self._config_path)
        return self._cfg

    def _ensure_artifacts(self) -> None:
        if (
            self._model is not None
            and self._live_ctx is not None
            and self._backtest_summary is not None
        ):
            return
        with self._lock:
            if self._model is None:
                model_path = self.cfg.paths.artifacts_dir / MODEL_ARTIFACT_NAME
                if model_path.is_file():
                    self._model = StructuralPricerModel.load(model_path)
            if self._live_ctx is None:
                ctx_path = self.cfg.paths.artifacts_dir / LIVE_CONTEXT_ARTIFACT_NAME
                if ctx_path.is_file():
                    self._live_ctx = LiveFeatureContext.load(ctx_path)
            if self._backtest_summary is None:
                summary_path = self.cfg.paths.artifacts_dir / BACKTEST_SUMMARY_NAME
                if summary_path.is_file():
                    self._backtest_summary = json.loads(summary_path.read_text(encoding="utf-8"))

    def preload(self) -> None:
        """Eagerly load available artifacts from disk once at worker startup."""
        self._ensure_artifacts()

    def get_model(self) -> StructuralPricerModel:
        self._ensure_artifacts()
        if self._model is None:
            raise HTTPException(
                status_code=503,
                detail="Trained model artifact not found. Run `tennis-pricer backtest` first.",
            )
        return self._model

    def get_live_context(self) -> LiveFeatureContext:
        self._ensure_artifacts()
        if self._live_ctx is None:
            raise HTTPException(
                status_code=503,
                detail=(
                    "Live feature context not found. "
                    "Run `tennis-pricer build-live-context` first."
                ),
            )
        return self._live_ctx

    def get_backtest_summary(self) -> dict[str, Any]:
        self._ensure_artifacts()
        if self._backtest_summary is None:
            raise HTTPException(
                status_code=404,
                detail="Backtest summary not found. Run `tennis-pricer backtest` first.",
            )
        return self._backtest_summary

    def health(self) -> HealthResponse:
        self._ensure_artifacts()
        as_of = str(self._live_ctx.as_of_date.date()) if self._live_ctx is not None else None
        players_count = len(self._live_ctx.player_meta) if self._live_ctx is not None else 0
        return HealthResponse(
            status="ok",
            version=__version__,
            model_loaded=self._model is not None,
            live_context_loaded=self._live_ctx is not None,
            as_of_date=as_of,
            players_count=players_count,
        )


def create_app(
    model: StructuralPricerModel | None = None,
    live_ctx: LiveFeatureContext | None = None,
    backtest_summary: dict[str, Any] | None = None,
    config_path: Path | None = None,
) -> FastAPI:
    """Create a configured FastAPI application instance."""
    container = _ServiceContainer(
        model=model,
        live_ctx=live_ctx,
        backtest_summary=backtest_summary,
        config_path=config_path,
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        container.preload()
        yield

    api = FastAPI(
        title="Tennis Fair-Value Pricing Engine",
        description=(
            "Probabilistic Fair-Value Pricing API for ATP & WTA Tour Best-of-3 "
            "Aces and Double Faults."
        ),
        version=__version__,
        lifespan=lifespan,
    )

    @api.get("/health", response_model=HealthResponse, tags=["system"])
    def health() -> HealthResponse:
        """Check service status and loaded artifacts."""
        return container.health()

    @api.get("/players", response_model=PlayersResponse, tags=["metadata"])
    def players(
        tour: Literal["ATP", "WTA"] = "ATP",
        q: str = "",
        limit: int = Query(default=20, ge=1, le=200),
    ) -> PlayersResponse:
        """Search known players for a tour ordered by recency and matches played."""
        ctx = container.get_live_context()
        matches = ctx.search_players(tour=tour, query=q, limit=limit)
        items = [
            PlayerInfo(
                player_id=m.player_id,
                name=m.name,
                hand=m.hand,
                ht=_clean_opt_float(m.ht),
                last_rank=_clean_opt_float(m.last_rank),
                matches_played=m.matches_played,
                last_match_date=str(m.last_match_date.date()),
            )
            for m in matches
        ]
        return PlayersResponse(tour=tour, count=len(items), players=items)

    @api.get("/tournaments", response_model=TournamentsResponse, tags=["metadata"])
    def tournaments(
        tour: Literal["ATP", "WTA"] = "ATP",
        q: str = "",
        limit: int = Query(default=50, ge=1, le=500),
    ) -> TournamentsResponse:
        """List historical tournament names available for out-of-time court speed lookup."""
        ctx = container.get_live_context()
        names = ctx.tourneys_by_tour.get(tour, [])
        q_low = q.strip().lower()
        filtered = [n for n in names if not q_low or q_low in n.lower()][:limit]
        return TournamentsResponse(tour=tour, count=len(filtered), tournaments=filtered)

    @api.post("/price", response_model=PriceResponse, tags=["pricing"])
    def price(request: PriceRequest) -> PriceResponse:
        """Generate coherent fair-value lines, ladders, totals, and handicaps for a BO3 match."""
        model_inst = container.get_model()
        ctx = container.get_live_context()
        cfg = container.cfg

        ml_odds = (
            (request.ml_odds_a, request.ml_odds_b)
            if request.ml_odds_a is not None and request.ml_odds_b is not None
            else None
        )
        try:
            _, priced = price_upcoming_match(
                model=model_inst,
                live_ctx=ctx,
                tour=request.tour,
                player_a=request.player_a,
                player_b=request.player_b,
                surface=request.surface,
                tourney_name=request.tourney_name,
                indoor=request.indoor,
                round_name=request.round_name,
                ml_odds=ml_odds,
                best_of=request.best_of,
                ladder_steps=cfg.pricing.ladder_steps,
                margin=request.margin,
                margin_method=request.margin_method,
                n_paths=request.n_paths,
                seed=cfg.simulation.random_seed,
            )
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return priced

    @api.get("/backtest/summary", response_model=BacktestSummaryResponse, tags=["diagnostics"])
    def backtest_summary() -> BacktestSummaryResponse:
        """Return frozen holdout (2025-2026) and walk-forward backtest metrics."""
        summary = container.get_backtest_summary()
        return BacktestSummaryResponse(
            holdout_years=str(summary["holdout_years"]),
            holdout_matches=int(summary["holdout_matches"]),
            kappas=dict(summary.get("kappas", {})),
            spw_day_stds=dict(summary.get("spw_day_stds", {})),
            holdout_metrics=list(summary.get("holdout_metrics", [])),
            surface_metrics=list(summary.get("surface_metrics", [])),
            walk_forward_metrics=list(summary.get("walk_forward_metrics", [])),
        )

    return api


app = create_app()

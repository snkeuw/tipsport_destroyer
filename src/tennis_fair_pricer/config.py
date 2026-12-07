"""Configuration schemas and YAML loader for tennis-fair-pricer."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

DEFAULT_CONFIG_PATH = Path("configs/default.yaml")
_PROJECT_ROOT = Path(__file__).resolve().parents[2]


class PathsConfig(BaseModel):
    """Filesystem locations for raw data, Silver Parquet, DuckDB, and model artifacts."""

    model_config = ConfigDict(extra="forbid")

    raw_dir: Path = Path("data/raw")
    processed_dir: Path = Path("data/processed")
    artifacts_dir: Path = Path("data/artifacts")
    duckdb_path: Path = Path("data/processed/tennis.duckdb")


class DataConfig(BaseModel):
    """Tour scope, chronological dataset splits, and match format constraints."""

    model_config = ConfigDict(extra="forbid")

    tours: list[Literal["ATP", "WTA"]] = Field(min_length=1)
    start_year: int = Field(ge=1990)
    end_year: int = Field(ge=1990)
    warmup_end_year: int = Field(ge=1990)
    train_val_end_year: int = Field(ge=1990)
    holdout_start_year: int = Field(ge=1990)
    holdout_end_year: int = Field(ge=1990)
    target_best_of: int = 3

    @model_validator(mode="after")
    def validate_chronological_splits(self) -> "DataConfig":
        """Enforce strictly non-overlapping chronological splits and BO3 target format."""
        if not (
            self.start_year
            <= self.warmup_end_year
            < self.train_val_end_year
            < self.holdout_start_year
            <= self.holdout_end_year
            <= self.end_year
        ):
            raise ValueError(
                "Chronological split years must satisfy: "
                "start_year <= warmup_end_year < train_val_end_year "
                "< holdout_start_year <= holdout_end_year <= end_year"
            )
        if self.target_best_of != 3:
            raise ValueError("target_best_of must be 3 (BO3 Tour-level pricing scope)")
        return self


class FeaturesConfig(BaseModel):
    """Hyperparameters for leak-free temporal feature generation."""

    model_config = ConfigDict(extra="forbid")

    elo_initial: float = Field(gt=0.0)
    elo_k_base: float = Field(gt=0.0)
    elo_surface_weight: float = Field(ge=0.0, le=1.0)
    ewma_half_life_days: float = Field(gt=0.0)
    ewma_short_half_life_days: float = Field(default=28.0, gt=0.0)
    ewma_long_half_life_days: float = Field(default=540.0, gt=0.0)
    eb_prior_strength_svpt: float = Field(gt=0.0)
    eb_subsurface_prior_strength_svpt: float = Field(default=1500.0, gt=0.0)
    eb_short_prior_strength_svpt: float = Field(default=120.0, gt=0.0)
    recent_matches_window: int = Field(default=8, ge=1, le=50)
    recent_matches_decay: float = Field(default=0.90, gt=0.0, le=1.0)
    eb_recent_prior_strength_svpt: float = Field(default=100.0, gt=0.0)
    baseline_half_life_days: float = Field(default=365.0, gt=0.0)
    court_speed_prior_matches: int = Field(gt=0)
    court_speed_year_decay: float = Field(default=0.65, gt=0.0, le=1.0)
    same_tourney_prior_matches: int = Field(default=15, gt=0)


class SimulationConfig(BaseModel):
    """Monte Carlo simulator configuration and serve probability bounds."""

    model_config = ConfigDict(extra="forbid")

    n_paths: int = Field(ge=100)
    random_seed: int = Field(ge=0)
    min_serve_prob: float = Field(gt=0.0, lt=1.0)
    max_serve_prob: float = Field(gt=0.0, lt=1.0)

    @model_validator(mode="after")
    def validate_serve_bounds(self) -> "SimulationConfig":
        """Ensure min_serve_prob is strictly less than max_serve_prob."""
        if self.min_serve_prob >= self.max_serve_prob:
            raise ValueError("min_serve_prob must be strictly smaller than max_serve_prob")
        return self


class ModelingConfig(BaseModel):
    """Hyperparameters for time-decayed model fitting."""

    model_config = ConfigDict(extra="forbid")

    train_recency_half_life_years: float | None = Field(default=3.0, gt=0.0)


class PricingConfig(BaseModel):
    """Fair-value ladder generation and optional simulated bookmaker margin settings."""

    model_config = ConfigDict(extra="forbid")

    ladder_steps: int = Field(ge=1)
    default_margin: float = Field(ge=0.0, le=0.15)
    max_margin: float = Field(ge=0.0, le=0.15)
    margin_method: Literal["proportional", "power"] = "power"
    supported_stats: list[Literal["aces", "double_faults"]] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_margin_bounds(self) -> "PricingConfig":
        """Ensure default_margin does not exceed max_margin."""
        if self.default_margin > self.max_margin:
            raise ValueError("default_margin cannot exceed max_margin")
        return self


class AppConfig(BaseModel):
    """Top-level validated application configuration."""

    model_config = ConfigDict(extra="forbid")

    paths: PathsConfig
    data: DataConfig
    features: FeaturesConfig
    simulation: SimulationConfig
    modeling: ModelingConfig = Field(default_factory=ModelingConfig)
    pricing: PricingConfig


def _resolve_config_path(config_path: Path | None) -> Path:
    """Resolve an explicit or default config path, falling back to project root."""
    target = DEFAULT_CONFIG_PATH if config_path is None else Path(config_path)
    if target.exists():
        return target
    if not target.is_absolute():
        root_candidate = _PROJECT_ROOT / target
        if root_candidate.exists():
            return root_candidate
    return target


def load_config(config_path: Path | None = None) -> AppConfig:
    """Load and validate application configuration from a YAML file.

    Args:
        config_path: Optional path to a YAML configuration file. Defaults to
            ``configs/default.yaml`` relative to the working directory or project root.

    Returns:
        Validated ``AppConfig`` instance.

    Raises:
        FileNotFoundError: If the configuration file does not exist.
        pydantic.ValidationError: If the YAML contents fail schema or domain validation.
    """
    resolved = _resolve_config_path(config_path)
    if not resolved.is_file():
        raise FileNotFoundError(f"Configuration file not found: {resolved}")

    with resolved.open("r", encoding="utf-8") as handle:
        raw_data = yaml.safe_load(handle)

    if raw_data is None:
        raw_data = {}

    return AppConfig.model_validate(raw_data)

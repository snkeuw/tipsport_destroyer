"""Tests for configuration validation and Phase 1 CLI commands."""

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError
from typer.testing import CliRunner

from tennis_fair_pricer import __version__, load_config
from tennis_fair_pricer.cli import app
from tennis_fair_pricer.config import AppConfig

runner = CliRunner()


def _load_default_dict() -> dict:
    with Path("configs/default.yaml").open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def test_load_default_config_succeeds() -> None:
    """Default YAML config loads cleanly and matches expected baseline parameters."""
    cfg = load_config()

    assert isinstance(cfg, AppConfig)
    assert cfg.data.tours == ["ATP", "WTA"]
    assert cfg.data.start_year == 2013
    assert cfg.data.holdout_start_year == 2025
    assert cfg.data.target_best_of == 3
    assert cfg.simulation.n_paths == 10_000
    assert cfg.pricing.default_margin == 0.0


def test_invalid_chronological_split_raises_validation_error() -> None:
    """Overlapping holdout and train/validation years must fail validation."""
    payload = _load_default_dict()
    payload["data"]["holdout_start_year"] = payload["data"]["train_val_end_year"]

    with pytest.raises(ValidationError, match="Chronological split years"):
        AppConfig.model_validate(payload)


def test_unknown_config_key_raises_validation_error() -> None:
    """Unknown YAML keys must be rejected via extra='forbid'."""
    payload = _load_default_dict()
    payload["pricing"]["unexpected_flag"] = True

    with pytest.raises(ValidationError):
        AppConfig.model_validate(payload)


@pytest.mark.parametrize(
    ("default_margin", "max_margin"),
    [
        (-0.01, 0.10),
        (0.11, 0.10),
    ],
)
def test_invalid_margin_raises_validation_error(
    default_margin: float, max_margin: float
) -> None:
    """Negative margins or default_margin > max_margin must be rejected."""
    payload = _load_default_dict()
    payload["pricing"]["default_margin"] = default_margin
    payload["pricing"]["max_margin"] = max_margin

    with pytest.raises(ValidationError):
        AppConfig.model_validate(payload)


def test_missing_config_file_raises_file_not_found(tmp_path: Path) -> None:
    """Requesting a nonexistent config path raises FileNotFoundError."""
    missing_path = tmp_path / "does_not_exist.yaml"

    with pytest.raises(FileNotFoundError):
        load_config(missing_path)


def test_cli_version_command() -> None:
    """CLI `version` command prints package name and version."""
    result = runner.invoke(app, ["version"])

    assert result.exit_code == 0
    assert f"tennis-fair-pricer {__version__}" in result.stdout


def test_cli_show_config_command() -> None:
    """CLI `show-config` command outputs valid JSON matching AppConfig."""
    result = runner.invoke(app, ["show-config"])

    assert result.exit_code == 0
    parsed = AppConfig.model_validate_json(result.stdout)
    assert parsed.simulation.n_paths == 10_000

"""Unit tests for raw CSV discovery, cleaning invariants, Parquet, and DuckDB views."""

from pathlib import Path

import numpy as np
import pandas as pd

from tennis_fair_pricer.data import (
    build_duckdb_views,
    clean_matches,
    discover_match_csvs,
    load_silver_parquet,
    run_eda_summary,
    save_silver_parquet,
)
from tennis_fair_pricer.data.ingest import REQUIRED_RAW_COLUMNS


def _make_raw_row(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {col: None for col in REQUIRED_RAW_COLUMNS}
    base.update(
        {
            "tourney_id": "2024-0400",
            "tourney_name": "Test Open",
            "surface": "Hard",
            "draw_size": 32,
            "tourney_level": "250",
            "indoor": "O",
            "tourney_date": 20240501,
            "match_num": 1,
            "winner_id": "P1",
            "winner_name": "Carlos Alcaraz",
            "winner_hand": "R",
            "winner_ht": 183,
            "winner_ioc": "ESP",
            "winner_age": 21.0,
            "winner_rank": 2,
            "winner_rank_points": 8000,
            "loser_id": "P2",
            "loser_name": "Jannik Sinner",
            "loser_hand": "R",
            "loser_ht": 191,
            "loser_ioc": "ITA",
            "loser_age": 22.5,
            "loser_rank": 1,
            "loser_rank_points": 9000,
            "score": "6-4 6-4",
            "best_of": 3,
            "round": "QF",
            "minutes": 95,
            "w_ace": 8,
            "w_df": 2,
            "w_svpt": 60,
            "w_1stIn": 40,
            "w_1stWon": 32,
            "w_2ndWon": 12,
            "w_SvGms": 10,
            "w_bpSaved": 2,
            "w_bpFaced": 3,
            "l_ace": 10,
            "l_df": 3,
            "l_svpt": 64,
            "l_1stIn": 42,
            "l_1stWon": 30,
            "l_2ndWon": 10,
            "l_SvGms": 10,
            "l_bpSaved": 3,
            "l_bpFaced": 6,
            "tour": "ATP",
            "season_year": 2024,
            "source_file": "2024.csv",
        }
    )
    base.update(overrides)
    return base


def test_clean_matches_filters_walkovers_and_flags_ret_and_bo5() -> None:
    """Walkovers are dropped; RET and BO5 update rate history but are excluded from BO3 eval."""
    raw = pd.DataFrame(
        [
            _make_raw_row(match_num=1, score="6-4 6-4", best_of=3),
            _make_raw_row(match_num=2, score="W/O", best_of=3),
            _make_raw_row(match_num=3, score="6-4 2-1 RET", best_of=3),
            _make_raw_row(match_num=4, score="6-4 6-4 6-4", best_of=5, tourney_level="G"),
        ]
    )

    cleaned = clean_matches(raw)

    assert len(cleaned) == 3
    assert not cleaned["is_walkover"].any()

    completed_bo3 = cleaned.loc[cleaned["match_num"] == 1].iloc[0]
    ret_bo3 = cleaned.loc[cleaned["match_num"] == 3].iloc[0]
    completed_bo5 = cleaned.loc[cleaned["match_num"] == 4].iloc[0]

    assert completed_bo3["use_for_bo3_eval"]
    assert completed_bo3["use_for_rate_history"]

    assert ret_bo3["is_retirement"]
    assert not ret_bo3["is_completed"]
    assert ret_bo3["use_for_rate_history"]
    assert not ret_bo3["use_for_bo3_eval"]

    assert not completed_bo5["is_bo3"]
    assert completed_bo5["use_for_rate_history"]
    assert not completed_bo5["use_for_bo3_eval"]


def test_clean_matches_normalizes_indoor_surface_and_invalid_stats() -> None:
    """Indoor '0' maps to 'O', missing surface maps to 'Unknown', and bad svpt voids stats."""
    raw = pd.DataFrame(
        [
            _make_raw_row(match_num=1, indoor="0", surface=None),
            _make_raw_row(match_num=2, w_svpt=0, w_ace=0, w_1stIn=0, w_1stWon=0, w_2ndWon=0),
            _make_raw_row(match_num=3, w_ace=70, w_svpt=60),
        ]
    )

    cleaned = clean_matches(raw)

    r1 = cleaned.loc[cleaned["match_num"] == 1].iloc[0]
    r2 = cleaned.loc[cleaned["match_num"] == 2].iloc[0]
    r3 = cleaned.loc[cleaned["match_num"] == 3].iloc[0]

    assert r1["indoor"] == "O"
    assert r1["surface"] == "Unknown"
    assert r1["has_valid_stats"]

    assert not r2["has_valid_stats"]
    assert np.isnan(r2["w_ace_rate"])
    assert not r2["use_for_bo3_eval"]

    assert not r3["has_valid_stats"]
    assert np.isnan(r3["total_aces"])


def test_clean_matches_strict_chronological_sort() -> None:
    """Matches must sort strictly by (tourney_date, tourney_id, round_order, match_num)."""
    raw = pd.DataFrame(
        [
            _make_raw_row(tourney_date=20240501, tourney_id="T1", round="F", match_num=10),
            _make_raw_row(tourney_date=20240501, tourney_id="T1", round="R32", match_num=50),
            _make_raw_row(tourney_date=20240501, tourney_id="T1", round="QF", match_num=20),
            _make_raw_row(tourney_date=20240424, tourney_id="T0", round="F", match_num=1),
        ]
    )

    cleaned = clean_matches(raw)

    assert cleaned["round"].tolist() == ["F", "R32", "QF", "F"]
    assert cleaned["tourney_id"].tolist() == ["T0", "T1", "T1", "T1"]


def test_clean_matches_optional_odds_matching() -> None:
    """Optional ML odds align by normalized player name and date tolerance."""
    raw = pd.DataFrame([_make_raw_row(tourney_date=20240501)])
    odds = pd.DataFrame(
        [
            {
                "tour": "ATP",
                "odds_date": pd.Timestamp("2024-05-03"),
                "odds_winner": "Alcaraz C.",
                "odds_loser": "Sinner J.",
                "ml_odds_winner": 1.85,
                "ml_odds_loser": 2.05,
                "ml_odds_source": "pinnacle",
            }
        ]
    )

    cleaned = clean_matches(raw, odds_df=odds)
    row = cleaned.iloc[0]

    assert row["ml_odds_winner"] == 1.85
    assert row["ml_odds_loser"] == 2.05
    assert row["ml_odds_source"] == "pinnacle"


def test_parquet_and_duckdb_views_roundtrip(tmp_path: Path) -> None:
    """Saving Silver Parquet and building DuckDB views returns valid EDA tables."""
    raw = pd.DataFrame(
        [
            _make_raw_row(tour="ATP", season_year=2024, match_num=1, surface="Hard"),
            _make_raw_row(tour="WTA", season_year=2024, match_num=2, surface="Clay", w_ace=4),
        ]
    )
    cleaned = clean_matches(raw)

    processed_dir = tmp_path / "processed"
    parquet_path = save_silver_parquet(cleaned, processed_dir)
    loaded = load_silver_parquet(processed_dir)
    assert len(loaded) == 2

    duckdb_path = build_duckdb_views(
        parquet_path=parquet_path,
        duckdb_path=processed_dir / "tennis.duckdb",
    )
    summary = run_eda_summary(duckdb_path)

    assert set(summary.keys()) == {"overview", "yearly", "surface"}
    assert len(summary["overview"]) == 2
    assert summary["overview"]["bo3_eval_matches"].sum() == 2


def test_discover_match_csvs_with_subdirs(tmp_path: Path) -> None:
    """discover_match_csvs locates and sorts ATP and WTA CSVs inside tour subdirectories."""
    (tmp_path / "atp").mkdir()
    (tmp_path / "wta").mkdir()
    (tmp_path / "atp" / "2025 (1).csv").write_text("col\n1\n", encoding="utf-8")
    (tmp_path / "wta" / "2026_wta (1).csv").write_text("col\n1\n", encoding="utf-8")

    found = discover_match_csvs(tmp_path, tours=["ATP", "WTA"], start_year=2025, end_year=2026)

    assert [(f.tour, f.season_year) for f in found] == [("ATP", 2025), ("WTA", 2026)]


def test_clean_matches_canonicalizes_tournament_aliases() -> None:
    """Same-venue tournament spelling variants collapse canonically without merging ties."""
    raw = pd.DataFrame(
        [
            _make_raw_row(tour="ATP", match_num=1, tourney_name="Tour Finals"),
            _make_raw_row(tour="ATP", match_num=2, tourney_name="ATP Tour Finals"),
            _make_raw_row(tour="ATP", match_num=3, tourney_name="Shanghai"),
            _make_raw_row(tour="ATP", match_num=4, tourney_name="Monte Carlo"),
            _make_raw_row(tour="ATP", match_num=5, tourney_name="Rio De Janeiro"),
            _make_raw_row(tour="ATP", match_num=6, tourney_name="Winston Salem"),
            _make_raw_row(tour="ATP", match_num=7, tourney_name="NextGen Finals"),
            _make_raw_row(tour="ATP", match_num=8, tourney_name="Davis Cup G1 PO: BAR vs ECU"),
            _make_raw_row(tour="WTA", match_num=9, tourney_name="Prague Open"),
            _make_raw_row(tour="WTA", match_num=10, tourney_name="Rosmalen"),
            _make_raw_row(tour="WTA", match_num=11, tourney_name="Riyadh Finals"),
            _make_raw_row(tour="WTA", match_num=12, tourney_name="Cancun Finals"),
        ]
    )

    cleaned = clean_matches(raw).set_index("match_num")

    assert cleaned.loc[1, "tourney_name"] == "ATP Finals"
    assert cleaned.loc[2, "tourney_name"] == "ATP Finals"
    assert cleaned.loc[3, "tourney_name"] == "Shanghai Masters"
    assert cleaned.loc[4, "tourney_name"] == "Monte Carlo Masters"
    assert cleaned.loc[5, "tourney_name"] == "Rio de Janeiro"
    assert cleaned.loc[6, "tourney_name"] == "Winston-Salem"
    assert cleaned.loc[7, "tourney_name"] == "Next Gen ATP Finals"
    assert cleaned.loc[8, "tourney_name"] == "Davis Cup G1 PO: BAR vs ECU"
    assert cleaned.loc[9, "tourney_name"] == "Prague"
    assert cleaned.loc[10, "tourney_name"] == "'s-Hertogenbosch"
    assert cleaned.loc[11, "tourney_name"] == "WTA Finals"
    assert cleaned.loc[12, "tourney_name"] == "Cancun Finals"

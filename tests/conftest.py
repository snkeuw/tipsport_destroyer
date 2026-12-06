"""Shared pytest fixtures and synthetic dataset builders."""

from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest

from tennis_fair_pricer.config import FeaturesConfig
from tennis_fair_pricer.data import clean_matches
from tennis_fair_pricer.data.ingest import REQUIRED_RAW_COLUMNS
from tennis_fair_pricer.features import build_feature_table


@pytest.fixture(scope="session")
def features_cfg() -> FeaturesConfig:
    """Standard FeaturesConfig used across synthetic pipeline tests."""
    return FeaturesConfig(
        elo_initial=1500.0,
        elo_k_base=32.0,
        elo_surface_weight=0.5,
        ewma_half_life_days=180.0,
        eb_prior_strength_svpt=300.0,
        court_speed_prior_matches=30,
    )


@pytest.fixture(scope="session")
def synthetic_dataset_factory(
    features_cfg: FeaturesConfig,
) -> Callable[..., tuple[pd.DataFrame, pd.DataFrame]]:
    """Return a factory generating cleaned synthetic ATP/WTA Silver and feature DataFrames."""

    def _build(
        n_matches: int = 120,
        seed: int = 77,
        n_players: int = 10,
        tourney_group_size: int = 6,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        rng = np.random.default_rng(seed)
        rows = []
        players = [f"P{i}" for i in range(1, n_players + 1)]

        for idx in range(n_matches):
            w_idx, l_idx = rng.choice(len(players), size=2, replace=False)
            tour = "ATP" if idx % 2 == 0 else "WTA"
            year = 2022 if idx < n_matches * 0.7 else 2023
            w_svpt = int(rng.integers(55, 92))
            l_svpt = int(rng.integers(55, 92))
            w_1st_in = int(0.62 * w_svpt)
            l_1st_in = int(0.60 * l_svpt)
            grp = idx // tourney_group_size

            row: dict[str, object] = {col: None for col in REQUIRED_RAW_COLUMNS}
            row.update(
                {
                    "tourney_id": f"{year}-{200 + grp}",
                    "tourney_name": "City Open",
                    "surface": "Hard" if idx % 3 != 0 else "Clay",
                    "draw_size": 32,
                    "tourney_level": "250",
                    "indoor": "O",
                    "tourney_date": year * 10000 + 201 + grp * 7,
                    "match_num": (idx % tourney_group_size) + 1,
                    "winner_id": players[w_idx],
                    "winner_name": f"Player {players[w_idx]}",
                    "winner_hand": "R",
                    "winner_ht": 188 if tour == "ATP" else 174,
                    "winner_ioc": "USA",
                    "winner_age": 24.0,
                    "winner_rank": int(w_idx + 1),
                    "winner_rank_points": 2000,
                    "loser_id": players[l_idx],
                    "loser_name": f"Player {players[l_idx]}",
                    "loser_hand": "L" if l_idx % 4 == 0 else "R",
                    "loser_ht": 184 if tour == "ATP" else 172,
                    "loser_ioc": "ESP",
                    "loser_age": 25.0,
                    "loser_rank": int(l_idx + 1),
                    "loser_rank_points": 1800,
                    "score": "6-4 6-4",
                    "best_of": 3,
                    "round": "R32",
                    "minutes": 90,
                    "w_ace": int(rng.binomial(w_svpt, 0.08 if tour == "ATP" else 0.04)),
                    "w_df": int(rng.binomial(w_svpt, 0.04)),
                    "w_svpt": w_svpt,
                    "w_1stIn": w_1st_in,
                    "w_1stWon": int(0.72 * w_1st_in),
                    "w_2ndWon": int(0.50 * (w_svpt - w_1st_in)),
                    "w_SvGms": 10,
                    "w_bpSaved": 2,
                    "w_bpFaced": 3,
                    "l_ace": int(rng.binomial(l_svpt, 0.07 if tour == "ATP" else 0.035)),
                    "l_df": int(rng.binomial(l_svpt, 0.05)),
                    "l_svpt": l_svpt,
                    "l_1stIn": l_1st_in,
                    "l_1stWon": int(0.65 * l_1st_in),
                    "l_2ndWon": int(0.45 * (l_svpt - l_1st_in)),
                    "l_SvGms": 10,
                    "l_bpSaved": 2,
                    "l_bpFaced": 5,
                    "tour": tour,
                    "season_year": year,
                    "source_file": "synth.csv",
                }
            )
            rows.append(row)

        silver = clean_matches(pd.DataFrame(rows))
        return silver, build_feature_table(silver, features_cfg)

    return _build

"""Automated anti-leakage invariance and domain sanity tests for Phase 3 features."""

from datetime import date

import pandas as pd

from tennis_fair_pricer.config import FeaturesConfig
from tennis_fair_pricer.data import clean_matches
from tennis_fair_pricer.data.ingest import REQUIRED_RAW_COLUMNS
from tennis_fair_pricer.features import build_feature_table
from tennis_fair_pricer.features.court_speed import CourtSpeedTracker
from tennis_fair_pricer.features.rates import PlayerRateTracker


def _raw_row(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {col: None for col in REQUIRED_RAW_COLUMNS}
    base.update(
        {
            "tourney_id": "2023-0500",
            "tourney_name": "City Open",
            "surface": "Hard",
            "draw_size": 32,
            "tourney_level": "500",
            "indoor": "O",
            "tourney_date": 20230301,
            "match_num": 1,
            "winner_id": "P1",
            "winner_name": "Server One",
            "winner_hand": "R",
            "winner_ht": 193,
            "winner_ioc": "USA",
            "winner_age": 24.0,
            "winner_rank": 10,
            "winner_rank_points": 3000,
            "loser_id": "P2",
            "loser_name": "Returner Two",
            "loser_hand": "R",
            "loser_ht": 180,
            "loser_ioc": "ESP",
            "loser_age": 25.0,
            "loser_rank": 15,
            "loser_rank_points": 2500,
            "score": "6-4 6-4",
            "best_of": 3,
            "round": "R32",
            "minutes": 90,
            "w_ace": 10,
            "w_df": 2,
            "w_svpt": 60,
            "w_1stIn": 40,
            "w_1stWon": 32,
            "w_2ndWon": 11,
            "w_SvGms": 10,
            "w_bpSaved": 2,
            "w_bpFaced": 3,
            "l_ace": 4,
            "l_df": 4,
            "l_svpt": 60,
            "l_1stIn": 38,
            "l_1stWon": 26,
            "l_2ndWon": 10,
            "l_SvGms": 10,
            "l_bpSaved": 3,
            "l_bpFaced": 6,
            "tour": "ATP",
            "season_year": 2023,
            "source_file": "2023.csv",
        }
    )
    base.update(overrides)
    return base


def _build_multi_season_silver() -> pd.DataFrame:
    rows = []
    # 2022 tournament (4 matches)
    for idx, (rnd, winner, loser) in enumerate(
        [("R32", "P1", "P3"), ("R32", "P2", "P4"), ("QF", "P1", "P2"), ("F", "P1", "P4")],
        start=1,
    ):
        rows.append(
            _raw_row(
                tourney_id="2022-0500",
                tourney_date=20220301,
                season_year=2022,
                round=rnd,
                match_num=idx,
                winner_id=winner,
                loser_id=loser,
            )
        )
    # 2023 tournament (4 matches across rounds)
    for idx, (rnd, winner, loser) in enumerate(
        [("R32", "P1", "P2"), ("R32", "P3", "P4"), ("QF", "P1", "P3"), ("F", "P1", "P4")],
        start=1,
    ):
        rows.append(
            _raw_row(
                tourney_id="2023-0500",
                tourney_date=20230301,
                season_year=2023,
                round=rnd,
                match_num=idx,
                winner_id=winner,
                loser_id=loser,
            )
        )
    # 2024 tournament (4 matches)
    for idx, (rnd, winner, loser) in enumerate(
        [("R32", "P2", "P3"), ("R32", "P4", "P1"), ("QF", "P2", "P4"), ("F", "P2", "P1")],
        start=1,
    ):
        rows.append(
            _raw_row(
                tourney_id="2024-0500",
                tourney_date=20240301,
                season_year=2024,
                round=rnd,
                match_num=idx,
                winner_id=winner,
                loser_id=loser,
            )
        )
    return clean_matches(pd.DataFrame(rows))


def _feature_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if not c.startswith("target_")]


def test_future_masking_invariance_exact() -> None:
    """Mutating or appending future matches must change zero bits of earlier features."""
    cfg = FeaturesConfig(
        elo_initial=1500.0,
        elo_k_base=32.0,
        elo_surface_weight=0.5,
        ewma_half_life_days=180.0,
        eb_prior_strength_svpt=300.0,
        court_speed_prior_matches=30,
    )
    silver_orig = _build_multi_season_silver()
    feat_orig = build_feature_table(silver_orig, cfg)

    cutoff = 6  # Mid-2023 tournament
    silver_mut = silver_orig.copy()
    # Mutate all future matches (> cutoff) drastically and flip winners
    future_mask = silver_mut.index > cutoff
    silver_mut.loc[future_mask, "w_ace"] = 45.0
    silver_mut.loc[future_mask, "w_df"] = 20.0
    silver_mut.loc[future_mask, "l_ace"] = 0.0
    silver_mut.loc[future_mask, "w_ace_rate"] = 45.0 / 60.0
    silver_mut.loc[future_mask, "l_ace_rate"] = 0.0
    silver_mut.loc[future_mask, ["winner_id", "loser_id"]] = silver_mut.loc[
        future_mask, ["loser_id", "winner_id"]
    ].to_numpy()

    # Append brand-new future matches in 2025
    extra = clean_matches(
        pd.DataFrame(
            [
                _raw_row(
                    tourney_id="2025-0500",
                    tourney_date=20250301,
                    season_year=2025,
                    match_num=99,
                    w_ace=30,
                    w_df=15,
                )
            ]
        )
    )
    silver_mut = pd.concat([silver_mut, extra], ignore_index=True)
    feat_mut = build_feature_table(silver_mut, cfg)

    cols = _feature_cols(feat_orig)
    pd.testing.assert_frame_equal(
        feat_orig.iloc[: cutoff + 1][cols],
        feat_mut.iloc[: cutoff + 1][cols],
        check_exact=True,
    )


def test_same_tournament_round_anti_leakage_and_forward_flow() -> None:
    """Later rounds (QF/F) must not leak into earlier rounds (R32), while R32 feeds QF."""
    cfg = FeaturesConfig(
        elo_initial=1500.0,
        elo_k_base=32.0,
        elo_surface_weight=0.5,
        ewma_half_life_days=180.0,
        eb_prior_strength_svpt=300.0,
        court_speed_prior_matches=30,
    )
    silver_base = _build_multi_season_silver()
    feat_base = build_feature_table(silver_base, cfg)

    # Mutate QF & F in 2023 -> R32 in 2023 must remain bit-identical
    silver_qf_mut = silver_base.copy()
    mask_qf_f = (silver_qf_mut["tourney_id"] == "2023-0500") & (
        silver_qf_mut["round"].isin(["QF", "F"])
    )
    silver_qf_mut.loc[mask_qf_f, "w_ace"] = 40.0
    silver_qf_mut.loc[mask_qf_f, "w_ace_rate"] = 40.0 / 60.0
    feat_qf_mut = build_feature_table(silver_qf_mut, cfg)

    r32_2023_idx = feat_base.index[
        (feat_base["tourney_id"] == "2023-0500") & (feat_base["round"] == "R32")
    ]
    cols = _feature_cols(feat_base)
    pd.testing.assert_frame_equal(
        feat_base.loc[r32_2023_idx, cols],
        feat_qf_mut.loc[r32_2023_idx, cols],
        check_exact=True,
    )

    # Mutate R32 in 2023 -> QF in 2023 MUST reflect higher same_tourney_ace_rate
    silver_r32_mut = silver_base.copy()
    mask_r32 = (silver_r32_mut["tourney_id"] == "2023-0500") & (
        silver_r32_mut["round"] == "R32"
    )
    silver_r32_mut.loc[mask_r32, "w_ace"] = 35.0
    silver_r32_mut.loc[mask_r32, "l_ace"] = 35.0
    silver_r32_mut.loc[mask_r32, "w_ace_rate"] = 35.0 / 60.0
    silver_r32_mut.loc[mask_r32, "l_ace_rate"] = 35.0 / 60.0
    feat_r32_mut = build_feature_table(silver_r32_mut, cfg)

    qf_2023_idx = feat_base.index[
        (feat_base["tourney_id"] == "2023-0500") & (feat_base["round"] == "QF")
    ]
    assert (
        feat_r32_mut.loc[qf_2023_idx, "same_tourney_ace_rate"].iloc[0]
        > feat_base.loc[qf_2023_idx, "same_tourney_ace_rate"].iloc[0]
    )


def test_target_symmetrization_is_balanced_and_deterministic() -> None:
    """Deterministic A/B orientation yields both 0 and 1 wins and identical reruns."""
    cfg = FeaturesConfig(
        elo_initial=1500.0,
        elo_k_base=32.0,
        elo_surface_weight=0.5,
        ewma_half_life_days=180.0,
        eb_prior_strength_svpt=300.0,
        court_speed_prior_matches=30,
    )
    rows = [
        _raw_row(tourney_id="2024-0001", match_num=i, tourney_date=20240101 + i)
        for i in range(1, 31)
    ]
    silver = clean_matches(pd.DataFrame(rows))
    f1 = build_feature_table(silver, cfg)
    f2 = build_feature_table(silver, cfg)

    pd.testing.assert_frame_equal(f1, f2, check_exact=True)
    win_rate = f1["target_a_won"].mean()
    assert 0.25 <= win_rate <= 0.75


def test_cold_start_and_returner_matchup_effect() -> None:
    """Unseen players receive finite priors; facing an elite returner lowers ace matchup."""
    cfg = FeaturesConfig(
        elo_initial=1500.0,
        elo_k_base=32.0,
        elo_surface_weight=0.5,
        ewma_half_life_days=180.0,
        eb_prior_strength_svpt=300.0,
        court_speed_prior_matches=30,
    )
    # Build history: ELITE_RET concedes 0 aces; WEAK_RET concedes 18 aces per match
    history = []
    for i in range(1, 8):
        history.append(
            _raw_row(
                tourney_id=f"2024-010{i}",
                tourney_date=20240101 + i,
                match_num=1,
                winner_id="ELITE_RET",
                loser_id=f"OPP_E_{i}",
                l_ace=0,
                l_svpt=60,
            )
        )
        history.append(
            _raw_row(
                tourney_id=f"2024-020{i}",
                tourney_date=20240101 + i,
                match_num=2,
                winner_id="WEAK_RET",
                loser_id=f"OPP_W_{i}",
                l_ace=18,
                l_svpt=60,
            )
        )
    # Target matches on same day with SRV vs ELITE_RET and SRV vs WEAK_RET
    history.append(
        _raw_row(
            tourney_id="2024-0900",
            tourney_date=20240201,
            match_num=1,
            winner_id="SRV",
            loser_id="ELITE_RET",
        )
    )
    history.append(
        _raw_row(
            tourney_id="2024-0901",
            tourney_date=20240201,
            match_num=2,
            winner_id="SRV",
            loser_id="WEAK_RET",
        )
    )
    feat = build_feature_table(clean_matches(pd.DataFrame(history)), cfg)

    row_elite = feat.loc[feat["tourney_id"] == "2024-0900"].iloc[0]
    row_weak = feat.loc[feat["tourney_id"] == "2024-0901"].iloc[0]

    mult_vs_elite = (
        row_elite["a_ace_matchup_mult"]
        if row_elite["player_a_id"] == "SRV"
        else row_elite["b_ace_matchup_mult"]
    )
    mult_vs_weak = (
        row_weak["a_ace_matchup_mult"]
        if row_weak["player_a_id"] == "SRV"
        else row_weak["b_ace_matchup_mult"]
    )

    assert pd.notna(mult_vs_elite)
    assert mult_vs_elite < mult_vs_weak


def test_recent_df_slump_and_surface_switch_isolation() -> None:
    """Recent DF spike raises df_recent_momentum; surface switch isolates court speed."""
    cfg = FeaturesConfig(
        elo_initial=1500.0,
        elo_k_base=32.0,
        elo_surface_weight=0.5,
        ewma_half_life_days=180.0,
        eb_prior_strength_svpt=300.0,
        court_speed_prior_matches=30,
    )
    rows = [
        # 2022-2023: City Open on Clay with very low aces (1 ace per player)
        _raw_row(
            tourney_id="2022-0700",
            tourney_name="Switch Open",
            surface="Clay",
            tourney_date=20220601,
            season_year=2022,
            match_num=1,
            winner_id="DF_GUY",
            loser_id="OTHER_1",
            w_ace=1,
            l_ace=1,
            w_df=1,
        ),
        _raw_row(
            tourney_id="2023-0700",
            tourney_name="Switch Open",
            surface="Clay",
            tourney_date=20230601,
            season_year=2023,
            match_num=1,
            winner_id="DF_GUY",
            loser_id="OTHER_2",
            w_ace=1,
            l_ace=1,
            w_df=1,
        ),
        # Recent 2024 DF slump: 12 double faults in 60 svpt
        _raw_row(
            tourney_id="2024-0699",
            tourney_name="Warmup",
            surface="Grass",
            tourney_date=20240525,
            season_year=2024,
            match_num=1,
            winner_id="DF_GUY",
            loser_id="OTHER_3",
            w_ace=10,
            w_df=12,
        ),
        # Switch Open moves to Grass in 2024
        _raw_row(
            tourney_id="2024-0700",
            tourney_name="Switch Open",
            surface="Grass",
            tourney_date=20240601,
            season_year=2024,
            match_num=1,
            winner_id="DF_GUY",
            loser_id="OTHER_4",
        ),
    ]

    feat = build_feature_table(clean_matches(pd.DataFrame(rows)), cfg)
    target = feat.loc[feat["tourney_id"] == "2024-0700"].iloc[0]

    momentum = (
        target["a_df_recent_momentum"]
        if target["player_a_id"] == "DF_GUY"
        else target["b_df_recent_momentum"]
    )
    assert momentum > 0.0
    # Grass Switch Open must not inherit the prior Clay tournament's effective matches
    assert target["tourney_hist_eff_matches"] == 0.0


def test_recent_n_matches_window_ignores_calendar_gaps_and_evicts_old() -> None:
    """Rolling last-N window ignores calendar gaps and evicts matches beyond maxlen."""
    tracker = PlayerRateTracker(
        short_half_life_days=28.0,
        med_half_life_days=180.0,
        recent_matches_window=3,
        recent_prior_strength_svpt=100.0,
    )
    tracker.update_match(
        tour="ATP",
        surface="Hard",
        match_ordinal=1,
        w_id="S1",
        l_id="O1",
        w_svpt=60.0,
        w_ace=20.0,
        w_df=0.0,
        w_1st_in=40.0,
        w_1st_won=32.0,
        w_2nd_won=12.0,
        l_svpt=60.0,
        l_ace=2.0,
        l_df=3.0,
        l_1st_in=36.0,
        l_1st_won=24.0,
        l_2nd_won=10.0,
    )

    f_day2 = tracker.get_pre_match("ATP", "S1", "Hard", match_ordinal=2)
    f_gap = tracker.get_pre_match("ATP", "S1", "Hard", match_ordinal=92)
    assert f_day2["ace_rate_last_n"] > f_day2["ace_rate_med"]
    assert f_gap["ace_rate_last_n"] > f_gap["ace_rate_short"]

    # Feed 3 zero-ace matches so the initial 20-ace match is evicted from deque(maxlen=3)
    for idx in range(3):
        tracker.update_match(
            tour="ATP",
            surface="Hard",
            match_ordinal=100 + idx,
            w_id="S1",
            l_id=f"O{idx + 2}",
            w_svpt=60.0,
            w_ace=0.0,
            w_df=0.0,
            w_1st_in=40.0,
            w_1st_won=32.0,
            w_2nd_won=12.0,
            l_svpt=60.0,
            l_ace=2.0,
            l_df=3.0,
            l_1st_in=36.0,
            l_1st_won=24.0,
            l_2nd_won=10.0,
        )

    hist = tracker._players[("ATP", "S1")]
    assert len(hist.recent_matches) == 3
    f_after_evict = tracker.get_pre_match("ATP", "S1", "Hard", match_ordinal=105)
    assert f_after_evict["ace_rate_last_n"] < f_after_evict["ace_rate_med"]


def test_recent_n_matches_geometric_decay_weights_newest_more() -> None:
    """With geometric decay < 1.0, having a spike match most recently raises ace_rate_last_n."""

    def _run_sequence(ace_seq: list[float]) -> float:
        tracker = PlayerRateTracker(
            short_half_life_days=28.0,
            med_half_life_days=180.0,
            recent_matches_window=4,
            recent_matches_decay=0.90,
            recent_prior_strength_svpt=100.0,
        )
        for idx, ace_cnt in enumerate(ace_seq, start=1):
            tracker.update_match(
                tour="ATP",
                surface="Hard",
                match_ordinal=idx,
                w_id="S1",
                l_id=f"O{idx}",
                w_svpt=60.0,
                w_ace=ace_cnt,
                w_df=1.0,
                w_1st_in=40.0,
                w_1st_won=30.0,
                w_2nd_won=10.0,
                l_svpt=60.0,
                l_ace=3.0,
                l_df=2.0,
                l_1st_in=36.0,
                l_1st_won=24.0,
                l_2nd_won=10.0,
            )
        return tracker.get_pre_match("ATP", "S1", "Hard", match_ordinal=10)["ace_rate_last_n"]

    oldest_spike = _run_sequence([18.0, 2.0, 2.0, 2.0])
    newest_spike = _run_sequence([2.0, 2.0, 2.0, 18.0])
    assert newest_spike > oldest_spike


def test_decayed_league_and_court_baselines_adapt_to_era_shift() -> None:
    """Decayed baselines forget stale 2015 high-DF era once 2018 low-DF matches accumulate."""
    rate_tracker = PlayerRateTracker(baseline_half_life_days=365.0, prior_strength_svpt=300.0)
    court_tracker = CourtSpeedTracker(env_half_life_days=365.0)

    ord_2015 = date(2015, 6, 1).toordinal()
    for idx in range(25):
        d = ord_2015 + idx
        rate_tracker.update_match(
            tour="ATP",
            surface="Hard",
            match_ordinal=d,
            w_id=f"A{idx}",
            l_id=f"B{idx}",
            w_svpt=80.0,
            w_ace=6.0,
            w_df=10.0,
            w_1st_in=48.0,
            w_1st_won=36.0,
            w_2nd_won=15.0,
            l_svpt=80.0,
            l_ace=6.0,
            l_df=10.0,
            l_1st_in=48.0,
            l_1st_won=36.0,
            l_2nd_won=15.0,
        )
        court_tracker.update(
            tour="ATP",
            tourney_id=f"2015-{idx}",
            tourney_name=f"OldOpen{idx}",
            surface="Hard",
            indoor="O",
            season_year=2015,
            match_ace_rate=0.075,
            match_df_rate=0.125,
            match_spw_rate=0.6375,
            expected_match_ace_rate=0.075,
            match_ordinal=d,
        )

    ord_2018 = date(2018, 10, 1).toordinal()
    for idx in range(25):
        d = ord_2018 + idx
        rate_tracker.update_match(
            tour="ATP",
            surface="Hard",
            match_ordinal=d,
            w_id=f"C{idx}",
            l_id=f"D{idx}",
            w_svpt=80.0,
            w_ace=6.0,
            w_df=1.0,
            w_1st_in=48.0,
            w_1st_won=36.0,
            w_2nd_won=15.0,
            l_svpt=80.0,
            l_ace=6.0,
            l_df=1.0,
            l_1st_in=48.0,
            l_1st_won=36.0,
            l_2nd_won=15.0,
        )
        court_tracker.update(
            tour="ATP",
            tourney_id=f"2018-{idx}",
            tourney_name=f"NewOpen{idx}",
            surface="Hard",
            indoor="O",
            season_year=2018,
            match_ace_rate=0.075,
            match_df_rate=0.0125,
            match_spw_rate=0.6375,
            expected_match_ace_rate=0.075,
            match_ordinal=d,
        )

    ord_2019 = date(2019, 1, 15).toordinal()
    league_base = rate_tracker.get_tour_surface_baseline("ATP", "Hard", match_ordinal=ord_2019)
    court_base = court_tracker.get_pre_match(
        tour="ATP",
        tourney_id="2019-NEW",
        tourney_name="Brand New Event",
        surface="Hard",
        indoor="O",
        season_year=2019,
        match_ordinal=ord_2019,
    )
    # 2015 DF rate was 12.5%, 2018 was 1.25%; decayed 2019 baseline must lie near recent low-DF era
    assert league_base["df_rate"] < 0.030
    assert court_base["tourney_hist_df_rate"] < 0.030


def test_atp_hard_subsurface_hierarchy_and_wta_three_surface() -> None:
    """ATP Hard splits hierarchically into Hard_I / Hard_O while WTA remains 3-surface."""
    tracker = PlayerRateTracker(
        prior_strength_svpt=300.0,
        subsurface_prior_strength_svpt=200.0,
        baseline_half_life_days=365.0,
    )
    d0 = date(2024, 1, 1).toordinal()

    # Build ATP league shift: Hard_I has higher aces & lower DF than Hard_O
    for idx in range(20):
        tracker.update_match(
            tour="ATP",
            surface="Hard",
            indoor="I",
            match_ordinal=d0 + idx,
            w_id=f"IN_A{idx}",
            l_id=f"IN_B{idx}",
            w_svpt=100.0,
            w_ace=15.0,
            w_df=1.0,
            w_1st_in=65.0,
            w_1st_won=50.0,
            w_2nd_won=20.0,
            l_svpt=100.0,
            l_ace=15.0,
            l_df=1.0,
            l_1st_in=65.0,
            l_1st_won=50.0,
            l_2nd_won=20.0,
        )
        tracker.update_match(
            tour="ATP",
            surface="Hard",
            indoor="O",
            match_ordinal=d0 + idx,
            w_id=f"OUT_A{idx}",
            l_id=f"OUT_B{idx}",
            w_svpt=100.0,
            w_ace=7.0,
            w_df=6.0,
            w_1st_in=60.0,
            w_1st_won=42.0,
            w_2nd_won=18.0,
            l_svpt=100.0,
            l_ace=7.0,
            l_df=6.0,
            l_1st_in=60.0,
            l_1st_won=42.0,
            l_2nd_won=18.0,
        )

    # P_HARD plays 8 high-ace Hard_O matches and 8 low-ace Clay matches (zero Hard_I so far)
    for idx in range(8):
        tracker.update_match(
            tour="ATP",
            surface="Hard",
            indoor="O",
            match_ordinal=d0 + 30 + idx,
            w_id="P_HARD",
            l_id=f"OPP_H{idx}",
            w_svpt=80.0,
            w_ace=16.0,
            w_df=3.0,
            w_1st_in=52.0,
            w_1st_won=40.0,
            w_2nd_won=15.0,
            l_svpt=80.0,
            l_ace=4.0,
            l_df=3.0,
            l_1st_in=48.0,
            l_1st_won=30.0,
            l_2nd_won=14.0,
        )
        tracker.update_match(
            tour="ATP",
            surface="Clay",
            indoor="O",
            match_ordinal=d0 + 40 + idx,
            w_id="P_HARD",
            l_id=f"OPP_C{idx}",
            w_svpt=80.0,
            w_ace=2.0,
            w_df=3.0,
            w_1st_in=50.0,
            w_1st_won=32.0,
            w_2nd_won=14.0,
            l_svpt=80.0,
            l_ace=2.0,
            l_df=3.0,
            l_1st_in=50.0,
            l_1st_won=32.0,
            l_2nd_won=14.0,
        )

    d_eval = d0 + 60
    base_i = tracker.get_tour_surface_baseline("ATP", "Hard", d_eval, indoor="I")
    base_o = tracker.get_tour_surface_baseline("ATP", "Hard", d_eval, indoor="O")
    assert base_i["df_rate"] < base_o["df_rate"]
    assert base_i["ace_rate"] > base_o["ace_rate"]

    # Before playing any Hard_I match, P_HARD inherits parent Hard profile + indoor shift
    pre_i = tracker.get_pre_match("ATP", "P_HARD", "Hard", d_eval, indoor="I")
    pre_o = tracker.get_pre_match("ATP", "P_HARD", "Hard", d_eval, indoor="O")
    assert pre_i["ace_rate_surf"] > pre_o["ace_rate_surf"]
    assert pre_i["df_rate_surf"] < pre_o["df_rate_surf"]

    # After P_HARD plays high-ace Hard_I matches, Hard_I ace_rate_surf rises further
    for idx in range(5):
        tracker.update_match(
            tour="ATP",
            surface="Hard",
            indoor="I",
            match_ordinal=d_eval + idx,
            w_id="P_HARD",
            l_id=f"OPP_I{idx}",
            w_svpt=80.0,
            w_ace=24.0,
            w_df=0.0,
            w_1st_in=56.0,
            w_1st_won=46.0,
            w_2nd_won=16.0,
            l_svpt=80.0,
            l_ace=5.0,
            l_df=2.0,
            l_1st_in=48.0,
            l_1st_won=32.0,
            l_2nd_won=14.0,
        )
    post_i = tracker.get_pre_match("ATP", "P_HARD", "Hard", d_eval + 10, indoor="I")
    assert post_i["ace_rate_surf"] > pre_i["ace_rate_surf"]

    # WTA remains strictly 3-surface regardless of indoor flag
    tracker.update_match(
        tour="WTA",
        surface="Hard",
        indoor="I",
        match_ordinal=d0,
        w_id="W1",
        l_id="W2",
        w_svpt=70.0,
        w_ace=8.0,
        w_df=2.0,
        w_1st_in=45.0,
        w_1st_won=32.0,
        w_2nd_won=12.0,
        l_svpt=70.0,
        l_ace=2.0,
        l_df=5.0,
        l_1st_in=42.0,
        l_1st_won=26.0,
        l_2nd_won=10.0,
    )
    w_i = tracker.get_pre_match("WTA", "W1", "Hard", d0 + 1, indoor="I")
    w_o = tracker.get_pre_match("WTA", "W1", "Hard", d0 + 1, indoor="O")
    assert w_i == w_o

"""Schema standardization, domain filtering, and optional ML odds alignment."""

import re
import unicodedata

import numpy as np
import pandas as pd

ROUND_ORDER: dict[str, int] = {
    "R128": 1,
    "R64": 2,
    "R32": 3,
    "RR": 3,
    "R16": 4,
    "QF": 5,
    "SF": 6,
    "BR": 7,
    "3rd/4th": 7,
    "F": 8,
}

TOURNEY_TIER_MAP: dict[str, str] = {
    "G": "grand_slam",
    "F": "tour_finals",
    "W": "tour_finals",
    "M": "masters_1000",
    "1000": "masters_1000",
    "PM": "masters_1000",
    "P5": "masters_1000",
    "500": "tier_500",
    "P": "tier_500",
    "250": "tier_250",
    "I": "tier_250",
    "O": "olympics",
    "D": "team_cup",
    "A": "other_tour",
}

_NUMERIC_STAT_COLS: tuple[str, ...] = (
    "draw_size",
    "best_of",
    "minutes",
    "winner_seed",
    "winner_ht",
    "winner_age",
    "winner_rank",
    "winner_rank_points",
    "loser_seed",
    "loser_ht",
    "loser_age",
    "loser_rank",
    "loser_rank_points",
    "w_ace",
    "w_df",
    "w_svpt",
    "w_1stIn",
    "w_1stWon",
    "w_2ndWon",
    "w_SvGms",
    "w_bpSaved",
    "w_bpFaced",
    "l_ace",
    "l_df",
    "l_svpt",
    "l_1stIn",
    "l_1stWon",
    "l_2ndWon",
    "l_SvGms",
    "l_bpSaved",
    "l_bpFaced",
)

_SURFACE_NORMALIZATION: dict[str, str] = {
    "hard": "Hard",
    "clay": "Clay",
    "grass": "Grass",
    "carpet": "Carpet",
}


def _strip_accents(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in normalized if not unicodedata.combining(ch))


def _normalize_name_key(name: object) -> str:
    """Normalize player name into ``lastname_firstinitial`` for cross-source matching.

    Handles both ``"Carlos Alcaraz"`` (TML/Sackmann) and ``"Alcaraz C."`` (tennis-data.co.uk).
    """
    if pd.isna(name):
        return ""
    raw = _strip_accents(str(name).strip())
    if not raw:
        return ""

    cleaned = re.sub(r"[^A-Za-z\s.\-]", " ", raw)
    tokens = [
        tok.replace(".", "").strip().lower()
        for tok in cleaned.split()
        if tok.replace(".", "")
    ]
    if not tokens:
        return ""
    if len(tokens) == 1:
        return tokens[0]

    # tennis-data.co.uk format: "Alcaraz C." or "Del Potro J.M." -> short initial token at end
    if len(tokens[-1]) <= 2 and len(tokens[0]) > 2:
        last_name = "_".join(tokens[:-1])
        first_initial = tokens[-1][0]
    else:
        first_initial = tokens[0][0]
        last_name = "_".join(tokens[1:])

    return f"{last_name}_{first_initial}"


def _clean_string_series(series: pd.Series, default: str = "") -> pd.Series:
    cleaned = series.fillna(default).astype(str).str.strip()
    return cleaned.replace({"nan": default, "None": default, "<NA>": default})


def _attach_optional_odds(df: pd.DataFrame, odds_df: pd.DataFrame | None) -> pd.DataFrame:
    df["ml_odds_winner"] = np.nan
    df["ml_odds_loser"] = np.nan
    df["ml_odds_source"] = pd.Series(None, index=df.index, dtype="object")

    if odds_df is None or odds_df.empty or df.empty:
        return df

    work_matches = df[["match_id", "tour", "tourney_date", "winner_name", "loser_name"]].copy()
    work_matches["_w_key"] = work_matches["winner_name"].map(_normalize_name_key)
    work_matches["_l_key"] = work_matches["loser_name"].map(_normalize_name_key)

    work_odds = odds_df.copy()
    work_odds["_w_key"] = work_odds["odds_winner"].map(_normalize_name_key)
    work_odds["_l_key"] = work_odds["odds_loser"].map(_normalize_name_key)
    work_odds = work_odds[(work_odds["_w_key"] != "") & (work_odds["_l_key"] != "")]

    odds_cols = [
        "tour",
        "_w_key",
        "_l_key",
        "odds_date",
        "ml_odds_winner",
        "ml_odds_loser",
        "ml_odds_source",
    ]
    merged = work_matches.merge(
        work_odds[odds_cols],
        on=["tour", "_w_key", "_l_key"],
        how="inner",
    )
    if merged.empty:
        return df

    merged["_date_diff"] = (merged["odds_date"] - merged["tourney_date"]).abs().dt.days
    merged = merged[merged["_date_diff"] <= 14]
    if merged.empty:
        return df

    best = (
        merged.sort_values(["match_id", "_date_diff", "odds_date"])
        .drop_duplicates(subset=["match_id"], keep="first")
        .set_index("match_id")
    )

    matched_ids = df["match_id"].isin(best.index)
    df.loc[matched_ids, "ml_odds_winner"] = df.loc[matched_ids, "match_id"].map(
        best["ml_odds_winner"]
    )
    df.loc[matched_ids, "ml_odds_loser"] = df.loc[matched_ids, "match_id"].map(
        best["ml_odds_loser"]
    )
    df.loc[matched_ids, "ml_odds_source"] = df.loc[matched_ids, "match_id"].map(
        best["ml_odds_source"]
    )
    return df


def clean_matches(
    raw_df: pd.DataFrame,
    odds_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Clean, validate, normalize, and chronologically sort raw ATP/WTA match records.

    Applies project domain invariants:
    - Drops walkovers (``W/O``) completely.
    - Retains retirements (``RET``) and BO5 matches with valid ``svpt`` for rate/Elo
      history (``use_for_rate_history``), while excluding them from BO3 full-match
      evaluation (``use_for_bo3_eval``).
    - Normalizes surface, indoor flags (including WTA ``'0' -> 'O'``), hands, and rounds.
    - Enforces strict chronological sorting by
      ``(tourney_date, tourney_id, round_order, match_num, tour)``.
    """
    df = raw_df.copy()

    # Dates & identifiers
    date_numeric = pd.to_numeric(df["tourney_date"], errors="coerce")
    df = df[date_numeric.notna()].copy()
    df["tourney_date_int"] = date_numeric.loc[df.index].astype("int32")
    df["tourney_date"] = pd.to_datetime(
        df["tourney_date_int"].astype(str), format="%Y%m%d", errors="coerce"
    )
    df = df[df["tourney_date"].notna()].copy()

    if "season_year" not in df.columns:
        df["season_year"] = df["tourney_date"].dt.year.astype("int32")
    else:
        df["season_year"] = pd.to_numeric(df["season_year"], errors="coerce").fillna(
            df["tourney_date"].dt.year
        ).astype("int32")

    df["tour"] = _clean_string_series(df["tour"], default="ATP").str.upper()
    df["tourney_id"] = _clean_string_series(df["tourney_id"])
    df["tourney_name"] = _clean_string_series(df["tourney_name"])
    df["match_num"] = pd.to_numeric(df["match_num"], errors="coerce").fillna(0).astype("int32")
    df["match_id"] = (
        df["tour"] + "_" + df["tourney_id"] + "_" + df["match_num"].astype(str)
    )

    for col in ("winner_id", "loser_id", "winner_name", "loser_name", "winner_ioc", "loser_ioc"):
        df[col] = _clean_string_series(df[col])

    # Surface, indoor, hand, round, tier normalization
    surface_lower = _clean_string_series(df["surface"]).str.lower()
    df["surface"] = surface_lower.map(_SURFACE_NORMALIZATION).fillna("Unknown")

    indoor_raw = _clean_string_series(df["indoor"]).str.upper()
    df["indoor"] = indoor_raw.map({"I": "I", "O": "O", "0": "O"}).fillna("Unknown")

    for hand_col in ("winner_hand", "loser_hand"):
        hand_raw = _clean_string_series(df[hand_col]).str.upper()
        df[hand_col] = hand_raw.where(hand_raw.isin(["R", "L"]), "U")

    df["round"] = _clean_string_series(df["round"], default="UNK")
    df["round_order"] = df["round"].map(ROUND_ORDER).fillna(0).astype("int8")

    df["tourney_level"] = _clean_string_series(df["tourney_level"], default="A")
    df["tourney_tier"] = df["tourney_level"].map(TOURNEY_TIER_MAP).fillna("other_tour")

    # Completion status flags (drop walkovers completely)
    score_str = _clean_string_series(df["score"])
    df["score"] = score_str
    df["is_walkover"] = score_str.str.contains(r"W/O|Walkover", case=False, regex=True)
    df = df[~df["is_walkover"]].copy()

    score_clean = df["score"]
    df["is_retirement"] = score_clean.str.contains("RET", case=False, regex=False)
    df["is_default_or_abandoned"] = (
        score_clean.str.contains(
            r"\bDEF\b|\bABD\b|Default|Unfinished|Played", case=False, regex=True
        )
        | (score_clean == "")
    )
    df["is_completed"] = ~(df["is_retirement"] | df["is_default_or_abandoned"])

    # Numeric casting
    for col in _NUMERIC_STAT_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")

    # Serve stat sanity checks
    w_valid = (
        df["w_ace"].notna()
        & df["w_df"].notna()
        & df["w_svpt"].notna()
        & df["w_1stIn"].notna()
        & df["w_1stWon"].notna()
        & df["w_2ndWon"].notna()
        & (df["w_svpt"] > 0)
        & (df["w_ace"] >= 0)
        & (df["w_df"] >= 0)
        & (df["w_1stIn"] >= 0)
        & (df["w_1stWon"] >= 0)
        & (df["w_2ndWon"] >= 0)
        & (df["w_ace"] <= df["w_svpt"])
        & (df["w_df"] <= df["w_svpt"])
        & (df["w_1stIn"] <= df["w_svpt"])
        & (df["w_1stWon"] <= df["w_1stIn"])
        & (df["w_2ndWon"] <= (df["w_svpt"] - df["w_1stIn"]))
    )
    l_valid = (
        df["l_ace"].notna()
        & df["l_df"].notna()
        & df["l_svpt"].notna()
        & df["l_1stIn"].notna()
        & df["l_1stWon"].notna()
        & df["l_2ndWon"].notna()
        & (df["l_svpt"] > 0)
        & (df["l_ace"] >= 0)
        & (df["l_df"] >= 0)
        & (df["l_1stIn"] >= 0)
        & (df["l_1stWon"] >= 0)
        & (df["l_2ndWon"] >= 0)
        & (df["l_ace"] <= df["l_svpt"])
        & (df["l_df"] <= df["l_svpt"])
        & (df["l_1stIn"] <= df["l_svpt"])
        & (df["l_1stWon"] <= df["l_1stIn"])
        & (df["l_2ndWon"] <= (df["l_svpt"] - df["l_1stIn"]))
    )
    df["has_valid_stats"] = (w_valid & l_valid).astype(bool)

    df["is_bo3"] = (df["best_of"] == 3).astype(bool)
    df["use_for_rate_history"] = df["has_valid_stats"]
    df["use_for_bo3_eval"] = (
        df["is_bo3"] & df["is_completed"] & df["has_valid_stats"]
    ).astype(bool)

    # Derived per-match rates & totals (NaN whenever stats are invalid)
    valid = df["has_valid_stats"]
    df["w_ace_rate"] = np.where(valid, df["w_ace"] / df["w_svpt"], np.nan)
    df["l_ace_rate"] = np.where(valid, df["l_ace"] / df["l_svpt"], np.nan)
    df["w_df_rate"] = np.where(valid, df["w_df"] / df["w_svpt"], np.nan)
    df["l_df_rate"] = np.where(valid, df["l_df"] / df["l_svpt"], np.nan)
    df["w_spw_rate"] = np.where(valid, (df["w_1stWon"] + df["w_2ndWon"]) / df["w_svpt"], np.nan)
    df["l_spw_rate"] = np.where(valid, (df["l_1stWon"] + df["l_2ndWon"]) / df["l_svpt"], np.nan)
    df["total_aces"] = np.where(valid, df["w_ace"] + df["l_ace"], np.nan)
    df["total_df"] = np.where(valid, df["w_df"] + df["l_df"], np.nan)

    df = _attach_optional_odds(df, odds_df)

    df = df.drop_duplicates(subset=["match_id"], keep="first")
    df = df.sort_values(
        ["tourney_date", "tourney_id", "round_order", "match_num", "tour"],
        kind="mergesort",
    ).reset_index(drop=True)
    return df

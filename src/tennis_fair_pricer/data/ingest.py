"""Raw CSV/XLSX discovery and ingestion for ATP/WTA match stats and optional ML odds."""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pandas as pd

REQUIRED_RAW_COLUMNS: tuple[str, ...] = (
    "tourney_id",
    "tourney_name",
    "surface",
    "draw_size",
    "tourney_level",
    "indoor",
    "tourney_date",
    "match_num",
    "winner_id",
    "winner_seed",
    "winner_entry",
    "winner_name",
    "winner_hand",
    "winner_ht",
    "winner_ioc",
    "winner_age",
    "winner_rank",
    "winner_rank_points",
    "loser_id",
    "loser_seed",
    "loser_entry",
    "loser_name",
    "loser_hand",
    "loser_ht",
    "loser_ioc",
    "loser_age",
    "loser_rank",
    "loser_rank_points",
    "score",
    "best_of",
    "round",
    "minutes",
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

_YEAR_PATTERN = re.compile(r"(19\d{2}|20\d{2})")


@dataclass(frozen=True)
class RawMatchFile:
    """Metadata describing a discovered raw match CSV file."""

    path: Path
    tour: Literal["ATP", "WTA"]
    season_year: int
    is_ongoing: bool = False


def _extract_season_year(path: Path) -> int | None:
    match = _YEAR_PATTERN.search(path.name)
    return int(match.group(1)) if match else None


def discover_match_csvs(
    raw_dir: Path,
    tours: list[str],
    start_year: int,
    end_year: int,
    include_ongoing: bool = True,
) -> list[RawMatchFile]:
    """Discover yearly ATP/WTA and optional ongoing match CSV files.

    Inspects ``raw_dir/atp`` and ``raw_dir/wta`` first; if those subdirectories contain no
    matching files for a tour, falls back to scanning ``raw_dir`` directly using filename cues.
    Yearly files are always ordered before ongoing tournament files so finalized records win
    during deduplication.
    """
    discovered: list[RawMatchFile] = []

    for tour in tours:
        tour_upper: Literal["ATP", "WTA"] = "WTA" if tour.upper() == "WTA" else "ATP"
        subdir = raw_dir / tour_upper.lower()
        candidates: list[Path] = []
        if subdir.is_dir():
            candidates = sorted(subdir.glob("*.csv"))

        if not candidates and raw_dir.is_dir():
            all_root_csvs = sorted(raw_dir.glob("*.csv"))
            if tour_upper == "WTA":
                candidates = [p for p in all_root_csvs if "wta" in p.name.lower()]
            else:
                candidates = [p for p in all_root_csvs if "wta" not in p.name.lower()]

        for path in candidates:
            name_low = path.name.lower()
            if "ongoing" in name_low:
                if include_ongoing:
                    discovered.append(
                        RawMatchFile(
                            path=path,
                            tour=tour_upper,
                            season_year=end_year,
                            is_ongoing=True,
                        )
                    )
                continue
            year = _extract_season_year(path)
            if year is None or not (start_year <= year <= end_year):
                continue
            discovered.append(RawMatchFile(path=path, tour=tour_upper, season_year=year))

    discovered.sort(
        key=lambda item: (item.is_ongoing, item.tour, item.season_year, item.path.name)
    )
    if not discovered:
        raise FileNotFoundError(
            f"No match CSV files found under '{raw_dir}' for tours={tours} "
            f"and years {start_year}-{end_year}."
        )
    return discovered


def load_raw_matches(
    raw_dir: Path,
    tours: list[str],
    start_year: int,
    end_year: int,
    include_ongoing: bool = True,
) -> pd.DataFrame:
    """Load and validate raw ATP/WTA CSV files into a single concatenated DataFrame."""
    files = discover_match_csvs(
        raw_dir=raw_dir,
        tours=tours,
        start_year=start_year,
        end_year=end_year,
        include_ongoing=include_ongoing,
    )
    frames: list[pd.DataFrame] = []

    for item in files:
        df = pd.read_csv(item.path, low_memory=False)
        missing = [col for col in REQUIRED_RAW_COLUMNS if col not in df.columns]
        if missing:
            raise ValueError(
                f"File '{item.path}' is missing required columns: {missing}"
            )
        if df.empty:
            continue
        df = df.copy()
        df["tour"] = item.tour
        if item.is_ongoing:
            derived_year = pd.to_numeric(df["tourney_date"], errors="coerce") // 10000
            df["season_year"] = derived_year.fillna(item.season_year).astype("int32")
        else:
            df["season_year"] = item.season_year
        df["source_file"] = item.path.name
        frames.append(df)

    if not frames:
        raise ValueError(f"Discovered CSV files under '{raw_dir}' contained zero match rows.")
    return pd.concat(frames, ignore_index=True)


def _infer_odds_tour(path: Path, df: pd.DataFrame) -> Literal["ATP", "WTA"]:
    if "WTA" in df.columns or "wta" in path.as_posix().lower():
        return "WTA"
    return "ATP"


def load_optional_ml_odds(
    odds_dir: Path,
    tours: list[str],
    start_year: int,
    end_year: int,
) -> pd.DataFrame | None:
    """Load optional historical Moneyline odds (e.g., tennis-data.co.uk XLSX/CSV).

    Returns ``None`` if ``odds_dir`` does not exist or contains no supported odds files.
    """
    if not odds_dir.is_dir():
        return None

    files = sorted(list(odds_dir.rglob("*.xlsx")) + list(odds_dir.rglob("*.csv")))
    if not files:
        return None

    allowed_tours = {t.upper() for t in tours}
    parsed_frames: list[pd.DataFrame] = []

    for path in files:
        df = pd.read_excel(path) if path.suffix.lower() == ".xlsx" else pd.read_csv(
            path, low_memory=False
        )
        required_cols = {"Date", "Winner", "Loser"}
        if not required_cols.issubset(df.columns):
            continue

        tour = _infer_odds_tour(path, df)
        if tour not in allowed_tours:
            continue

        odds_date = pd.to_datetime(df["Date"], errors="coerce")
        year_mask = odds_date.dt.year.between(start_year, end_year)

        psw = pd.to_numeric(df["PSW"], errors="coerce") if "PSW" in df.columns else pd.Series(
            float("nan"), index=df.index
        )
        psl = pd.to_numeric(df["PSL"], errors="coerce") if "PSL" in df.columns else pd.Series(
            float("nan"), index=df.index
        )
        avgw = pd.to_numeric(df["AvgW"], errors="coerce") if "AvgW" in df.columns else pd.Series(
            float("nan"), index=df.index
        )
        avgl = pd.to_numeric(df["AvgL"], errors="coerce") if "AvgL" in df.columns else pd.Series(
            float("nan"), index=df.index
        )

        has_pinnacle = psw.notna() & psl.notna() & (psw > 1.0) & (psl > 1.0)
        has_avg = avgw.notna() & avgl.notna() & (avgw > 1.0) & (avgl > 1.0)

        ml_w = psw.where(has_pinnacle, avgw.where(has_avg))
        ml_l = psl.where(has_pinnacle, avgl.where(has_avg))
        src = pd.Series(
            pd.NA, index=df.index, dtype="object"
        )
        src = src.where(~has_pinnacle, "pinnacle")
        src = src.where(has_pinnacle | ~has_avg, "market_avg")

        valid_mask = year_mask & odds_date.notna() & ml_w.notna() & ml_l.notna()
        if not valid_mask.any():
            continue

        out = pd.DataFrame(
            {
                "tour": tour,
                "odds_date": odds_date.loc[valid_mask],
                "odds_winner": df.loc[valid_mask, "Winner"].astype(str).str.strip(),
                "odds_loser": df.loc[valid_mask, "Loser"].astype(str).str.strip(),
                "ml_odds_winner": ml_w.loc[valid_mask].astype("float64"),
                "ml_odds_loser": ml_l.loc[valid_mask].astype("float64"),
                "ml_odds_source": src.loc[valid_mask].astype("object"),
            }
        )
        parsed_frames.append(out)

    if not parsed_frames:
        return None
    return pd.concat(parsed_frames, ignore_index=True)

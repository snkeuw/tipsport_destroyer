"""Silver Parquet persistence and DuckDB analytical view management."""

from pathlib import Path

import duckdb
import pandas as pd

SILVER_PARQUET_NAME = "matches_silver.parquet"
_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_SQL_PATH = _PROJECT_ROOT / "sql" / "analytics_views.sql"


def save_silver_parquet(df: pd.DataFrame, processed_dir: Path) -> Path:
    """Persist cleaned Silver match DataFrame to Parquet."""
    processed_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = processed_dir / SILVER_PARQUET_NAME
    df.to_parquet(parquet_path, engine="pyarrow", index=False)
    return parquet_path


def load_silver_parquet(processed_dir: Path) -> pd.DataFrame:
    """Load the cleaned Silver match DataFrame from Parquet."""
    parquet_path = processed_dir / SILVER_PARQUET_NAME
    if not parquet_path.is_file():
        raise FileNotFoundError(
            f"Silver Parquet file not found at '{parquet_path}'. Run `tennis-pricer ingest` first."
        )
    return pd.read_parquet(parquet_path, engine="pyarrow")


def build_duckdb_views(
    parquet_path: Path,
    duckdb_path: Path,
    sql_path: Path | None = None,
) -> Path:
    """Create or refresh DuckDB analytical views backed by the Silver Parquet file."""
    resolved_parquet = parquet_path.resolve()
    if not resolved_parquet.is_file():
        raise FileNotFoundError(f"Parquet file not found: {resolved_parquet}")

    views_sql_path = _DEFAULT_SQL_PATH if sql_path is None else Path(sql_path)
    if not views_sql_path.is_file():
        raise FileNotFoundError(f"Analytics SQL file not found: {views_sql_path}")

    sql_template = views_sql_path.read_text(encoding="utf-8")
    rendered_sql = sql_template.format(parquet_path=resolved_parquet.as_posix())

    duckdb_path.parent.mkdir(parents=True, exist_ok=True)
    conn = duckdb.connect(str(duckdb_path))
    try:
        conn.execute(rendered_sql)
    finally:
        conn.close()

    return duckdb_path


def run_eda_summary(duckdb_path: Path) -> dict[str, pd.DataFrame]:
    """Query overview, yearly completeness, and surface statistics from DuckDB views."""
    if not duckdb_path.is_file():
        raise FileNotFoundError(
            f"DuckDB database not found at '{duckdb_path}'. Run `tennis-pricer ingest` first."
        )

    conn = duckdb.connect(str(duckdb_path), read_only=True)
    try:
        overview = conn.execute(
            """
            SELECT
                tour,
                COUNT(*) AS total_matches_ex_wo,
                SUM(CASE WHEN use_for_rate_history THEN 1 ELSE 0 END) AS rate_history_matches,
                SUM(CASE WHEN use_for_bo3_eval THEN 1 ELSE 0 END) AS bo3_eval_matches,
                SUM(CASE WHEN NOT is_bo3 THEN 1 ELSE 0 END) AS non_bo3_matches,
                SUM(CASE WHEN is_retirement THEN 1 ELSE 0 END) AS retirements,
                ROUND(
                    100.0 * SUM(CASE WHEN has_valid_stats THEN 1 ELSE 0 END)
                    / NULLIF(COUNT(*), 0),
                    2
                ) AS stats_completeness_pct,
                MIN(season_year) AS min_year,
                MAX(season_year) AS max_year
            FROM v_matches_silver
            GROUP BY tour
            ORDER BY tour
            """
        ).df()
        yearly = conn.execute("SELECT * FROM v_yearly_completeness").df()
        surface = conn.execute("SELECT * FROM v_surface_stats_summary").df()
    finally:
        conn.close()

    return {"overview": overview, "yearly": yearly, "surface": surface}

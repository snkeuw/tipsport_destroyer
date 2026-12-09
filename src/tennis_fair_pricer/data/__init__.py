"""Data ingestion, cleaning, Silver Parquet persistence, and DuckDB analytics."""

from tennis_fair_pricer.data.clean import clean_matches
from tennis_fair_pricer.data.ingest import (
    RawMatchFile,
    discover_match_csvs,
    load_optional_ml_odds,
    load_raw_matches,
)
from tennis_fair_pricer.data.store import (
    SILVER_PARQUET_NAME,
    build_duckdb_views,
    load_silver_parquet,
    run_eda_summary,
    save_silver_parquet,
)
from tennis_fair_pricer.data.sync import (
    TML_BASE_URL,
    SyncFileResult,
    SyncFileSpec,
    build_tml_sync_specs,
    sync_tml_data,
)

__all__ = [
    "RawMatchFile",
    "SILVER_PARQUET_NAME",
    "SyncFileResult",
    "SyncFileSpec",
    "TML_BASE_URL",
    "build_duckdb_views",
    "build_tml_sync_specs",
    "clean_matches",
    "discover_match_csvs",
    "load_optional_ml_odds",
    "load_raw_matches",
    "load_silver_parquet",
    "run_eda_summary",
    "save_silver_parquet",
    "sync_tml_data",
]

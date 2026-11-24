# Raw Data Landing Zone (`data/raw/`)

Place your raw historical `.csv` (and optional `.xlsx`) files in this directory before starting **Phase 2**.

## Suggested Layout (Optional)

You can drop files directly into `data/raw/` or organize them by source:

- `data/raw/atp/` — ATP match statistics CSVs (e.g., TML-Database yearly files `2013.csv`–`2026.csv`)
- `data/raw/wta/` — WTA match statistics CSVs (e.g., `wta_matches_2013.csv`–`wta_matches_2026.csv`)
- `data/raw/odds/` — Optional historical Moneyline odds files (e.g., `tennis-data.co.uk` `.xlsx`/`.csv`)

In **Phase 2**, we will inspect whatever files are present here, standardize their structure, and compile them into a unified Silver Parquet dataset and DuckDB analytical views.

> **Note:** Once `.gitignore` is added in **Phase 1**, all `.csv`, `.xlsx`, `.parquet`, and `.duckdb` files under `data/` will be ignored by Git so raw datasets stay out of version control.

-- Analytical DuckDB views over Silver Parquet match data.

CREATE OR REPLACE VIEW v_matches_silver AS
SELECT *
FROM read_parquet('{parquet_path}');

CREATE OR REPLACE VIEW v_bo3_eval_matches AS
SELECT *
FROM v_matches_silver
WHERE use_for_bo3_eval = TRUE;

CREATE OR REPLACE VIEW v_yearly_completeness AS
SELECT
    tour,
    season_year,
    COUNT(*) AS total_matches_ex_wo,
    SUM(CASE WHEN use_for_bo3_eval THEN 1 ELSE 0 END) AS bo3_eval_matches,
    SUM(CASE WHEN use_for_rate_history THEN 1 ELSE 0 END) AS rate_history_matches,
    ROUND(
        100.0 * SUM(CASE WHEN has_valid_stats THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0),
        2
    ) AS stats_completeness_pct,
    SUM(CASE WHEN is_retirement THEN 1 ELSE 0 END) AS retirements,
    SUM(CASE WHEN NOT is_bo3 THEN 1 ELSE 0 END) AS non_bo3_matches,
    ROUND(
        100.0 * SUM(CASE WHEN ml_odds_winner IS NOT NULL THEN 1 ELSE 0 END) / NULLIF(COUNT(*), 0),
        2
    ) AS ml_odds_matched_pct
FROM v_matches_silver
GROUP BY tour, season_year
ORDER BY tour, season_year;

CREATE OR REPLACE VIEW v_surface_stats_summary AS
SELECT
    tour,
    surface,
    COUNT(*) AS bo3_eval_matches,
    ROUND(AVG(total_aces), 2) AS avg_total_aces,
    ROUND(AVG(total_df), 2) AS avg_total_df,
    ROUND(AVG(w_ace_rate + l_ace_rate) / 2.0 * 100.0, 2) AS avg_ace_rate_pct,
    ROUND(AVG(w_df_rate + l_df_rate) / 2.0 * 100.0, 2) AS avg_df_rate_pct,
    ROUND(AVG(w_svpt + l_svpt), 1) AS avg_total_svpt
FROM v_bo3_eval_matches
GROUP BY tour, surface
ORDER BY tour, bo3_eval_matches DESC;

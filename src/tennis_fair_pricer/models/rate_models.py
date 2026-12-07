"""Server-returner stacked rate models (LightGBM cross-entropy and Ridge)."""

from dataclasses import dataclass
from typing import Literal

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Directional per-perspective numeric features produced by stack_server_returner
RATE_FEATURE_COLS: tuple[str, ...] = (
    # Server multi-horizon serve rates & momentum
    "srv_ace_rate_short",
    "srv_ace_rate_last_n",
    "srv_ace_rate_med",
    "srv_ace_rate_long",
    "srv_ace_rate_surf",
    "srv_ace_recent_momentum",
    "srv_ace_last_n_momentum",
    "srv_df_rate_short",
    "srv_df_rate_last_n",
    "srv_df_rate_med",
    "srv_df_rate_long",
    "srv_df_rate_surf",
    "srv_df_per_2nd_serve_short",
    "srv_df_per_2nd_serve_last_n",
    "srv_df_per_2nd_serve_med",
    "srv_df_recent_momentum",
    "srv_df_last_n_momentum",
    "srv_first_in_rate_short",
    "srv_first_in_rate_last_n",
    "srv_first_in_rate_med",
    "srv_first_in_rate_surf",
    "srv_first_in_recent_momentum",
    "srv_first_won_rate_med",
    "srv_first_won_rate_surf",
    "srv_second_won_rate_med",
    "srv_second_won_rate_surf",
    "srv_spw_rate_short",
    "srv_spw_rate_last_n",
    "srv_spw_rate_med",
    "srv_spw_rate_long",
    "srv_spw_rate_surf",
    "srv_spw_recent_momentum",
    "srv_spw_last_n_momentum",
    "srv_serve_svpt_eff_med",
    # Returner tendencies ("catchers" vs passive returners & 2nd-serve pressure)
    "ret_ret_ace_against_short",
    "ret_ret_ace_against_last_n",
    "ret_ret_ace_against_med",
    "ret_ret_ace_against_long",
    "ret_ret_ace_against_surf",
    "ret_ret_df_against_short",
    "ret_ret_df_against_last_n",
    "ret_ret_df_against_med",
    "ret_ret_df_against_surf",
    "ret_ret_spw_against_short",
    "ret_ret_spw_against_last_n",
    "ret_ret_spw_against_med",
    "ret_ret_spw_against_long",
    "ret_ret_spw_against_surf",
    "ret_ret_2nd_won_med",
    "ret_ret_svpt_eff_med",
    # Explicit server x returner matchup interactions
    "srv_ace_matchup_mult",
    "srv_ace_matchup_logodds",
    "srv_ace_short_matchup_logodds",
    "srv_ace_last_n_matchup_logodds",
    "srv_df_matchup_mult",
    "srv_df_matchup_logodds",
    "srv_df_short_matchup_logodds",
    "srv_df_last_n_matchup_logodds",
    "srv_spw_matchup_logodds",
    "srv_spw_last_n_matchup_logodds",
    # Player physical, ranking, Elo & fatigue features
    "srv_ht",
    "ret_ht",
    "srv_ht_diff",
    "srv_age",
    "ret_age",
    "srv_log_rank",
    "ret_log_rank",
    "srv_log_rank_diff",
    "srv_elo_blended",
    "ret_elo_blended",
    "srv_elo_blended_diff",
    "abs_elo_blended_diff",
    "srv_elo_surface_diff",
    "srv_elo_win_prob",
    "srv_elo_matches",
    "srv_elo_surface_matches",
    "srv_days_since_last_match",
    "ret_days_since_last_match",
    "srv_matches_last_14d",
    "srv_svpt_last_7d",
    "ret_matches_last_14d",
    "ret_svpt_last_7d",
    # Court speed & tournament environment context
    "base_tour_surf_ace_rate",
    "base_tour_surf_df_rate",
    "base_tour_surf_spw_rate",
    "tourney_hist_ace_rate",
    "tourney_hist_df_rate",
    "tourney_hist_spw_rate",
    "tourney_hist_ace_residual",
    "tourney_hist_eff_matches",
    "same_tourney_prior_matches",
    "same_tourney_ace_rate",
    "same_tourney_df_rate",
    "same_tourney_spw_rate",
    "same_tourney_ace_residual",
    "is_hard_indoor",
    "round_order",
    "draw_size",
)

_SHARED_CONTEXT_COLS: tuple[str, ...] = (
    "abs_elo_blended_diff",
    "base_tour_surf_ace_rate",
    "base_tour_surf_df_rate",
    "base_tour_surf_spw_rate",
    "tourney_hist_ace_rate",
    "tourney_hist_df_rate",
    "tourney_hist_spw_rate",
    "tourney_hist_ace_residual",
    "tourney_hist_eff_matches",
    "same_tourney_prior_matches",
    "same_tourney_ace_rate",
    "same_tourney_df_rate",
    "same_tourney_spw_rate",
    "same_tourney_ace_residual",
    "is_indoor",
    "round_order",
    "draw_size",
    "same_hand",
)


def _extract_perspective(match_df: pd.DataFrame, server: Literal["a", "b"]) -> pd.DataFrame:
    ret = "b" if server == "a" else "a"
    sign = 1.0 if server == "a" else -1.0

    data: dict[str, np.ndarray | pd.Series] = {}

    # Server & returner prefixed columns
    a_cols = [c for c in match_df.columns if c.startswith("a_")]
    for col in a_cols:
        stem = col[2:]
        data[f"srv_{stem}"] = match_df[f"{server}_{stem}"].to_numpy(dtype=np.float64)
        data[f"ret_{stem}"] = match_df[f"{ret}_{stem}"].to_numpy(dtype=np.float64)

    # Directional differentials
    data["srv_ht_diff"] = sign * match_df["ht_diff_a_minus_b"].to_numpy(dtype=np.float64)
    data["srv_log_rank_diff"] = sign * match_df["log_rank_diff"].to_numpy(dtype=np.float64)
    data["srv_elo_blended_diff"] = sign * match_df["elo_blended_diff"].to_numpy(dtype=np.float64)
    data["srv_elo_surface_diff"] = sign * match_df["elo_surface_diff"].to_numpy(dtype=np.float64)
    win_prob_a = match_df["elo_win_prob_a"].to_numpy(dtype=np.float64)
    data["srv_elo_win_prob"] = win_prob_a if server == "a" else (1.0 - win_prob_a)

    for col in _SHARED_CONTEXT_COLS:
        data[col] = match_df[col].to_numpy(dtype=np.float64)

    if "is_hard_indoor" in match_df.columns:
        data["is_hard_indoor"] = match_df["is_hard_indoor"].to_numpy(dtype=np.float64)
    else:
        data["is_hard_indoor"] = (
            (match_df["tour"].astype(str).str.upper() == "ATP")
            & (match_df["surface"].astype(str) == "Hard")
            & (match_df["is_indoor"].to_numpy(dtype=np.float64) == 1.0)
        ).astype(np.float64)

    surf = match_df["surface"].astype(str)
    data["surf_hard"] = (surf == "Hard").to_numpy(dtype=np.float64)
    data["surf_clay"] = (surf == "Clay").to_numpy(dtype=np.float64)
    data["surf_grass"] = (surf == "Grass").to_numpy(dtype=np.float64)

    tier = match_df["tourney_tier"].astype(str)
    data["tier_grand_slam"] = (tier == "grand_slam").to_numpy(dtype=np.float64)
    data["tier_masters_1000"] = (tier == "masters_1000").to_numpy(dtype=np.float64)
    data["tier_tier_500"] = (tier == "tier_500").to_numpy(dtype=np.float64)
    data["tier_tier_250"] = (tier == "tier_250").to_numpy(dtype=np.float64)
    data["tier_team_cup"] = (tier == "team_cup").to_numpy(dtype=np.float64)

    # Optional targets when training/evaluating
    target_map = {
        "target_ace_rate": f"target_{server}_ace_rate",
        "target_df_rate": f"target_{server}_df_rate",
        "target_spw_rate": f"target_{server}_spw_rate",
        "target_aces": f"target_{server}_aces",
        "target_df": f"target_{server}_df",
        "target_svpt": f"target_{server}_svpt",
    }
    for out_col, src_col in target_map.items():
        if src_col in match_df.columns:
            data[out_col] = match_df[src_col].to_numpy(dtype=np.float64)

    out = pd.DataFrame(data, index=match_df.index)
    out["tour"] = match_df["tour"].astype(str).to_numpy()
    if "tourney_date" in match_df.columns:
        out["tourney_date"] = pd.to_datetime(match_df["tourney_date"]).to_numpy()
    if "season_year" in match_df.columns:
        out["season_year"] = pd.to_numeric(match_df["season_year"], errors="coerce").to_numpy(
            dtype=np.float64
        )
    return out


def stack_server_returner(match_df: pd.DataFrame) -> pd.DataFrame:
    """Stack ``N`` match rows into ``2N`` directional (server, returner) observations.

    First ``N`` rows correspond to Player A serving to Player B; next ``N`` rows correspond
    to Player B serving to Player A.
    """
    if match_df.empty:
        return pd.DataFrame(columns=list(RATE_FEATURE_COLS) + ["tour"])
    part_a = _extract_perspective(match_df, "a")
    part_b = _extract_perspective(match_df, "b")
    return pd.concat([part_a, part_b], ignore_index=True)


def _compute_sample_weights(
    stacked_df: pd.DataFrame,
    recency_half_life_years: float | None = None,
) -> np.ndarray:
    """Compute sample weights combining service points played with exponential recency decay."""
    base_w = np.maximum(stacked_df["target_svpt"].to_numpy(dtype=np.float64), 1.0)
    if recency_half_life_years is None or recency_half_life_years <= 0.0:
        return base_w

    half_life = float(recency_half_life_years)
    if "tourney_date" in stacked_df.columns:
        dates = pd.to_datetime(stacked_df["tourney_date"], errors="coerce")
        if dates.notna().all():
            max_date = dates.max()
            age_years = np.maximum(
                0.0,
                (max_date - dates).dt.total_seconds().to_numpy(dtype=np.float64)
                / (365.25 * 86400.0),
            )
            return base_w * np.power(2.0, -age_years / half_life)

    if "season_year" in stacked_df.columns:
        years = pd.to_numeric(stacked_df["season_year"], errors="coerce").to_numpy(
            dtype=np.float64
        )
        if np.isfinite(years).all():
            age_years = np.maximum(0.0, float(np.max(years)) - years)
            return base_w * np.power(2.0, -age_years / half_life)

    return base_w


def _build_regressor(model_type: Literal["lightgbm", "ridge"]) -> lgb.LGBMRegressor | Pipeline:
    if model_type == "lightgbm":
        return lgb.LGBMRegressor(
            objective="cross_entropy",
            n_estimators=400,
            learning_rate=0.03,
            num_leaves=31,
            min_child_samples=80,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=5.0,
            random_state=42,
            verbosity=-1,
            n_jobs=-1,
        )
    if model_type == "ridge":
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("ridge", Ridge(alpha=50.0)),
            ]
        )
    raise ValueError(f"Unsupported rate model_type: {model_type}")


@dataclass
class TourRateModelBundle:
    """Per-tour bundle predicting pre-match ``p_spw``, ``p_ace``, and ``p_df`` rates."""

    tour: str
    model_type: Literal["lightgbm", "ridge"]
    spw_model: lgb.LGBMRegressor | Pipeline
    ace_model: lgb.LGBMRegressor | Pipeline
    df_model: lgb.LGBMRegressor | Pipeline
    feature_cols: tuple[str, ...] = RATE_FEATURE_COLS

    @classmethod
    def fit(
        cls,
        tour: str,
        train_df: pd.DataFrame,
        val_df: pd.DataFrame | None = None,
        model_type: Literal["lightgbm", "ridge"] = "lightgbm",
        recency_half_life_years: float | None = None,
        feature_cols: tuple[str, ...] | None = None,
    ) -> "TourRateModelBundle":
        """Fit ``spw``, ``ace``, and ``df`` rate models weighted by service points and recency."""
        tr_sub = train_df[train_df["tour"] == tour]
        if tr_sub.empty:
            raise ValueError(f"No training rows found for tour={tour}")

        cols = tuple(feature_cols) if feature_cols is not None else RATE_FEATURE_COLS
        tr_stacked = stack_server_returner(tr_sub)
        x_tr = tr_stacked[list(cols)]
        w_tr = _compute_sample_weights(tr_stacked, recency_half_life_years=recency_half_life_years)

        val_stacked: pd.DataFrame | None = None
        if val_df is not None:
            val_sub = val_df[val_df["tour"] == tour]
            if not val_sub.empty:
                val_stacked = stack_server_returner(val_sub)

        fitted: dict[str, lgb.LGBMRegressor | Pipeline] = {}
        for key, target_col in (
            ("spw", "target_spw_rate"),
            ("ace", "target_ace_rate"),
            ("df", "target_df_rate"),
        ):
            y_tr = np.clip(tr_stacked[target_col].to_numpy(dtype=np.float64), 0.0, 1.0)
            model = _build_regressor(model_type)

            if model_type == "lightgbm":
                if val_stacked is not None:
                    x_val = val_stacked[list(cols)]
                    y_val = np.clip(val_stacked[target_col].to_numpy(dtype=np.float64), 0.0, 1.0)
                    w_val = np.maximum(val_stacked["target_svpt"].to_numpy(dtype=np.float64), 1.0)
                    model.fit(
                        x_tr,
                        y_tr,
                        sample_weight=w_tr,
                        eval_set=[(x_val, y_val)],
                        eval_sample_weight=[w_val],
                        callbacks=[lgb.early_stopping(40, verbose=False)],
                    )
                else:
                    model.fit(x_tr, y_tr, sample_weight=w_tr)
            else:
                model.fit(x_tr, y_tr, ridge__sample_weight=w_tr)

            fitted[key] = model

        return cls(
            tour=tour,
            model_type=model_type,
            spw_model=fitted["spw"],
            ace_model=fitted["ace"],
            df_model=fitted["df"],
            feature_cols=cols,
        )

    def predict_match_rates(
        self,
        match_df: pd.DataFrame,
        min_spw: float = 0.35,
        max_spw: float = 0.85,
    ) -> pd.DataFrame:
        """Predict symmetric ``p_spw``, ``p_ace``, and ``p_df`` for Player A and Player B."""
        if match_df.empty:
            return pd.DataFrame(
                columns=["p_spw_a", "p_spw_b", "p_ace_a", "p_ace_b", "p_df_a", "p_df_b"]
            )

        n = len(match_df)
        stacked = stack_server_returner(match_df)
        x = stacked[list(self.feature_cols)]

        spw = np.clip(np.asarray(self.spw_model.predict(x), dtype=np.float64), min_spw, max_spw)
        ace = np.clip(np.asarray(self.ace_model.predict(x), dtype=np.float64), 0.002, 0.40)
        df = np.clip(np.asarray(self.df_model.predict(x), dtype=np.float64), 0.002, 0.30)

        return pd.DataFrame(
            {
                "p_spw_a": spw[:n],
                "p_spw_b": spw[n:],
                "p_ace_a": ace[:n],
                "p_ace_b": ace[n:],
                "p_df_a": df[:n],
                "p_df_b": df[n:],
            },
            index=match_df.index,
        )

"""Baseline count models: Historical Poisson and Direct LightGBM (NegBin)."""

import math
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import gammaln

from tennis_fair_pricer.models.rate_models import RATE_FEATURE_COLS, stack_server_returner


def poisson_pmf_matrix(lam: np.ndarray, max_k: int) -> np.ndarray:
    """Compute vectorized discrete Poisson PMF matrix of shape ``(N, max_k + 1)``."""
    lam_arr = np.clip(np.asarray(lam, dtype=np.float64), 1e-4, float(max_k))[:, None]
    ks = np.arange(max_k + 1, dtype=np.float64)[None, :]
    log_pmf = ks * np.log(lam_arr) - lam_arr - gammaln(ks + 1.0)
    pmf = np.exp(log_pmf)
    pmf /= np.maximum(pmf.sum(axis=1, keepdims=True), 1e-12)
    return pmf


def negbin_pmf_matrix(mu: np.ndarray, r: float, max_k: int) -> np.ndarray:
    """Compute vectorized Negative Binomial PMF matrix with mean ``mu`` and dispersion ``r``."""
    mu_arr = np.clip(np.asarray(mu, dtype=np.float64), 1e-4, float(max_k))[:, None]
    ks = np.arange(max_k + 1, dtype=np.float64)[None, :]
    log_pmf = (
        gammaln(ks + r)
        - gammaln(r)
        - gammaln(ks + 1.0)
        + r * np.log(r / (r + mu_arr))
        + ks * np.log(mu_arr / (r + mu_arr))
    )
    pmf = np.exp(log_pmf)
    pmf /= np.maximum(pmf.sum(axis=1, keepdims=True), 1e-12)
    return pmf


def fit_negbin_dispersion(
    counts: np.ndarray,
    mu: np.ndarray,
    min_r: float = 0.5,
    max_r: float = 500.0,
) -> float:
    """Estimate Negative Binomial dispersion ``r`` via Maximum Likelihood."""
    k = np.maximum(0.0, np.asarray(counts, dtype=np.float64))
    m = np.clip(np.asarray(mu, dtype=np.float64), 1e-4, 200.0)

    def _neg_ll(log_r: float) -> float:
        r = math.exp(log_r)
        ll = (
            gammaln(k + r)
            - gammaln(r)
            - gammaln(k + 1.0)
            + r * np.log(r / (r + m))
            + k * np.log(m / (r + m))
        )
        return float(-np.mean(ll))

    res = minimize_scalar(_neg_ll, bounds=(math.log(min_r), math.log(max_r)), method="bounded")
    return float(math.exp(res.x))


def _convolve_pmf_rows(pmf_a: np.ndarray, pmf_b: np.ndarray, max_k_total: int) -> np.ndarray:
    n = pmf_a.shape[0]
    out = np.zeros((n, max_k_total + 1), dtype=np.float64)
    for i in range(n):
        conv = np.convolve(pmf_a[i], pmf_b[i])
        out[i] = conv[: max_k_total + 1]
    out /= np.maximum(out.sum(axis=1, keepdims=True), 1e-12)
    return out


@dataclass
class HistoricalPoissonBaseline:
    """Simple reference baseline: surface-mean BO3 ``svpt`` x player historical rate."""

    mean_svpt_by_tour_surf: dict[tuple[str, str], float]
    default_svpt_by_tour: dict[str, float]

    @classmethod
    def fit(cls, train_bo3_df: pd.DataFrame) -> "HistoricalPoissonBaseline":
        """Learn empirical average BO3 service points per ``(tour, surface)``."""
        svpt_map: dict[tuple[str, str], float] = {}
        tour_defaults: dict[str, float] = {}

        for tour, t_grp in train_bo3_df.groupby("tour"):
            all_svpt = np.concatenate(
                [t_grp["target_a_svpt"].to_numpy(), t_grp["target_b_svpt"].to_numpy()]
            )
            tour_defaults[str(tour)] = float(np.mean(all_svpt))
            for surface, s_grp in t_grp.groupby("surface"):
                s_svpt = np.concatenate(
                    [s_grp["target_a_svpt"].to_numpy(), s_grp["target_b_svpt"].to_numpy()]
                )
                svpt_map[(str(tour), str(surface))] = float(np.mean(s_svpt))

        return cls(mean_svpt_by_tour_surf=svpt_map, default_svpt_by_tour=tour_defaults)

    def _expected_svpt(self, df: pd.DataFrame) -> np.ndarray:
        return np.array(
            [
                self.mean_svpt_by_tour_surf.get(
                    (str(t), str(s)), self.default_svpt_by_tour.get(str(t), 72.0)
                )
                for t, s in zip(df["tour"], df["surface"], strict=False)
            ],
            dtype=np.float64,
        )

    def predict_batch_pmfs(
        self,
        bo3_df: pd.DataFrame,
        max_k_player: int = 50,
        max_k_total: int = 85,
    ) -> dict[str, np.ndarray]:
        """Predict independent Poisson PMFs for Player A, Player B, and Match Total."""
        exp_svpt = self._expected_svpt(bo3_df)
        lam_ace_a = np.maximum(
            0.05, exp_svpt * bo3_df["a_ace_rate_surf"].to_numpy(dtype=np.float64)
        )
        lam_ace_b = np.maximum(
            0.05, exp_svpt * bo3_df["b_ace_rate_surf"].to_numpy(dtype=np.float64)
        )
        lam_df_a = np.maximum(0.05, exp_svpt * bo3_df["a_df_rate_med"].to_numpy(dtype=np.float64))
        lam_df_b = np.maximum(0.05, exp_svpt * bo3_df["b_df_rate_med"].to_numpy(dtype=np.float64))

        return {
            "ace_a": poisson_pmf_matrix(lam_ace_a, max_k_player),
            "ace_b": poisson_pmf_matrix(lam_ace_b, max_k_player),
            "ace_total": poisson_pmf_matrix(lam_ace_a + lam_ace_b, max_k_total),
            "df_a": poisson_pmf_matrix(lam_df_a, max_k_player),
            "df_b": poisson_pmf_matrix(lam_df_b, max_k_player),
            "df_total": poisson_pmf_matrix(lam_df_a + lam_df_b, max_k_total),
        }


@dataclass
class DirectLightGBMBaseline:
    """Direct Poisson LightGBM count predictor + MLE NegBin dispersion (no simulator)."""

    ace_models: dict[str, lgb.LGBMRegressor]
    df_models: dict[str, lgb.LGBMRegressor]
    dispersions: dict[tuple[str, str], float]

    @classmethod
    def fit(
        cls,
        train_bo3_df: pd.DataFrame,
        val_bo3_df: pd.DataFrame,
        tours: list[str],
    ) -> "DirectLightGBMBaseline":
        """Train direct Poisson LightGBM models and fit NegBin dispersion on validation."""
        ace_models: dict[str, lgb.LGBMRegressor] = {}
        df_models: dict[str, lgb.LGBMRegressor] = {}
        dispersions: dict[tuple[str, str], float] = {}

        for tour in tours:
            tr_sub = train_bo3_df[train_bo3_df["tour"] == tour]
            val_sub = val_bo3_df[val_bo3_df["tour"] == tour]
            if tr_sub.empty:
                continue

            tr_stacked = stack_server_returner(tr_sub)
            x_tr = tr_stacked[list(RATE_FEATURE_COLS)]
            val_stacked = stack_server_returner(val_sub) if not val_sub.empty else None

            for stat, target_col, store_dict in (
                ("aces", "target_aces", ace_models),
                ("double_faults", "target_df", df_models),
            ):
                y_tr = np.maximum(0.0, tr_stacked[target_col].to_numpy(dtype=np.float64))
                model = lgb.LGBMRegressor(
                    objective="poisson",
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
                if val_stacked is not None:
                    x_val = val_stacked[list(RATE_FEATURE_COLS)]
                    y_val = np.maximum(0.0, val_stacked[target_col].to_numpy(dtype=np.float64))
                    model.fit(
                        x_tr,
                        y_tr,
                        eval_set=[(x_val, y_val)],
                        callbacks=[lgb.early_stopping(40, verbose=False)],
                    )
                    mu_val = np.clip(model.predict(x_val), 0.05, 60.0)
                    dispersions[(tour, stat)] = fit_negbin_dispersion(y_val, mu_val)
                else:
                    model.fit(x_tr, y_tr)
                    mu_tr = np.clip(model.predict(x_tr), 0.05, 60.0)
                    dispersions[(tour, stat)] = fit_negbin_dispersion(y_tr, mu_tr)

                store_dict[tour] = model

        return cls(ace_models=ace_models, df_models=df_models, dispersions=dispersions)

    def predict_batch_pmfs(
        self,
        bo3_df: pd.DataFrame,
        max_k_player: int = 50,
        max_k_total: int = 85,
    ) -> dict[str, np.ndarray]:
        """Predict NegBin marginal PMFs and independent-convolution Match Total PMFs."""
        n = len(bo3_df)
        out = {
            "ace_a": np.zeros((n, max_k_player + 1), dtype=np.float64),
            "ace_b": np.zeros((n, max_k_player + 1), dtype=np.float64),
            "ace_total": np.zeros((n, max_k_total + 1), dtype=np.float64),
            "df_a": np.zeros((n, max_k_player + 1), dtype=np.float64),
            "df_b": np.zeros((n, max_k_player + 1), dtype=np.float64),
            "df_total": np.zeros((n, max_k_total + 1), dtype=np.float64),
        }

        for tour, idx_labels in bo3_df.groupby("tour").groups.items():
            pos = bo3_df.index.get_indexer(idx_labels)
            sub = bo3_df.loc[idx_labels]
            m = len(sub)
            stacked = stack_server_returner(sub)
            x = stacked[list(RATE_FEATURE_COLS)]

            mu_ace = np.clip(self.ace_models[str(tour)].predict(x), 0.05, float(max_k_player))
            mu_df = np.clip(self.df_models[str(tour)].predict(x), 0.05, float(max_k_player))
            r_ace = self.dispersions[(str(tour), "aces")]
            r_df = self.dispersions[(str(tour), "double_faults")]

            pmf_ace_a = negbin_pmf_matrix(mu_ace[:m], r_ace, max_k_player)
            pmf_ace_b = negbin_pmf_matrix(mu_ace[m:], r_ace, max_k_player)
            pmf_df_a = negbin_pmf_matrix(mu_df[:m], r_df, max_k_player)
            pmf_df_b = negbin_pmf_matrix(mu_df[m:], r_df, max_k_player)

            out["ace_a"][pos] = pmf_ace_a
            out["ace_b"][pos] = pmf_ace_b
            out["ace_total"][pos] = _convolve_pmf_rows(pmf_ace_a, pmf_ace_b, max_k_total)
            out["df_a"][pos] = pmf_df_a
            out["df_b"][pos] = pmf_df_b
            out["df_total"][pos] = _convolve_pmf_rows(pmf_df_a, pmf_df_b, max_k_total)

        return out

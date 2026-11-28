"""Machine learning model training, comparison, and persistence for SalesIQ."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from database.db import MODELS_DIR
from src.evaluation import chronological_split, evaluate_predictions
from src.feature_engineering import aggregate_sales, build_features


class SeasonalNaiveRegressor(BaseEstimator, RegressorMixin):
    """Seasonal Naive baseline predicting the prior seasonal lag value."""

    def __init__(self, primary_lag_col: str = "lag_7", fallback_lag_col: str = "lag_1") -> None:
        self.primary_lag_col = primary_lag_col
        self.fallback_lag_col = fallback_lag_col
        self.default_value_: float = 0.0

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "SeasonalNaiveRegressor":
        self.default_value_ = float(np.mean(y)) if len(y) > 0 else 0.0
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            if self.primary_lag_col in X.columns:
                preds = X[self.primary_lag_col].to_numpy(dtype=float)
                return np.nan_to_num(preds, nan=self.default_value_)
            if self.fallback_lag_col in X.columns:
                preds = X[self.fallback_lag_col].to_numpy(dtype=float)
                return np.nan_to_num(preds, nan=self.default_value_)
        return np.full(len(X), self.default_value_, dtype=float)


def _slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def _build_candidate_models(frequency: str, train_size: int, feature_cols: List[str]) -> Dict[str, Any]:
    """Instantiate the four forecasting models configured for dataset scale."""
    seasonal_lag = "lag_7" if frequency.upper().startswith("D") else "lag_4"
    if seasonal_lag not in feature_cols:
        seasonal_lag = "lag_1"

    min_leaf_hgb = max(2, min(10, train_size // 8))
    min_leaf_rf = max(1, min(3, train_size // 12))

    return {
        "Linear Regression": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("regressor", LinearRegression()),
            ]
        ),
        "Random Forest Regressor": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "regressor",
                    RandomForestRegressor(
                        n_estimators=200,
                        max_depth=12,
                        min_samples_leaf=min_leaf_rf,
                        random_state=42,
                        n_jobs=1,
                    ),
                ),
            ]
        ),
        "HistGradientBoosting Regressor": HistGradientBoostingRegressor(
            max_iter=200,
            learning_rate=0.06,
            max_depth=6,
            min_samples_leaf=min_leaf_hgb,
            random_state=42,
        ),
        "Seasonal Naive": SeasonalNaiveRegressor(
            primary_lag_col=seasonal_lag,
            fallback_lag_col="lag_1",
        ),
    }


def train_and_evaluate_models(
    sales_df: pd.DataFrame,
    dataset_id: int,
    frequency: str = "D",
    val_ratio: float = 0.2,
) -> Dict[str, Any]:
    """Train 4 models chronologically, compare validation error, and save artifacts."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    freq_code = "D" if frequency.upper().startswith("D") else "W"

    agg_df = aggregate_sales(sales_df, frequency=freq_code)
    feat_df, feature_cols, feat_meta = build_features(agg_df, frequency=freq_code)

    train_df, val_df = chronological_split(feat_df, val_ratio=val_ratio)
    X_train = train_df[feature_cols]
    y_train = train_df["revenue"].to_numpy(dtype=float)
    X_val = val_df[feature_cols]
    y_val = val_df["revenue"].to_numpy(dtype=float)

    candidates = _build_candidate_models(freq_code, len(train_df), feature_cols)

    results: List[Dict[str, Any]] = []
    val_predictions_df = pd.DataFrame(
        {
            "date": val_df["date"],
            "actual_revenue": y_val,
        }
    )

    for model_name, estimator in candidates.items():
        estimator.fit(X_train, y_train)
        val_pred = np.clip(estimator.predict(X_val), a_min=0.0, a_max=None)
        metrics = evaluate_predictions(y_val, val_pred)
        val_predictions_df[model_name] = val_pred

        # Refit on full feature history after honest out-of-sample evaluation
        full_X = feat_df[feature_cols]
        full_y = feat_df["revenue"].to_numpy(dtype=float)
        final_estimator = _build_candidate_models(freq_code, len(feat_df), feature_cols)[model_name]
        final_estimator.fit(full_X, full_y)

        artifact_path = Path(MODELS_DIR) / f"dataset_{dataset_id}_{freq_code}_{_slugify(model_name)}.joblib"
        is_seasonal_naive = model_name == "Seasonal Naive"
        bundle = {
            "estimator_type": "seasonal_naive" if is_seasonal_naive else "sklearn",
            "model_name": model_name,
            "dataset_id": dataset_id,
            "frequency": freq_code,
            "feature_cols": feature_cols,
            "lags": feat_meta["lags"],
            "rolls": feat_meta["rolls"],
            "residual_std": metrics["residual_std"],
            "metrics": metrics,
        }
        if is_seasonal_naive:
            # Store lag settings instead of a custom class instance for stable pickling across reruns.
            bundle.update(
                {
                    "primary_lag_col": final_estimator.primary_lag_col,
                    "fallback_lag_col": final_estimator.fallback_lag_col,
                    "default_value": final_estimator.default_value_,
                }
            )
        else:
            bundle["estimator"] = final_estimator
        joblib.dump(bundle, artifact_path)

        results.append(
            {
                "model_name": model_name,
                "frequency": freq_code,
                "mae": metrics["mae"],
                "rmse": metrics["rmse"],
                "mape": metrics["mape"],
                "r2": metrics["r2"],
                "residual_std": metrics["residual_std"],
                "train_size": len(train_df),
                "val_size": len(val_df),
                "is_best": False,
                "model_path": str(artifact_path),
                "feature_columns": feature_cols,
            }
        )

    # Select best model by lowest validation RMSE, tie-break MAE
    best_idx = min(range(len(results)), key=lambda i: (results[i]["rmse"], results[i]["mae"]))
    results[best_idx]["is_best"] = True

    return {
        "results": sorted(results, key=lambda r: (not r["is_best"], r["rmse"])),
        "best_model": results[best_idx],
        "validation_df": val_predictions_df,
        "aggregated_series": agg_df,
        "feature_meta": feat_meta,
    }

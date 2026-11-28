"""Recursive multi-step future sales forecasting with prediction intervals."""

from __future__ import annotations

import math
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd

from src.feature_engineering import aggregate_sales, compute_single_future_features

Z_SCORES = {
    80: 1.2816,
    90: 1.6449,
    95: 1.9600,
}


def generate_recursive_forecast(
    sales_df: pd.DataFrame,
    model_path: str,
    horizon_days: int = 30,
    confidence_level: int = 95,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Generate recursive future sales predictions without using future actuals."""
    bundle = joblib.load(model_path)
    estimator_type = bundle.get("estimator_type", "sklearn")
    estimator = bundle.get("estimator")
    if estimator_type not in {"sklearn", "seasonal_naive"}:
        raise ValueError(f"Unsupported saved estimator type: {estimator_type}")
    if estimator_type == "sklearn" and estimator is None:
        raise ValueError("The saved forecasting model does not contain an estimator.")
    frequency: str = bundle["frequency"]
    feature_cols = bundle["feature_cols"]
    lags = bundle["lags"]
    rolls = bundle["rolls"]
    residual_std = float(bundle.get("residual_std") or 0.0)
    model_name: str = bundle["model_name"]

    agg_df = aggregate_sales(sales_df, frequency=frequency)
    if agg_df.empty:
        raise ValueError("Dataset contains no sales records to forecast from.")

    working_history = agg_df[["date", "revenue"]].copy()
    last_date = pd.to_datetime(working_history["date"].max())

    if frequency == "D":
        n_steps = int(horizon_days)
        step_delta = pd.Timedelta(days=1)
    else:
        n_steps = max(1, int(math.ceil(horizon_days / 7.0)))
        step_delta = pd.Timedelta(days=7)

    z = Z_SCORES.get(confidence_level, 1.96)

    # Check if underlying estimator is a RandomForest for ensemble tree spread
    rf_estimators = None
    if (
        estimator is not None
        and hasattr(estimator, "named_steps")
        and "regressor" in estimator.named_steps
    ):
        reg = estimator.named_steps["regressor"]
        if hasattr(reg, "estimators_"):
            rf_estimators = reg.estimators_
            imputer = estimator.named_steps.get("imputer")
    else:
        imputer = None

    forecast_rows = []
    for step in range(1, n_steps + 1):
        next_date = last_date + step * step_delta
        X_step = compute_single_future_features(
            history_df=working_history,
            target_date=next_date,
            lags=lags,
            rolls=rolls,
            feature_cols=feature_cols,
        )

        if estimator_type == "seasonal_naive":
            primary_lag_col = bundle["primary_lag_col"]
            fallback_lag_col = bundle["fallback_lag_col"]
            default_value = float(bundle["default_value"])
            if primary_lag_col in X_step.columns:
                lag_value = X_step[primary_lag_col].iloc[0]
                raw_pred = float(lag_value) if pd.notna(lag_value) else default_value
            elif fallback_lag_col in X_step.columns:
                lag_value = X_step[fallback_lag_col].iloc[0]
                raw_pred = float(lag_value) if pd.notna(lag_value) else default_value
            else:
                raw_pred = default_value
        else:
            raw_pred = float(estimator.predict(X_step)[0])
        pred_rev = max(0.0, raw_pred)

        # Horizon-widening empirical interval based on validation residual std
        horizon_scale = math.sqrt(1.0 + 0.04 * (step - 1))
        margin = z * residual_std * horizon_scale

        # Blend tree spread if Random Forest Regressor
        if rf_estimators is not None:
            X_arr = imputer.transform(X_step) if imputer is not None else X_step.to_numpy()
            tree_preds = np.array([float(tree.predict(X_arr)[0]) for tree in rf_estimators])
            tree_std = float(np.std(tree_preds))
            blended_std = math.sqrt(0.5 * (residual_std ** 2) + 0.5 * (tree_std ** 2))
            margin = z * blended_std * horizon_scale

        lower_bound = max(0.0, pred_rev - margin)
        upper_bound = max(pred_rev, pred_rev + margin)

        forecast_rows.append(
            {
                "forecast_date": next_date,
                "predicted_revenue": round(pred_rev, 2),
                "lower_bound": round(lower_bound, 2),
                "upper_bound": round(upper_bound, 2),
                "step": step,
            }
        )

        # Append prediction to working history so subsequent steps use predicted lags recursively
        working_history = pd.concat(
            [
                working_history,
                pd.DataFrame({"date": [next_date], "revenue": [pred_rev]}),
            ],
            ignore_index=True,
        )

    forecast_df = pd.DataFrame(forecast_rows)

    recent_avg = float(agg_df["revenue"].tail(min(len(agg_df), n_steps)).mean())
    forecast_avg = float(forecast_df["predicted_revenue"].mean())
    trend_pct = ((forecast_avg - recent_avg) / recent_avg * 100.0) if recent_avg > 1e-6 else 0.0

    summary = {
        "model_name": model_name,
        "frequency": frequency,
        "horizon_days": horizon_days,
        "periods_forecasted": n_steps,
        "total_predicted_revenue": round(float(forecast_df["predicted_revenue"].sum()), 2),
        "avg_period_revenue": round(forecast_avg, 2),
        "recent_avg_period_revenue": round(recent_avg, 2),
        "trend_pct_vs_recent": round(trend_pct, 2),
        "confidence_level": confidence_level,
        "interval_note": (
            "Intervals combine out-of-sample validation residual spread with Random Forest tree dispersion."
            if rf_estimators is not None
            else "Intervals are empirical prediction bands derived from chronological validation residuals."
        ),
    }
    return forecast_df, agg_df, summary

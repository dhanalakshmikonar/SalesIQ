"""Chronological evaluation and error metrics for SalesIQ forecasting models."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def chronological_split(
    df: pd.DataFrame,
    val_ratio: float = 0.2,
    min_train: int = 4,
    min_val: int = 2,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split time-ordered DataFrame chronologically without shuffling."""
    n = len(df)
    if n < (min_train + min_val):
        raise ValueError(
            f"Not enough rows ({n}) for chronological train/validation split. Need at least {min_train + min_val}."
        )

    val_size = max(min_val, int(round(n * val_ratio)))
    if n - val_size < min_train:
        val_size = n - min_train

    split_idx = n - val_size
    train_df = df.iloc[:split_idx].copy().reset_index(drop=True)
    val_df = df.iloc[split_idx:].copy().reset_index(drop=True)
    return train_df, val_df


def compute_mape(y_true: np.ndarray, y_pred: np.ndarray) -> Optional[float]:
    """Compute Mean Absolute Percentage Error (%), safely handling zero actual values."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.asarray(y_pred, dtype=float)
    non_zero_mask = np.abs(y_t) > 1e-6
    if not np.any(non_zero_mask):
        return None
    ape = np.abs((y_t[non_zero_mask] - y_p[non_zero_mask]) / y_t[non_zero_mask])
    return float(np.mean(ape) * 100.0)


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Optional[float]]:
    """Compute MAE, RMSE, MAPE, R2, and residual standard deviation."""
    y_t = np.asarray(y_true, dtype=float)
    y_p = np.clip(np.asarray(y_pred, dtype=float), a_min=0.0, a_max=None)

    mae = float(mean_absolute_error(y_t, y_p))
    rmse = float(np.sqrt(mean_squared_error(y_t, y_p)))
    mape = compute_mape(y_t, y_p)
    r2 = float(r2_score(y_t, y_p)) if len(y_t) >= 2 and np.var(y_t) > 1e-9 else None

    residuals = y_t - y_p
    residual_std = float(np.std(residuals, ddof=1)) if len(residuals) > 1 else float(mae)

    return {
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "mape": round(mape, 2) if mape is not None else None,
        "r2": round(r2, 4) if r2 is not None else None,
        "residual_std": round(max(residual_std, 1e-6), 2),
    }

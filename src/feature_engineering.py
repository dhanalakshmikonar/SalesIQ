"""Time-series aggregation and leakage-free feature engineering for SalesIQ."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd


def aggregate_sales(df: pd.DataFrame, frequency: str = "D") -> pd.DataFrame:
    """Aggregate transaction-level sales into a continuous Daily or Weekly series."""
    if df.empty:
        return pd.DataFrame(columns=["date", "revenue", "units", "orders"])

    work = df.copy()
    work["order_date"] = pd.to_datetime(work["order_date"])

    freq_code = "D" if frequency.upper().startswith("D") else "W-MON"

    if freq_code == "D":
        work["period_date"] = work["order_date"].dt.floor("D")
    else:
        # Anchor weekly buckets to Monday of each week
        work["period_date"] = work["order_date"].dt.to_period("W-SUN").apply(lambda p: p.start_time)

    agg = (
        work.groupby("period_date", as_index=False)
        .agg(
            revenue=("revenue", "sum"),
            units=("quantity", "sum"),
            orders=("order_id", "nunique") if "order_id" in work.columns else ("revenue", "count"),
        )
        .rename(columns={"period_date": "date"})
        .sort_values("date")
    )

    full_idx = pd.date_range(start=agg["date"].min(), end=agg["date"].max(), freq=freq_code)
    full_df = pd.DataFrame({"date": full_idx}).merge(agg, on="date", how="left")
    full_df["revenue"] = full_df["revenue"].fillna(0.0).astype(float)
    full_df["units"] = full_df["units"].fillna(0.0).astype(float)
    full_df["orders"] = full_df["orders"].fillna(0).astype(int)
    return full_df.reset_index(drop=True)


def select_lag_config(n_periods: int, frequency: str) -> Dict[str, List[int]]:
    """Choose lag and rolling window sizes dynamically based on history length."""
    is_daily = frequency.upper().startswith("D")
    if is_daily:
        if n_periods >= 90:
            return {"lags": [1, 7, 14, 30], "rolls": [7, 14, 30]}
        if n_periods >= 35:
            return {"lags": [1, 7, 14], "rolls": [7, 14]}
        if n_periods >= 16:
            return {"lags": [1, 3, 7], "rolls": [3, 7]}
        return {"lags": [1], "rolls": [3]}

    # Weekly
    if n_periods >= 36:
        return {"lags": [1, 2, 4, 12], "rolls": [4, 8, 12]}
    if n_periods >= 16:
        return {"lags": [1, 2, 4], "rolls": [4]}
    return {"lags": [1], "rolls": [2]}


def _previous_month_sales_map(dates: pd.Series, values: pd.Series) -> pd.Series:
    """Map each date to total sales in the preceding calendar month (strictly causal)."""
    ym = pd.to_datetime(dates).dt.to_period("M")
    monthly_totals = values.groupby(ym).sum()
    fallback = float(monthly_totals.iloc[0]) if not monthly_totals.empty else 0.0

    prev_vals = []
    for period in ym:
        prev_period = period - 1
        prev_vals.append(float(monthly_totals.get(prev_period, np.nan)))

    result = pd.Series(prev_vals, index=dates.index, dtype=float)
    # Fill earliest month (no M-1 in history) with expanding/first month baseline only if needed
    return result.fillna(fallback)


def build_features(
    series_df: pd.DataFrame,
    frequency: str = "D",
) -> Tuple[pd.DataFrame, List[str], Dict[str, Any]]:
    """Build strictly causal calendar, lag, rolling, and previous-month features."""
    df = series_df.sort_values("date").reset_index(drop=True).copy()
    n_periods = len(df)
    if n_periods < 6:
        raise ValueError(
            f"At least 6 aggregated {'days' if frequency == 'D' else 'weeks'} of sales data are required for modeling (found {n_periods})."
        )

    config = select_lag_config(n_periods, frequency)
    lags = config["lags"]
    rolls = config["rolls"]

    df["day"] = df["date"].dt.day.astype(int)
    df["month"] = df["date"].dt.month.astype(int)
    df["year"] = df["date"].dt.year.astype(int)
    df["day_of_week"] = df["date"].dt.dayofweek.astype(int)
    df["week_number"] = df["date"].dt.isocalendar().week.astype(int)
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    for lag in lags:
        df[f"lag_{lag}"] = df["revenue"].shift(lag)

    shifted = df["revenue"].shift(1)
    for win in rolls:
        df[f"rolling_mean_{win}"] = shifted.rolling(window=win, min_periods=1).mean()

    df["previous_month_sales"] = _previous_month_sales_map(df["date"], df["revenue"])

    feature_cols = (
        ["day", "month", "year", "day_of_week", "week_number", "is_weekend"]
        + [f"lag_{lag}" for lag in lags]
        + [f"rolling_mean_{win}" for win in rolls]
        + ["previous_month_sales"]
    )

    max_lag = max(lags)
    # Keep enough rows after trimming warmup
    if n_periods - max_lag >= 6:
        feat_df = df.iloc[max_lag:].copy()
    else:
        feat_df = df.dropna(subset=[f"lag_{lags[0]}"]).copy()
        for col in feature_cols:
            if feat_df[col].isna().any():
                feat_df[col] = feat_df[col].fillna(feat_df["revenue"].median())

    feat_df = feat_df.reset_index(drop=True)
    metadata = {
        "lags": lags,
        "rolls": rolls,
        "frequency": frequency,
        "raw_periods": n_periods,
        "feature_rows": len(feat_df),
    }
    return feat_df, feature_cols, metadata


def compute_single_future_features(
    history_df: pd.DataFrame,
    target_date: pd.Timestamp,
    lags: List[int],
    rolls: List[int],
    feature_cols: List[str],
) -> pd.DataFrame:
    """Compute one future step's feature row solely from past history + prior predictions."""
    hist = history_df.sort_values("date")
    rev_values = hist["revenue"].to_numpy(dtype=float)
    n_hist = len(rev_values)

    row: Dict[str, float] = {
        "day": float(target_date.day),
        "month": float(target_date.month),
        "year": float(target_date.year),
        "day_of_week": float(target_date.dayofweek),
        "week_number": float(target_date.isocalendar().week),
        "is_weekend": float(1 if target_date.dayofweek >= 5 else 0),
    }

    fallback_val = float(np.mean(rev_values)) if n_hist > 0 else 0.0
    for lag in lags:
        if n_hist >= lag:
            row[f"lag_{lag}"] = float(rev_values[-lag])
        else:
            row[f"lag_{lag}"] = fallback_val

    for win in rolls:
        window_slice = rev_values[-win:] if n_hist > 0 else np.array([0.0])
        row[f"rolling_mean_{win}"] = float(np.mean(window_slice))

    # Previous calendar month sales from history + earlier predicted days
    target_period = target_date.to_period("M")
    prev_period = target_period - 1
    hist_periods = pd.to_datetime(hist["date"]).dt.to_period("M")
    prev_mask = hist_periods == prev_period
    if prev_mask.any():
        row["previous_month_sales"] = float(hist.loc[prev_mask, "revenue"].sum())
    else:
        monthly_sums = hist.groupby(hist_periods)["revenue"].sum()
        row["previous_month_sales"] = float(monthly_sums.iloc[-1]) if not monthly_sums.empty else fallback_val

    ordered = {col: [row[col]] for col in feature_cols}
    return pd.DataFrame(ordered)

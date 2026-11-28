"""Reusable Plotly interactive charts styled for SalesIQ."""

from __future__ import annotations

from typing import List, Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

PALETTE = ["#1B365D", "#2B547E", "#0D9488", "#3B82F6", "#64748B", "#0EA5E9", "#1E40AF"]


def _apply_theme(fig: go.Figure, title: str, height: int = 380) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#1B365D", family="sans-serif")),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#1E293B", size=12),
        height=height,
        margin=dict(l=40, r=24, t=52, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="x unified",
    )
    fig.update_xaxes(showgrid=False, linecolor="#CBD5E1")
    fig.update_yaxes(gridcolor="#E2E8F0", linecolor="#CBD5E1", zeroline=False)
    return fig


def plot_monthly_revenue(df: pd.DataFrame, currency: str = "₹") -> go.Figure:
    work = df.copy()
    work["order_date"] = pd.to_datetime(work["order_date"])
    work["month"] = work["order_date"].dt.to_period("M").astype(str)
    monthly = work.groupby("month", as_index=False)["revenue"].sum().sort_values("month")

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=monthly["month"],
            y=monthly["revenue"],
            mode="lines+markers",
            name="Monthly Revenue",
            line=dict(color="#1B365D", width=3),
            marker=dict(size=7, color="#0D9488"),
            fill="tozeroy",
            fillcolor="rgba(27, 54, 93, 0.08)",
            hovertemplate=f"Month: %{{x}}<br>Revenue: {currency}%{{y:,.2f}}<extra></extra>",
        )
    )
    fig = _apply_theme(fig, "Monthly Revenue Trend")
    fig.update_xaxes(tickformat="%b %Y")
    fig.update_yaxes(tickprefix=currency)
    return fig


def plot_daily_sales(df: pd.DataFrame, currency: str = "₹") -> go.Figure:
    work = df.copy()
    work["order_date"] = pd.to_datetime(work["order_date"]).dt.floor("D")
    daily = (
        work.groupby("order_date", as_index=False)["revenue"]
        .sum()
        .sort_values("order_date")
    )
    daily["ma_7"] = daily["revenue"].rolling(7, min_periods=1).mean()

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=daily["order_date"],
            y=daily["revenue"],
            mode="lines",
            name="Daily Revenue",
            line=dict(color="#94A3B8", width=1.4),
            hovertemplate=f"Date: %{{x|%d/%m/%Y}}<br>Revenue: {currency}%{{y:,.2f}}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=daily["order_date"],
            y=daily["ma_7"],
            mode="lines",
            name="7-Day Moving Avg",
            line=dict(color="#1B365D", width=2.6),
            hovertemplate=f"7D Avg: {currency}%{{y:,.2f}}<extra></extra>",
        )
    )
    fig = _apply_theme(fig, "Daily Sales Trend & 7-Day Moving Average")
    fig.update_xaxes(tickformat="%d/%m/%Y")
    fig.update_yaxes(tickprefix=currency)
    return fig


def plot_category_revenue(df: pd.DataFrame, currency: str = "₹") -> go.Figure:
    cat = (
        df.groupby("category", as_index=False)["revenue"]
        .sum()
        .sort_values("revenue", ascending=True)
    )
    fig = px.bar(
        cat,
        x="revenue",
        y="category",
        orientation="h",
        color="revenue",
        color_continuous_scale=["#93C5FD", "#1B365D"],
        labels={"revenue": f"Revenue ({currency})", "category": "Category"},
    )
    fig.update_coloraxes(showscale=False)
    fig.update_traces(
        hovertemplate=f"Category: %{{y}}<br>Revenue: {currency}%{{x:,.2f}}<extra></extra>"
    )
    fig = _apply_theme(fig, "Category-Wise Revenue")
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(tickprefix=currency)
    return fig


def plot_product_performance(df: pd.DataFrame, top_n: int = 10, currency: str = "₹") -> go.Figure:
    prod = (
        df.groupby("product", as_index=False)["revenue"]
        .sum()
        .sort_values("revenue", ascending=False)
        .head(top_n)
        .sort_values("revenue", ascending=True)
    )
    fig = go.Figure(
        go.Bar(
            x=prod["revenue"],
            y=prod["product"],
            orientation="h",
            marker_color="#2B547E",
            hovertemplate=f"%{{y}}<br>Revenue: {currency}%{{x:,.2f}}<extra></extra>",
        )
    )
    fig = _apply_theme(fig, f"Top {len(prod)} Products by Revenue")
    fig.update_layout(hovermode="closest")
    fig.update_xaxes(tickprefix=currency)
    return fig


def plot_regional_sales(df: pd.DataFrame, currency: str = "₹") -> go.Figure:
    reg = (
        df.groupby("region", as_index=False)["revenue"]
        .sum()
        .sort_values("revenue", ascending=False)
    )
    fig = px.pie(
        reg,
        names="region",
        values="revenue",
        hole=0.48,
        color_discrete_sequence=PALETTE,
    )
    fig.update_traces(
        textposition="inside",
        textinfo="percent+label",
        hovertemplate=f"%{{label}}<br>Revenue: {currency}%{{value:,.2f}} (%{{percent}})<extra></extra>",
    )
    fig = _apply_theme(fig, "Regional Sales Distribution", height=410)
    fig.update_layout(
        hovermode="closest",
        showlegend=True,
        margin=dict(l=12, r=12, t=52, b=58),
        legend=dict(
            orientation="h",
            x=0.5,
            y=0.02,
            xanchor="center",
            yanchor="bottom",
            font=dict(size=10),
        ),
    )
    fig.update_traces(domain=dict(x=[0.02, 0.98], y=[0.16, 0.94]))
    return fig


def plot_model_comparison(eval_df: pd.DataFrame, currency: str = "₹") -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=eval_df["model_name"],
            y=eval_df["mae"],
            name=f"MAE ({currency})",
            marker_color="#3B82F6",
            hovertemplate=f"%{{x}}<br>MAE: {currency}%{{y:,.2f}}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            x=eval_df["model_name"],
            y=eval_df["rmse"],
            name=f"RMSE ({currency})",
            marker_color="#1B365D",
            hovertemplate=f"%{{x}}<br>RMSE: {currency}%{{y:,.2f}}<extra></extra>",
        )
    )
    fig = _apply_theme(fig, "Model Validation Error Comparison (Lower is Better)", height=360)
    fig.update_layout(barmode="group", hovermode="x unified")
    fig.update_yaxes(tickprefix=currency)
    return fig


def plot_validation_actual_vs_pred(
    val_df: pd.DataFrame,
    model_names: List[str],
    currency: str = "₹",
) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=val_df["date"],
            y=val_df["actual_revenue"],
            mode="lines+markers",
            name="Actual Sales",
            line=dict(color="#1B365D", width=3),
            marker=dict(size=6),
            hovertemplate=f"Date: %{{x|%d/%m/%Y}}<br>Actual: {currency}%{{y:,.2f}}<extra></extra>",
        )
    )
    colors = ["#0D9488", "#3B82F6", "#F59E0B", "#64748B"]
    for idx, name in enumerate(model_names):
        if name in val_df.columns:
            fig.add_trace(
                go.Scatter(
                    x=val_df["date"],
                    y=val_df[name],
                    mode="lines",
                    name=name,
                    line=dict(color=colors[idx % len(colors)], width=2, dash="dot" if idx > 0 else "solid"),
                    hovertemplate=f"Date: %{{x|%d/%m/%Y}}<br>{name}: {currency}%{{y:,.2f}}<extra></extra>",
                )
            )
    fig = _apply_theme(fig, "Chronological Validation: Actual vs Model Predictions", height=390)
    fig.update_yaxes(title_text=f"Revenue ({currency})")
    fig.update_yaxes(tickprefix=currency)
    fig.update_xaxes(tickformat="%d/%m/%Y")
    return fig


def plot_historical_and_forecast(
    hist_df: pd.DataFrame,
    forecast_df: pd.DataFrame,
    model_name: str,
    currency: str = "₹",
    history_tail_points: int = 90,
) -> go.Figure:
    recent_hist = hist_df.tail(history_tail_points).copy()

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=recent_hist["date"],
            y=recent_hist["revenue"],
            mode="lines",
            name="Historical Sales",
            line=dict(color="#1B365D", width=2.5),
            hovertemplate=f"Date: %{{x|%d/%m/%Y}}<br>Actual: {currency}%{{y:,.2f}}<extra></extra>",
        )
    )

    if not forecast_df.empty:
        # Shaded prediction interval
        fig.add_trace(
            go.Scatter(
                x=pd.concat([forecast_df["forecast_date"], forecast_df["forecast_date"].iloc[::-1]]),
                y=pd.concat([forecast_df["upper_bound"], forecast_df["lower_bound"].iloc[::-1]]),
                fill="toself",
                fillcolor="rgba(13, 148, 136, 0.16)",
                line=dict(color="rgba(255,255,255,0)"),
                hoverinfo="skip",
                showlegend=True,
                name="Prediction Interval",
            )
        )

        # Connect last historical point smoothly to first forecast point
        connect_dates = pd.concat([recent_hist["date"].iloc[-1:], forecast_df["forecast_date"]])
        connect_vals = pd.concat([recent_hist["revenue"].iloc[-1:], forecast_df["predicted_revenue"]])

        fig.add_trace(
            go.Scatter(
                x=connect_dates,
                y=connect_vals,
                mode="lines+markers",
                name=f"Forecast ({model_name})",
                line=dict(color="#0D9488", width=3),
                marker=dict(size=6, color="#0D9488"),
                hovertemplate=f"Date: %{{x|%d/%m/%Y}}<br>Forecast: {currency}%{{y:,.2f}}<extra></extra>",
            )
        )

    fig = _apply_theme(fig, f"Historical vs Predicted Sales ({model_name})", height=430)
    fig.update_yaxes(tickprefix=currency)
    fig.update_xaxes(tickformat="%d/%m/%Y")
    return fig


def plot_mom_growth(mom_df: pd.DataFrame, currency: str = "₹") -> go.Figure:
    colors = ["#059669" if (pd.notna(v) and v >= 0) else "#DC2626" for v in mom_df["mom_growth_pct"]]
    fig = go.Figure(
        go.Bar(
            x=mom_df["month"],
            y=mom_df["mom_growth_pct"].fillna(0),
            marker_color=colors,
            name="MoM Growth %",
            hovertemplate="Month: %{x}<br>MoM Growth: %{y:.2f}%<extra></extra>",
        )
    )
    fig = _apply_theme(fig, "Month-over-Month Revenue Growth (%)", height=350)
    fig.update_yaxes(title_text="Growth (%)")
    return fig


def plot_seasonality_bars(
    seasonal_df: pd.DataFrame,
    x_col: str,
    title: str,
    currency: str = "₹",
) -> go.Figure:
    fig = go.Figure(
        go.Bar(
            x=seasonal_df[x_col],
            y=seasonal_df["avg_daily_revenue"],
            marker_color="#2B547E",
            hovertemplate=f"%{{x}}<br>Avg Daily Sales: {currency}%{{y:,.2f}}<extra></extra>",
        )
    )
    fig = _apply_theme(fig, title, height=340)
    fig.update_yaxes(title_text=f"Avg Daily Revenue ({currency})")
    fig.update_yaxes(tickprefix=currency)
    return fig


def plot_revenue_distribution(df: pd.DataFrame, currency: str = "₹") -> go.Figure:
    fig = px.histogram(
        df,
        x="revenue",
        nbins=35,
        color_discrete_sequence=["#1B365D"],
        labels={"revenue": f"Order Line Revenue ({currency})"},
        hover_data={"revenue": ":,.2f"},
    )
    fig.update_traces(
        hovertemplate=f"Revenue: {currency}%{{x:,.2f}}<br>Orders: %{{y}}<extra></extra>"
    )
    fig = _apply_theme(fig, "Order Revenue Distribution", height=350)
    fig.update_layout(bargap=0.06, hovermode="x")
    fig.update_xaxes(tickprefix=currency)
    return fig

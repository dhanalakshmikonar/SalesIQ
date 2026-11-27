"""Interactive Sales Analysis deep-dive page for SalesIQ."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from database.db import get_sales_records
from src.feature_engineering import aggregate_sales
from src.insights import compute_dashboard_kpis
from utils.charts import plot_category_revenue, plot_product_performance, plot_regional_sales
from utils.styles import format_currency, render_kpi_card, render_page_header


def render(dataset_id: int | None, currency: str = "₹") -> None:
    render_page_header(
        "Sales Performance Analysis",
        "Slice historical transactions by date range, category, region, and product to uncover revenue drivers.",
    )

    if dataset_id is None:
        st.info("Please select or upload a dataset first.")
        return

    df = get_sales_records(dataset_id)
    if df.empty:
        st.warning("No records available for the selected dataset.")
        return

    min_date = df["order_date"].min().date()
    max_date = df["order_date"].max().date()

    with st.expander("Filter Transactions", expanded=True):
        f1, f2, f3 = st.columns([1.2, 1, 1])
        date_range = f1.date_input(
            "Date Range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
            format="DD/MM/YYYY",
        )
        categories = sorted(df["category"].unique().tolist())
        selected_cats = f2.multiselect("Categories", options=categories, default=categories)

        regions = sorted(df["region"].unique().tolist())
        selected_regs = f3.multiselect("Regions", options=regions, default=regions)

    if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
        start_d, end_d = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
    else:
        start_d, end_d = pd.Timestamp(min_date), pd.Timestamp(max_date)

    filtered = df[
        (df["order_date"] >= start_d)
        & (df["order_date"] <= end_d)
        & (df["category"].isin(selected_cats if selected_cats else categories))
        & (df["region"].isin(selected_regs if selected_regs else regions))
    ].copy()

    if filtered.empty:
        st.warning("No transactions match the selected filters.")
        return

    kpis = compute_dashboard_kpis(filtered)
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Filtered Revenue", format_currency(kpis["total_revenue"], currency))
    with k2:
        render_kpi_card("Filtered Orders", f"{kpis['total_orders']:,}")
    with k3:
        render_kpi_card("Units Sold", f"{kpis['total_units']:,.0f}")
    with k4:
        render_kpi_card("Avg Order Value", format_currency(kpis["avg_order_value"], currency))

    st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

    granularity = st.radio(
        "Time-Series Granularity",
        options=["Daily", "Weekly", "Monthly"],
        horizontal=True,
    )

    if granularity == "Daily":
        ts = aggregate_sales(filtered, frequency="D")
    elif granularity == "Weekly":
        ts = aggregate_sales(filtered, frequency="W")
    else:
        tmp = filtered.copy()
        tmp["date"] = tmp["order_date"].dt.to_period("M").dt.to_timestamp()
        ts = (
            tmp.groupby("date", as_index=False)
            .agg(revenue=("revenue", "sum"), units=("quantity", "sum"), orders=("order_id", "nunique"))
            .sort_values("date")
        )

    fig_ts = px.area(
        ts,
        x="date",
        y="revenue",
        title=f"{granularity} Revenue Trend",
        color_discrete_sequence=["#1B365D"],
        labels={"date": "Date", "revenue": f"Revenue ({currency})"},
    )
    fig_ts.update_layout(paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF", height=360)
    fig_ts.update_xaxes(tickformat="%d/%m/%Y")
    fig_ts.update_yaxes(tickprefix=currency)
    fig_ts.update_traces(
        hovertemplate=f"Date: %{{x|%d/%m/%Y}}<br>Revenue: {currency}%{{y:,.2f}}<extra></extra>"
    )
    st.plotly_chart(fig_ts, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(plot_category_revenue(filtered, currency=currency), use_container_width=True)
    with c2:
        st.plotly_chart(plot_regional_sales(filtered, currency=currency), use_container_width=True)

    # Category x Region pivot heatmap
    pivot = (
        filtered.pivot_table(
            index="category",
            columns="region",
            values="revenue",
            aggfunc="sum",
            fill_value=0.0,
        )
        .round(2)
    )
    col_p1, col_p2 = st.columns([1.1, 0.9])
    with col_p1:
        st.plotly_chart(plot_product_performance(filtered, top_n=12, currency=currency), use_container_width=True)
    with col_p2:
        st.subheader("Category × Region Revenue Matrix")
        st.dataframe(
            pivot.style.format(lambda value: format_currency(value, currency)),
            use_container_width=True,
        )

    with st.expander("Explore Filtered Transaction Records (Latest 500)"):
        display_df = filtered.sort_values("order_date", ascending=False).head(500).copy()
        display_df["order_date"] = display_df["order_date"].dt.strftime("%d/%m/%Y")
        display_df["revenue"] = display_df["revenue"].map(lambda value: format_currency(value, currency))
        st.dataframe(display_df, use_container_width=True, hide_index=True)

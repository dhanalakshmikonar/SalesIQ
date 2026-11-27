"""Overview / Business Dashboard page for SalesIQ."""

from __future__ import annotations

import streamlit as st

from database.db import get_dataset_metadata, get_sales_records
from src.insights import compute_dashboard_kpis
from utils.charts import (
    plot_category_revenue,
    plot_daily_sales,
    plot_monthly_revenue,
    plot_product_performance,
    plot_regional_sales,
)
from utils.styles import format_currency, format_indian_date, render_kpi_card, render_page_header


def render(dataset_id: int | None, currency: str = "₹") -> None:
    render_page_header(
        "Executive Business Dashboard",
        "Real-time revenue KPIs, product & category leaders, and historical sales performance.",
    )

    if dataset_id is None:
        st.info("No dataset is currently selected. Upload a sales dataset or load the built-in sample data from the Upload Data page.")
        return

    meta = get_dataset_metadata(dataset_id)
    df = get_sales_records(dataset_id)

    if df.empty:
        st.warning("The selected dataset has no sales records.")
        return

    st.caption(
        f"Active Dataset: **{meta['name']}** | Date Span: "
        f"`{format_indian_date(meta['date_min'])}` to `{format_indian_date(meta['date_max'])}` | "
        f"Records: **{meta['row_count']:,}**"
    )

    kpis = compute_dashboard_kpis(df)

    # Row 1: Primary Financial & Volume KPIs
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            "Total Revenue",
            format_currency(kpis["total_revenue"], currency),
            f"{meta['product_count']} products across {meta['category_count']} categories",
        )
    with c2:
        render_kpi_card(
            "Total Orders",
            f"{kpis['total_orders']:,}",
            f"{meta['region_count']} active regions",
        )
    with c3:
        render_kpi_card(
            "Total Units Sold",
            f"{kpis['total_units']:,.0f}",
            f"Avg {kpis['total_units'] / max(kpis['total_orders'], 1):.1f} units / order",
        )
    with c4:
        render_kpi_card(
            "Average Order Value",
            format_currency(kpis["avg_order_value"], currency),
            "Revenue per unique order",
        )

    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

    # Row 2: Growth & Leader KPIs
    g1, g2, g3 = st.columns(3)
    with g1:
        growth = kpis["revenue_growth_pct"]
        if growth is not None:
            tone = "positive" if growth >= 0 else "negative"
            render_kpi_card(
                "Revenue Growth",
                f"{growth:+.2f}%",
                kpis["growth_label"],
                delta_tone=tone,
            )
        else:
            render_kpi_card("Revenue Growth", "N/A", kpis["growth_label"])
    with g2:
        render_kpi_card(
            "Best Performing Product",
            kpis["best_product"],
            f"Revenue: {format_currency(kpis['best_product_revenue'], currency)}",
        )
    with g3:
        render_kpi_card(
            "Best Performing Category",
            kpis["best_category"],
            f"Revenue: {format_currency(kpis['best_category_revenue'], currency)}",
        )

    st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)

    # Trend Charts
    col_left, col_right = st.columns(2)
    with col_left:
        st.plotly_chart(plot_monthly_revenue(df, currency=currency), use_container_width=True)
    with col_right:
        st.plotly_chart(plot_daily_sales(df, currency=currency), use_container_width=True)

    # Breakdown Charts
    col_a, col_b, col_c = st.columns([1, 1.1, 0.9])
    with col_a:
        st.plotly_chart(plot_category_revenue(df, currency=currency), use_container_width=True)
    with col_b:
        st.plotly_chart(plot_product_performance(df, top_n=10, currency=currency), use_container_width=True)
    with col_c:
        st.plotly_chart(plot_regional_sales(df, currency=currency), use_container_width=True)

"""Automated Sales Intelligence page for SalesIQ."""

from __future__ import annotations

import streamlit as st

from database.db import get_sales_records
from src.insights import generate_sales_intelligence
from utils.charts import (
    plot_mom_growth,
    plot_regional_sales,
    plot_revenue_distribution,
    plot_seasonality_bars,
)
from utils.styles import format_currency, render_kpi_card, render_page_header


def render(dataset_id: int | None, currency: str = "₹") -> None:
    render_page_header(
        "Sales Intelligence & Anomaly Signals",
        "Data-driven product rankings, category disparities, seasonality patterns, declining SKUs, and revenue concentration.",
    )

    if dataset_id is None:
        st.info("Please select or upload a dataset to generate Sales Intelligence.")
        return

    df = get_sales_records(dataset_id)
    if df.empty:
        st.warning("No sales records available.")
        return

    intel = generate_sales_intelligence(df)
    if not intel.get("has_data"):
        st.warning("Insufficient data for Sales Intelligence.")
        return

    # Automated Executive Insight Cards
    st.subheader("Key Actionable Insights")
    insights = intel["insights"]
    cols = st.columns(2)
    for idx, item in enumerate(insights):
        tone_cls = f"insight-{item.get('tone', 'info')}"
        with cols[idx % 2]:
            st.markdown(
                f"""
                <div class="insight-card {tone_cls}">
                    <div style="font-size:0.78rem;font-weight:700;text-transform:uppercase;color:#64748B;">{item['title']}</div>
                    <div style="font-size:1.08rem;font-weight:700;color:#1B365D;margin:2px 0;">{item['metric']}</div>
                    <div style="font-size:0.88rem;color:#334155;">{item['detail']}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.divider()

    # Top 10 & Bottom 10 Products
    st.subheader("Product Portfolio Extremes")
    p_left, p_right = st.columns(2)
    with p_left:
        st.markdown("**Top 10 Products by Revenue**")
        top_disp = intel["top_10_products"][["product", "revenue", "units", "orders", "revenue_share_pct"]].copy()
        top_disp["revenue"] = top_disp["revenue"].map(lambda value: format_currency(value, currency))
        top_disp.columns = ["Product", f"Revenue ({currency})", "Units", "Orders", "Share (%)"]
        st.dataframe(top_disp, use_container_width=True, hide_index=True)

    with p_right:
        st.markdown("**Bottom 10 Products by Revenue**")
        bot_disp = intel["bottom_10_products"][["product", "revenue", "units", "orders", "revenue_share_pct"]].copy()
        bot_disp["revenue"] = bot_disp["revenue"].map(lambda value: format_currency(value, currency))
        bot_disp.columns = ["Product", f"Revenue ({currency})", "Units", "Orders", "Share (%)"]
        st.dataframe(bot_disp, use_container_width=True, hide_index=True)

    # Best/Worst Categories & Regional Revenue
    st.subheader("Category & Regional Dynamics")
    c_left, c_right = st.columns([1.1, 0.9])
    with c_left:
        best_c = intel["best_category"]
        worst_c = intel["worst_category"]
        bc1, bc2 = st.columns(2)
        if best_c:
            with bc1:
                render_kpi_card("Best Category", best_c["category"], f"{format_currency(best_c['revenue'], currency)} ({best_c['revenue_share_pct']:.1f}%)", delta_tone="positive")
        if worst_c:
            with bc2:
                render_kpi_card("Lowest Category", worst_c["category"], f"{format_currency(worst_c['revenue'], currency)} ({worst_c['revenue_share_pct']:.1f}%)")
        st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
        cat_disp = intel["category_table"].copy()
        cat_disp["revenue"] = cat_disp["revenue"].map(lambda value: format_currency(value, currency))
        cat_disp.columns = ["Category", f"Revenue ({currency})", "Units", "Orders", "Products", "Share (%)"]
        st.dataframe(cat_disp, use_container_width=True, hide_index=True)

    with c_right:
        st.plotly_chart(plot_regional_sales(df, currency=currency), use_container_width=True)
        reg_disp = intel["region_table"].copy()
        reg_disp["revenue"] = reg_disp["revenue"].map(lambda value: format_currency(value, currency))
        reg_disp.columns = ["Region", f"Revenue ({currency})", "Units", "Orders", "Share (%)"]
        st.dataframe(reg_disp, use_container_width=True, hide_index=True)

    # Month-over-Month & Seasonality
    st.subheader("Growth & Seasonal Sales Patterns")
    st.plotly_chart(plot_mom_growth(intel["mom_growth"], currency=currency), use_container_width=True)

    s1, s2 = st.columns(2)
    with s1:
        st.plotly_chart(
            plot_seasonality_bars(intel["seasonal_monthly"], "month_name", "Monthly Seasonality (Avg Daily Revenue)", currency=currency),
            use_container_width=True,
        )
    with s2:
        st.plotly_chart(
            plot_seasonality_bars(intel["seasonal_weekday"], "dow_name", "Day-of-Week Seasonality (Avg Daily Revenue)", currency=currency),
            use_container_width=True,
        )

    # Declining Product Performance
    st.subheader("Declining Product Performance Watchlist")
    decl = intel["declining_products"]
    if decl.empty:
        st.success("No products showed a >5% revenue decline between the first half and second half of the dataset.")
    else:
        decl_disp = decl.copy()
        for amount_column in ["early_revenue", "recent_revenue", "change_amount"]:
            decl_disp[amount_column] = decl_disp[amount_column].map(
                lambda value: format_currency(value, currency)
            )
        decl_disp.columns = ["Product", f"Earlier Half ({currency})", f"Recent Half ({currency})", f"Change ({currency})", "Change (%)"]
        st.dataframe(decl_disp, use_container_width=True, hide_index=True)

    # Revenue Distribution
    st.subheader("Revenue Distribution & Pareto Concentration")
    d_left, d_right = st.columns([1.2, 0.8])
    with d_left:
        st.plotly_chart(plot_revenue_distribution(df, currency=currency), use_container_width=True)
    with d_right:
        stats = intel["distribution_stats"]
        render_kpi_card("Top 20% Product Share", f"{intel['top_20_share_pct']:.1f}%", "Pareto catalog revenue concentration")
        st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
        stats_rows = [
            {"Statistic": "Minimum Line Revenue", "Value": format_currency(stats["min"], currency)},
            {"Statistic": "25th Percentile (Q1)", "Value": format_currency(stats["p25"], currency)},
            {"Statistic": "Median (Q2)", "Value": format_currency(stats["median"], currency)},
            {"Statistic": "Mean Line Revenue", "Value": format_currency(stats["mean"], currency)},
            {"Statistic": "75th Percentile (Q3)", "Value": format_currency(stats["p75"], currency)},
            {"Statistic": "90th Percentile", "Value": format_currency(stats["p90"], currency)},
            {"Statistic": "Maximum Line Revenue", "Value": format_currency(stats["max"], currency)},
        ]
        st.dataframe(stats_rows, use_container_width=True, hide_index=True)

"""Data-driven business KPIs and Sales Intelligence engine for SalesIQ."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd


def compute_dashboard_kpis(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute core executive KPIs strictly from the active dataset."""
    if df.empty:
        return {
            "total_revenue": 0.0,
            "total_orders": 0,
            "total_units": 0.0,
            "avg_order_value": 0.0,
            "revenue_growth_pct": None,
            "growth_label": "Insufficient period data",
            "best_product": "N/A",
            "best_product_revenue": 0.0,
            "best_category": "N/A",
            "best_category_revenue": 0.0,
        }

    work = df.copy()
    work["order_date"] = pd.to_datetime(work["order_date"])

    total_revenue = float(work["revenue"].sum())
    if "order_id" in work.columns and work["order_id"].notna().any():
        total_orders = int(work["order_id"].nunique())
    else:
        total_orders = int(len(work))
    total_units = float(work["quantity"].sum())
    avg_order_value = total_revenue / total_orders if total_orders > 0 else 0.0

    # Monthly growth calculation
    work["year_month"] = work["order_date"].dt.to_period("M")
    monthly = work.groupby("year_month")["revenue"].sum().sort_index()

    revenue_growth_pct = None
    growth_label = "Need >= 2 months"
    if len(monthly) >= 2:
        prev_rev = float(monthly.iloc[-2])
        curr_rev = float(monthly.iloc[-1])
        if prev_rev > 1e-6:
            revenue_growth_pct = ((curr_rev - prev_rev) / prev_rev) * 100.0
            growth_label = f"{monthly.index[-1]} vs {monthly.index[-2]}"
    elif len(work) >= 4:
        # Compare second half vs first half of available date span
        mid_date = work["order_date"].min() + (work["order_date"].max() - work["order_date"].min()) / 2
        early_rev = float(work.loc[work["order_date"] <= mid_date, "revenue"].sum())
        late_rev = float(work.loc[work["order_date"] > mid_date, "revenue"].sum())
        if early_rev > 1e-6:
            revenue_growth_pct = ((late_rev - early_rev) / early_rev) * 100.0
            growth_label = "2nd half vs 1st half"

    prod_rev = work.groupby("product")["revenue"].sum().sort_values(ascending=False)
    best_product = str(prod_rev.index[0]) if not prod_rev.empty else "N/A"
    best_product_revenue = float(prod_rev.iloc[0]) if not prod_rev.empty else 0.0

    cat_rev = work.groupby("category")["revenue"].sum().sort_values(ascending=False)
    best_category = str(cat_rev.index[0]) if not cat_rev.empty else "N/A"
    best_category_revenue = float(cat_rev.iloc[0]) if not cat_rev.empty else 0.0

    return {
        "total_revenue": round(total_revenue, 2),
        "total_orders": total_orders,
        "total_units": round(total_units, 2),
        "avg_order_value": round(avg_order_value, 2),
        "revenue_growth_pct": round(revenue_growth_pct, 2) if revenue_growth_pct is not None else None,
        "growth_label": growth_label,
        "best_product": best_product,
        "best_product_revenue": round(best_product_revenue, 2),
        "best_category": best_category,
        "best_category_revenue": round(best_category_revenue, 2),
    }


def generate_sales_intelligence(df: pd.DataFrame) -> Dict[str, Any]:
    """Generate comprehensive, strictly data-supported Sales Intelligence tables & insights."""
    if df.empty:
        return {"has_data": False}

    work = df.copy()
    work["order_date"] = pd.to_datetime(work["order_date"])
    total_rev = float(work["revenue"].sum())

    # Product performance
    prod_df = (
        work.groupby("product", as_index=False)
        .agg(
            revenue=("revenue", "sum"),
            units=("quantity", "sum"),
            orders=("order_id", "nunique"),
            avg_price=("unit_price", "mean"),
        )
        .sort_values("revenue", ascending=False)
        .reset_index(drop=True)
    )
    prod_df["revenue_share_pct"] = np.where(
        total_rev > 0, (prod_df["revenue"] / total_rev) * 100.0, 0.0
    ).round(2)

    top_10_products = prod_df.head(10).copy()
    bottom_10_products = prod_df.sort_values("revenue", ascending=True).head(10).copy()

    # Category performance
    cat_df = (
        work.groupby("category", as_index=False)
        .agg(
            revenue=("revenue", "sum"),
            units=("quantity", "sum"),
            orders=("order_id", "nunique"),
            products=("product", "nunique"),
        )
        .sort_values("revenue", ascending=False)
        .reset_index(drop=True)
    )
    cat_df["revenue_share_pct"] = np.where(
        total_rev > 0, (cat_df["revenue"] / total_rev) * 100.0, 0.0
    ).round(2)

    # Region performance
    reg_df = (
        work.groupby("region", as_index=False)
        .agg(
            revenue=("revenue", "sum"),
            units=("quantity", "sum"),
            orders=("order_id", "nunique"),
        )
        .sort_values("revenue", ascending=False)
        .reset_index(drop=True)
    )
    reg_df["revenue_share_pct"] = np.where(
        total_rev > 0, (reg_df["revenue"] / total_rev) * 100.0, 0.0
    ).round(2)

    # Month-over-Month Growth
    work["month_period"] = work["order_date"].dt.to_period("M")
    mom_df = (
        work.groupby("month_period", as_index=False)
        .agg(revenue=("revenue", "sum"), orders=("order_id", "nunique"), units=("quantity", "sum"))
        .sort_values("month_period")
    )
    mom_df["month"] = mom_df["month_period"].astype(str)
    mom_df["mom_growth_pct"] = mom_df["revenue"].pct_change() * 100.0
    mom_df["mom_growth_pct"] = mom_df["mom_growth_pct"].replace([np.inf, -np.inf], np.nan).round(2)

    # Seasonal patterns: Calendar Month & Day of Week
    work["date"] = work["order_date"].dt.floor("D")
    daily_totals = (
        work.groupby("date", as_index=False)["revenue"]
        .sum()
    )
    daily_totals["month_num"] = daily_totals["date"].dt.month
    daily_totals["month_name"] = daily_totals["date"].dt.strftime("%b")
    daily_totals["dow_num"] = daily_totals["date"].dt.dayofweek
    daily_totals["dow_name"] = daily_totals["date"].dt.strftime("%A")

    seasonal_monthly = (
        daily_totals.groupby(["month_num", "month_name"], as_index=False)
        .agg(avg_daily_revenue=("revenue", "mean"), total_revenue=("revenue", "sum"))
        .sort_values("month_num")
    )
    seasonal_weekday = (
        daily_totals.groupby(["dow_num", "dow_name"], as_index=False)
        .agg(avg_daily_revenue=("revenue", "mean"), total_revenue=("revenue", "sum"))
        .sort_values("dow_num")
    )

    # Declining product performance (compare first half vs second half of dataset date span)
    min_d = work["order_date"].min()
    max_d = work["order_date"].max()
    span_days = (max_d - min_d).days
    declining_products = pd.DataFrame()
    if span_days >= 14:
        mid_d = min_d + pd.Timedelta(days=span_days // 2)
        early_prod = (
            work.loc[work["order_date"] <= mid_d]
            .groupby("product")["revenue"]
            .sum()
            .rename("early_revenue")
        )
        recent_prod = (
            work.loc[work["order_date"] > mid_d]
            .groupby("product")["revenue"]
            .sum()
            .rename("recent_revenue")
        )
        comp = pd.concat([early_prod, recent_prod], axis=1).fillna(0.0).reset_index()
        comp = comp[comp["early_revenue"] > 0].copy()
        comp["change_amount"] = (comp["recent_revenue"] - comp["early_revenue"]).round(2)
        comp["change_pct"] = ((comp["change_amount"] / comp["early_revenue"]) * 100.0).round(2)
        declining_products = (
            comp[comp["change_pct"] < -5.0]
            .sort_values("change_pct", ascending=True)
            .reset_index(drop=True)
        )

    # Revenue distribution & Pareto concentration
    rev_series = work["revenue"]
    dist_stats = {
        "min": round(float(rev_series.min()), 2),
        "p25": round(float(rev_series.quantile(0.25)), 2),
        "median": round(float(rev_series.median()), 2),
        "mean": round(float(rev_series.mean()), 2),
        "p75": round(float(rev_series.quantile(0.75)), 2),
        "p90": round(float(rev_series.quantile(0.90)), 2),
        "max": round(float(rev_series.max()), 2),
    }

    pareto_df = prod_df[["product", "revenue", "revenue_share_pct"]].copy()
    pareto_df["cumulative_share_pct"] = pareto_df["revenue_share_pct"].cumsum().round(2)
    n_top_20 = max(1, int(np.ceil(len(pareto_df) * 0.2)))
    top_20_share = float(pareto_df.head(n_top_20)["revenue_share_pct"].sum()) if not pareto_df.empty else 0.0

    # Generate concise data-backed insights list
    insights: List[Dict[str, str]] = []
    if not prod_df.empty:
        top_p = prod_df.iloc[0]
        insights.append(
            {
                "title": "Top Revenue Driver",
                "metric": f"{top_p['product']} ({top_p['revenue_share_pct']:.1f}% share)",
                "detail": f"Generated ₹{top_p['revenue']:,.2f} across {int(top_p['orders']):,} orders and {top_p['units']:,.0f} units.",
                "tone": "positive",
            }
        )
    if len(cat_df) >= 2:
        best_c = cat_df.iloc[0]
        worst_c = cat_df.iloc[-1]
        insights.append(
            {
                "title": "Category Leadership & Gap",
                "metric": f"{best_c['category']} vs {worst_c['category']}",
                "detail": f"{best_c['category']} leads with {best_c['revenue_share_pct']:.1f}% of revenue, while {worst_c['category']} contributes {worst_c['revenue_share_pct']:.1f}%.",
                "tone": "info",
            }
        )
    if not reg_df.empty:
        top_r = reg_df.iloc[0]
        insights.append(
            {
                "title": "Strongest Regional Market",
                "metric": f"{top_r['region']} ({top_r['revenue_share_pct']:.1f}%)",
                "detail": f"Accounts for ₹{top_r['revenue']:,.2f} across {int(top_r['orders']):,} orders.",
                "tone": "info",
            }
        )
    valid_mom = mom_df.dropna(subset=["mom_growth_pct"])
    if not valid_mom.empty:
        last_mom = valid_mom.iloc[-1]
        tone = "positive" if last_mom["mom_growth_pct"] >= 0 else "warning"
        insights.append(
            {
                "title": "Latest Month-over-Month Trend",
                "metric": f"{last_mom['mom_growth_pct']:+.2f}% ({last_mom['month']})",
                "detail": f"Monthly revenue reached ₹{last_mom['revenue']:,.2f} across {int(last_mom['orders']):,} orders.",
                "tone": tone,
            }
        )
    if len(seasonal_monthly) >= 2:
        peak_m = seasonal_monthly.loc[seasonal_monthly["avg_daily_revenue"].idxmax()]
        low_m = seasonal_monthly.loc[seasonal_monthly["avg_daily_revenue"].idxmin()]
        insights.append(
            {
                "title": "Seasonal Peak Pattern",
                "metric": f"Peak: {peak_m['month_name']} | Softest: {low_m['month_name']}",
                "detail": f"Average daily sales peak in {peak_m['month_name']} (₹{peak_m['avg_daily_revenue']:,.2f}/day) vs {low_m['month_name']} (₹{low_m['avg_daily_revenue']:,.2f}/day).",
                "tone": "info",
            }
        )
    if not declining_products.empty:
        worst_decl = declining_products.iloc[0]
        insights.append(
            {
                "title": "Declining Product Alert",
                "metric": f"{len(declining_products)} product(s) down >5%",
                "detail": f"Steepest drop: {worst_decl['product']} ({worst_decl['change_pct']:+.1f}% comparing recent half vs earlier half).",
                "tone": "warning",
            }
        )
    if len(pareto_df) >= 3:
        insights.append(
            {
                "title": "Revenue Concentration",
                "metric": f"Top {n_top_20} product(s) = {top_20_share:.1f}%",
                "detail": f"Top 20% of catalog items generate {top_20_share:.1f}% of total sales revenue.",
                "tone": "info",
            }
        )

    return {
        "has_data": True,
        "top_10_products": top_10_products,
        "bottom_10_products": bottom_10_products,
        "product_table": prod_df,
        "category_table": cat_df,
        "best_category": cat_df.iloc[0].to_dict() if not cat_df.empty else None,
        "worst_category": cat_df.iloc[-1].to_dict() if not cat_df.empty else None,
        "region_table": reg_df,
        "mom_growth": mom_df,
        "seasonal_monthly": seasonal_monthly,
        "seasonal_weekday": seasonal_weekday,
        "declining_products": declining_products,
        "distribution_stats": dist_stats,
        "pareto_table": pareto_df,
        "top_20_share_pct": round(top_20_share, 2),
        "insights": insights,
    }

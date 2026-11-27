"""Export generators for CSV, Excel, PDF business reports, and Power BI datasets."""

from __future__ import annotations

import io
import zipfile
from datetime import datetime
from typing import Any, Dict, Optional

import pandas as pd
from fpdf import FPDF

from utils.styles import format_currency, format_indian_date


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialize DataFrame to UTF-8 CSV bytes."""
    return df.to_csv(index=False).encode("utf-8")


def dataframe_to_excel_bytes(df: pd.DataFrame, sheet_name: str = "SalesData") -> bytes:
    """Serialize DataFrame to XLSX bytes using OpenPyXL."""
    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name=sheet_name[:31])
    output.seek(0)
    return output.getvalue()


def build_sales_analysis_export(sales_df: pd.DataFrame) -> pd.DataFrame:
    """Build a structured monthly & category sales analysis summary CSV."""
    work = sales_df.copy()
    work["order_date"] = pd.to_datetime(work["order_date"])
    work["Year_Month"] = work["order_date"].dt.to_period("M").astype(str)

    summary = (
        work.groupby(["Year_Month", "Category", "Region"] if "Category" in work.columns else ["Year_Month", "category", "region"], as_index=False)
        .agg(
            Total_Revenue=("revenue", "sum"),
            Total_Units=("quantity", "sum"),
            Total_Orders=("order_id", "nunique"),
            Avg_Unit_Price=("unit_price", "mean"),
        )
        .sort_values(["Year_Month", "Total_Revenue"], ascending=[True, False])
    )
    summary["Total_Revenue"] = summary["Total_Revenue"].round(2)
    summary["Avg_Unit_Price"] = summary["Avg_Unit_Price"].round(2)
    return summary


def build_powerbi_exports(
    sales_df: pd.DataFrame,
    forecast_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    dataset_name: str,
) -> Dict[str, pd.DataFrame]:
    """Generate the five standardized Power BI-ready CSV tables."""
    work = sales_df.copy()
    work["order_date"] = pd.to_datetime(work["order_date"])

    # 1. Historical Sales
    hist_pbi = pd.DataFrame(
        {
            "Dataset": dataset_name,
            "Order_ID": work["order_id"],
            "Date": work["order_date"].dt.strftime("%Y-%m-%d"),
            "Year": work["order_date"].dt.year,
            "Month_Number": work["order_date"].dt.month,
            "Year_Month": work["order_date"].dt.to_period("M").astype(str),
            "Product": work["product"],
            "Category": work["category"],
            "Region": work["region"],
            "Customer_ID": work["customer_id"],
            "Quantity": work["quantity"].round(2),
            "Unit_Price": work["unit_price"].round(2),
            "Revenue": work["revenue"].round(2),
        }
    )

    # 2. Forecast Results
    if forecast_df is not None and not forecast_df.empty:
        fc = forecast_df.copy()
        fc["forecast_date"] = pd.to_datetime(fc["forecast_date"])
        fc_pbi = pd.DataFrame(
            {
                "Dataset": dataset_name,
                "Forecast_Date": fc["forecast_date"].dt.strftime("%Y-%m-%d"),
                "Model_Name": fc["model_name"] if "model_name" in fc.columns else "Selected Model",
                "Frequency": fc["frequency"] if "frequency" in fc.columns else "D",
                "Horizon_Days": fc["horizon_days"] if "horizon_days" in fc.columns else len(fc),
                "Predicted_Revenue": fc["predicted_revenue"].round(2),
                "Lower_Bound": fc["lower_bound"].round(2),
                "Upper_Bound": fc["upper_bound"].round(2),
                "Generated_At": fc["created_at"] if "created_at" in fc.columns else datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            }
        )
    else:
        fc_pbi = pd.DataFrame(
            columns=[
                "Dataset",
                "Forecast_Date",
                "Model_Name",
                "Frequency",
                "Horizon_Days",
                "Predicted_Revenue",
                "Lower_Bound",
                "Upper_Bound",
                "Generated_At",
            ]
        )

    # 3. Product Performance
    total_rev = float(work["revenue"].sum())
    prod_pbi = (
        work.groupby(["product", "category"], as_index=False)
        .agg(
            Total_Revenue=("revenue", "sum"),
            Total_Units=("quantity", "sum"),
            Total_Orders=("order_id", "nunique"),
            Avg_Unit_Price=("unit_price", "mean"),
        )
        .rename(columns={"product": "Product", "category": "Category"})
        .sort_values("Total_Revenue", ascending=False)
    )
    prod_pbi["Revenue_Share_Pct"] = (
        (prod_pbi["Total_Revenue"] / total_rev * 100.0).round(2) if total_rev > 0 else 0.0
    )
    prod_pbi["Total_Revenue"] = prod_pbi["Total_Revenue"].round(2)
    prod_pbi["Avg_Unit_Price"] = prod_pbi["Avg_Unit_Price"].round(2)

    # 4. Category Performance
    cat_pbi = (
        work.groupby("category", as_index=False)
        .agg(
            Total_Revenue=("revenue", "sum"),
            Total_Units=("quantity", "sum"),
            Total_Orders=("order_id", "nunique"),
            Product_Count=("product", "nunique"),
        )
        .rename(columns={"category": "Category"})
        .sort_values("Total_Revenue", ascending=False)
    )
    cat_pbi["Revenue_Share_Pct"] = (
        (cat_pbi["Total_Revenue"] / total_rev * 100.0).round(2) if total_rev > 0 else 0.0
    )
    cat_pbi["Total_Revenue"] = cat_pbi["Total_Revenue"].round(2)

    # 5. Model Evaluation
    if eval_df is not None and not eval_df.empty:
        eval_pbi = pd.DataFrame(
            {
                "Dataset": dataset_name,
                "Model_Name": eval_df["model_name"],
                "Frequency": eval_df["frequency"],
                "MAE": eval_df["mae"],
                "RMSE": eval_df["rmse"],
                "MAPE_Pct": eval_df["mape"],
                "R2_Score": eval_df["r2"],
                "Train_Samples": eval_df["train_size"],
                "Validation_Samples": eval_df["val_size"],
                "Selected_Best": eval_df["is_best"].astype(bool),
                "Trained_At": eval_df["trained_at"],
            }
        )
    else:
        eval_pbi = pd.DataFrame(
            columns=[
                "Dataset",
                "Model_Name",
                "Frequency",
                "MAE",
                "RMSE",
                "MAPE_Pct",
                "R2_Score",
                "Train_Samples",
                "Validation_Samples",
                "Selected_Best",
                "Trained_At",
            ]
        )

    return {
        "powerbi_historical_sales.csv": hist_pbi,
        "powerbi_forecast_results.csv": fc_pbi,
        "powerbi_product_performance.csv": prod_pbi,
        "powerbi_category_performance.csv": cat_pbi,
        "powerbi_model_evaluation.csv": eval_pbi,
    }


def bundle_csvs_as_zip(csv_tables: Dict[str, pd.DataFrame]) -> bytes:
    """Package multiple DataFrames as CSV files inside a single ZIP archive."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for filename, df in csv_tables.items():
            zf.writestr(filename, df.to_csv(index=False))
    buf.seek(0)
    return buf.getvalue()


def _safe_text(text: Any) -> str:
    """Sanitize text for standard FPDF Helvetica Latin-1 rendering."""
    return str(text).encode("latin-1", "replace").decode("latin-1")


def _format_pdf_currency(amount: float, currency: str) -> str:
    """Use an ASCII rupee label because the built-in PDF font lacks the rupee glyph."""
    return format_currency(amount, currency).replace("₹", "Rs. ")


class _SalesIQPDF(FPDF):
    def header(self) -> None:
        self.set_fill_color(27, 54, 93)
        self.rect(0, 0, 210, 22, "F")
        self.set_text_color(255, 255, 255)
        self.set_font("Helvetica", "B", 15)
        self.set_xy(12, 6)
        self.cell(0, 7, "SalesIQ - Executive Business Intelligence Report", ln=False)
        self.set_font("Helvetica", "", 9)
        self.set_xy(12, 13)
        self.cell(0, 5, "Predict. Analyze. Optimize.", ln=False)
        self.ln(16)

    def footer(self) -> None:
        self.set_y(-14)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(100, 116, 139)
        self.cell(0, 8, f"Generated by SalesIQ on {datetime.now().strftime('%d/%m/%Y %H:%M')} | Page {self.page_no()}", align="C")


def generate_pdf_report(
    dataset_meta: Dict[str, Any],
    kpis: Dict[str, Any],
    intelligence: Dict[str, Any],
    eval_df: Optional[pd.DataFrame],
    forecast_df: Optional[pd.DataFrame],
    currency: str = "₹",
) -> bytes:
    """Generate a clean, multi-section executive PDF business report."""
    pdf = _SalesIQPDF()
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.add_page()

    # Dataset Summary
    pdf.set_text_color(27, 54, 93)
    pdf.set_font("Helvetica", "B", 13)
    pdf.cell(0, 8, _safe_text(f"Dataset Overview: {dataset_meta.get('name', 'Active Dataset')}"), ln=True)
    pdf.set_text_color(51, 65, 85)
    pdf.set_font("Helvetica", "", 10)
    date_min = dataset_meta.get("date_min")
    date_max = dataset_meta.get("date_max")
    pdf.cell(
        0,
        6,
        _safe_text(
            f"Date Range: {format_indian_date(date_min) if date_min else 'N/A'} to "
            f"{format_indian_date(date_max) if date_max else 'N/A'}  |  "
            f"Records: {dataset_meta.get('row_count', 0):,}  |  "
            f"Products: {dataset_meta.get('product_count', 0)}  |  "
            f"Categories: {dataset_meta.get('category_count', 0)}"
        ),
        ln=True,
    )
    pdf.ln(4)

    # KPI Section
    pdf.set_text_color(27, 54, 93)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 8, "Executive Performance KPIs", ln=True)
    pdf.set_text_color(30, 41, 59)
    pdf.set_font("Helvetica", "", 10)

    growth_str = f"{kpis['revenue_growth_pct']:+.2f}% ({kpis['growth_label']})" if kpis.get("revenue_growth_pct") is not None else "N/A"
    kpi_lines = [
        f"Total Revenue: {_format_pdf_currency(kpis.get('total_revenue', 0), currency)}",
        f"Total Orders: {kpis.get('total_orders', 0):,}",
        f"Total Units Sold: {kpis.get('total_units', 0):,.0f}",
        f"Average Order Value: {_format_pdf_currency(kpis.get('avg_order_value', 0), currency)}",
        f"Revenue Growth: {growth_str}",
        f"Best Product: {kpis.get('best_product', 'N/A')} ({_format_pdf_currency(kpis.get('best_product_revenue', 0), currency)})",
        f"Best Category: {kpis.get('best_category', 'N/A')} ({_format_pdf_currency(kpis.get('best_category_revenue', 0), currency)})",
    ]
    for line in kpi_lines:
        pdf.cell(0, 6, _safe_text(f"  - {line}"), ln=True)
    pdf.ln(4)

    # Top Categories
    if intelligence.get("has_data") and not intelligence["category_table"].empty:
        pdf.set_text_color(27, 54, 93)
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(0, 8, "Category Revenue Breakdown", ln=True)
        pdf.set_font("Helvetica", "B", 9)
        pdf.set_fill_color(241, 245, 249)
        pdf.set_text_color(30, 41, 59)
        pdf.cell(68, 7, "Category", border=1, fill=True)
        pdf.cell(42, 7, "Revenue", border=1, fill=True, align="R")
        pdf.cell(35, 7, "Units", border=1, fill=True, align="R")
        pdf.cell(35, 7, "Share (%)", border=1, fill=True, align="R", ln=True)

        pdf.set_font("Helvetica", "", 9)
        for _, row in intelligence["category_table"].head(10).iterrows():
            pdf.cell(68, 6.5, _safe_text(str(row["category"])[:32]), border=1)
            pdf.cell(42, 6.5, _safe_text(_format_pdf_currency(row["revenue"], currency)), border=1, align="R")
            pdf.cell(35, 6.5, _safe_text(f"{row['units']:,.0f}"), border=1, align="R")
            pdf.cell(35, 6.5, _safe_text(f"{row['revenue_share_pct']:.1f}%"), border=1, align="R", ln=True)
        pdf.ln(4)

    # Top Products
    if intelligence.get("has_data") and not intelligence["top_10_products"].empty:
        pdf.set_text_color(27, 54, 93)
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(0, 8, "Top Performing Products", ln=True)
        pdf.set_font("Helvetica", "B", 9)
        pdf.set_fill_color(241, 245, 249)
        pdf.set_text_color(30, 41, 59)
        pdf.cell(78, 7, "Product", border=1, fill=True)
        pdf.cell(42, 7, "Revenue", border=1, fill=True, align="R")
        pdf.cell(30, 7, "Orders", border=1, fill=True, align="R")
        pdf.cell(30, 7, "Share (%)", border=1, fill=True, align="R", ln=True)

        pdf.set_font("Helvetica", "", 9)
        for _, row in intelligence["top_10_products"].head(8).iterrows():
            pdf.cell(78, 6.5, _safe_text(str(row["product"])[:36]), border=1)
            pdf.cell(42, 6.5, _safe_text(_format_pdf_currency(row["revenue"], currency)), border=1, align="R")
            pdf.cell(30, 6.5, _safe_text(f"{int(row['orders']):,}"), border=1, align="R")
            pdf.cell(30, 6.5, _safe_text(f"{row['revenue_share_pct']:.1f}%"), border=1, align="R", ln=True)
        pdf.ln(4)

    # Model Evaluation
    if eval_df is not None and not eval_df.empty:
        pdf.set_text_color(27, 54, 93)
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(0, 8, "AI Forecasting Model Evaluation", ln=True)
        pdf.set_font("Helvetica", "B", 9)
        pdf.set_fill_color(241, 245, 249)
        pdf.set_text_color(30, 41, 59)
        pdf.cell(64, 7, "Model", border=1, fill=True)
        pdf.cell(22, 7, "Freq", border=1, fill=True, align="C")
        pdf.cell(32, 7, "MAE", border=1, fill=True, align="R")
        pdf.cell(32, 7, "RMSE", border=1, fill=True, align="R")
        pdf.cell(30, 7, "MAPE", border=1, fill=True, align="R", ln=True)

        pdf.set_font("Helvetica", "", 9)
        for _, row in eval_df.iterrows():
            tag = " *" if row["is_best"] else ""
            mape_s = f"{row['mape']:.2f}%" if pd.notna(row["mape"]) else "N/A"
            pdf.cell(64, 6.5, _safe_text(f"{row['model_name']}{tag}"[:32]), border=1)
            pdf.cell(22, 6.5, _safe_text(row["frequency"]), border=1, align="C")
            pdf.cell(32, 6.5, _safe_text(_format_pdf_currency(row["mae"], currency)), border=1, align="R")
            pdf.cell(32, 6.5, _safe_text(_format_pdf_currency(row["rmse"], currency)), border=1, align="R")
            pdf.cell(30, 6.5, _safe_text(mape_s), border=1, align="R", ln=True)
        pdf.set_font("Helvetica", "I", 8)
        pdf.cell(0, 5, "* Selected best model based on chronological validation RMSE.", ln=True)
        pdf.ln(3)

    # Forecast Summary
    if forecast_df is not None and not forecast_df.empty:
        pdf.set_text_color(27, 54, 93)
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(0, 8, "Latest Revenue Forecast Summary", ln=True)
        pdf.set_text_color(30, 41, 59)
        pdf.set_font("Helvetica", "", 10)
        total_fc = float(forecast_df["predicted_revenue"].sum())
        fc_model = str(forecast_df["model_name"].iloc[0]) if "model_name" in forecast_df.columns else "Best Model"
        fc_horizon = int(forecast_df["horizon_days"].iloc[0]) if "horizon_days" in forecast_df.columns else len(forecast_df)
        d_min = format_indian_date(pd.to_datetime(forecast_df["forecast_date"]).min())
        d_max = format_indian_date(pd.to_datetime(forecast_df["forecast_date"]).max())
        pdf.cell(0, 6, _safe_text(f"  - Model Used: {fc_model} | Horizon: {fc_horizon} days ({d_min} to {d_max})"), ln=True)
        pdf.cell(0, 6, _safe_text(f"  - Total Predicted Revenue: {_format_pdf_currency(total_fc, currency)}"), ln=True)
        pdf.ln(3)

    # Key Insights
    if intelligence.get("has_data") and intelligence.get("insights"):
        pdf.set_text_color(27, 54, 93)
        pdf.set_font("Helvetica", "B", 12)
        pdf.set_x(pdf.l_margin)
        pdf.cell(0, 8, "Actionable Sales Intelligence", ln=True)
        pdf.set_text_color(30, 41, 59)
        pdf.set_font("Helvetica", "", 9.5)
        for item in intelligence["insights"]:
            pdf.set_x(pdf.l_margin)
            pdf.multi_cell(
                pdf.epw,
                5.5,
                _safe_text(f"- {item['title']} [{item['metric']}]: {item['detail']}"),
            )

    raw_out = pdf.output()
    if isinstance(raw_out, str):
        return raw_out.encode("latin-1")
    return bytes(raw_out)

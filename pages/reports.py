"""Reports, PDF Business Export, and Power BI CSV Integration page for SalesIQ."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from database.db import (
    get_dataset_metadata,
    get_latest_forecast,
    get_model_performance,
    get_sales_records,
)
from src.insights import compute_dashboard_kpis, generate_sales_intelligence
from utils.report_generator import (
    build_powerbi_exports,
    build_sales_analysis_export,
    bundle_csvs_as_zip,
    dataframe_to_csv_bytes,
    dataframe_to_excel_bytes,
    generate_pdf_report,
)
from utils.styles import format_currency, format_indian_date, render_page_header


def render(dataset_id: int | None, currency: str = "₹") -> None:
    render_page_header(
        "Reports & Power BI Integration",
        "Download executive PDF business reports, analytical datasets, and standardized Power BI CSV exports.",
    )

    if dataset_id is None:
        st.info("Please select or upload a dataset first.")
        return

    meta = get_dataset_metadata(dataset_id)
    sales_df = get_sales_records(dataset_id)
    if sales_df.empty:
        st.warning("No sales records found for the selected dataset.")
        return

    eval_df = get_model_performance(dataset_id)
    forecast_df = get_latest_forecast(dataset_id)
    kpis = compute_dashboard_kpis(sales_df)
    intel = generate_sales_intelligence(sales_df)

    tab_std, tab_pbi = st.tabs(["Standard & PDF Reports", "Power BI Integration (CSV Exports)"])

    with tab_std:
        st.subheader("Executive PDF Business Report")
        st.caption("Includes dataset summary, KPIs, category & product tables, model evaluation, forecast summary, and sales intelligence highlights.")
        pdf_bytes = generate_pdf_report(
            dataset_meta=meta,
            kpis=kpis,
            intelligence=intel,
            eval_df=eval_df,
            forecast_df=forecast_df,
            currency=currency,
        )
        st.download_button(
            "Download Executive PDF Business Report",
            data=pdf_bytes,
            file_name=f"SalesIQ_Report_Dataset_{dataset_id}.pdf",
            mime="application/pdf",
            type="primary",
            use_container_width=True,
        )

        st.divider()
        st.subheader("Dataset, Analytics & ML Exports")

        r1, r2 = st.columns(2)
        with r1:
            st.markdown("**1. Cleaned Sales Data**")
            st.download_button(
                "Download Cleaned Sales (CSV)",
                data=dataframe_to_csv_bytes(sales_df),
                file_name=f"cleaned_sales_{dataset_id}.csv",
                mime="text/csv",
                use_container_width=True,
            )
            st.download_button(
                "Download Cleaned Sales (XLSX)",
                data=dataframe_to_excel_bytes(sales_df, sheet_name="CleanedSales"),
                file_name=f"cleaned_sales_{dataset_id}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )

            st.markdown("**2. Sales Analysis Summary**")
            analysis_df = build_sales_analysis_export(sales_df)
            st.download_button(
                "Download Sales Analysis Summary (CSV)",
                data=dataframe_to_csv_bytes(analysis_df),
                file_name=f"sales_analysis_{dataset_id}.csv",
                mime="text/csv",
                use_container_width=True,
            )

        with r2:
            st.markdown("**3. Forecast Results**")
            if not forecast_df.empty:
                st.download_button(
                    "Download Forecast Results (CSV)",
                    data=dataframe_to_csv_bytes(forecast_df),
                    file_name=f"forecast_results_{dataset_id}.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
            else:
                st.info("Generate a forecast on the AI Predictions page to enable Forecast Results export.")

            st.markdown("**4. Model Evaluation**")
            if not eval_df.empty:
                eval_export = eval_df.drop(columns=["model_path", "feature_columns_json"], errors="ignore")
                st.download_button(
                    "Download Model Evaluation (CSV)",
                    data=dataframe_to_csv_bytes(eval_export),
                    file_name=f"model_evaluation_{dataset_id}.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
            else:
                st.info("Train models on the AI Predictions page to enable Model Evaluation export.")

    with tab_pbi:
        st.info(
            "Power BI integration works through standardized CSV exports below (SalesIQ does not establish a live Power BI server connection)."
        )

        pbi_tables = build_powerbi_exports(
            sales_df=sales_df,
            forecast_df=forecast_df,
            eval_df=eval_df,
            dataset_name=meta["name"],
        )

        zip_bytes = bundle_csvs_as_zip(pbi_tables)
        st.download_button(
            "Download Complete Power BI CSV Bundle (.zip)",
            data=zip_bytes,
            file_name=f"SalesIQ_PowerBI_Bundle_{dataset_id}.zip",
            mime="application/zip",
            type="primary",
            use_container_width=True,
        )

        st.markdown("### Individual Power BI CSV Tables")
        p_cols = st.columns(2)
        labels = {
            "powerbi_historical_sales.csv": "Historical Sales",
            "powerbi_forecast_results.csv": "Forecast Results",
            "powerbi_product_performance.csv": "Product Performance",
            "powerbi_category_performance.csv": "Category Performance",
            "powerbi_model_evaluation.csv": "Model Evaluation",
        }
        for idx, (fname, tbl) in enumerate(pbi_tables.items()):
            with p_cols[idx % 2]:
                st.download_button(
                    f"Export {labels[fname]} ({len(tbl):,} rows)",
                    data=dataframe_to_csv_bytes(tbl),
                    file_name=fname,
                    mime="text/csv",
                    use_container_width=True,
                )

        preview_choice = st.selectbox("Preview Power BI Export Schema", options=list(pbi_tables.keys()))
        preview = pbi_tables[preview_choice].head(15).copy()
        for column in preview.columns:
            if "share" not in column.lower() and any(
                token in column.lower()
                for token in ("revenue", "unit_price", "mae", "rmse")
            ):
                preview[column] = preview[column].map(
                    lambda value: format_currency(value, currency)
                )
            elif column in {"Date", "Forecast_Date"}:
                preview[column] = preview[column].map(format_indian_date)
            elif column == "Generated_At":
                preview[column] = pd.to_datetime(preview[column]).dt.strftime("%d/%m/%Y %H:%M")
        st.dataframe(preview, use_container_width=True, hide_index=True)

        with st.expander("Step-by-Step Guide: Importing into Power BI Desktop", expanded=True):
            st.markdown(
                """
                1. **Download** either the ZIP bundle (and extract it) or individual CSV files above.
                2. Open **Power BI Desktop** and click **Home → Get data → Text/CSV**.
                3. Import all five CSV tables:
                   - `powerbi_historical_sales.csv` (Fact table for transactions)
                   - `powerbi_forecast_results.csv` (Fact table for AI predictions & intervals)
                   - `powerbi_product_performance.csv` (Product summary dimension)
                   - `powerbi_category_performance.csv` (Category summary dimension)
                   - `powerbi_model_evaluation.csv` (Model accuracy metrics)
                4. In **Model view**, create relationships:
                   - `powerbi_historical_sales[Product]` → `powerbi_product_performance[Product]`
                   - `powerbi_historical_sales[Category]` → `powerbi_category_performance[Category]`
                5. Create a dedicated **Date Table** in Power BI (via DAX `CALENDARAUTO()`) and link it to `Date` and `Forecast_Date` to plot Historical vs. Predicted Revenue on a unified axis.
                """
            )

"""Data Upload, Validation, Cleaning, and Dataset Management page for SalesIQ."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from database.db import (
    BASE_DIR,
    create_dataset,
    delete_dataset,
    get_sales_records,
    list_datasets,
)
from src.preprocessing import (
    CANONICAL_COLUMNS,
    COLUMN_DISPLAY_NAMES,
    clean_and_transform_data,
    inspect_data_quality,
    load_csv_path,
    load_uploaded_file,
    suggest_column_mapping,
    validate_mapping,
)
from utils.report_generator import dataframe_to_csv_bytes, dataframe_to_excel_bytes
from utils.styles import format_currency, format_indian_date, render_page_header

SAMPLE_PATH = BASE_DIR / "data" / "sample_sales.csv"


def render(dataset_id: int | None, currency: str = "₹") -> None:
    render_page_header(
        "Data Upload & Management",
        "Upload CSV or Excel sales files, map columns, audit data quality, clean records, and manage isolated datasets.",
    )

    tab_upload, tab_manage = st.tabs(["Upload & Clean Dataset", "Manage Stored Datasets"])

    with tab_upload:
        col_up, col_sample = st.columns([2, 1])
        with col_up:
            uploaded_file = st.file_uploader(
                "Upload Sales Dataset (CSV or XLSX)",
                type=["csv", "xlsx", "xls"],
                help="Supports standard transaction tables with columns like Order_ID, Order_Date, Product, Category, Quantity, Unit_Price, Revenue, Region, Customer_ID.",
            )
        with col_sample:
            st.markdown("**Sample Dataset**")
            if SAMPLE_PATH.exists():
                sample_bytes = SAMPLE_PATH.read_bytes()
                st.download_button(
                    "Download Sample CSV",
                    data=sample_bytes,
                    file_name="sample_sales.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
                if st.button("Load Sample Dataset into Workspace", use_container_width=True):
                    raw_sample = load_csv_path(str(SAMPLE_PATH))
                    sample_map = suggest_column_mapping(raw_sample)
                    cleaned_sample, summary = clean_and_transform_data(raw_sample, sample_map)
                    new_id = create_dataset(
                        name="Enterprise Sample Sales (18M)",
                        filename="sample_sales.csv",
                        file_type="CSV",
                        df=cleaned_sample,
                        cleaning_summary=summary,
                        column_mapping=sample_map,
                        is_sample=True,
                    )
                    st.session_state["active_dataset_id"] = new_id
                    st.success(f"Sample dataset loaded ({len(cleaned_sample):,} records).")
                    st.rerun()

        if uploaded_file is not None:
            try:
                raw_df, file_type = load_uploaded_file(uploaded_file)
            except Exception as exc:
                st.error(f"Could not read file: {exc}")
                return

            if raw_df.empty:
                st.error("The uploaded file contains zero rows.")
                return

            st.subheader("1. Raw Dataset Preview")
            st.caption(f"Detected **{len(raw_df):,} rows** and **{raw_df.shape[1]} columns** in `{uploaded_file.name}`.")
            st.dataframe(raw_df.head(20), use_container_width=True)

            st.subheader("2. Column Mapping")
            st.caption("Match your file's columns to SalesIQ canonical fields. `Order_Date` and either `Revenue` or (`Quantity` + `Unit_Price`) are required.")

            suggested = suggest_column_mapping(raw_df)
            col_options = ["(Not Mapped)"] + [str(c) for c in raw_df.columns]

            mapping: dict[str, str | None] = {}
            map_cols = st.columns(3)
            for idx, canonical in enumerate(CANONICAL_COLUMNS):
                display_name = COLUMN_DISPLAY_NAMES[canonical]
                default_col = suggested.get(canonical)
                default_idx = col_options.index(default_col) if default_col in col_options else 0
                with map_cols[idx % 3]:
                    selected = st.selectbox(
                        f"{display_name}",
                        options=col_options,
                        index=default_idx,
                        key=f"map_{canonical}_{uploaded_file.name}",
                    )
                    mapping[canonical] = None if selected == "(Not Mapped)" else selected

            mapping_errors = validate_mapping(mapping)
            if mapping_errors:
                for err in mapping_errors:
                    st.error(err)
                return

            st.subheader("3. Data Quality Audit")
            quality = inspect_data_quality(raw_df, mapping)
            q1, q2, q3, q4 = st.columns(4)
            q1.metric("Raw Rows", f"{quality['total_rows']:,}")
            q2.metric("Exact Duplicates", f"{quality['exact_duplicates']:,}")
            q3.metric("Invalid Dates", f"{quality['invalid_dates']:,}")
            total_missing = sum(quality["missing_by_field"].values())
            q4.metric("Missing Cells (Mapped)", f"{total_missing:,}")

            with st.expander("View Field-Level Validation Details"):
                audit_rows = []
                for field_label, miss_cnt in quality["missing_by_field"].items():
                    audit_rows.append(
                        {
                            "Mapped Field": field_label,
                            "Missing Values": miss_cnt,
                            "Non-Numeric Values": quality["invalid_numeric"].get(field_label, 0),
                            "Negative Values": quality["negative_values"].get(field_label, 0),
                        }
                    )
                st.dataframe(pd.DataFrame(audit_rows), use_container_width=True, hide_index=True)

            st.subheader("4. Cleaning Options & Import")
            default_name = Path(uploaded_file.name).stem.replace("_", " ").title()
            dataset_name = st.text_input("Dataset Name in Workspace", value=default_name)

            opt1, opt2, opt3 = st.columns(3)
            drop_dups = opt1.checkbox("Remove exact duplicate rows", value=True)
            drop_neg = opt2.checkbox("Remove negative quantities / prices / revenue", value=True)
            recalc_mode = opt3.selectbox(
                "Revenue Calculation",
                options=[
                    "Calculate Quantity × Unit_Price when Revenue is missing",
                    "Always recalculate Revenue = Quantity × Unit_Price",
                ],
            )
            always_recompute = recalc_mode.startswith("Always")

            if st.button("Clean & Save Dataset to Database", type="primary", use_container_width=True):
                try:
                    cleaned_df, clean_report = clean_and_transform_data(
                        raw_df,
                        mapping=mapping,
                        drop_duplicates=drop_dups,
                        remove_negative=drop_neg,
                        recompute_missing_revenue=True,
                        always_recompute_revenue=always_recompute,
                    )
                    if cleaned_df.empty:
                        st.error("No valid rows remained after cleaning. Check your column mapping and date formats.")
                        return

                    saved_id = create_dataset(
                        name=dataset_name.strip() or default_name,
                        filename=uploaded_file.name,
                        file_type=file_type,
                        df=cleaned_df,
                        cleaning_summary=clean_report,
                        column_mapping=mapping,
                        is_sample=False,
                    )
                    st.session_state["active_dataset_id"] = saved_id
                    st.session_state["last_cleaning_report"] = clean_report
                    st.success(
                        f"Dataset **{dataset_name}** saved with **{clean_report['final_rows']:,}** clean records! "
                        f"Removed {clean_report['rows_removed_total']:,} invalid/duplicate rows; "
                        f"computed revenue for {clean_report['revenue_calculated_rows']:,} rows."
                    )
                except Exception as exc:
                    st.error(f"Cleaning failed: {exc}")

        # Cleaned dataset preview & download for currently active dataset
        if dataset_id is not None:
            active_df = get_sales_records(dataset_id)
            if not active_df.empty:
                st.divider()
                st.subheader("Active Cleaned Dataset Export")
                d1, d2 = st.columns(2)
                d1.download_button(
                    "Download Cleaned Data (CSV)",
                    data=dataframe_to_csv_bytes(active_df),
                    file_name=f"cleaned_sales_dataset_{dataset_id}.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
                d2.download_button(
                    "Download Cleaned Data (XLSX)",
                    data=dataframe_to_excel_bytes(active_df, sheet_name="CleanedSales"),
                    file_name=f"cleaned_sales_dataset_{dataset_id}.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    use_container_width=True,
                )

    with tab_manage:
        datasets = list_datasets()
        if not datasets:
            st.info("No datasets stored in SQLite yet.")
            return

        for ds in datasets:
            with st.container(border=True):
                c1, c2, c3, c4 = st.columns([2.5, 2, 1, 1])
                badge = " (Sample)" if ds["is_sample"] else ""
                c1.markdown(f"**{ds['name']}**{badge}")
                c1.caption(
                    f"File: `{ds['filename']}` | Uploaded: "
                    f"{format_indian_date(ds['uploaded_at'])}"
                )

                c2.markdown(
                    f"Rows: **{ds['row_count']:,}** | Revenue: **{format_currency(ds['total_revenue'] or 0.0, currency)}**"
                )
                c2.caption(
                    f"Span: {format_indian_date(ds['date_min'])} to "
                    f"{format_indian_date(ds['date_max'])}"
                )

                is_active = ds["id"] == dataset_id
                if is_active:
                    c3.success("Active")
                else:
                    if c3.button("Select", key=f"sel_ds_{ds['id']}", use_container_width=True):
                        st.session_state["active_dataset_id"] = ds["id"]
                        st.rerun()

                if c4.button("Delete", key=f"del_ds_{ds['id']}", use_container_width=True):
                    delete_dataset(ds["id"])
                    if st.session_state.get("active_dataset_id") == ds["id"]:
                        remaining = list_datasets()
                        st.session_state["active_dataset_id"] = remaining[0]["id"] if remaining else None
                    st.success(f"Deleted dataset '{ds['name']}' and its related models/forecasts.")
                    st.rerun()

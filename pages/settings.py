"""Application Settings, Preferences, and SQLite Diagnostics page for SalesIQ."""

from __future__ import annotations

import streamlit as st

from database.db import (
    BASE_DIR,
    create_dataset,
    delete_dataset,
    get_database_stats,
    get_dataset_metadata,
    list_datasets,
    set_setting,
)
from src.preprocessing import clean_and_transform_data, load_csv_path, suggest_column_mapping
from utils.styles import format_currency, format_indian_date, render_page_header


def render(dataset_id: int | None, currency: str = "₹") -> None:
    render_page_header(
        "Platform Settings & Governance",
        "Configure display preferences, inspect dataset metadata, manage SQLite storage, and reset sample data.",
    )

    tab_prefs, tab_ds, tab_sys = st.tabs(["Preferences", "Dataset Metadata & Cleanup", "Database Diagnostics"])

    with tab_prefs:
        st.subheader("Display & Forecasting Defaults")
        with st.form("prefs_form"):
            cur_options = ["₹"]
            cur_idx = cur_options.index(currency) if currency in cur_options else 0
            new_currency = st.selectbox("Currency Symbol", options=cur_options, index=cur_idx)

            h_options = [7, 30, 90]
            cur_h = int(st.session_state.get("default_horizon", 30))
            new_horizon = st.selectbox("Default Forecast Horizon (Days)", options=h_options, index=h_options.index(cur_h) if cur_h in h_options else 1)

            c_options = [80, 90, 95]
            cur_c = int(st.session_state.get("confidence_level", 95))
            new_conf = st.selectbox("Default Prediction Interval (%)", options=c_options, index=c_options.index(cur_c) if cur_c in c_options else 2)

            if st.form_submit_button("Save Preferences", type="primary"):
                set_setting("currency_symbol", new_currency)
                set_setting("default_horizon", str(new_horizon))
                set_setting("confidence_level", str(new_conf))
                st.session_state["currency_symbol"] = new_currency
                st.session_state["default_horizon"] = new_horizon
                st.session_state["confidence_level"] = new_conf
                st.success("Preferences saved.")
                st.rerun()

    with tab_ds:
        datasets = list_datasets()
        if dataset_id is not None:
            meta = get_dataset_metadata(dataset_id)
            if meta:
                st.subheader(f"Active Dataset Metadata: {meta['name']}")
                m1, m2, m3 = st.columns(3)
                m1.metric("Rows", f"{meta['row_count']:,}")
                m2.metric("Total Revenue", format_currency(meta["total_revenue"] or 0.0, currency))
                m3.metric("File Type", meta["file_type"])
                with st.expander("Cleaning Report & Column Mapping JSON"):
                    st.json({"cleaning_summary": meta["cleaning_summary"], "column_mapping": meta["column_mapping"]})

        st.subheader("Delete Datasets & Associated Models")
        if not datasets:
            st.info("No datasets stored.")
        else:
            for ds in datasets:
                c1, c2, c3 = st.columns([3, 2, 1])
                c1.write(f"**{ds['name']}** (`{ds['filename']}`)")
                c2.caption(
                    f"{ds['row_count']:,} rows | {format_indian_date(ds['date_min'])} to "
                    f"{format_indian_date(ds['date_max'])}"
                )
                if c3.button("Delete", key=f"settings_del_{ds['id']}", use_container_width=True):
                    delete_dataset(ds["id"])
                    if st.session_state.get("active_dataset_id") == ds["id"]:
                        rem = list_datasets()
                        st.session_state["active_dataset_id"] = rem[0]["id"] if rem else None
                    st.success(f"Deleted '{ds['name']}'.")
                    st.rerun()

        st.divider()
        sample_path = BASE_DIR / "data" / "sample_sales.csv"
        if sample_path.exists():
            if st.button("Import Fresh Copy of Sample Dataset"):
                raw_sample = load_csv_path(str(sample_path))
                s_map = suggest_column_mapping(raw_sample)
                cleaned, summary = clean_and_transform_data(raw_sample, s_map)
                new_id = create_dataset(
                    name="Enterprise Sample Sales (18M)",
                    filename="sample_sales.csv",
                    file_type="CSV",
                    df=cleaned,
                    cleaning_summary=summary,
                    column_mapping=s_map,
                    is_sample=True,
                )
                st.session_state["active_dataset_id"] = new_id
                st.success("Loaded a fresh copy of the sample dataset.")
                st.rerun()

    with tab_sys:
        stats = get_database_stats()
        st.subheader("SQLite & Model Registry Diagnostics")
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Stored Datasets", stats["datasets"])
        s2.metric("Sales Records", f"{stats['sales_records']:,}")
        s3.metric("Trained Models", stats["model_performance"])
        s4.metric("Forecast Points", f"{stats['forecast_history']:,}")

        st.caption(
            f"SQLite Database: `{stats['db_path']}` ({stats['db_size_kb']} KB) | "
            f"Saved Joblib Artifacts: {stats['model_files_count']} ({stats['models_size_kb']} KB)"
        )

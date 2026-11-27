"""SalesIQ — AI Sales Forecasting & Business Intelligence Platform."""

from __future__ import annotations

import os

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))

import streamlit as st

from database.db import (
    BASE_DIR,
    create_dataset,
    get_setting,
    init_db,
    list_datasets,
    set_setting,
)
from pages import (
    dashboard,
    intelligence,
    prediction,
    reports,
    sales_analysis,
    upload_data,
)
from src.preprocessing import (
    clean_and_transform_data,
    load_csv_path,
    suggest_column_mapping,
)
from utils.styles import format_indian_date, inject_custom_css

st.set_page_config(
    page_title="SalesIQ — AI Sales Forecasting & BI",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _bootstrap_application() -> None:
    """Initialize SQLite schema, preferences, and first-run sample dataset."""
    init_db()

    st.session_state["currency_symbol"] = "₹"
    if "default_horizon" not in st.session_state:
        st.session_state["default_horizon"] = int(get_setting("default_horizon", "30"))
    if "confidence_level" not in st.session_state:
        st.session_state["confidence_level"] = int(get_setting("confidence_level", "95"))

    datasets = list_datasets()
    if not datasets and get_setting("sample_seeded", "0") != "1":
        sample_path = BASE_DIR / "data" / "sample_sales.csv"
        if sample_path.exists():
            raw_sample = load_csv_path(str(sample_path))
            sample_map = suggest_column_mapping(raw_sample)
            cleaned_df, clean_summary = clean_and_transform_data(raw_sample, sample_map)
            ds_id = create_dataset(
                name="Enterprise Sample Sales (18M)",
                filename="sample_sales.csv",
                file_type="CSV",
                df=cleaned_df,
                cleaning_summary=clean_summary,
                column_mapping=sample_map,
                is_sample=True,
            )
            st.session_state["active_dataset_id"] = ds_id
        set_setting("sample_seeded", "1")


def main() -> None:
    inject_custom_css()
    _bootstrap_application()

    pages = {
        "Overview": dashboard,
        "Upload Data": upload_data,
        "Sales Analysis": sales_analysis,
        "AI Predictions": prediction,
        "Sales Intelligence": intelligence,
        "Reports": reports,
    }

    with st.sidebar:
        st.markdown(
            """
            <div class="brand-box">
                <div class="brand-title">SalesIQ</div>
                <div class="brand-tagline">Predict. Analyze. Optimize.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if st.session_state.get("nav_page") not in pages:
            st.session_state["nav_page"] = "Overview"

        selected_page = st.radio(
            "Navigation",
            options=list(pages.keys()),
            index=0,
            key="nav_page",
        )

        st.markdown("<hr style='border-color: rgba(255,255,255,0.14); margin: 0.75rem 0;'>", unsafe_allow_html=True)

        datasets = list_datasets()
        active_dataset_id: int | None = None

        if datasets:
            ds_options = {
                ds["id"]: f"{ds['name']} ({ds['row_count']:,} rows)"
                for ds in datasets
            }
            ids = list(ds_options.keys())
            current_id = st.session_state.get("active_dataset_id")
            default_idx = ids.index(current_id) if current_id in ids else 0

            active_dataset_id = st.selectbox(
                "Active Dataset",
                options=ids,
                index=default_idx,
                format_func=lambda x: ds_options[x],
            )
            st.session_state["active_dataset_id"] = active_dataset_id

            active_meta = next((d for d in datasets if d["id"] == active_dataset_id), None)
            if active_meta:
                st.caption(
                    f"Range: {format_indian_date(active_meta['date_min'])} → "
                    f"{format_indian_date(active_meta['date_max'])}\n\n"
                    f"Products: {active_meta['product_count']} | Categories: {active_meta['category_count']}"
                )
        else:
            st.session_state["active_dataset_id"] = None
            st.caption("No active dataset. Go to **Upload Data** to import CSV/XLSX or load sample data.")

        st.markdown("<hr style='border-color: rgba(255,255,255,0.14); margin: 0.9rem 0 0.5rem 0;'>", unsafe_allow_html=True)
        st.caption("SalesIQ Enterprise BI • Local SQLite + Scikit-learn")

    currency = "₹"
    pages[selected_page].render(active_dataset_id, currency=currency)


if __name__ == "__main__":
    main()

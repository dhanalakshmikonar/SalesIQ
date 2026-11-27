"""AI Sales Prediction Engine & Future Forecasting page for SalesIQ."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from database.db import (
    get_best_model_record,
    get_forecast_history_runs,
    get_latest_forecast,
    get_model_performance,
    get_sales_records,
    save_forecast_history,
    save_model_results,
)
from src.forecasting import generate_recursive_forecast
from src.train_model import train_and_evaluate_models
from utils.charts import (
    plot_historical_and_forecast,
    plot_model_comparison,
    plot_validation_actual_vs_pred,
)
from utils.styles import format_currency, format_indian_date, render_kpi_card, render_page_header


def render(dataset_id: int | None, currency: str = "₹") -> None:
    render_page_header(
        "AI Sales Prediction & Future Forecasting",
        "Train chronological ML models without data leakage, compare validation accuracy, and forecast 7, 30, or 90 days ahead.",
    )

    if dataset_id is None:
        st.info("Select or upload a dataset first to train AI forecasting models.")
        return

    df = get_sales_records(dataset_id)
    if df.empty:
        st.warning("The selected dataset has no records.")
        return

    st.subheader("1. Train & Evaluate Forecasting Models")
    c1, c2, c3 = st.columns([1, 1, 1.2])
    freq_label = c1.selectbox(
        "Aggregation Granularity",
        options=["Daily (D)", "Weekly (W)"],
        index=0,
    )
    freq_code = "D" if freq_label.startswith("Daily") else "W"
    val_pct = c2.slider("Chronological Validation Split (%)", min_value=10, max_value=35, value=20, step=5)
    c3.markdown("<div style='height: 27px;'></div>", unsafe_allow_html=True)
    train_clicked = c3.button("Train All 4 Models", type="primary", use_container_width=True)

    if train_clicked:
        with st.spinner("Engineering lag/rolling features and training models chronologically..."):
            try:
                outcome = train_and_evaluate_models(
                    sales_df=df,
                    dataset_id=dataset_id,
                    frequency=freq_code,
                    val_ratio=val_pct / 100.0,
                )
                save_model_results(dataset_id, freq_code, outcome["results"])
                st.session_state[f"val_df_{dataset_id}_{freq_code}"] = outcome["validation_df"]
                st.session_state[f"feat_meta_{dataset_id}_{freq_code}"] = outcome["feature_meta"]
                st.success(
                    f"Training complete! Best model: **{outcome['best_model']['model_name']}** "
                    f"(Validation RMSE: {format_currency(outcome['best_model']['rmse'], currency)})."
                )
            except Exception as exc:
                st.error(f"Model training error: {exc}")

    eval_df = get_model_performance(dataset_id, frequency=freq_code)
    if eval_df.empty:
        st.info(f"No trained {freq_label} models yet for this dataset. Click **Train All 4 Models** to run evaluation.")
    else:
        best_row = eval_df.iloc[0]
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            render_kpi_card("Selected Best Model", str(best_row["model_name"]), f"Granularity: {freq_code}")
        with m2:
            render_kpi_card("Validation RMSE", format_currency(float(best_row["rmse"]), currency), f"Val samples: {int(best_row['val_size'])}")
        with m3:
            render_kpi_card("Validation MAE", format_currency(float(best_row["mae"]), currency), f"Train samples: {int(best_row['train_size'])}")
        with m4:
            mape_str = f"{best_row['mape']:.2f}%" if pd.notna(best_row["mape"]) else "N/A (zeros)"
            render_kpi_card("Validation MAPE", mape_str, "Excludes zero-sales periods")

        st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

        display_eval = eval_df[
            ["model_name", "frequency", "mae", "rmse", "mape", "r2", "train_size", "val_size", "is_best", "trained_at"]
        ].copy()
        display_eval["is_best"] = display_eval["is_best"].map({1: "Best Model", 0: ""})
        display_eval["mae"] = display_eval["mae"].map(lambda value: format_currency(value, currency))
        display_eval["rmse"] = display_eval["rmse"].map(lambda value: format_currency(value, currency))
        display_eval["trained_at"] = pd.to_datetime(display_eval["trained_at"]).dt.strftime("%d/%m/%Y")
        display_eval.columns = ["Model", "Freq", "MAE", "RMSE", "MAPE (%)", "R²", "Train Rows", "Val Rows", "Status", "Trained At"]
        st.dataframe(display_eval, use_container_width=True, hide_index=True)

        col_ch1, col_ch2 = st.columns(2)
        with col_ch1:
            st.plotly_chart(plot_model_comparison(eval_df, currency=currency), use_container_width=True)
        with col_ch2:
            val_df = st.session_state.get(f"val_df_{dataset_id}_{freq_code}")
            if val_df is not None and not val_df.empty:
                st.plotly_chart(
                    plot_validation_actual_vs_pred(
                        val_df,
                        model_names=eval_df["model_name"].tolist(),
                        currency=currency,
                    ),
                    use_container_width=True,
                )
            else:
                st.info("Re-run training in this session to view the chronological validation curve overlay.")

        st.divider()
        st.subheader("2. Future Sales Forecasting (Recursive Lag Engine)")

        default_horizon = int(st.session_state.get("default_horizon", 30))
        horizon_options = {"Next 7 Days": 7, "Next 30 Days": 30, "Next 90 Days": 90}
        default_h_label = next((k for k, v in horizon_options.items() if v == default_horizon), "Next 30 Days")

        fc1, fc2, fc3, fc4 = st.columns([1, 1.3, 1, 1.1])
        horizon_label = fc1.selectbox("Forecast Horizon", options=list(horizon_options.keys()), index=list(horizon_options.keys()).index(default_h_label))
        horizon_days = horizon_options[horizon_label]

        model_names = eval_df["model_name"].tolist()
        selected_model_name = fc2.selectbox("Model for Forecast", options=model_names, index=0)

        conf_default = int(st.session_state.get("confidence_level", 95))
        conf_opts = [80, 90, 95]
        conf_level = fc3.selectbox("Prediction Interval (%)", options=conf_opts, index=conf_opts.index(conf_default) if conf_default in conf_opts else 2)

        fc4.markdown("<div style='height: 27px;'></div>", unsafe_allow_html=True)
        forecast_clicked = fc4.button("Generate Forecast", type="primary", use_container_width=True)

        if forecast_clicked:
            selected_rec = eval_df[eval_df["model_name"] == selected_model_name].iloc[0]
            try:
                with st.spinner("Running recursive step-by-step forecast..."):
                    fc_df, agg_hist, fc_summary = generate_recursive_forecast(
                        sales_df=df,
                        model_path=str(selected_rec["model_path"]),
                        horizon_days=horizon_days,
                        confidence_level=conf_level,
                    )
                    save_forecast_history(
                        dataset_id=dataset_id,
                        model_id=int(selected_rec["id"]),
                        model_name=selected_model_name,
                        frequency=freq_code,
                        horizon_days=horizon_days,
                        forecast_df=fc_df,
                    )
                    st.session_state[f"latest_fc_{dataset_id}"] = (fc_df, agg_hist, fc_summary)
                    st.success(f"Generated {horizon_label.lower()} forecast using **{selected_model_name}**.")
            except Exception as exc:
                st.error(f"Forecast generation failed: {exc}")

        # Display latest forecast from session or SQLite
        cached = st.session_state.get(f"latest_fc_{dataset_id}")
        if cached:
            fc_df, agg_hist, fc_summary = cached
        else:
            db_fc = get_latest_forecast(dataset_id)
            if not db_fc.empty:
                from src.feature_engineering import aggregate_sales

                fc_freq = str(db_fc["frequency"].iloc[0])
                agg_hist = aggregate_sales(df, frequency=fc_freq)
                recent_avg = float(agg_hist["revenue"].tail(len(db_fc)).mean()) if not agg_hist.empty else 0.0
                fc_avg = float(db_fc["predicted_revenue"].mean())
                trend = ((fc_avg - recent_avg) / recent_avg * 100.0) if recent_avg > 1e-6 else 0.0
                fc_summary = {
                    "model_name": str(db_fc["model_name"].iloc[0]),
                    "frequency": fc_freq,
                    "horizon_days": int(db_fc["horizon_days"].iloc[0]),
                    "periods_forecasted": len(db_fc),
                    "total_predicted_revenue": float(db_fc["predicted_revenue"].sum()),
                    "avg_period_revenue": fc_avg,
                    "trend_pct_vs_recent": trend,
                    "interval_note": "Loaded from saved SQLite forecast history.",
                }
                fc_df = db_fc
            else:
                fc_df, agg_hist, fc_summary = pd.DataFrame(), pd.DataFrame(), {}

        if not fc_df.empty:
            fk1, fk2, fk3 = st.columns(3)
            with fk1:
                render_kpi_card(
                    f"Predicted Revenue ({fc_summary['horizon_days']}D)",
                    format_currency(fc_summary["total_predicted_revenue"], currency),
                    f"Model: {fc_summary['model_name']}",
                )
            with fk2:
                per_label = "Day" if fc_summary["frequency"] == "D" else "Week"
                render_kpi_card(
                    f"Avg Forecast / {per_label}",
                    format_currency(fc_summary["avg_period_revenue"], currency),
                    f"{fc_summary['periods_forecasted']} forecasted {per_label.lower()}(s)",
                )
            with fk3:
                tr = fc_summary["trend_pct_vs_recent"]
                render_kpi_card(
                    "Forecast Trend vs Recent",
                    f"{tr:+.2f}%",
                    "Compared against matching recent window",
                    delta_tone="positive" if tr >= 0 else "negative",
                )

            st.caption(fc_summary.get("interval_note", ""))
            st.plotly_chart(
                plot_historical_and_forecast(
                    agg_hist,
                    fc_df,
                    model_name=fc_summary["model_name"],
                    currency=currency,
                ),
                use_container_width=True,
            )

            with st.expander("View Forecast Estimates Table"):
                tbl = fc_df[["forecast_date", "predicted_revenue", "lower_bound", "upper_bound"]].copy()
                tbl["forecast_date"] = pd.to_datetime(tbl["forecast_date"]).dt.strftime("%d/%m/%Y")
                for amount_column in ["predicted_revenue", "lower_bound", "upper_bound"]:
                    tbl[amount_column] = tbl[amount_column].map(
                        lambda value: format_currency(value, currency)
                    )
                tbl.columns = ["Forecast Date", f"Predicted Revenue ({currency})", f"Lower Bound ({currency})", f"Upper Bound ({currency})"]
                st.dataframe(tbl, use_container_width=True, hide_index=True)

            runs_df = get_forecast_history_runs(dataset_id)
            if not runs_df.empty:
                with st.expander("Forecast Audit History"):
                    display_runs = runs_df.copy()
                    display_runs["created_at"] = pd.to_datetime(display_runs["created_at"]).dt.strftime(
                        "%d/%m/%Y %H:%M"
                    )
                    for date_column in ["start_date", "end_date"]:
                        display_runs[date_column] = pd.to_datetime(
                            display_runs[date_column]
                        ).dt.strftime("%d/%m/%Y")
                    display_runs["total_predicted_revenue"] = display_runs[
                        "total_predicted_revenue"
                    ].map(lambda value: format_currency(value, currency))
                    st.dataframe(display_runs, use_container_width=True, hide_index=True)

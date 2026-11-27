# SalesIQ — AI Sales Forecasting & Business Intelligence Platform

**Tagline:** *Predict. Analyze. Optimize.*

SalesIQ is a complete local Python web application built with **Streamlit**, **Pandas**, **Scikit-learn**, **Plotly**, **SQLite**, **Joblib**, **OpenPyXL**, and **FPDF2**. It enables businesses to upload historical sales datasets (CSV or Excel), clean and audit transaction records, explore executive KPIs and trends, train leak-free machine learning forecasting models, generate recursive future revenue forecasts, surface automated Sales Intelligence, and export PDF reports plus Power BI-compatible CSV datasets.

---

## Key Features

- **Executive Business Dashboard (`Overview`)**:
  - Dynamically calculated KPIs: Total Revenue, Total Orders, Total Units Sold, Average Order Value, Revenue Growth, Best Performing Product, and Best Performing Category.
  - Interactive Plotly charts for monthly revenue trends, daily sales trends (with 7-day moving average), category-wise revenue, top product performance, and regional distribution.
- **Data Upload & Management (`Upload Data`)**:
  - Supports `.csv` and `.xlsx` uploads plus a built-in 18-month synthetic sample dataset (`data/sample_sales.csv`).
  - Interactive column mapping, date & numeric validation, missing-value and duplicate detection, automatic `Revenue = Quantity × Unit_Price` computation, cleaned CSV/XLSX downloads, and multi-dataset isolation in SQLite.
- **Sales Analysis (`Sales Analysis`)**:
  - Interactive filtering by date range, category, and region, Daily/Weekly/Monthly granularity switcher, Category × Region revenue matrix, and transaction explorer.
- **AI Sales Prediction Engine & Future Forecasting (`AI Predictions`)**:
  - Aggregates transactions into continuous Daily or Weekly time series.
  - Engineers strictly causal features (`day`, `month`, `year`, `day_of_week`, `week_number`, `is_weekend`, lagged sales, causal rolling averages, and `previous_month_sales`).
  - Trains **Linear Regression**, **Random Forest Regressor**, **HistGradientBoosting Regressor**, and a **Seasonal Naive** baseline using **chronological train-validation splits** (no random shuffling, no future leakage).
  - Evaluates models using **MAE**, **RMSE**, **MAPE** (safely handling zero-sales periods), and **R²**, automatically selects the best model, and saves artifacts via `joblib`.
  - Generates **Next 7 Days**, **Next 30 Days**, and **Next 90 Days** forecasts recursively (never using future actuals) with empirical prediction intervals.
- **Sales Intelligence (`Sales Intelligence`)**:
  - Data-supported insights: Top 10 & Bottom 10 products, best/worst categories, regional revenue, Month-over-Month growth, monthly & weekday seasonality, declining product alerts, and revenue Pareto concentration.
- **Reports & Power BI Integration (`Reports`)**:
  - One-click downloads for Cleaned Sales Data (CSV/XLSX), Sales Analysis Summary (CSV), Forecast Results (CSV), Model Evaluation (CSV), and a branded **Executive PDF Business Report**.
  - Generates five Power BI-ready CSV exports (`powerbi_historical_sales.csv`, `powerbi_forecast_results.csv`, `powerbi_product_performance.csv`, `powerbi_category_performance.csv`, `powerbi_model_evaluation.csv`) individually or as a ZIP bundle, along with step-by-step Power BI Desktop import instructions.
- **Settings & Governance (`Settings`)**:
  - Configurable currency symbol, default horizon, and prediction interval confidence, plus dataset deletion and SQLite/model storage diagnostics.

---

## Project Structure

```text
SalesIQ/
├── .streamlit/
│   └── config.toml
├── app.py
├── requirements.txt
├── README.md
├── pages/
│   ├── dashboard.py
│   ├── upload_data.py
│   ├── sales_analysis.py
│   ├── prediction.py
│   ├── intelligence.py
│   ├── reports.py
│   └── settings.py
├── src/
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── train_model.py
│   ├── forecasting.py
│   ├── evaluation.py
│   └── insights.py
├── database/
│   └── db.py
├── models/
├── data/
│   └── sample_sales.csv
└── utils/
    ├── charts.py
    ├── report_generator.py
    └── styles.py
```

---

## Installation & Running Locally

### 1. Prerequisites
- Python 3.10 or higher recommended
- `pip` package manager

### 2. Create a Virtual Environment (Recommended)
```bash
python -m venv .venv
```
Activate the environment:
- **Windows (PowerShell):**
  ```powershell
  .\.venv\Scripts\Activate.ps1
  ```
- **macOS / Linux:**
  ```bash
  source .venv/bin/activate
  ```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Launch SalesIQ
```bash
streamlit run app.py
```
The application opens automatically in your browser (default `http://localhost:8501`). On first launch, SalesIQ initializes `database/salesiq.db` and loads the built-in 18-month `data/sample_sales.csv` dataset so every module is immediately ready to explore.

---

## Using Your Own Data

1. Navigate to **Upload Data** in the sidebar.
2. Upload a `.csv` or `.xlsx` file containing columns such as:
   `Order_ID`, `Order_Date`, `Product`, `Category`, `Quantity`, `Unit_Price`, `Revenue`, `Region`, `Customer_ID`.
3. Verify or adjust the **Column Mapping** (`Order_Date` and either `Revenue` or `Quantity + Unit_Price` are required).
4. Review the **Data Quality Audit** and click **Clean & Save Dataset to Database**.
5. Switch between multiple uploaded datasets anytime using the **Active Dataset** dropdown in the sidebar.

---

## Power BI Integration Guide (CSV Export Workflow)

SalesIQ integrates with Microsoft Power BI through standardized CSV exports (no live server/API connection required):

1. Go to **Reports → Power BI Integration (CSV Exports)**.
2. Click **Download Complete Power BI CSV Bundle (.zip)** or export individual tables.
3. Open **Power BI Desktop → Home → Get data → Text/CSV** and import the 5 files:
   - `powerbi_historical_sales.csv`
   - `powerbi_forecast_results.csv`
   - `powerbi_product_performance.csv`
   - `powerbi_category_performance.csv`
   - `powerbi_model_evaluation.csv`
4. Link `Product` and `Category` relationships in **Model View**, and connect `Date` / `Forecast_Date` to a shared Power BI Calendar table (`CALENDARAUTO()`).

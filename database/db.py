"""SQLite database management layer for SalesIQ."""

from __future__ import annotations

import json
import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "database" / "salesiq.db"
MODELS_DIR = BASE_DIR / "models"


def ensure_directories() -> None:
    """Ensure database and models directories exist."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)


@contextmanager
def get_connection() -> Generator[sqlite3.Connection, None, None]:
    """Yield a SQLite connection with foreign keys enabled."""
    ensure_directories()
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db() -> None:
    """Create all required SQLite tables and indexes if they do not exist."""
    with get_connection() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS datasets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                filename TEXT NOT NULL,
                file_type TEXT NOT NULL,
                row_count INTEGER NOT NULL DEFAULT 0,
                is_sample INTEGER NOT NULL DEFAULT 0,
                uploaded_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS dataset_metadata (
                dataset_id INTEGER PRIMARY KEY,
                date_min TEXT,
                date_max TEXT,
                total_revenue REAL DEFAULT 0.0,
                total_orders INTEGER DEFAULT 0,
                total_units REAL DEFAULT 0.0,
                product_count INTEGER DEFAULT 0,
                category_count INTEGER DEFAULT 0,
                region_count INTEGER DEFAULT 0,
                cleaning_summary_json TEXT,
                column_mapping_json TEXT,
                updated_at TEXT NOT NULL,
                FOREIGN KEY (dataset_id) REFERENCES datasets(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS sales_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                dataset_id INTEGER NOT NULL,
                order_id TEXT,
                order_date TEXT NOT NULL,
                product TEXT NOT NULL,
                category TEXT NOT NULL,
                quantity REAL NOT NULL,
                unit_price REAL NOT NULL,
                revenue REAL NOT NULL,
                region TEXT NOT NULL,
                customer_id TEXT,
                FOREIGN KEY (dataset_id) REFERENCES datasets(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_sales_dataset_date
                ON sales_records(dataset_id, order_date);

            CREATE INDEX IF NOT EXISTS idx_sales_dataset_product
                ON sales_records(dataset_id, product);

            CREATE TABLE IF NOT EXISTS model_performance (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                dataset_id INTEGER NOT NULL,
                model_name TEXT NOT NULL,
                frequency TEXT NOT NULL,
                mae REAL,
                rmse REAL,
                mape REAL,
                r2 REAL,
                train_size INTEGER NOT NULL,
                val_size INTEGER NOT NULL,
                is_best INTEGER NOT NULL DEFAULT 0,
                model_path TEXT,
                feature_columns_json TEXT,
                trained_at TEXT NOT NULL,
                FOREIGN KEY (dataset_id) REFERENCES datasets(id) ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_model_perf_dataset
                ON model_performance(dataset_id, frequency);

            CREATE TABLE IF NOT EXISTS forecast_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                dataset_id INTEGER NOT NULL,
                model_id INTEGER,
                model_name TEXT NOT NULL,
                frequency TEXT NOT NULL,
                horizon_days INTEGER NOT NULL,
                forecast_date TEXT NOT NULL,
                predicted_revenue REAL NOT NULL,
                lower_bound REAL,
                upper_bound REAL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (dataset_id) REFERENCES datasets(id) ON DELETE CASCADE,
                FOREIGN KEY (model_id) REFERENCES model_performance(id) ON DELETE SET NULL
            );

            CREATE INDEX IF NOT EXISTS idx_forecast_dataset
                ON forecast_history(dataset_id, created_at);

            CREATE TABLE IF NOT EXISTS app_settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            """
        )


def _now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def create_dataset(
    name: str,
    filename: str,
    file_type: str,
    df: pd.DataFrame,
    cleaning_summary: Optional[Dict[str, Any]] = None,
    column_mapping: Optional[Dict[str, Any]] = None,
    is_sample: bool = False,
) -> int:
    """Persist a cleaned dataset, its metadata, and all sales records."""
    now = _now_iso()
    df_clean = df.copy()
    df_clean["order_date"] = pd.to_datetime(df_clean["order_date"]).dt.strftime("%Y-%m-%d")

    date_min = str(df_clean["order_date"].min()) if not df_clean.empty else None
    date_max = str(df_clean["order_date"].max()) if not df_clean.empty else None
    total_revenue = float(df_clean["revenue"].sum()) if not df_clean.empty else 0.0
    total_orders = (
        int(df_clean["order_id"].nunique())
        if "order_id" in df_clean.columns and df_clean["order_id"].notna().any()
        else int(len(df_clean))
    )
    total_units = float(df_clean["quantity"].sum()) if not df_clean.empty else 0.0
    product_count = int(df_clean["product"].nunique()) if not df_clean.empty else 0
    category_count = int(df_clean["category"].nunique()) if not df_clean.empty else 0
    region_count = int(df_clean["region"].nunique()) if not df_clean.empty else 0

    with get_connection() as conn:
        cursor = conn.execute(
            """
            INSERT INTO datasets (name, filename, file_type, row_count, is_sample, uploaded_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (name, filename, file_type, int(len(df_clean)), 1 if is_sample else 0, now),
        )
        dataset_id = int(cursor.lastrowid)

        conn.execute(
            """
            INSERT INTO dataset_metadata (
                dataset_id, date_min, date_max, total_revenue, total_orders,
                total_units, product_count, category_count, region_count,
                cleaning_summary_json, column_mapping_json, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                dataset_id,
                date_min,
                date_max,
                total_revenue,
                total_orders,
                total_units,
                product_count,
                category_count,
                region_count,
                json.dumps(cleaning_summary or {}),
                json.dumps(column_mapping or {}),
                now,
            ),
        )

        records = [
            (
                dataset_id,
                str(row.order_id) if pd.notna(row.order_id) else None,
                str(row.order_date),
                str(row.product),
                str(row.category),
                float(row.quantity),
                float(row.unit_price),
                float(row.revenue),
                str(row.region),
                str(row.customer_id) if pd.notna(row.customer_id) else None,
            )
            for row in df_clean[
                [
                    "order_id",
                    "order_date",
                    "product",
                    "category",
                    "quantity",
                    "unit_price",
                    "revenue",
                    "region",
                    "customer_id",
                ]
            ].itertuples(index=False)
        ]

        conn.executemany(
            """
            INSERT INTO sales_records (
                dataset_id, order_id, order_date, product, category,
                quantity, unit_price, revenue, region, customer_id
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            records,
        )

    return dataset_id


def list_datasets() -> List[Dict[str, Any]]:
    """Return all datasets joined with summary metadata, newest first."""
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT
                d.id, d.name, d.filename, d.file_type, d.row_count, d.is_sample, d.uploaded_at,
                m.date_min, m.date_max, m.total_revenue, m.total_orders, m.total_units,
                m.product_count, m.category_count, m.region_count
            FROM datasets d
            LEFT JOIN dataset_metadata m ON d.id = m.dataset_id
            ORDER BY d.id DESC
            """
        ).fetchall()
    return [dict(row) for row in rows]


def get_dataset_metadata(dataset_id: int) -> Optional[Dict[str, Any]]:
    """Fetch full metadata for a specific dataset."""
    with get_connection() as conn:
        row = conn.execute(
            """
            SELECT
                d.id, d.name, d.filename, d.file_type, d.row_count, d.is_sample, d.uploaded_at,
                m.date_min, m.date_max, m.total_revenue, m.total_orders, m.total_units,
                m.product_count, m.category_count, m.region_count,
                m.cleaning_summary_json, m.column_mapping_json, m.updated_at
            FROM datasets d
            LEFT JOIN dataset_metadata m ON d.id = m.dataset_id
            WHERE d.id = ?
            """,
            (dataset_id,),
        ).fetchone()
    if not row:
        return None
    data = dict(row)
    data["cleaning_summary"] = json.loads(data.get("cleaning_summary_json") or "{}")
    data["column_mapping"] = json.loads(data.get("column_mapping_json") or "{}")
    return data


def get_sales_records(dataset_id: int) -> pd.DataFrame:
    """Return sales records for a given dataset as a typed DataFrame."""
    with get_connection() as conn:
        df = pd.read_sql_query(
            """
            SELECT
                order_id, order_date, product, category,
                quantity, unit_price, revenue, region, customer_id
            FROM sales_records
            WHERE dataset_id = ?
            ORDER BY order_date ASC, id ASC
            """,
            conn,
            params=(dataset_id,),
        )
    if not df.empty:
        df["order_date"] = pd.to_datetime(df["order_date"])
        df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce").fillna(0.0)
        df["unit_price"] = pd.to_numeric(df["unit_price"], errors="coerce").fillna(0.0)
        df["revenue"] = pd.to_numeric(df["revenue"], errors="coerce").fillna(0.0)
    return df


def save_model_results(
    dataset_id: int,
    frequency: str,
    results: List[Dict[str, Any]],
) -> List[int]:
    """Replace model evaluations for dataset+frequency and store new results."""
    now = _now_iso()
    inserted_ids: List[int] = []
    with get_connection() as conn:
        old_rows = conn.execute(
            "SELECT model_path FROM model_performance WHERE dataset_id = ? AND frequency = ?",
            (dataset_id, frequency),
        ).fetchall()
        new_paths = {r.get("model_path") for r in results if r.get("model_path")}
        for old in old_rows:
            old_path = old["model_path"]
            if old_path and old_path not in new_paths and os.path.exists(old_path):
                try:
                    os.remove(old_path)
                except OSError:
                    pass

        conn.execute(
            "DELETE FROM model_performance WHERE dataset_id = ? AND frequency = ?",
            (dataset_id, frequency),
        )

        for item in results:
            cur = conn.execute(
                """
                INSERT INTO model_performance (
                    dataset_id, model_name, frequency, mae, rmse, mape, r2,
                    train_size, val_size, is_best, model_path, feature_columns_json, trained_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    dataset_id,
                    item["model_name"],
                    frequency,
                    item.get("mae"),
                    item.get("rmse"),
                    item.get("mape"),
                    item.get("r2"),
                    int(item["train_size"]),
                    int(item["val_size"]),
                    1 if item.get("is_best") else 0,
                    item.get("model_path"),
                    json.dumps(item.get("feature_columns", [])),
                    now,
                ),
            )
            inserted_ids.append(int(cur.lastrowid))
    return inserted_ids


def get_model_performance(dataset_id: int, frequency: Optional[str] = None) -> pd.DataFrame:
    """Return model evaluation records for a dataset."""
    query = """
        SELECT
            id, dataset_id, model_name, frequency, mae, rmse, mape, r2,
            train_size, val_size, is_best, model_path, feature_columns_json, trained_at
        FROM model_performance
        WHERE dataset_id = ?
    """
    params: List[Any] = [dataset_id]
    if frequency:
        query += " AND frequency = ?"
        params.append(frequency)
    query += " ORDER BY is_best DESC, rmse ASC"

    with get_connection() as conn:
        df = pd.read_sql_query(query, conn, params=params)
    return df


def get_best_model_record(
    dataset_id: int, frequency: Optional[str] = None
) -> Optional[Dict[str, Any]]:
    """Return the best model row for a dataset (optionally filtered by frequency)."""
    query = """
        SELECT *
        FROM model_performance
        WHERE dataset_id = ?
    """
    params: List[Any] = [dataset_id]
    if frequency:
        query += " AND frequency = ?"
        params.append(frequency)
    query += " ORDER BY is_best DESC, trained_at DESC, rmse ASC LIMIT 1"

    with get_connection() as conn:
        row = conn.execute(query, params).fetchone()
    return dict(row) if row else None


def save_forecast_history(
    dataset_id: int,
    model_id: Optional[int],
    model_name: str,
    frequency: str,
    horizon_days: int,
    forecast_df: pd.DataFrame,
) -> None:
    """Persist generated forecast points for a dataset."""
    now = _now_iso()
    df_copy = forecast_df.copy()
    df_copy["forecast_date"] = pd.to_datetime(df_copy["forecast_date"]).dt.strftime("%Y-%m-%d")

    rows = [
        (
            dataset_id,
            model_id,
            model_name,
            frequency,
            int(horizon_days),
            str(r.forecast_date),
            float(r.predicted_revenue),
            float(r.lower_bound) if pd.notna(r.lower_bound) else None,
            float(r.upper_bound) if pd.notna(r.upper_bound) else None,
            now,
        )
        for r in df_copy[
            ["forecast_date", "predicted_revenue", "lower_bound", "upper_bound"]
        ].itertuples(index=False)
    ]

    with get_connection() as conn:
        conn.executemany(
            """
            INSERT INTO forecast_history (
                dataset_id, model_id, model_name, frequency, horizon_days,
                forecast_date, predicted_revenue, lower_bound, upper_bound, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )


def get_latest_forecast(dataset_id: int) -> pd.DataFrame:
    """Return the most recently generated forecast batch for a dataset."""
    with get_connection() as conn:
        latest = conn.execute(
            """
            SELECT created_at, model_name, frequency, horizon_days
            FROM forecast_history
            WHERE dataset_id = ?
            ORDER BY id DESC
            LIMIT 1
            """,
            (dataset_id,),
        ).fetchone()
        if not latest:
            return pd.DataFrame()

        df = pd.read_sql_query(
            """
            SELECT
                model_name, frequency, horizon_days, forecast_date,
                predicted_revenue, lower_bound, upper_bound, created_at
            FROM forecast_history
            WHERE dataset_id = ? AND created_at = ?
            ORDER BY forecast_date ASC
            """,
            conn,
            params=(dataset_id, latest["created_at"]),
        )
    if not df.empty:
        df["forecast_date"] = pd.to_datetime(df["forecast_date"])
    return df


def get_forecast_history_runs(dataset_id: int) -> pd.DataFrame:
    """Return summary of all forecast runs for a dataset."""
    with get_connection() as conn:
        df = pd.read_sql_query(
            """
            SELECT
                created_at,
                model_name,
                frequency,
                horizon_days,
                COUNT(*) AS periods,
                SUM(predicted_revenue) AS total_predicted_revenue,
                MIN(forecast_date) AS start_date,
                MAX(forecast_date) AS end_date
            FROM forecast_history
            WHERE dataset_id = ?
            GROUP BY created_at, model_name, frequency, horizon_days
            ORDER BY created_at DESC
            """,
            conn,
            params=(dataset_id,),
        )
    return df


def delete_dataset(dataset_id: int) -> None:
    """Delete a dataset, all related SQLite records, and saved joblib model files."""
    with get_connection() as conn:
        model_rows = conn.execute(
            "SELECT model_path FROM model_performance WHERE dataset_id = ?",
            (dataset_id,),
        ).fetchall()
        for row in model_rows:
            path = row["model_path"]
            if path and os.path.exists(path):
                try:
                    os.remove(path)
                except OSError:
                    pass

        conn.execute("DELETE FROM forecast_history WHERE dataset_id = ?", (dataset_id,))
        conn.execute("DELETE FROM model_performance WHERE dataset_id = ?", (dataset_id,))
        conn.execute("DELETE FROM sales_records WHERE dataset_id = ?", (dataset_id,))
        conn.execute("DELETE FROM dataset_metadata WHERE dataset_id = ?", (dataset_id,))
        conn.execute("DELETE FROM datasets WHERE id = ?", (dataset_id,))


def get_setting(key: str, default: str = "") -> str:
    """Get a persistent application setting."""
    with get_connection() as conn:
        row = conn.execute(
            "SELECT value FROM app_settings WHERE key = ?", (key,)
        ).fetchone()
    return row["value"] if row else default


def set_setting(key: str, value: str) -> None:
    """Upsert a persistent application setting."""
    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO app_settings (key, value) VALUES (?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value
            """,
            (key, str(value)),
        )


def get_database_stats() -> Dict[str, Any]:
    """Return storage and row count statistics for Settings diagnostics."""
    db_size_kb = round(DB_PATH.stat().st_size / 1024, 2) if DB_PATH.exists() else 0.0
    model_files = list(MODELS_DIR.glob("*.joblib")) if MODELS_DIR.exists() else []
    models_size_kb = round(sum(f.stat().st_size for f in model_files) / 1024, 2)
    with get_connection() as conn:
        counts = {
            "datasets": conn.execute("SELECT COUNT(*) FROM datasets").fetchone()[0],
            "sales_records": conn.execute("SELECT COUNT(*) FROM sales_records").fetchone()[0],
            "model_performance": conn.execute("SELECT COUNT(*) FROM model_performance").fetchone()[0],
            "forecast_history": conn.execute("SELECT COUNT(*) FROM forecast_history").fetchone()[0],
        }
    return {
        "db_path": str(DB_PATH),
        "db_size_kb": db_size_kb,
        "model_files_count": len(model_files),
        "models_size_kb": models_size_kb,
        **counts,
    }

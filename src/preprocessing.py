"""Data loading, validation, column mapping, and cleaning for SalesIQ."""

from __future__ import annotations

import io
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

CANONICAL_COLUMNS = [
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

COLUMN_DISPLAY_NAMES = {
    "order_id": "Order_ID",
    "order_date": "Order_Date",
    "product": "Product",
    "category": "Category",
    "quantity": "Quantity",
    "unit_price": "Unit_Price",
    "revenue": "Revenue",
    "region": "Region",
    "customer_id": "Customer_ID",
}

SYNONYM_MAP: Dict[str, List[str]] = {
    "order_id": ["order_id", "orderid", "invoice", "invoice_id", "transaction_id", "txn_id", "id"],
    "order_date": ["order_date", "date", "sale_date", "sales_date", "transaction_date", "invoice_date", "created_at"],
    "product": ["product", "product_name", "item", "item_name", "sku", "sku_name", "merchandise"],
    "category": ["category", "product_category", "segment", "department", "group", "type"],
    "quantity": ["quantity", "qty", "units", "units_sold", "count", "volume"],
    "unit_price": ["unit_price", "price", "item_price", "rate", "unit_cost", "selling_price"],
    "revenue": ["revenue", "sales", "total", "total_sales", "amount", "gross_sales", "net_sales", "value"],
    "region": ["region", "territory", "area", "country", "market", "location", "state", "zone"],
    "customer_id": ["customer_id", "customer", "client_id", "client", "account_id", "buyer_id"],
}


def load_uploaded_file(uploaded_file: Any) -> Tuple[pd.DataFrame, str]:
    """Load a CSV or XLSX uploaded file into a raw DataFrame."""
    filename = getattr(uploaded_file, "name", "uploaded_file.csv")
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else "csv"

    raw_bytes = uploaded_file.getvalue() if hasattr(uploaded_file, "getvalue") else uploaded_file.read()
    buffer = io.BytesIO(raw_bytes)

    if ext in {"xlsx", "xls"}:
        df = pd.read_excel(buffer, engine="openpyxl")
        return df, "XLSX"

    if ext == "csv":
        for encoding in ("utf-8-sig", "utf-8", "latin1"):
            try:
                buffer.seek(0)
                df = pd.read_csv(buffer, encoding=encoding)
                return df, "CSV"
            except UnicodeDecodeError:
                continue
        raise ValueError("Unable to decode CSV file. Please save it using UTF-8 encoding.")

    raise ValueError(f"Unsupported file format '.{ext}'. Please upload a CSV or XLSX file.")


def load_csv_path(file_path: str) -> pd.DataFrame:
    """Load a local CSV file path into a raw DataFrame."""
    return pd.read_csv(file_path)


def suggest_column_mapping(df: pd.DataFrame) -> Dict[str, Optional[str]]:
    """Auto-suggest mappings from canonical SalesIQ fields to uploaded columns."""
    normalized_cols = {
        str(col).strip().lower().replace(" ", "_").replace("-", "_"): str(col)
        for col in df.columns
    }
    mapping: Dict[str, Optional[str]] = {}
    used_source_cols = set()

    for canonical in CANONICAL_COLUMNS:
        matched: Optional[str] = None
        for alias in SYNONYM_MAP[canonical]:
            if alias in normalized_cols and normalized_cols[alias] not in used_source_cols:
                matched = normalized_cols[alias]
                break
        if matched is None:
            for norm_name, orig_name in normalized_cols.items():
                if orig_name in used_source_cols:
                    continue
                if any(alias in norm_name for alias in SYNONYM_MAP[canonical]):
                    matched = orig_name
                    break
        if matched is not None:
            used_source_cols.add(matched)
        mapping[canonical] = matched

    return mapping


def validate_mapping(mapping: Dict[str, Optional[str]]) -> List[str]:
    """Validate that required semantic fields are mapped."""
    errors: List[str] = []
    if not mapping.get("order_date"):
        errors.append("Order_Date mapping is required for time-series analysis and forecasting.")

    has_revenue = bool(mapping.get("revenue"))
    has_qty_and_price = bool(mapping.get("quantity")) and bool(mapping.get("unit_price"))
    if not has_revenue and not has_qty_and_price:
        errors.append(
            "Map either Revenue directly, or map both Quantity and Unit_Price so Revenue can be calculated."
        )
    return errors


def inspect_data_quality(df: pd.DataFrame, mapping: Dict[str, Optional[str]]) -> Dict[str, Any]:
    """Inspect missing values, duplicates, invalid dates, and invalid numbers prior to cleaning."""
    total_rows = int(len(df))
    exact_duplicates = int(df.duplicated().sum())

    missing_by_field: Dict[str, int] = {}
    for canonical, source_col in mapping.items():
        if source_col and source_col in df.columns:
            missing_by_field[COLUMN_DISPLAY_NAMES[canonical]] = int(df[source_col].isna().sum())

    invalid_dates = 0
    date_col = mapping.get("order_date")
    if date_col and date_col in df.columns:
        parsed_dates = pd.to_datetime(df[date_col], errors="coerce")
        invalid_dates = int((parsed_dates.isna() & df[date_col].notna()).sum())

    invalid_numeric: Dict[str, int] = {}
    negative_values: Dict[str, int] = {}
    for num_field in ("quantity", "unit_price", "revenue"):
        src = mapping.get(num_field)
        if src and src in df.columns:
            parsed_num = pd.to_numeric(df[src], errors="coerce")
            bad_parse = int((parsed_num.isna() & df[src].notna()).sum())
            neg_count = int((parsed_num < 0).sum())
            invalid_numeric[COLUMN_DISPLAY_NAMES[num_field]] = bad_parse
            negative_values[COLUMN_DISPLAY_NAMES[num_field]] = neg_count

    return {
        "total_rows": total_rows,
        "total_columns": int(df.shape[1]),
        "exact_duplicates": exact_duplicates,
        "missing_by_field": missing_by_field,
        "invalid_dates": invalid_dates,
        "invalid_numeric": invalid_numeric,
        "negative_values": negative_values,
    }


def clean_and_transform_data(
    raw_df: pd.DataFrame,
    mapping: Dict[str, Optional[str]],
    drop_duplicates: bool = True,
    remove_negative: bool = True,
    recompute_missing_revenue: bool = True,
    always_recompute_revenue: bool = False,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Clean, type-convert, deduplicate, and standardize raw sales data."""
    validation_errors = validate_mapping(mapping)
    if validation_errors:
        raise ValueError(" ".join(validation_errors))

    df = raw_df.copy()
    initial_rows = int(len(df))
    work = pd.DataFrame(index=df.index)

    for canonical in CANONICAL_COLUMNS:
        src_col = mapping.get(canonical)
        if src_col and src_col in df.columns:
            work[canonical] = df[src_col]
        else:
            work[canonical] = np.nan

    # Parse Order Date
    work["order_date"] = pd.to_datetime(work["order_date"], errors="coerce")
    invalid_date_rows = int(work["order_date"].isna().sum())
    work = work.dropna(subset=["order_date"]).copy()

    # Numeric conversions
    for num_col in ("quantity", "unit_price", "revenue"):
        if work[num_col].dtype == object:
            cleaned_str = (
                work[num_col]
                .astype(str)
                .str.replace(r"[$,€£,\s]", "", regex=True)
                .replace({"": np.nan, "nan": np.nan, "None": np.nan, "null": np.nan})
            )
            work[num_col] = pd.to_numeric(cleaned_str, errors="coerce")
        else:
            work[num_col] = pd.to_numeric(work[num_col], errors="coerce")

    # Calculate Revenue = Quantity * Unit_Price when needed
    computed_revenue_rows = 0
    if always_recompute_revenue and mapping.get("quantity") and mapping.get("unit_price"):
        valid_qp = work["quantity"].notna() & work["unit_price"].notna()
        computed_revenue_rows = int(valid_qp.sum())
        work.loc[valid_qp, "revenue"] = work.loc[valid_qp, "quantity"] * work.loc[valid_qp, "unit_price"]
    elif recompute_missing_revenue:
        needs_rev = work["revenue"].isna() & work["quantity"].notna() & work["unit_price"].notna()
        computed_revenue_rows = int(needs_rev.sum())
        work.loc[needs_rev, "revenue"] = work.loc[needs_rev, "quantity"] * work.loc[needs_rev, "unit_price"]

    # Backfill Quantity or Unit_Price sensibly if unmapped or partially missing
    if work["quantity"].isna().all():
        work["quantity"] = 1.0
    else:
        work["quantity"] = work["quantity"].fillna(1.0)

    if work["unit_price"].isna().all():
        safe_qty = work["quantity"].replace(0, np.nan)
        work["unit_price"] = (work["revenue"] / safe_qty).fillna(0.0)
    else:
        missing_up = work["unit_price"].isna() & work["revenue"].notna() & (work["quantity"] > 0)
        work.loc[missing_up, "unit_price"] = work.loc[missing_up, "revenue"] / work.loc[missing_up, "quantity"]
        work["unit_price"] = work["unit_price"].fillna(work["unit_price"].median() if work["unit_price"].notna().any() else 0.0)

    # Drop rows still missing revenue
    missing_rev_dropped = int(work["revenue"].isna().sum())
    work = work.dropna(subset=["revenue"]).copy()

    # Negative value handling
    negative_removed = 0
    if remove_negative:
        valid_mask = (work["revenue"] >= 0) & (work["quantity"] >= 0) & (work["unit_price"] >= 0)
        negative_removed = int((~valid_mask).sum())
        work = work.loc[valid_mask].copy()

    # Standardize categorical/text fields
    text_defaults = {
        "product": "General Product",
        "category": "Uncategorized",
        "region": "Unspecified",
        "customer_id": "GUEST",
    }
    for col, default_val in text_defaults.items():
        work[col] = (
            work[col]
            .fillna(default_val)
            .astype(str)
            .str.strip()
            .replace({"": default_val, "nan": default_val, "None": default_val})
        )

    # Generate Order_ID if missing
    if work["order_id"].isna().all():
        work["order_id"] = [f"ORD-{idx + 1:06d}" for idx in range(len(work))]
    else:
        missing_oid = work["order_id"].isna() | (work["order_id"].astype(str).str.strip().isin(["", "nan", "None"]))
        if missing_oid.any():
            gen_ids = [f"ORD-AUTO-{i + 1:05d}" for i in range(int(missing_oid.sum()))]
            work.loc[missing_oid, "order_id"] = gen_ids
        work["order_id"] = work["order_id"].astype(str).str.strip()

    # Deduplicate
    duplicates_removed = 0
    if drop_duplicates:
        before_dedup = len(work)
        work = work.drop_duplicates().copy()
        duplicates_removed = int(before_dedup - len(work))

    # Final types & sorting
    work["quantity"] = work["quantity"].astype(float).round(2)
    work["unit_price"] = work["unit_price"].astype(float).round(2)
    work["revenue"] = work["revenue"].astype(float).round(2)
    work = work.sort_values("order_date").reset_index(drop=True)

    cleaning_report = {
        "initial_rows": initial_rows,
        "final_rows": int(len(work)),
        "invalid_date_rows_removed": invalid_date_rows,
        "missing_revenue_rows_removed": missing_rev_dropped,
        "negative_rows_removed": negative_removed,
        "duplicates_removed": duplicates_removed,
        "revenue_calculated_rows": computed_revenue_rows,
        "rows_removed_total": int(initial_rows - len(work)),
    }

    return work, cleaning_report

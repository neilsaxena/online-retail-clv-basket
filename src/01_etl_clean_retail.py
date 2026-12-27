"""
01_etl_clean_retail.py
Fast streaming ETL for UCI Online Retail II (data/online_retail_II.xlsx, ~1.07M rows).
Produces an auditable row-and-revenue cleaning waterfall, separates cancellations/returns
and anonymous guest checkouts, flags non-product fee SKUs, and caches clean tables.
"""

import json
import re
from pathlib import Path
import numpy as np
import openpyxl
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_XLSX = BASE_DIR / "data" / "online_retail_II.xlsx"
DATA_DIR = BASE_DIR / "outputs" / "data"
TABLES_DIR = BASE_DIR / "outputs" / "tables"

# Known non-product / accounting / postage / fee stock codes in UCI Online Retail II
NON_PRODUCT_CODES = {
    "POST", "DOT", "M", "BANK CHARGES", "ADJUST", "ADJUST2", "D", "C2",
    "CRUK", "PADS", "S", "B", "SP1002", "AMAZONFEE",
}


def is_non_product_code(code: str) -> bool:
    u = code.upper().strip()
    if u in NON_PRODUCT_CODES:
        return True
    if u.startswith("TEST") or u.startswith("GIFT_"):
        return True
    if u.startswith("DCGS") or u.startswith("DCGSS"):
        return True
    return False


def load_raw_excel(path: Path) -> pd.DataFrame:
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    frames = []
    for sheet_name in wb.sheetnames:
        ws = wb[sheet_name]
        rows_iter = ws.iter_rows(values_only=True)
        headers = [str(h).strip() for h in next(rows_iter)]
        records = list(rows_iter)
        df_s = pd.DataFrame(records, columns=headers)
        df_s["sheet_source"] = sheet_name
        frames.append(df_s)
        print(f"  Loaded sheet '{sheet_name}': {len(df_s):,} rows")
    wb.close()
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Streaming {RAW_XLSX} ...")
    raw = load_raw_excel(RAW_XLSX)
    raw = raw.rename(columns={
        "Invoice": "invoice",
        "StockCode": "stock_code",
        "Description": "description",
        "Quantity": "quantity",
        "InvoiceDate": "invoice_date",
        "Price": "price",
        "Customer ID": "customer_id",
        "Country": "country",
    })

    # Standardize types cleanly
    raw["invoice"] = raw["invoice"].astype(str).str.strip()
    raw["stock_code"] = raw["stock_code"].astype(str).str.strip()
    raw["description"] = raw["description"].fillna("").astype(str).str.strip()
    raw["quantity"] = pd.to_numeric(raw["quantity"], errors="coerce")
    raw["price"] = pd.to_numeric(raw["price"], errors="coerce")
    raw["invoice_date"] = pd.to_datetime(raw["invoice_date"], errors="coerce")
    raw["country"] = raw["country"].fillna("Unknown").astype(str).str.strip()
    raw["customer_id"] = raw["customer_id"].apply(
        lambda x: str(int(float(x))) if pd.notna(x) and str(x).strip() != "" else ""
    )
    raw["line_total"] = raw["quantity"] * raw["price"]
    raw["year_month"] = raw["invoice_date"].dt.to_period("M").astype(str)

    waterfall = []

    def _log(step: str, df_slice: pd.DataFrame, note: str):
        waterfall.append({
            "step": step,
            "rows": int(len(df_slice)),
            "gross_value_gbp": round(float(df_slice["line_total"].sum()), 2),
            "note": note,
        })

    _log("1. Raw combined sheets (2009-10 + 2010-11)", raw, "Both Excel sheets concatenated")

    # Remove exact duplicates across core business columns (overlapping Dec 1-9, 2010 exists between sheets!)
    dedup_cols = ["invoice", "stock_code", "description", "quantity", "invoice_date", "price", "customer_id", "country"]
    dup_mask = raw.duplicated(subset=dedup_cols, keep="first")
    df_dedup = raw[~dup_mask].copy()
    _log("2. Exact duplicate rows removed", raw[dup_mask], "Includes Dec 2010 sheet overlap + duplicate lines")

    # Separate invalid/missing core fields
    bad_core = df_dedup["quantity"].isna() | df_dedup["price"].isna() | df_dedup["invoice_date"].isna()
    df_core = df_dedup[~bad_core].copy()
    if bad_core.sum() > 0:
        _log("3a. Malformed date/qty/price dropped", df_dedup[bad_core], "Unparseable numeric or timestamp")

    # Separate non-product fee/service SKUs
    non_prod_mask = df_core["stock_code"].map(is_non_product_code)
    _log("3. Non-product SKUs separated (POST/DOT/M/fees)", df_core[non_prod_mask], "Postage, bank charges, manual adjustments, gift vouchers")
    df_prod = df_core[~non_prod_mask].copy()

    # Flag invalid zero/negative unit prices (accounting write-offs / damaged stock markers)
    bad_price_mask = df_prod["price"] <= 0
    _log("4. Zero or negative unit price rows separated", df_prod[bad_price_mask], "Accounting write-offs / free replacements")
    df_priced = df_prod[~bad_price_mask].copy()

    # Split Cancellations/Returns (Invoice starts with C OR Quantity < 0) vs Valid Gross Sales
    is_return = df_priced["invoice"].str.upper().str.startswith("C") | (df_priced["quantity"] < 0)
    returns_all = df_priced[is_return].copy()
    sales_all = df_priced[~is_return].copy()

    _log("5. Product cancellations/returns (C-invoices & qty<0)", returns_all, "Retained in separate returns ledger")
    _log("6. Valid gross product sales (all customers)", sales_all, "Includes known + guest checkouts")

    # Guest / missing Customer ID audit
    guest_sales = sales_all[sales_all["customer_id"] == ""]
    known_sales = sales_all[sales_all["customer_id"] != ""].copy()
    known_returns = returns_all[returns_all["customer_id"] != ""].copy()

    _log("7a. Anonymous/guest sales (no Customer ID)", guest_sales, "Excluded from CLV/cohorts; tracked in revenue audit")
    _log("7b. Known-customer gross sales (CLV/cohort base)", known_sales, "Identified customers for RFM, cohorts, BG/NBD & ML")
    _log("7c. Known-customer returns ledger", known_returns, "Matched to customer accounts for net spend & return rate")

    wf_df = pd.DataFrame(waterfall)
    wf_df.to_csv(TABLES_DIR / "01_cleaning_waterfall.csv", index=False)

    # Save canonical SKU descriptions (most frequent non-empty description per StockCode)
    desc_lookup = (
        sales_all[sales_all["description"] != ""]
        .groupby(["stock_code", "description"]).size()
        .reset_index(name="n")
        .sort_values(["stock_code", "n"], ascending=[True, False])
        .drop_duplicates("stock_code")
        .set_index("stock_code")["description"]
        .to_dict()
    )
    known_sales["canon_desc"] = known_sales["stock_code"].map(desc_lookup).fillna(known_sales["description"])
    known_returns["canon_desc"] = known_returns["stock_code"].map(desc_lookup).fillna(known_returns["description"])

    # Monthly summary (Gross all, Guest, Known Gross, Known Returns, Net Known)
    m_all = sales_all.groupby("year_month").agg(
        gross_all_gbp=("line_total", "sum"),
        orders_all=("invoice", "nunique"),
        qty_all=("quantity", "sum"),
    )
    m_guest = guest_sales.groupby("year_month").agg(guest_gbp=("line_total", "sum"))
    m_ret_all = returns_all.groupby("year_month").agg(
        returns_all_gbp=("line_total", lambda s: -s.sum()),
        cancel_invoices_all=("invoice", "nunique"),
    )
    m_known = known_sales.groupby("year_month").agg(
        known_gross_gbp=("line_total", "sum"),
        known_orders=("invoice", "nunique"),
        active_customers=("customer_id", "nunique"),
        uk_known_gbp=("line_total", lambda s: s[known_sales.loc[s.index, "country"] == "United Kingdom"].sum()),
    )
    m_known_ret = known_returns.groupby("year_month").agg(
        known_returns_gbp=("line_total", lambda s: -s.sum()),
    )
    monthly = m_all.join([m_guest, m_ret_all, m_known, m_known_ret], how="outer").fillna(0).reset_index()
    monthly["net_all_gbp"] = monthly["gross_all_gbp"] - monthly["returns_all_gbp"]
    monthly["net_known_gbp"] = monthly["known_gross_gbp"] - monthly["known_returns_gbp"]
    monthly["guest_share_pct"] = np.where(monthly["gross_all_gbp"] > 0, monthly["guest_gbp"] / monthly["gross_all_gbp"] * 100, 0)
    monthly["return_rate_pct"] = np.where(monthly["gross_all_gbp"] > 0, monthly["returns_all_gbp"] / monthly["gross_all_gbp"] * 100, 0)
    monthly["export_known_gbp"] = monthly["known_gross_gbp"] - monthly["uk_known_gbp"]
    monthly = monthly.sort_values("year_month").reset_index(drop=True)
    monthly.to_csv(DATA_DIR / "monthly_summary.csv", index=False)

    # Order-level table (known customers)
    orders = (
        known_sales.groupby("invoice", as_index=False)
        .agg(
            customer_id=("customer_id", "first"),
            invoice_date=("invoice_date", "min"),
            year_month=("year_month", "first"),
            country=("country", "first"),
            n_lines=("stock_code", "count"),
            n_unique_skus=("stock_code", "nunique"),
            total_qty=("quantity", "sum"),
            order_value_gbp=("line_total", "sum"),
        )
    )
    orders["is_uk"] = (orders["country"] == "United Kingdom").astype(int)
    orders.to_csv(DATA_DIR / "order_level.csv", index=False)

    # Customer-level full 2-year summary
    cust_sales = (
        orders.groupby("customer_id", as_index=False)
        .agg(
            country=("country", "first"),
            is_uk=("is_uk", "first"),
            first_order=("invoice_date", "min"),
            last_order=("invoice_date", "max"),
            n_orders=("invoice", "nunique"),
            total_qty=("total_qty", "sum"),
            gross_rev_gbp=("order_value_gbp", "sum"),
            avg_order_value_gbp=("order_value_gbp", "mean"),
        )
    )
    cust_skus = known_sales.groupby("customer_id")["stock_code"].nunique().rename("unique_skus")
    cust_ret = known_returns.groupby("customer_id").agg(
        n_cancel_invoices=("invoice", "nunique"),
        return_qty=("quantity", lambda s: -s.sum()),
        return_value_gbp=("line_total", lambda s: -s.sum()),
    )
    customers = cust_sales.merge(cust_skus, on="customer_id", how="left").merge(cust_ret, on="customer_id", how="left")
    for c in ["n_cancel_invoices", "return_qty", "return_value_gbp"]:
        customers[c] = customers[c].fillna(0)
    customers["net_rev_gbp"] = customers["gross_rev_gbp"] - customers["return_value_gbp"]
    customers["return_rate_pct"] = np.where(
        customers["gross_rev_gbp"] > 0,
        (customers["return_value_gbp"] / customers["gross_rev_gbp"]).clip(0, 2.0) * 100,
        0.0,
    )
    customers["cohort_month"] = pd.to_datetime(customers["first_order"]).dt.to_period("M").astype(str)
    max_date = pd.to_datetime(orders["invoice_date"]).max()
    customers["recency_days"] = (max_date - pd.to_datetime(customers["last_order"])).dt.days
    customers["tenure_days"] = (max_date - pd.to_datetime(customers["first_order"])).dt.days
    customers["is_repeat"] = (customers["n_orders"] >= 2).astype(int)
    customers.to_csv(DATA_DIR / "customer_level.csv", index=False)

    # Save compressed line-item caches for fast downstream elasticity, market basket & returns scripts
    keep_cols = ["invoice", "stock_code", "canon_desc", "quantity", "invoice_date", "year_month", "price", "line_total", "customer_id", "country"]
    sales_all_out = sales_all.copy()
    sales_all_out["canon_desc"] = sales_all_out["stock_code"].map(desc_lookup).fillna(sales_all_out["description"])
    sales_all_out[keep_cols].to_csv(DATA_DIR / "sales_all_clean.csv.gz", index=False, compression="gzip")

    returns_all_out = returns_all.copy()
    returns_all_out["canon_desc"] = returns_all_out["stock_code"].map(desc_lookup).fillna(returns_all_out["description"])
    returns_all_out[keep_cols].to_csv(DATA_DIR / "returns_all_clean.csv.gz", index=False, compression="gzip")

    # Summary audit JSON
    guest_rev_share = float(guest_sales["line_total"].sum() / sales_all["line_total"].sum() * 100)
    ret_rev_share = float((-returns_all["line_total"].sum()) / sales_all["line_total"].sum() * 100)
    audit = {
        "raw_rows": int(len(raw)),
        "exact_dups_removed": int(dup_mask.sum()),
        "non_product_rows_removed": int(non_prod_mask.sum()),
        "bad_price_rows_removed": int(bad_price_mask.sum()),
        "return_rows_all": int(len(returns_all)),
        "return_invoices_all": int(returns_all["invoice"].nunique()),
        "sales_rows_all": int(len(sales_all)),
        "sales_rows_known": int(len(known_sales)),
        "guest_sales_rows": int(len(guest_sales)),
        "known_orders": int(len(orders)),
        "unique_customers_known": int(len(customers)),
        "unique_skus_sales": int(sales_all["stock_code"].nunique()),
        "date_min": str(sales_all["invoice_date"].min().date()),
        "date_max": str(sales_all["invoice_date"].max().date()),
        "gross_sales_all_gbp_m": round(float(sales_all["line_total"].sum() / 1e6), 2),
        "returns_all_gbp_m": round(float((-returns_all["line_total"].sum()) / 1e6), 2),
        "net_sales_all_gbp_m": round(float((sales_all["line_total"].sum() + returns_all["line_total"].sum()) / 1e6), 2),
        "known_gross_gbp_m": round(float(known_sales["line_total"].sum() / 1e6), 2),
        "guest_rev_share_pct": round(guest_rev_share, 2),
        "overall_return_rate_pct": round(ret_rev_share, 2),
        "uk_known_rev_share_pct": round(float(known_sales.loc[known_sales["country"] == "United Kingdom", "line_total"].sum() / known_sales["line_total"].sum() * 100), 2),
    }
    (TABLES_DIR / "00_etl_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    print("\n=== CLEANING WATERFALL ===")
    print(wf_df.to_string(index=False))
    print("\n=== ETL AUDIT ===")
    for k, v in audit.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()

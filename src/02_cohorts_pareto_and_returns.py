"""
02_cohorts_pareto_and_returns.py
Computes Pareto/Lorenz revenue concentration, buyer-type economics (one-time vs repeat,
UK vs export, wholesale-proxy vs regular retail-proxy), monthly acquisition cohort
retention heatmaps (active buyers & revenue), inter-purchase gap distributions,
and a full cancellation/return diagnostic (including extreme single-invoice audit).
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "outputs" / "data"
TABLES_DIR = BASE_DIR / "outputs" / "tables"


def gini_coefficient(values: np.ndarray) -> float:
    x = np.sort(np.clip(np.asarray(values, dtype=float), 0, None))
    if len(x) == 0 or x.sum() == 0:
        return 0.0
    n = len(x)
    index = np.arange(1, n + 1)
    return float((2.0 * np.sum(index * x) / (n * x.sum())) - (n + 1.0) / n)


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    customers = pd.read_csv(DATA_DIR / "customer_level.csv")
    orders = pd.read_csv(DATA_DIR / "order_level.csv", parse_dates=["invoice_date"])
    sales_all = pd.read_csv(DATA_DIR / "sales_all_clean.csv.gz", parse_dates=["invoice_date"])
    returns_all = pd.read_csv(DATA_DIR / "returns_all_clean.csv.gz", parse_dates=["invoice_date"])

    # Collapse same-day invoices per customer for purchase-occasion analysis
    orders["order_date"] = orders["invoice_date"].dt.normalize()
    cust_days = (
        orders.groupby(["customer_id", "order_date"], as_index=False)
        .agg(day_val_gbp=("order_value_gbp", "sum"), day_qty=("total_qty", "sum"), n_inv=("invoice", "nunique"))
        .sort_values(["customer_id", "order_date"])
    )
    cust_day_stats = cust_days.groupby("customer_id").agg(
        n_active_days=("order_date", "nunique"),
        avg_day_val_gbp=("day_val_gbp", "mean"),
        avg_day_qty=("day_qty", "mean"),
    )
    customers = customers.merge(cust_day_stats, on="customer_id", how="left")

    # 1. Pareto / Lorenz concentration (gross and net revenue)
    c_sorted = customers.sort_values("net_rev_gbp", ascending=False).reset_index(drop=True)
    n_cust = len(c_sorted)
    total_gross = float(c_sorted["gross_rev_gbp"].sum())
    total_net = float(c_sorted["net_rev_gbp"].sum())
    total_orders = float(c_sorted["n_orders"].sum())
    total_ret = float(c_sorted["return_value_gbp"].sum())

    pareto_rows = []
    for pct in [1, 5, 10, 20, 50, 100]:
        k = max(1, int(round(n_cust * pct / 100.0)))
        sub = c_sorted.iloc[:k]
        pareto_rows.append({
            "top_pct_customers": pct,
            "n_customers": k,
            "gross_rev_gbp": round(float(sub["gross_rev_gbp"].sum()), 2),
            "net_rev_gbp": round(float(sub["net_rev_gbp"].sum()), 2),
            "gross_rev_share_pct": round(float(sub["gross_rev_gbp"].sum() / total_gross * 100), 2),
            "net_rev_share_pct": round(float(sub["net_rev_gbp"].sum() / total_net * 100), 2),
            "orders_share_pct": round(float(sub["n_orders"].sum() / total_orders * 100), 2),
            "returns_share_pct": round(float(sub["return_value_gbp"].sum() / total_ret * 100), 2) if total_ret > 0 else 0.0,
            "min_net_rev_cutoff_gbp": round(float(sub["net_rev_gbp"].min()), 2),
        })
    pareto_df = pd.DataFrame(pareto_rows)
    pareto_df.to_csv(TABLES_DIR / "02_pareto_summary.csv", index=False)

    # Lorenz curve (101 points from 0% to 100%, ascending cumulative)
    asc = np.sort(np.clip(customers["net_rev_gbp"].values, 0, None))
    cum_share = np.cumsum(asc) / asc.sum() * 100
    lorenz_rows = [{"cum_cust_pct": 0.0, "cum_rev_pct": 0.0}]
    for p in range(1, 101):
        idx = min(len(asc) - 1, int(np.floor(p / 100.0 * len(asc))) - 1)
        idx = max(idx, 0)
        lorenz_rows.append({"cum_cust_pct": float(p), "cum_rev_pct": round(float(cum_share[idx]), 2)})
    pd.DataFrame(lorenz_rows).to_csv(TABLES_DIR / "02_lorenz_curve.csv", index=False)

    gini_gross = gini_coefficient(customers["gross_rev_gbp"].values)
    gini_net = gini_coefficient(customers["net_rev_gbp"].values)

    # 2. Buyer-type economics (Frequency tier, UK vs Export, Wholesale-proxy vs Regular Retail-proxy)
    def freq_bucket(n):
        if n == 1:
            return "1. One-time (1 order)"
        elif n <= 4:
            return "2. Light repeat (2-4)"
        elif n <= 9:
            return "3. Core repeat (5-9)"
        else:
            return "4. Power buyer (10+)"

    customers["freq_tier"] = customers["n_orders"].map(freq_bucket)
    customers["geo_group"] = np.where(customers["is_uk"] == 1, "United Kingdom", "Export (Non-UK)")
    # Wholesale proxy: avg order >= £1,000 OR avg order qty >= 300 units
    customers["buyer_scale"] = np.where(
        (customers["avg_order_value_gbp"] >= 1000) | (customers["avg_day_qty"] >= 300),
        "Wholesale-proxy (AOV >= £1k or qty >= 300)",
        "Regular retail-proxy",
    )

    def summarize_group(df_in: pd.DataFrame, col: str, dim: str) -> pd.DataFrame:
        g = df_in.groupby(col, as_index=False).agg(
            n_customers=("customer_id", "count"),
            n_orders=("n_orders", "sum"),
            gross_rev_gbp=("gross_rev_gbp", "sum"),
            return_value_gbp=("return_value_gbp", "sum"),
            net_rev_gbp=("net_rev_gbp", "sum"),
            median_net_rev=("net_rev_gbp", "median"),
            median_aov=("avg_order_value_gbp", "median"),
            avg_orders=("n_orders", "mean"),
        )
        g["dimension"] = dim
        g = g.rename(columns={col: "segment"})
        g["cust_share_pct"] = (g["n_customers"] / n_cust * 100).round(2)
        g["net_rev_share_pct"] = (g["net_rev_gbp"] / total_net * 100).round(2)
        g["return_rate_pct"] = np.where(g["gross_rev_gbp"] > 0, g["return_value_gbp"] / g["gross_rev_gbp"] * 100, 0).round(2)
        g["avg_orders"] = g["avg_orders"].round(2)
        return g

    econ = pd.concat([
        summarize_group(customers, "freq_tier", "Order frequency"),
        summarize_group(customers, "geo_group", "Geography"),
        summarize_group(customers, "buyer_scale", "Order scale proxy"),
    ], ignore_index=True)
    econ.to_csv(TABLES_DIR / "02_buyer_type_economics.csv", index=False)

    # Top 12 countries (known customers net revenue)
    top_countries = (
        customers.groupby("country", as_index=False)
        .agg(
            n_customers=("customer_id", "count"),
            n_orders=("n_orders", "sum"),
            gross_rev_gbp=("gross_rev_gbp", "sum"),
            return_value_gbp=("return_value_gbp", "sum"),
            net_rev_gbp=("net_rev_gbp", "sum"),
            median_aov=("avg_order_value_gbp", "median"),
            repeat_rate_pct=("is_repeat", lambda s: s.mean() * 100),
        )
        .sort_values("net_rev_gbp", ascending=False)
        .head(15)
    )
    top_countries["rev_share_pct"] = (top_countries["net_rev_gbp"] / total_net * 100).round(2)
    top_countries["return_rate_pct"] = np.where(
        top_countries["gross_rev_gbp"] > 0,
        top_countries["return_value_gbp"] / top_countries["gross_rev_gbp"] * 100,
        0,
    ).round(2)
    top_countries.to_csv(TABLES_DIR / "02_top_countries.csv", index=False)

    # 3. Monthly acquisition cohort retention (active buyers & revenue vs Month 0)
    orders_c = orders.merge(customers[["customer_id", "cohort_month"]], on="customer_id", how="left")
    orders_c["order_period"] = orders_c["invoice_date"].dt.to_period("M")
    orders_c["cohort_period"] = pd.PeriodIndex(orders_c["cohort_month"], freq="M")
    orders_c["month_index"] = (orders_c["order_period"] - orders_c["cohort_period"]).apply(lambda p: p.n)

    cohort_sizes = customers.groupby("cohort_month")["customer_id"].nunique().rename("cohort_size")
    cohort_active = (
        orders_c.groupby(["cohort_month", "month_index"])["customer_id"]
        .nunique()
        .unstack(fill_value=0)
    )
    cohort_active_pct = cohort_active.div(cohort_sizes, axis=0) * 100
    # Mask unobserved future cells cleanly as NaN (data ends in 2011-12)
    last_period = orders_c["order_period"].max()
    for cm in cohort_active_pct.index:
        max_m = (last_period - pd.Period(cm, freq="M")).n
        for col in cohort_active_pct.columns:
            if col > max_m:
                cohort_active_pct.loc[cm, col] = np.nan

    cohort_active_out = cohort_active_pct.round(2).copy()
    cohort_active_out.insert(0, "cohort_size", cohort_sizes)
    cohort_active_out.to_csv(TABLES_DIR / "02_cohort_retention_active.csv")

    cohort_rev = (
        orders_c.groupby(["cohort_month", "month_index"])["order_value_gbp"]
        .sum()
        .unstack(fill_value=0)
    )
    m0_rev = cohort_rev[0].replace(0, np.nan)
    cohort_rev_pct = cohort_rev.div(m0_rev, axis=0) * 100
    for cm in cohort_rev_pct.index:
        max_m = (last_period - pd.Period(cm, freq="M")).n
        for col in cohort_rev_pct.columns:
            if col > max_m:
                cohort_rev_pct.loc[cm, col] = np.nan
    cohort_rev_out = cohort_rev_pct.round(2).copy()
    cohort_rev_out.insert(0, "m0_gross_gbp", m0_rev.round(0))
    cohort_rev_out.to_csv(TABLES_DIR / "02_cohort_retention_revenue.csv")

    # Average retention curve (excluding partial final month 2011-12 for fair m_index comparison)
    full_months = orders_c[orders_c["order_period"] < pd.Period("2011-12", freq="M")].copy()
    avg_ret_rows = []
    for m in range(1, 19):
        eligible_cohorts = [
            cm for cm in cohort_sizes.index
            if (pd.Period("2011-11", freq="M") - pd.Period(cm, freq="M")).n >= m
        ]
        if not eligible_cohorts:
            continue
        denom = int(cohort_sizes.loc[eligible_cohorts].sum())
        num = int(
            full_months[
                full_months["cohort_month"].isin(eligible_cohorts) & (full_months["month_index"] == m)
            ]["customer_id"].nunique()
        )
        avg_ret_rows.append({
            "month_index": m,
            "n_cohorts": len(eligible_cohorts),
            "eligible_customers": denom,
            "active_customers": num,
            "retention_pct": round(num / denom * 100, 2),
        })
    pd.DataFrame(avg_ret_rows).to_csv(TABLES_DIR / "02_avg_retention_curve.csv", index=False)

    # 4. Inter-purchase days distribution (unique active purchase days!)
    cust_days["prev_date"] = cust_days.groupby("customer_id")["order_date"].shift(1)
    cust_days["gap_days"] = (cust_days["order_date"] - cust_days["prev_date"]).dt.days
    cust_days["order_num"] = cust_days.groupby("customer_id").cumcount() + 1
    gaps = cust_days.dropna(subset=["gap_days"]).copy()

    def gap_stats(s: pd.Series, label: str) -> dict:
        return {
            "transition": label,
            "n_gaps": int(len(s)),
            "median_days": round(float(s.median()), 1),
            "mean_days": round(float(s.mean()), 1),
            "p25_days": round(float(s.quantile(0.25)), 1),
            "p75_days": round(float(s.quantile(0.75)), 1),
            "p90_days": round(float(s.quantile(0.90)), 1),
            "pct_within_30d": round(float((s <= 30).mean() * 100), 1),
            "pct_within_90d": round(float((s <= 90).mean() * 100), 1),
            "pct_within_180d": round(float((s <= 180).mean() * 100), 1),
            "pct_over_180d": round(float((s > 180).mean() * 100), 1),
        }

    gap_rows = [
        gap_stats(gaps["gap_days"], "All repeat gaps"),
        gap_stats(gaps.loc[gaps["order_num"] == 2, "gap_days"], "1st to 2nd order day"),
        gap_stats(gaps.loc[gaps["order_num"] == 3, "gap_days"], "2nd to 3rd order day"),
        gap_stats(gaps.loc[gaps["order_num"] == 4, "gap_days"], "3rd to 4th order day"),
        gap_stats(gaps.loc[gaps["order_num"] >= 5, "gap_days"], "4th+ order day"),
    ]
    pd.DataFrame(gap_rows).to_csv(TABLES_DIR / "02_interpurchase_gaps.csv", index=False)

    # Histogram bins for plotting
    bins = [0, 7, 14, 30, 60, 90, 120, 180, 270, 365, 9999]
    labels = ["1-7d", "8-14d", "15-30d", "31-60d", "61-90d", "91-120d", "121-180d", "181-270d", "271-365d", "365d+"]
    gaps["bin"] = pd.cut(gaps["gap_days"], bins=bins, labels=labels, right=True)
    gap_hist = gaps.groupby("bin", observed=False).size().reset_index(name="n_gaps")
    gap_hist["share_pct"] = (gap_hist["n_gaps"] / len(gaps) * 100).round(2)
    gap_hist.to_csv(TABLES_DIR / "02_gap_histogram.csv", index=False)

    # 5. Cancellation & Return Diagnostics (transparent: NO reason-for-return column!)
    returns_all["abs_val"] = -returns_all["line_total"]
    returns_all["abs_qty"] = returns_all["quantity"].abs()
    returns_all["is_c_invoice"] = returns_all["invoice"].str.upper().str.startswith("C").astype(int)

    # Top 15 single cancellation/return invoices (mega-reversal audit)
    top_inv = (
        returns_all.groupby(["invoice", "year_month", "country", "customer_id"], dropna=False)
        .agg(
            n_lines=("stock_code", "count"),
            abs_qty=("abs_qty", "sum"),
            abs_val_gbp=("abs_val", "sum"),
            top_item=("canon_desc", "first"),
        )
        .reset_index()
        .sort_values("abs_val_gbp", ascending=False)
        .head(15)
    )
    top_inv["customer_id"] = top_inv["customer_id"].astype(object).fillna("Guest")
    top_inv.to_csv(TABLES_DIR / "02_top_single_returns.csv", index=False)

    total_sales_all = float(sales_all["line_total"].sum())
    total_ret_all = float(returns_all["abs_val"].sum())
    top5_ret = float(top_inv.head(5)["abs_val_gbp"].sum())
    top10_ret = float(top_inv.head(10)["abs_val_gbp"].sum())

    # Returns by SKU (min £2,500 gross sales for stable return rate %, sort by return value)
    sku_s = sales_all.groupby("stock_code").agg(
        canon_desc=("canon_desc", "first"),
        gross_sales_gbp=("line_total", "sum"),
        sold_qty=("quantity", "sum"),
        sold_orders=("invoice", "nunique"),
    )
    sku_r = returns_all.groupby("stock_code").agg(
        ret_val_gbp=("abs_val", "sum"),
        ret_qty=("abs_qty", "sum"),
        ret_lines=("invoice", "count"),
        ret_invoices=("invoice", "nunique"),
    )
    sku_df = sku_s.join(sku_r, how="left").fillna(0).reset_index()
    sku_df["return_rate_pct"] = np.where(sku_df["gross_sales_gbp"] > 0, sku_df["ret_val_gbp"] / sku_df["gross_sales_gbp"] * 100, 0).round(2)
    sku_df.sort_values("ret_val_gbp", ascending=False).head(25).to_csv(TABLES_DIR / "02_returns_by_sku_value.csv", index=False)
    sku_df[sku_df["gross_sales_gbp"] >= 5000].sort_values("return_rate_pct", ascending=False).head(20).to_csv(TABLES_DIR / "02_returns_by_sku_rate.csv", index=False)

    # Returns by line-quantity bucket (sales vs returns quantity distribution)
    q_bins = [0, 1, 5, 12, 24, 99, 499, 9999999]
    q_labels = ["1 unit", "2-5 units", "6-12 units", "13-24 units", "25-99 units", "100-499 units", "500+ units"]
    sales_all["qty_bin"] = pd.cut(sales_all["quantity"], bins=q_bins, labels=q_labels)
    returns_all["qty_bin"] = pd.cut(returns_all["abs_qty"], bins=q_bins, labels=q_labels)
    qs = sales_all.groupby("qty_bin", observed=False).agg(gross_gbp=("line_total", "sum"), sales_lines=("invoice", "count"))
    qr = returns_all.groupby("qty_bin", observed=False).agg(ret_gbp=("abs_val", "sum"), ret_lines=("invoice", "count"))
    q_tbl = qs.join(qr, how="outer").fillna(0).reset_index()
    q_tbl["return_rate_val_pct"] = np.where(q_tbl["gross_gbp"] > 0, q_tbl["ret_gbp"] / q_tbl["gross_gbp"] * 100, 0).round(2)
    q_tbl["return_line_ratio_pct"] = np.where(q_tbl["sales_lines"] > 0, q_tbl["ret_lines"] / q_tbl["sales_lines"] * 100, 0).round(2)
    q_tbl.to_csv(TABLES_DIR / "02_returns_by_qty_bucket.csv", index=False)

    # Returns by Geography (UK vs Export) & Return-invoice type (C-prefix vs non-C negative qty)
    ret_geo = pd.DataFrame([
        {
            "group": "United Kingdom",
            "gross_gbp": round(float(sales_all.loc[sales_all["country"] == "United Kingdom", "line_total"].sum()), 2),
            "ret_gbp": round(float(returns_all.loc[returns_all["country"] == "United Kingdom", "abs_val"].sum()), 2),
            "ret_invoices": int(returns_all.loc[returns_all["country"] == "United Kingdom", "invoice"].nunique()),
        },
        {
            "group": "Export (Non-UK)",
            "gross_gbp": round(float(sales_all.loc[sales_all["country"] != "United Kingdom", "line_total"].sum()), 2),
            "ret_gbp": round(float(returns_all.loc[returns_all["country"] != "United Kingdom", "abs_val"].sum()), 2),
            "ret_invoices": int(returns_all.loc[returns_all["country"] != "United Kingdom", "invoice"].nunique()),
        },
    ])
    ret_geo["return_rate_pct"] = (ret_geo["ret_gbp"] / ret_geo["gross_gbp"] * 100).round(2)
    ret_geo.to_csv(TABLES_DIR / "02_returns_by_geo.csv", index=False)

    # Save headline JSON metrics
    c_m1_ret = float(pd.DataFrame(avg_ret_rows).loc[0, "retention_pct"]) if avg_ret_rows else 0.0
    c_m6_ret = float(pd.DataFrame(avg_ret_rows).query("month_index == 6")["retention_pct"].iloc[0]) if any(r["month_index"] == 6 for r in avg_ret_rows) else 0.0
    c_m12_ret = float(pd.DataFrame(avg_ret_rows).query("month_index == 12")["retention_pct"].iloc[0]) if any(r["month_index"] == 12 for r in avg_ret_rows) else 0.0

    # One-time vs repeat headline stats
    onetime = customers[customers["n_orders"] == 1]
    repeat = customers[customers["n_orders"] >= 2]
    summary = {
        "n_customers_known": int(n_cust),
        "n_repeat_customers": int(len(repeat)),
        "repeat_customer_share_pct": round(len(repeat) / n_cust * 100, 2),
        "repeat_net_rev_share_pct": round(float(repeat["net_rev_gbp"].sum() / total_net * 100), 2),
        "onetime_customer_share_pct": round(len(onetime) / n_cust * 100, 2),
        "onetime_net_rev_share_pct": round(float(onetime["net_rev_gbp"].sum() / total_net * 100), 2),
        "gini_gross": round(gini_gross, 4),
        "gini_net": round(gini_net, 4),
        "top1_net_rev_pct": float(pareto_df.loc[pareto_df["top_pct_customers"] == 1, "net_rev_share_pct"].iloc[0]),
        "top10_net_rev_pct": float(pareto_df.loc[pareto_df["top_pct_customers"] == 10, "net_rev_share_pct"].iloc[0]),
        "top20_net_rev_pct": float(pareto_df.loc[pareto_df["top_pct_customers"] == 20, "net_rev_share_pct"].iloc[0]),
        "avg_m1_retention_pct": c_m1_ret,
        "avg_m6_retention_pct": c_m6_ret,
        "avg_m12_retention_pct": c_m12_ret,
        "median_gap_days_all": float(gaps["gap_days"].median()),
        "median_gap_1_to_2": float(gaps.loc[gaps["order_num"] == 2, "gap_days"].median()),
        "pct_gaps_within_180d": round(float((gaps["gap_days"] <= 180).mean() * 100), 1),
        "overall_return_rate_all_pct": round(total_ret_all / total_sales_all * 100, 2),
        "return_rate_ex_top5_invoices_pct": round((total_ret_all - top5_ret) / total_sales_all * 100, 2),
        "return_rate_ex_top10_invoices_pct": round((total_ret_all - top10_ret) / total_sales_all * 100, 2),
        "top5_returns_share_of_all_returns_pct": round(top5_ret / total_ret_all * 100, 2),
        "c_prefix_return_rows": int(returns_all["is_c_invoice"].sum()),
        "total_return_rows": int(len(returns_all)),
        "avg_active_days_per_cust": round(float(customers["n_active_days"].mean()), 2),
        "n_unique_day_repeat_cust": int((customers["n_active_days"] >= 2).sum()),
    }
    (TABLES_DIR / "02_summary_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=== PARETO ===")
    print(pareto_df.to_string(index=False))
    print("\n=== BUYER ECONOMICS ===")
    print(econ[["dimension", "segment", "n_customers", "cust_share_pct", "net_rev_share_pct", "return_rate_pct"]].to_string(index=False))
    print("\n=== INTER-PURCHASE GAPS ===")
    print(pd.DataFrame(gap_rows).to_string(index=False))
    print("\n=== TOP 5 SINGLE RETURN INVOICES ===")
    print(top_inv.head(5).to_string(index=False))
    print("\n=== SUMMARY METRICS ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()

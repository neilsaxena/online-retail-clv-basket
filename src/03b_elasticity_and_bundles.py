"""
03b_elasticity_and_bundles.py
Step 4 product & pricing diagnostics:
  1. Within-SKU Two-Way Fixed-Effects Price Elasticity (log Q on log P)
     comparing Pooled OLS, SKU FE, and Two-Way (SKU + Year-Month) FE with
     SKU-clustered standard errors, PLUS a crucial bulk/volume-discount
     confounding robustness check (excl. qty > 24 lines and using modal price).
  2. Market Basket Analysis (exact pairwise co-occurrence counting on clean
     multi-item baskets): Support, Confidence, Lift for top bundle pairs.
"""

import json
from collections import Counter
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "outputs" / "data"
TABLES_DIR = BASE_DIR / "outputs" / "tables"


def demean_two_way(arr: np.ndarray, g1: np.ndarray, g2: np.ndarray, n1: int, n2: int, max_iter: int = 80, tol: float = 1e-10) -> np.ndarray:
    """Alternating projections (Frisch-Waugh-Lovell) for exact two-way FE demeaning."""
    v = arr.astype(float).copy()
    c1 = np.bincount(g1, minlength=n1).astype(float)
    c2 = np.bincount(g2, minlength=n2).astype(float)
    c1[c1 == 0] = 1.0
    c2[c2 == 0] = 1.0
    for _ in range(max_iter):
        v_old = v.copy()
        m1 = np.bincount(g1, weights=v, minlength=n1) / c1
        v -= m1[g1]
        m2 = np.bincount(g2, weights=v, minlength=n2) / c2
        v -= m2[g2]
        if np.max(np.abs(v - v_old)) < tol:
            break
    return v


def estimate_elasticity(df_panel: pd.DataFrame, label: str, use_time_fe: bool = True, use_sku_fe: bool = True) -> dict:
    """Single-regressor FE regression with cluster-robust SE clustered by SKU."""
    y = df_panel["log_q"].values.astype(float)
    x = df_panel["log_p"].values.astype(float)
    sku_codes, sku_uniques = pd.factorize(df_panel["stock_code"])
    ym_codes, ym_uniques = pd.factorize(df_panel["year_month"])
    n = len(y)
    G = len(sku_uniques)

    if use_sku_fe and use_time_fe:
        yd = demean_two_way(y, sku_codes, ym_codes, G, len(ym_uniques))
        xd = demean_two_way(x, sku_codes, ym_codes, G, len(ym_uniques))
        df_dof = n - G - len(ym_uniques) + 1 - 1
    elif use_sku_fe:
        c = np.bincount(sku_codes, minlength=G).astype(float)
        yd = y - (np.bincount(sku_codes, weights=y, minlength=G) / c)[sku_codes]
        xd = x - (np.bincount(sku_codes, weights=x, minlength=G) / c)[sku_codes]
        df_dof = n - G - 1
    else:
        yd = y - y.mean()
        xd = x - x.mean()
        df_dof = n - 2

    sxx = float(np.sum(xd * xd))
    beta = float(np.sum(xd * yd) / sxx)
    resid = yd - beta * xd
    r2_within = float(1.0 - np.sum(resid ** 2) / np.sum(yd ** 2))

    # Cluster-robust variance (clustered by SKU) with standard small-sample adjustment
    scores = xd * resid
    cluster_sums = np.bincount(sku_codes, weights=scores, minlength=G)
    dof_adj = (G / (G - 1.0)) * ((n - 1.0) / max(df_dof, 1.0))
    se_cluster = float(np.sqrt(dof_adj * np.sum(cluster_sums ** 2) / (sxx ** 2)))
    t_stat = beta / se_cluster if se_cluster > 0 else np.nan
    from scipy.stats import t as student_t
    p_val = float(2.0 * (1.0 - student_t.cdf(abs(t_stat), df=max(G - 1, 1))))
    return {
        "model": label,
        "n_obs": int(n),
        "n_skus": int(G),
        "n_months": int(len(ym_uniques)),
        "elasticity": round(beta, 4),
        "se_clustered": round(se_cluster, 4),
        "ci95_low": round(beta - 1.96 * se_cluster, 4),
        "ci95_high": round(beta + 1.96 * se_cluster, 4),
        "t_stat": round(t_stat, 2),
        "p_value": round(p_val, 6),
        "r2_within": round(r2_within, 4),
    }


def build_sku_month_panel(sales_sub: pd.DataFrame, price_mode: str = "wavg") -> pd.DataFrame:
    if price_mode == "wavg":
        panel = (
            sales_sub.groupby(["stock_code", "year_month"], as_index=False)
            .agg(
                total_qty=("quantity", "sum"),
                total_rev=("line_total", "sum"),
                n_orders=("invoice", "nunique"),
                canon_desc=("canon_desc", "first"),
            )
        )
        panel["price_used"] = panel["total_rev"] / panel["total_qty"]
    else:
        # Modal line price in the month (reduces bulk-discount averaging bias!)
        modal_p = (
            sales_sub.groupby(["stock_code", "year_month", "price"]).size()
            .reset_index(name="n")
            .sort_values(["stock_code", "year_month", "n", "price"], ascending=[True, True, False, True])
            .drop_duplicates(["stock_code", "year_month"])
            .rename(columns={"price": "price_used"})[["stock_code", "year_month", "price_used"]]
        )
        panel = (
            sales_sub.groupby(["stock_code", "year_month"], as_index=False)
            .agg(
                total_qty=("quantity", "sum"),
                n_orders=("invoice", "nunique"),
                canon_desc=("canon_desc", "first"),
            )
        ).merge(modal_p, on=["stock_code", "year_month"], how="left")

    panel = panel[(panel["total_qty"] > 0) & (panel["price_used"] > 0)].copy()
    panel["log_q"] = np.log(panel["total_qty"])
    panel["log_p"] = np.log(panel["price_used"])

    # Keep SKUs present in >= 12 months with genuine price variation (std log P >= 0.03 and >= 3 unique monthly prices)
    sku_stats = panel.groupby("stock_code").agg(
        n_months=("year_month", "nunique"),
        std_log_p=("log_p", "std"),
        n_unique_p=("price_used", lambda s: s.round(2).nunique()),
    )
    valid_skus = sku_stats[
        (sku_stats["n_months"] >= 12)
        & (sku_stats["std_log_p"] >= 0.03)
        & (sku_stats["n_unique_p"] >= 3)
    ].index
    return panel[panel["stock_code"].isin(valid_skus)].copy()


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    sales = pd.read_csv(DATA_DIR / "sales_all_clean.csv.gz")
    # Exclude partial Dec 2011 for balanced monthly quantity comparison!
    sales_full_mo = sales[sales["year_month"] < "2011-12"].copy()
    print(f"Sales lines (full months 2009-12..2011-11): {len(sales_full_mo):,}")

    # ------------------------------------------------------------
    # 1. Price Elasticity Models (including bulk-discount robustness!)
    # ------------------------------------------------------------
    p_all = build_sku_month_panel(sales_full_mo, price_mode="wavg")
    p_modal = build_sku_month_panel(sales_full_mo, price_mode="modal")
    # Exclude bulk lines (qty > 24) to check whether volume discounts drive the elasticity!
    sales_retail_lines = sales_full_mo[sales_full_mo["quantity"] <= 24].copy()
    p_nobulk = build_sku_month_panel(sales_retail_lines, price_mode="modal")
    # Also test orders-count outcome (how many separate orders bought the SKU) under modal price
    p_orders = p_modal.copy()
    p_orders["log_q"] = np.log(p_orders["n_orders"])

    elast_rows = [
        estimate_elasticity(p_all, "1. Pooled OLS (All lines, weighted avg price)", use_sku_fe=False, use_time_fe=False),
        estimate_elasticity(p_all, "2. SKU FE only (All lines, weighted avg price)", use_sku_fe=True, use_time_fe=False),
        estimate_elasticity(p_all, "3. Two-Way FE: SKU + Month (All lines, wavg price)", use_sku_fe=True, use_time_fe=True),
        estimate_elasticity(p_modal, "4. Two-Way FE (All lines, modal unit price)", use_sku_fe=True, use_time_fe=True),
        estimate_elasticity(p_nobulk, "5. Two-Way FE (Retail lines qty<=24, modal price)", use_sku_fe=True, use_time_fe=True),
        estimate_elasticity(p_orders, "6. Two-Way FE (Outcome: order count, modal price)", use_sku_fe=True, use_time_fe=True),
    ]
    elast_df = pd.DataFrame(elast_rows)
    elast_df.to_csv(TABLES_DIR / "03b_elasticity_models.csv", index=False)

    # Individual SKU elasticities for top 25 highest-revenue SKUs in p_nobulk (cleanest price signal)
    sku_rev = sales_retail_lines.groupby("stock_code")["line_total"].sum()
    top_skus = (
        p_nobulk.groupby("stock_code")
        .agg(canon_desc=("canon_desc", "first"), n_mo=("year_month", "nunique"), std_lp=("log_p", "std"), min_p=("price_used", "min"), max_p=("price_used", "max"))
        .join(sku_rev.rename("retail_rev_gbp"))
        .query("n_mo >= 18 and std_lp >= 0.05")
        .sort_values("retail_rev_gbp", ascending=False)
        .head(25)
    )
    ind_rows = []
    for code, row in top_skus.iterrows():
        sub = p_nobulk[p_nobulk["stock_code"] == code]
        xd = sub["log_p"].values - sub["log_p"].mean()
        yd = sub["log_q"].values - sub["log_q"].mean()
        b = float(np.sum(xd * yd) / np.sum(xd ** 2))
        resid = yd - b * xd
        se = float(np.sqrt(np.sum(resid ** 2) / max(len(sub) - 2, 1) / np.sum(xd ** 2)))
        ind_rows.append({
            "stock_code": code,
            "canon_desc": row["canon_desc"],
            "n_months": int(row["n_mo"]),
            "min_price_gbp": round(float(row["min_p"]), 2),
            "max_price_gbp": round(float(row["max_p"]), 2),
            "retail_rev_gbp": round(float(row["retail_rev_gbp"]), 0),
            "elasticity": round(b, 3),
            "se": round(se, 3),
            "ci95_low": round(b - 1.96 * se, 3),
            "ci95_high": round(b + 1.96 * se, 3),
        })
    ind_df = pd.DataFrame(ind_rows).sort_values("elasticity")
    ind_df.to_csv(TABLES_DIR / "03b_top_sku_elasticities.csv", index=False)

    # ------------------------------------------------------------
    # 2. Market Basket Analysis (Fast Exact Pairwise Co-Occurrence)
    # ------------------------------------------------------------
    desc_map = (
        sales.groupby(["stock_code", "canon_desc"]).size()
        .reset_index(name="n")
        .sort_values(["stock_code", "n"], ascending=[True, False])
        .drop_duplicates("stock_code")
        .set_index("stock_code")["canon_desc"]
        .to_dict()
    )
    inv_sizes = sales.groupby("invoice")["stock_code"].nunique()
    total_invoices = int(len(inv_sizes))
    multi_invoices = int((inv_sizes >= 2).sum())
    # Exclude giant 100+ SKU wholesale pallets to focus on meaningful retail gift bundles
    kept_inv_ids = inv_sizes[(inv_sizes >= 2) & (inv_sizes <= 100)].index
    baskets_df = sales[sales["invoice"].isin(kept_inv_ids)][["invoice", "stock_code", "line_total"]].drop_duplicates(["invoice", "stock_code"])
    inv_val_map = sales[sales["invoice"].isin(kept_inv_ids)].groupby("invoice")["line_total"].sum().to_dict()

    # Keep SKUs appearing in >= 100 kept baskets so combinations stay super clean and fast
    sku_bask_counts = baskets_df["stock_code"].value_counts()
    freq_skus = set(sku_bask_counts[sku_bask_counts >= 100].index)
    baskets_filt = baskets_df[baskets_df["stock_code"].isin(freq_skus)]

    grouped = baskets_filt.groupby("invoice")["stock_code"].apply(lambda s: sorted(set(s)))
    n_baskets = int(len(kept_inv_ids))
    print(f"Market Basket: {total_invoices:,} total invoices | {multi_invoices:,} multi-item | {n_baskets:,} kept (2-100 SKUs) | {len(freq_skus):,} SKUs >= 100 baskets")

    item_counts = Counter()
    pair_counts = Counter()
    pair_val_sums = Counter()
    for inv_id, items in grouped.items():
        val = float(inv_val_map.get(inv_id, 0.0))
        for it in items:
            item_counts[it] += 1
        for a, b in combinations(items, 2):
            pair = (a, b)
            pair_counts[pair] += 1
            pair_val_sums[pair] += val

    rules = []
    for (a, b), co_cnt in pair_counts.items():
        if co_cnt < 100:
            continue
        supp = co_cnt / n_baskets
        pa = item_counts[a] / n_baskets
        pb = item_counts[b] / n_baskets
        lift = supp / (pa * pb)
        conf_ab = co_cnt / item_counts[a]
        conf_ba = co_cnt / item_counts[b]
        if lift >= 2.0 and max(conf_ab, conf_ba) >= 0.25:
            rules.append({
                "sku_a": a,
                "desc_a": desc_map.get(a, a),
                "sku_b": b,
                "desc_b": desc_map.get(b, b),
                "co_baskets": int(co_cnt),
                "count_a": int(item_counts[a]),
                "count_b": int(item_counts[b]),
                "support_pct": round(supp * 100, 2),
                "conf_a_to_b_pct": round(conf_ab * 100, 1),
                "conf_b_to_a_pct": round(conf_ba * 100, 1),
                "lift": round(lift, 2),
                "avg_basket_val_gbp": round(pair_val_sums[(a, b)] / co_cnt, 0),
            })

    rules_df = pd.DataFrame(rules)
    rules_by_lift = rules_df.sort_values("lift", ascending=False).head(30)
    rules_by_support = rules_df.sort_values("co_baskets", ascending=False).head(30)
    rules_by_lift.to_csv(TABLES_DIR / "03b_bundle_rules_by_lift.csv", index=False)
    rules_by_support.to_csv(TABLES_DIR / "03b_bundle_rules_by_count.csv", index=False)

    # Summary JSON
    summary = {
        "n_total_invoices": total_invoices,
        "n_multi_item_invoices": multi_invoices,
        "n_kept_baskets_2_to_100": n_baskets,
        "n_freq_skus_100plus": int(len(freq_skus)),
        "n_qualifying_rules": int(len(rules_df)),
        "median_basket_skus": round(float(inv_sizes.median()), 1),
        "p90_basket_skus": round(float(inv_sizes.quantile(0.90)), 1),
        "top_rule_desc": f"{rules_by_lift.iloc[0]['desc_a']} + {rules_by_lift.iloc[0]['desc_b']}" if len(rules_by_lift) else "",
        "top_rule_lift": float(rules_by_lift.iloc[0]["lift"]) if len(rules_by_lift) else 0.0,
        "top_count_pair": f"{rules_by_support.iloc[0]['desc_a']} + {rules_by_support.iloc[0]['desc_b']}" if len(rules_by_support) else "",
        "top_count_baskets": int(rules_by_support.iloc[0]["co_baskets"]) if len(rules_by_support) else 0,
    }
    (TABLES_DIR / "03b_basket_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== ELASTICITY MODELS ===")
    print(elast_df[["model", "n_obs", "n_skus", "elasticity", "se_clustered", "t_stat", "p_value", "r2_within"]].to_string(index=False))
    print("\n=== TOP 10 BUNDLE RULES BY SUPPORT (CO-OCCURRENCE) ===")
    print(rules_by_support[["desc_a", "desc_b", "co_baskets", "support_pct", "conf_a_to_b_pct", "conf_b_to_a_pct", "lift"]].head(10).to_string(index=False))
    print("\n=== TOP 10 BUNDLE RULES BY LIFT ===")
    print(rules_by_lift[["desc_a", "desc_b", "co_baskets", "support_pct", "conf_a_to_b_pct", "lift"]].head(10).to_string(index=False))


if __name__ == "__main__":
    main()

"""
03_clv_segments_and_ml.py
Strict temporal calibration/holdout modeling suite:
  1. BG/NBD + Gamma-Gamma Customer Lifetime Value (Fader, Hardie & Lee 2005)
     with closed-form MLE in scipy, validated out-of-time against actual holdout.
  2. K-Means RFM + Behavioral Segmentation (k sweep + Ward hierarchical ARI check).
  3. Repeat-Purchase Propensity ML Bake-Off (Logistic Regression, Random Forest,
     HistGradientBoosting + BG/NBD unsupervised benchmark) via 5-fold Stratified CV
     on strictly calibration-window features predicting holdout purchase.
  4. Win-Back A/B Experiment Power & Illustrative ROI Table (no COGS assumed).
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln, hyp2f1, logsumexp
from scipy.stats import spearmanr, pearsonr, norm
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    adjusted_rand_score,
    average_precision_score,
    brier_score_loss,
    calinski_harabasz_score,
    log_loss,
    roc_auc_score,
    roc_curve,
    silhouette_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "outputs" / "data"
TABLES_DIR = BASE_DIR / "outputs" / "tables"

CAL_END = pd.Timestamp("2011-05-31 23:59:59")


# ============================================================
# BG/NBD (Fader, Hardie & Lee 2005, Marketing Science)
# Units: weeks (days / 7.0) for crisp numerical conditioning
# ============================================================
def bgnbd_neg_loglik(params, x, tx, T):
    r, alpha, a, b = np.exp(params)
    # Weak soft barrier to keep parameters well-conditioned
    if np.any(np.array([r, alpha, a, b]) < 1e-6) or np.any(np.array([r, alpha, a, b]) > 1e4):
        return 1e15

    a1 = gammaln(r + x) - gammaln(r) + r * np.log(alpha)
    a2 = gammaln(a + b) + gammaln(b + x) - gammaln(b) - gammaln(a + b + x)
    a3 = -(r + x) * np.log(alpha + T)

    pos = x > 0
    a4 = np.full_like(x, -np.inf, dtype=float)
    a4[pos] = (
        np.log(a) - np.log(b + x[pos] - 1.0)
        - (r + x[pos]) * np.log(alpha + tx[pos])
    )
    ll = a1 + a2 + np.logaddexp(a3, a4)
    val = -float(np.sum(ll))
    return val if np.isfinite(val) else 1e15


def fit_bgnbd(x, tx, T):
    best_res = None
    starts = [
        np.log([0.5, 4.0, 0.5, 2.0]),
        np.log([0.25, 3.0, 0.8, 2.5]),
        np.log([1.0, 8.0, 0.3, 1.5]),
        np.log([0.8, 6.0, 1.2, 3.5]),
    ]
    bounds = [(np.log(1e-4), np.log(200.0))] * 4
    for s in starts:
        res = minimize(bgnbd_neg_loglik, s, args=(x, tx, T), method="L-BFGS-B", bounds=bounds)
        if best_res is None or (np.isfinite(res.fun) and res.fun < best_res.fun):
            best_res = res
    r, alpha, a, b = np.exp(best_res.x)
    return {"r": float(r), "alpha": float(alpha), "a": float(a), "b": float(b), "ll": float(-best_res.fun), "converged": bool(best_res.success)}


def bgnbd_p_alive(params, x, tx, T):
    r, alpha, a, b = params["r"], params["alpha"], params["a"], params["b"]
    out = np.ones_like(x, dtype=float)
    pos = x > 0
    log_ratio = (
        np.log(a) - np.log(b + x[pos] - 1.0)
        + (r + x[pos]) * (np.log(alpha + T[pos]) - np.log(alpha + tx[pos]))
    )
    # 1 / (1 + exp(log_ratio)) stably
    out[pos] = np.where(log_ratio > 50, 0.0, 1.0 / (1.0 + np.exp(np.clip(log_ratio, -50, 50))))
    return out


def bgnbd_expected_purchases(params, x, tx, T, t_future: float):
    r, alpha, a, b = params["r"], params["alpha"], params["a"], params["b"]
    # Guard removable singularity at a == 1.0
    a_eff = a if abs(a - 1.0) > 1e-4 else (1.0 + 1e-4 if a >= 1.0 else 1.0 - 1e-4)
    z = t_future / (alpha + T + t_future)
    term_hyp = hyp2f1(r + x, b + x, a_eff + b + x - 1.0, z)
    num = ((a_eff + b + x - 1.0) / (a_eff - 1.0)) * (1.0 - np.power((alpha + T) / (alpha + T + t_future), r + x) * term_hyp)
    p_alive_denom = np.ones_like(x, dtype=float)
    pos = x > 0
    log_ratio = (
        np.log(a_eff) - np.log(b + x[pos] - 1.0)
        + (r + x[pos]) * (np.log(alpha + T[pos]) - np.log(alpha + tx[pos]))
    )
    p_alive_denom[pos] = 1.0 + np.exp(np.clip(log_ratio, -50, 50))
    return np.clip(num / p_alive_denom, 0.0, None)


# ============================================================
# Gamma-Gamma Monetary Model (Fader & Hardie 2013)
# ============================================================
def gg_neg_loglik(params, x, mx):
    p, q, v = np.exp(params)
    if q <= 1.01:
        return 1e15
    ll = (
        gammaln(p * x + q) - gammaln(p * x) - gammaln(q)
        + q * np.log(v) + (p * x - 1.0) * np.log(mx)
        + (p * x) * np.log(x) - (p * x + q) * np.log(v + x * mx)
    )
    val = -float(np.sum(ll))
    return val if np.isfinite(val) else 1e15


def fit_gamma_gamma(x, mx):
    # Note: restrict q > 1.02 so population mean p*v/(q-1) is strictly positive & finite
    best_res = None
    mean_mx = float(np.median(mx))
    starts = [
        np.log([2.0, 3.0, mean_mx]),
        np.log([1.0, 2.5, mean_mx * 0.8]),
        np.log([4.0, 4.0, mean_mx * 0.5]),
        np.log([0.8, 2.0, mean_mx * 1.5]),
    ]
    bounds = [
        (np.log(1e-2), np.log(50.0)),
        (np.log(1.02), np.log(50.0)),
        (np.log(1.0), np.log(1e5)),
    ]
    for s in starts:
        res = minimize(gg_neg_loglik, s, args=(x, mx), method="L-BFGS-B", bounds=bounds)
        if best_res is None or (np.isfinite(res.fun) and res.fun < best_res.fun):
            best_res = res
    p, q, v = np.exp(best_res.x)
    return {
        "p": float(p), "q": float(q), "v": float(v),
        "pop_mean_gbp": float(p * v / (q - 1.0)),
        "ll": float(-best_res.fun),
        "converged": bool(best_res.success),
    }


def gg_expected_avg_value(params, x, mx):
    p, q, v = params["p"], params["q"], params["v"]
    pop_mean = p * v / (q - 1.0)
    w = (p * x) / (p * x + q - 1.0)
    return w * mx + (1.0 - w) * pop_mean


def build_calibration_features(orders_cal, returns_cal, cust_days_cal, cal_end):
    # Daily purchase occasions per customer in calibration
    day_agg = cust_days_cal.groupby("customer_id").agg(
        first_day=("order_date", "min"),
        last_day=("order_date", "max"),
        n_days=("order_date", "nunique"),
        gross_rev_cal=("day_val_gbp", "sum"),
        avg_day_val_cal=("day_val_gbp", "mean"),
        max_day_val_cal=("day_val_gbp", "max"),
        total_qty_cal=("day_qty", "sum"),
        n_invoices_cal=("n_inv", "sum"),
        sum_daily_skus_cal=("n_skus", "sum"),
        q4_rev_cal=("q4_val", "sum"),
        is_uk=("is_uk", "first"),
    ).reset_index()

    cal_end_day = cal_end.normalize()
    day_agg["recency_cal_days"] = (cal_end_day - day_agg["last_day"]).dt.days.astype(float)
    day_agg["tenure_cal_days"] = (cal_end_day - day_agg["first_day"]).dt.days.astype(float)
    day_agg["x_bgnbd"] = (day_agg["n_days"] - 1).astype(float)
    day_agg["tx_weeks"] = ((day_agg["last_day"] - day_agg["first_day"]).dt.days / 7.0).astype(float)
    day_agg["T_weeks"] = np.maximum((cal_end_day - day_agg["first_day"]).dt.days / 7.0, 0.143)
    day_agg["freq_rate_per_30d"] = day_agg["n_days"] / np.maximum(day_agg["tenure_cal_days"], 14.0) * 30.0
    day_agg["avg_skus_per_day"] = day_agg["sum_daily_skus_cal"] / day_agg["n_days"]
    day_agg["q4_rev_share"] = np.where(day_agg["gross_rev_cal"] > 0, day_agg["q4_rev_cal"] / day_agg["gross_rev_cal"], 0.0)
    day_agg["is_repeat_cal"] = (day_agg["n_days"] >= 2).astype(int)

    # Inter-purchase gap stats in calibration
    c_sorted = cust_days_cal.sort_values(["customer_id", "order_date"]).copy()
    c_sorted["gap"] = c_sorted.groupby("customer_id")["order_date"].diff().dt.days
    gap_f = c_sorted.groupby("customer_id")["gap"].agg(
        avg_gap_cal="mean",
        std_gap_cal="std",
    ).reset_index()
    day_agg = day_agg.merge(gap_f, on="customer_id", how="left")
    day_agg["has_gap"] = day_agg["avg_gap_cal"].notna().astype(int)
    day_agg["avg_gap_cal"] = day_agg["avg_gap_cal"].fillna(day_agg["tenure_cal_days"])
    day_agg["cv_gap_cal"] = np.where(
        (day_agg["std_gap_cal"].notna()) & (day_agg["avg_gap_cal"] > 0),
        day_agg["std_gap_cal"] / day_agg["avg_gap_cal"],
        0.0,
    )

    # Calibration returns
    ret_f = returns_cal.groupby("customer_id").agg(
        n_cancel_cal=("invoice", "nunique"),
        ret_val_cal=("line_total", lambda s: -s.sum()),
    ).reset_index()
    day_agg = day_agg.merge(ret_f, on="customer_id", how="left")
    day_agg["n_cancel_cal"] = day_agg["n_cancel_cal"].fillna(0.0)
    day_agg["ret_val_cal"] = day_agg["ret_val_cal"].fillna(0.0)
    day_agg["net_rev_cal"] = day_agg["gross_rev_cal"] - day_agg["ret_val_cal"]
    day_agg["return_rate_cal_pct"] = np.where(
        day_agg["gross_rev_cal"] > 0,
        (day_agg["ret_val_cal"] / day_agg["gross_rev_cal"]).clip(0, 2.0) * 100.0,
        0.0,
    )
    return day_agg


def main() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    orders = pd.read_csv(DATA_DIR / "order_level.csv", parse_dates=["invoice_date"])
    customers_full = pd.read_csv(DATA_DIR / "customer_level.csv")
    returns_all = pd.read_csv(DATA_DIR / "returns_all_clean.csv.gz", parse_dates=["invoice_date"])
    returns_known = returns_all[returns_all["customer_id"].notna() & (returns_all["customer_id"].astype(str) != "")].copy()
    returns_known["customer_id"] = returns_known["customer_id"].astype(float).astype(int)
    orders["customer_id"] = orders["customer_id"].astype(int)
    customers_full["customer_id"] = customers_full["customer_id"].astype(int)

    orders["order_date"] = orders["invoice_date"].dt.normalize()
    orders["is_q4"] = orders["invoice_date"].dt.month.isin([10, 11, 12]).astype(int)
    orders["q4_val"] = orders["order_value_gbp"] * orders["is_q4"]

    max_date = orders["order_date"].max()
    cal_end_day = CAL_END.normalize()
    t_hold_days = int((max_date - cal_end_day).days)
    t_hold_weeks = t_hold_days / 7.0
    print(f"Calibration end: {cal_end_day.date()} | Holdout end: {max_date.date()} ({t_hold_days} days = {t_hold_weeks:.2f} weeks)")

    orders_cal = orders[orders["invoice_date"] <= CAL_END].copy()
    orders_hold = orders[orders["invoice_date"] > CAL_END].copy()
    returns_cal = returns_known[returns_known["invoice_date"] <= CAL_END].copy()

    # Daily purchase occasions in calibration and holdout
    cust_days_cal = (
        orders_cal.groupby(["customer_id", "order_date"], as_index=False)
        .agg(
            day_val_gbp=("order_value_gbp", "sum"),
            day_qty=("total_qty", "sum"),
            n_inv=("invoice", "nunique"),
            n_skus=("n_unique_skus", "sum"),
            q4_val=("q4_val", "sum"),
            is_uk=("is_uk", "first"),
        )
    )
    cust_days_hold = (
        orders_hold.groupby(["customer_id", "order_date"], as_index=False)
        .agg(hold_day_val=("order_value_gbp", "sum"))
    )
    hold_agg = cust_days_hold.groupby("customer_id").agg(
        actual_hold_days=("order_date", "nunique"),
        actual_hold_rev=("hold_day_val", "sum"),
    ).reset_index()

    cal_df = build_calibration_features(orders_cal, returns_cal, cust_days_cal, CAL_END)
    cal_df = cal_df.merge(hold_agg, on="customer_id", how="left")
    cal_df["actual_hold_days"] = cal_df["actual_hold_days"].fillna(0.0)
    cal_df["actual_hold_rev"] = cal_df["actual_hold_rev"].fillna(0.0)
    cal_df["bought_in_holdout"] = (cal_df["actual_hold_days"] >= 1).astype(int)

    # ------------------------------------------------------------
    # 1. BG/NBD + Gamma-Gamma CLV (Calibration -> Holdout Audit)
    # ------------------------------------------------------------
    x = cal_df["x_bgnbd"].values
    tx = cal_df["tx_weeks"].values
    T = cal_df["T_weeks"].values
    bg_params = fit_bgnbd(x, tx, T)
    print("\n=== BG/NBD FIT ===")
    print(bg_params)

    cal_df["p_alive"] = bgnbd_p_alive(bg_params, x, tx, T)
    cal_df["pred_hold_days_bgnbd"] = bgnbd_expected_purchases(bg_params, x, tx, T, t_hold_weeks)
    # Also predict forward 26 weeks (6 months)
    cal_df["pred_26w_days_bgnbd"] = bgnbd_expected_purchases(bg_params, x, tx, T, 26.0)

    # Naive run-rate baseline: (n_days / max(T_weeks, 4)) * t_hold_weeks
    cal_df["pred_hold_days_naive"] = (cal_df["n_days"] / np.maximum(cal_df["T_weeks"], 4.0)) * t_hold_weeks

    # Gamma-Gamma on calibration repeat buyers (x >= 1)
    rep_mask = (cal_df["x_bgnbd"] >= 1) & (cal_df["avg_day_val_cal"] > 0)
    rep_x = cal_df.loc[rep_mask, "x_bgnbd"].values
    rep_mx = cal_df.loc[rep_mask, "avg_day_val_cal"].values
    # Check frequency-monetary independence assumption
    fm_pearson_r, fm_pearson_p = pearsonr(rep_x, rep_mx)
    fm_spearman_r, fm_spearman_p = spearmanr(rep_x, rep_mx)
    gg_params = fit_gamma_gamma(rep_x, rep_mx)
    print("\n=== GAMMA-GAMMA FIT ===")
    print(gg_params)
    print(f"Freq-Monetary independence check: Pearson r={fm_pearson_r:.4f} (p={fm_pearson_p:.4g}), Spearman rho={fm_spearman_r:.4f} (p={fm_spearman_p:.4g})")

    # Predicted expected value per day (for x=0, Gamma-Gamma uses population mean)
    cal_df["pred_avg_val_gg"] = gg_expected_avg_value(gg_params, cal_df["x_bgnbd"].values, cal_df["avg_day_val_cal"].values)
    cal_df["pred_hold_rev_clv"] = cal_df["pred_hold_days_bgnbd"] * cal_df["pred_avg_val_gg"]
    cal_df["pred_hold_rev_naive"] = (cal_df["gross_rev_cal"] / np.maximum(cal_df["T_weeks"], 4.0)) * t_hold_weeks
    cal_df["pred_26w_rev_clv"] = cal_df["pred_26w_days_bgnbd"] * cal_df["pred_avg_val_gg"]

    # Holdout validation metrics
    act_d = cal_df["actual_hold_days"].values
    pred_d = cal_df["pred_hold_days_bgnbd"].values
    naive_d = cal_df["pred_hold_days_naive"].values
    act_r = cal_df["actual_hold_rev"].values
    pred_r = cal_df["pred_hold_rev_clv"].values
    naive_r = cal_df["pred_hold_rev_naive"].values

    def metrics_block(y_true, y_pred):
        rho, _ = spearmanr(y_true, y_pred)
        return {
            "actual_total": round(float(y_true.sum()), 2),
            "pred_total": round(float(y_pred.sum()), 2),
            "agg_bias_pct": round(float((y_pred.sum() - y_true.sum()) / y_true.sum() * 100), 2) if y_true.sum() > 0 else 0.0,
            "mae": round(float(np.mean(np.abs(y_true - y_pred))), 3),
            "rmse": round(float(np.sqrt(np.mean((y_true - y_pred) ** 2))), 3),
            "spearman_rho": round(float(rho), 4),
        }

    clv_audit = {
        "cal_customers": int(len(cal_df)),
        "holdout_days": t_hold_days,
        "holdout_weeks": round(t_hold_weeks, 2),
        "actual_holdout_buyers": int(cal_df["bought_in_holdout"].sum()),
        "actual_holdout_reorder_rate_pct": round(float(cal_df["bought_in_holdout"].mean() * 100), 2),
        "bgnbd_params": bg_params,
        "gg_params": gg_params,
        "freq_monetary_pearson_r": round(float(fm_pearson_r), 4),
        "freq_monetary_pearson_p": round(float(fm_pearson_p), 4),
        "freq_monetary_spearman_rho": round(float(fm_spearman_r), 4),
        "freq_monetary_spearman_p": round(float(fm_spearman_p), 4),
        "orders_bgnbd": metrics_block(act_d, pred_d),
        "orders_naive_runrate": metrics_block(act_d, naive_d),
        "revenue_clv": metrics_block(act_r, pred_r),
        "revenue_naive_runrate": metrics_block(act_r, naive_r),
    }

    # Frequency-bin calibration table (BG/NBD vs Actual vs Naive)
    def x_bin(v):
        if v == 0:
            return "0 (One-time)"
        elif v == 1:
            return "1 repeat"
        elif v == 2:
            return "2 repeats"
        elif v <= 4:
            return "3-4 repeats"
        elif v <= 9:
            return "5-9 repeats"
        else:
            return "10+ repeats"

    cal_df["x_bin"] = cal_df["x_bgnbd"].map(x_bin)
    order_bins = ["0 (One-time)", "1 repeat", "2 repeats", "3-4 repeats", "5-9 repeats", "10+ repeats"]
    cal_by_freq = (
        cal_df.groupby("x_bin")
        .agg(
            n_customers=("customer_id", "count"),
            avg_p_alive=("p_alive", "mean"),
            actual_reorder_pct=("bought_in_holdout", lambda s: s.mean() * 100),
            actual_avg_orders=("actual_hold_days", "mean"),
            pred_avg_orders_bgnbd=("pred_hold_days_bgnbd", "mean"),
            pred_avg_orders_naive=("pred_hold_days_naive", "mean"),
            actual_total_rev=("actual_hold_rev", "sum"),
            pred_total_rev_clv=("pred_hold_rev_clv", "sum"),
        )
        .reindex(order_bins)
        .reset_index()
    )
    cal_by_freq.to_csv(TABLES_DIR / "03_clv_calibration_by_freq.csv", index=False)

    # Also fit BG/NBD + Gamma-Gamma on FULL 2-year dataset for live forward 6-month scoring
    cust_days_full = (
        orders.groupby(["customer_id", "order_date"], as_index=False)
        .agg(day_val_gbp=("order_value_gbp", "sum"))
    )
    full_bg = cust_days_full.groupby("customer_id").agg(
        first_day=("order_date", "min"),
        last_day=("order_date", "max"),
        n_days=("order_date", "nunique"),
        avg_day_val=("day_val_gbp", "mean"),
    ).reset_index()
    full_bg["x"] = (full_bg["n_days"] - 1).astype(float)
    full_bg["tx_weeks"] = ((full_bg["last_day"] - full_bg["first_day"]).dt.days / 7.0).astype(float)
    full_bg["T_weeks"] = np.maximum((max_date - full_bg["first_day"]).dt.days / 7.0, 0.143)
    bg_full_params = fit_bgnbd(full_bg["x"].values, full_bg["tx_weeks"].values, full_bg["T_weeks"].values)
    rep_f = full_bg[(full_bg["x"] >= 1) & (full_bg["avg_day_val"] > 0)]
    gg_full_params = fit_gamma_gamma(rep_f["x"].values, rep_f["avg_day_val"].values)
    full_bg["p_alive_full"] = bgnbd_p_alive(bg_full_params, full_bg["x"].values, full_bg["tx_weeks"].values, full_bg["T_weeks"].values)
    full_bg["pred_next6m_orders"] = bgnbd_expected_purchases(bg_full_params, full_bg["x"].values, full_bg["tx_weeks"].values, full_bg["T_weeks"].values, 26.0)
    full_bg["pred_next6m_rev"] = full_bg["pred_next6m_orders"] * gg_expected_avg_value(gg_full_params, full_bg["x"].values, full_bg["avg_day_val"].values)
    clv_audit["full_2yr_bgnbd_params"] = bg_full_params
    clv_audit["full_2yr_gg_params"] = gg_full_params
    clv_audit["full_pred_next6m_total_rev_gbp_m"] = round(float(full_bg["pred_next6m_rev"].sum() / 1e6), 2)

    # ------------------------------------------------------------
    # 2. K-Means RFM + Behavioral Segmentation (Full Customer Base)
    # ------------------------------------------------------------
    seg_df = customers_full.merge(
        full_bg[["customer_id", "n_days", "p_alive_full", "pred_next6m_orders", "pred_next6m_rev"]],
        on="customer_id", how="left"
    )
    seg_feat = pd.DataFrame({
        "recency": np.log1p(seg_df["recency_days"].clip(0)),
        "frequency": np.log1p(seg_df["n_days"].clip(1)),
        "monetary": np.log1p(seg_df["net_rev_gbp"].clip(0)),
        "aov": np.log1p(seg_df["avg_order_value_gbp"].clip(0)),
        "return_rate": seg_df["return_rate_pct"].clip(0, 100),
    })
    # Winsorize at 1st/99th percentile before z-scoring
    for c in seg_feat.columns:
        lo, hi = seg_feat[c].quantile([0.01, 0.99])
        seg_feat[c] = seg_feat[c].clip(lo, hi)
    X_seg = StandardScaler().fit_transform(seg_feat)

    k_rows = []
    labels_by_k = {}
    for k in range(2, 9):
        km = KMeans(n_clusters=k, n_init=25, random_state=42)
        lab = km.fit_predict(X_seg)
        labels_by_k[k] = lab
        sil = float(silhouette_score(X_seg, lab))
        ch = float(calinski_harabasz_score(X_seg, lab))
        ward_lab = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X_seg)
        ari = float(adjusted_rand_score(lab, ward_lab))
        min_share = float(pd.Series(lab).value_counts(normalize=True).min() * 100)
        k_rows.append({
            "k": k, "inertia": round(float(km.inertia_), 1),
            "silhouette": round(sil, 4), "calinski_harabasz": round(ch, 1),
            "ari_vs_ward": round(ari, 4), "min_cluster_pct": round(min_share, 2),
        })
    k_df = pd.DataFrame(k_rows)
    k_df.to_csv(TABLES_DIR / "03_kmeans_sweep.csv", index=False)

    # Choose k=5 for crisp operational separation (or k=4 if min_cluster_pct < 3%)
    chosen_k = 5 if float(k_df.loc[k_df["k"] == 5, "min_cluster_pct"].iloc[0]) >= 3.0 else 4
    seg_df["cluster_id"] = labels_by_k[chosen_k]

    # Profile raw clusters and assign clear descriptive business labels deterministically
    prof = seg_df.groupby("cluster_id").agg(
        n_customers=("customer_id", "count"),
        median_recency=("recency_days", "median"),
        median_days=("n_days", "median"),
        median_net_rev=("net_rev_gbp", "median"),
        mean_return_rate=("return_rate_pct", "mean"),
        mean_p_alive=("p_alive_full", "mean"),
    ).reset_index()

    # Label heuristically by centroid ranks (ensures unique, faithful names!)
    name_map = {}
    used = set()
    # Highest return rate cluster if notably above average (> 8%)
    hi_ret_row = prof.sort_values("mean_return_rate", ascending=False).iloc[0]
    if hi_ret_row["mean_return_rate"] >= 8.0:
        name_map[int(hi_ret_row["cluster_id"])] = "Return-Heavy Accounts"
        used.add(int(hi_ret_row["cluster_id"]))

    rem = prof[~prof["cluster_id"].isin(used)].copy()
    # Champions / VIPs: highest monetary & frequency
    vip_id = int(rem.sort_values(["median_net_rev", "median_days"], ascending=False).iloc[0]["cluster_id"])
    name_map[vip_id] = "Champions & VIP Buyers"
    used.add(vip_id)

    rem = prof[~prof["cluster_id"].isin(used)].copy()
    # Dormant / Lost: highest recency
    lost_id = int(rem.sort_values("median_recency", ascending=False).iloc[0]["cluster_id"])
    name_map[lost_id] = "Dormant / One-Time"
    used.add(lost_id)

    rem = prof[~prof["cluster_id"].isin(used)].copy()
    if len(rem) == 2:
        # Compare median_net_rev vs median_recency: older higher-value -> At-Risk High-Value; newer smaller -> Regular Active
        r_sorted = rem.sort_values("median_net_rev", ascending=False)
        id_hi = int(r_sorted.iloc[0]["cluster_id"])
        id_lo = int(r_sorted.iloc[1]["cluster_id"])
        if r_sorted.iloc[0]["median_recency"] > r_sorted.iloc[1]["median_recency"]:
            name_map[id_hi] = "Lapsed Mid-Value Buyers"
            name_map[id_lo] = "Steady / Recent Active"
        else:
            name_map[id_hi] = "Growing Loyal Buyers"
            name_map[id_lo] = "Lapsed Mid-Value Buyers"
    elif len(rem) == 1:
        name_map[int(rem.iloc[0]["cluster_id"])] = "Steady / Recent Active"

    seg_df["segment_name"] = seg_df["cluster_id"].map(name_map)
    seg_summary = seg_df.groupby("segment_name", as_index=False).agg(
        n_customers=("customer_id", "count"),
        median_recency_days=("recency_days", "median"),
        median_order_days=("n_days", "median"),
        median_orders=("n_orders", "median"),
        median_net_rev_gbp=("net_rev_gbp", "median"),
        total_net_rev_gbp=("net_rev_gbp", "sum"),
        mean_aov_gbp=("avg_order_value_gbp", "mean"),
        mean_return_rate_pct=("return_rate_pct", "mean"),
        mean_p_alive=("p_alive_full", "mean"),
        pred_next6m_rev_gbp=("pred_next6m_rev", "sum"),
        uk_share_pct=("is_uk", lambda s: s.mean() * 100),
    )
    seg_summary["cust_share_pct"] = (seg_summary["n_customers"] / len(seg_df) * 100).round(2)
    seg_summary["rev_share_pct"] = (seg_summary["total_net_rev_gbp"] / seg_summary["total_net_rev_gbp"].sum() * 100).round(2)
    seg_summary = seg_summary.sort_values("total_net_rev_gbp", ascending=False).reset_index(drop=True)
    seg_summary.to_csv(TABLES_DIR / "03_segment_profiles.csv", index=False)

    # Save customer-level scored file (compact columns for dashboard sampling / downstream)
    seg_df[[
        "customer_id", "country", "is_uk", "recency_days", "n_days", "n_orders",
        "gross_rev_gbp", "net_rev_gbp", "avg_order_value_gbp", "return_rate_pct",
        "p_alive_full", "pred_next6m_orders", "pred_next6m_rev", "segment_name",
    ]].to_csv(DATA_DIR / "customer_scored_full.csv", index=False)

    # ------------------------------------------------------------
    # 3. Repeat-Purchase Propensity ML Bake-Off (5-Fold Out-of-Fold)
    # ------------------------------------------------------------
    feat_cols = [
        "recency_cal_days", "tenure_cal_days", "n_days", "n_invoices_cal",
        "freq_rate_per_30d", "gross_rev_cal", "net_rev_cal", "avg_day_val_cal",
        "max_day_val_cal", "total_qty_cal", "sum_daily_skus_cal", "avg_skus_per_day",
        "return_rate_cal_pct", "n_cancel_cal", "is_uk", "avg_gap_cal", "cv_gap_cal",
        "q4_rev_share", "is_repeat_cal", "has_gap",
    ]
    X_ml = cal_df[feat_cols].copy().replace([np.inf, -np.inf], np.nan).fillna(0.0)
    # Log-transform skewed monetary/qty features inside a clean copy for linear stability
    X_ml_log = X_ml.copy()
    for c in ["gross_rev_cal", "avg_day_val_cal", "max_day_val_cal", "total_qty_cal", "sum_daily_skus_cal", "n_days", "n_invoices_cal"]:
        X_ml_log[c] = np.log1p(X_ml_log[c].clip(0))
    X_ml_log["net_rev_cal"] = np.sign(X_ml_log["net_rev_cal"]) * np.log1p(np.abs(X_ml_log["net_rev_cal"]))
    y_ml = cal_df["bought_in_holdout"].values

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000)),
        ]),
        "Random Forest": RandomForestClassifier(
            n_estimators=400, max_depth=8, min_samples_leaf=20, random_state=42, n_jobs=-1
        ),
        "Gradient Boosting (HistGBM)": HistGradientBoostingClassifier(
            max_depth=4, learning_rate=0.05, max_iter=200, min_samples_leaf=30, random_state=42
        ),
    }

    oof_preds = {}
    ml_rows = []
    roc_data = {}
    calib_data = {}

    for name, model in models.items():
        oof = np.zeros(len(y_ml), dtype=float)
        X_use = X_ml_log if "Logistic" in name else X_ml
        for tr_idx, va_idx in skf.split(X_use, y_ml):
            model.fit(X_use.iloc[tr_idx], y_ml[tr_idx])
            oof[va_idx] = model.predict_proba(X_use.iloc[va_idx])[:, 1]
        oof_preds[name] = oof

        auc = roc_auc_score(y_ml, oof)
        ap = average_precision_score(y_ml, oof)
        brier = brier_score_loss(y_ml, oof)
        ll = log_loss(y_ml, np.clip(oof, 1e-6, 1 - 1e-6))

        order_idx = np.argsort(-oof)
        k10 = int(round(0.10 * len(y_ml)))
        k20 = int(round(0.20 * len(y_ml)))
        base_rate = float(y_ml.mean())
        cap10 = float(y_ml[order_idx[:k10]].sum() / y_ml.sum() * 100)
        cap20 = float(y_ml[order_idx[:k20]].sum() / y_ml.sum() * 100)
        lift10 = float(y_ml[order_idx[:k10]].mean() / base_rate)
        lift20 = float(y_ml[order_idx[:k20]].mean() / base_rate)

        ml_rows.append({
            "model": name,
            "roc_auc": round(auc, 4),
            "pr_auc": round(ap, 4),
            "brier_score": round(brier, 4),
            "log_loss": round(ll, 4),
            "top10_capture_pct": round(cap10, 2),
            "top20_capture_pct": round(cap20, 2),
            "top10_lift": round(lift10, 2),
            "top20_lift": round(lift20, 2),
        })

        fpr, tpr, _ = roc_curve(y_ml, oof)
        # Downsample ROC curve to ~80 points for clean JSON embedding
        sel = np.linspace(0, len(fpr) - 1, min(80, len(fpr))).astype(int)
        roc_data[name] = [{"fpr": round(float(fpr[i]), 4), "tpr": round(float(tpr[i]), 4)} for i in sel]

        # 10-bin calibration curve (quantile bins)
        q_bins = pd.qcut(oof, q=10, labels=False, duplicates="drop")
        cb = pd.DataFrame({"y": y_ml, "p": oof, "bin": q_bins}).groupby("bin").agg(
            mean_pred=("p", "mean"), actual_rate=("y", "mean"), n=("y", "count")
        )
        calib_data[name] = [
            {"mean_pred": round(float(r.mean_pred), 4), "actual_rate": round(float(r.actual_rate), 4), "n": int(r.n)}
            for r in cb.itertuples()
        ]

    # Add BG/NBD expected-purchases ranking as an unsupervised generative benchmark
    bg_score = 1.0 - np.exp(-cal_df["pred_hold_days_bgnbd"].values)
    # Note: simple Poisson-approx probability from BG/NBD expected orders for AUC/Lift comparison
    bg_auc = roc_auc_score(y_ml, bg_score)
    bg_ap = average_precision_score(y_ml, bg_score)
    bg_brier = brier_score_loss(y_ml, np.clip(bg_score, 0, 1))
    bg_ll = log_loss(y_ml, np.clip(bg_score, 1e-6, 1 - 1e-6))
    ord_bg = np.argsort(-bg_score)
    k10 = int(round(0.10 * len(y_ml)))
    k20 = int(round(0.20 * len(y_ml)))
    base_rate = float(y_ml.mean())
    ml_rows.append({
        "model": "BG/NBD (Unsupervised Baseline)",
        "roc_auc": round(bg_auc, 4),
        "pr_auc": round(bg_ap, 4),
        "brier_score": round(bg_brier, 4),
        "log_loss": round(bg_ll, 4),
        "top10_capture_pct": round(float(y_ml[ord_bg[:k10]].sum() / y_ml.sum() * 100), 2),
        "top20_capture_pct": round(float(y_ml[ord_bg[:k20]].sum() / y_ml.sum() * 100), 2),
        "top10_lift": round(float(y_ml[ord_bg[:k10]].mean() / base_rate), 2),
        "top20_lift": round(float(y_ml[ord_bg[:k20]].mean() / base_rate), 2),
    })
    fpr_b, tpr_b, _ = roc_curve(y_ml, bg_score)
    sel_b = np.linspace(0, len(fpr_b) - 1, min(80, len(fpr_b))).astype(int)
    roc_data["BG/NBD (Unsupervised Baseline)"] = [{"fpr": round(float(fpr_b[i]), 4), "tpr": round(float(tpr_b[i]), 4)} for i in sel_b]

    ml_df = pd.DataFrame(ml_rows).sort_values("roc_auc", ascending=False).reset_index(drop=True)
    ml_df.to_csv(TABLES_DIR / "03_ml_model_comparison.csv", index=False)

    # Decile lift table for best ML model
    best_ml_name = ml_df[~ml_df["model"].str.contains("BG/NBD")].iloc[0]["model"]
    best_oof = oof_preds[best_ml_name]
    dec_df = pd.DataFrame({
        "prob": best_oof,
        "actual": y_ml,
        "actual_hold_rev": cal_df["actual_hold_rev"].values,
    }).sort_values("prob", ascending=False).reset_index(drop=True)
    dec_df["decile"] = pd.qcut(dec_df.index, q=10, labels=list(range(1, 11)))
    lift_tbl = dec_df.groupby("decile", observed=False).agg(
        n_customers=("actual", "count"),
        avg_pred_prob_pct=("prob", lambda s: s.mean() * 100),
        actual_reorder_pct=("actual", lambda s: s.mean() * 100),
        actual_buyers=("actual", "sum"),
        actual_hold_rev_gbp=("actual_hold_rev", "sum"),
    ).reset_index()
    lift_tbl["decile"] = lift_tbl["decile"].astype(int)
    lift_tbl["lift_vs_avg"] = (lift_tbl["actual_reorder_pct"] / (base_rate * 100)).round(2)
    lift_tbl["cum_buyers_capture_pct"] = (lift_tbl["actual_buyers"].cumsum() / lift_tbl["actual_buyers"].sum() * 100).round(2)
    lift_tbl["cum_rev_capture_pct"] = (lift_tbl["actual_hold_rev_gbp"].cumsum() / lift_tbl["actual_hold_rev_gbp"].sum() * 100).round(2)
    lift_tbl.to_csv(TABLES_DIR / "03_ml_decile_lift.csv", index=False)

    # Permutation feature importance on HistGradientBoosting (or best ML model) on full cal sample (quick diagnostic)
    gb_full = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, max_iter=200, min_samples_leaf=30, random_state=42)
    gb_full.fit(X_ml, y_ml)
    pi = permutation_importance(gb_full, X_ml, y_ml, scoring="roc_auc", n_repeats=8, random_state=42)
    imp_df = pd.DataFrame({
        "feature": feat_cols,
        "importance_mean": pi.importances_mean.round(4),
        "importance_std": pi.importances_std.round(4),
    }).sort_values("importance_mean", ascending=False).reset_index(drop=True)
    imp_df.to_csv(TABLES_DIR / "03_feature_importance.csv", index=False)

    # Save ROC + calibration curves JSON for offline SVG rendering
    (TABLES_DIR / "03_roc_and_calib.json").write_text(
        json.dumps({"best_ml_model": best_ml_name, "roc": roc_data, "calibration": calib_data}, indent=2),
        encoding="utf-8",
    )

    # ------------------------------------------------------------
    # 4. Win-Back A/B Experiment Power & Illustrative ROI Table
    # ------------------------------------------------------------
    # Target pools: (1) Narrow P(alive) repeat band, (2) Broader calibration lapsed-repeat (>=90d recency & repeat), (3) Blanket
    at_risk_pool = cal_df[(cal_df["p_alive"] >= 0.30) & (cal_df["p_alive"] <= 0.75) & (cal_df["x_bgnbd"] >= 1)].copy()
    lapsed_rep_pool = cal_df[(cal_df["recency_cal_days"] >= 90) & (cal_df["x_bgnbd"] >= 1)].copy()
    p0_risk = float(at_risk_pool["bought_in_holdout"].mean())
    p95_risk_rev = float(at_risk_pool.loc[at_risk_pool["bought_in_holdout"] == 1, "actual_hold_rev"].quantile(0.95))
    avg_rev_win_risk = float(at_risk_pool.loc[at_risk_pool["bought_in_holdout"] == 1, "actual_hold_rev"].clip(upper=p95_risk_rev).mean())

    p0_lapsed = float(lapsed_rep_pool["bought_in_holdout"].mean())
    p95_lap_rev = float(lapsed_rep_pool.loc[lapsed_rep_pool["bought_in_holdout"] == 1, "actual_hold_rev"].quantile(0.95))
    avg_rev_win_lap = float(lapsed_rep_pool.loc[lapsed_rep_pool["bought_in_holdout"] == 1, "actual_hold_rev"].clip(upper=p95_lap_rev).mean())

    p0_all = float(cal_df["bought_in_holdout"].mean())
    p95_all_rev = float(cal_df.loc[cal_df["bought_in_holdout"] == 1, "actual_hold_rev"].quantile(0.95))
    avg_rev_win_all = float(cal_df.loc[cal_df["bought_in_holdout"] == 1, "actual_hold_rev"].clip(upper=p95_all_rev).mean())

    def two_prop_mde(p0, n_per_arm, alpha=0.05, power=0.80):
        z = norm.ppf(1 - alpha / 2) + norm.ppf(power)
        return float(z * np.sqrt(2 * p0 * (1 - p0) / n_per_arm))

    ab_rows = []
    # 50/50 split test sizes
    for label, pool_n, p0, avg_rev in [
        ("Narrow At-Risk (0.30 <= P(alive) <= 0.75, repeat)", len(at_risk_pool), p0_risk, avg_rev_win_risk),
        ("Lapsed Repeat (90+ days inactive, repeat)", len(lapsed_rep_pool), p0_lapsed, avg_rev_win_lap),
        ("Blanket All Calibration Customers", len(cal_df), p0_all, avg_rev_win_all),
    ]:
        n_arm = pool_n // 2
        mde_pp = two_prop_mde(p0, n_arm) * 100
        for margin_pct in [30, 40, 50]:
            for lift_pp in [3.0, 5.0]:
                # Illustrative £3/customer contact + incentive cost
                cost_per_cust = 3.0
                inc_orders = pool_n * (lift_pp / 100.0)
                inc_rev = inc_orders * avg_rev
                inc_gp = inc_rev * (margin_pct / 100.0)
                total_cost = pool_n * cost_per_cust
                net_profit = inc_gp - total_cost
                roi_pct = (net_profit / total_cost) * 100 if total_cost > 0 else 0
                ab_rows.append({
                    "strategy": label,
                    "pool_customers": pool_n,
                    "n_per_arm": n_arm,
                    "baseline_reorder_pct": round(p0 * 100, 1),
                    "mde_80pct_pp": round(mde_pp, 2),
                    "avg_rev_per_buyer_p95cap_gbp": round(avg_rev, 0),
                    "illustrative_margin_pct": margin_pct,
                    "assumed_lift_pp": lift_pp,
                    "cost_per_cust_gbp": cost_per_cust,
                    "total_cost_gbp": round(total_cost, 0),
                    "incremental_gp_gbp": round(inc_gp, 0),
                    "net_profit_gbp": round(net_profit, 0),
                    "roi_pct": round(roi_pct, 1),
                })
    ab_df = pd.DataFrame(ab_rows)
    ab_df.to_csv(TABLES_DIR / "03_ab_winback_roi.csv", index=False)

    # Save audit summary
    clv_audit["chosen_k"] = chosen_k
    clv_audit["chosen_k_silhouette"] = float(k_df.loc[k_df["k"] == chosen_k, "silhouette"].iloc[0])
    clv_audit["chosen_k_ari_ward"] = float(k_df.loc[k_df["k"] == chosen_k, "ari_vs_ward"].iloc[0])
    clv_audit["best_ml_model"] = best_ml_name
    clv_audit["at_risk_pool_n"] = int(len(at_risk_pool))
    clv_audit["at_risk_baseline_reorder_pct"] = round(p0_risk * 100, 2)
    clv_audit["at_risk_avg_rev_p95cap_gbp"] = round(avg_rev_win_risk, 2)
    clv_audit["at_risk_mde_pp"] = round(two_prop_mde(p0_risk, len(at_risk_pool) // 2) * 100, 2)
    clv_audit["lapsed_rep_pool_n"] = int(len(lapsed_rep_pool))
    clv_audit["lapsed_rep_baseline_reorder_pct"] = round(p0_lapsed * 100, 2)
    clv_audit["lapsed_rep_avg_rev_p95cap_gbp"] = round(avg_rev_win_lap, 2)
    clv_audit["lapsed_rep_mde_pp"] = round(two_prop_mde(p0_lapsed, len(lapsed_rep_pool) // 2) * 100, 2)
    (TABLES_DIR / "03_clv_ml_audit.json").write_text(json.dumps(clv_audit, indent=2), encoding="utf-8")

    # Save calibration predictions for diagnostics plots
    cal_df[[
        "customer_id", "x_bgnbd", "p_alive", "pred_hold_days_bgnbd", "actual_hold_days",
        "pred_hold_rev_clv", "actual_hold_rev", "bought_in_holdout",
    ]].assign(best_ml_prob=best_oof).to_csv(DATA_DIR / "calibration_holdout_scored.csv", index=False)

    print("\n=== CLV HOLDOUT VALIDATION ===")
    print("  BG/NBD orders:", clv_audit["orders_bgnbd"])
    print("  Naive orders:", clv_audit["orders_naive_runrate"])
    print("  CLV revenue:", clv_audit["revenue_clv"])
    print("  Naive revenue:", clv_audit["revenue_naive_runrate"])
    print("\n=== K-MEANS SWEEP ===")
    print(k_df.to_string(index=False))
    print(f"\n=== SEGMENTS (k={chosen_k}) ===")
    print(seg_summary[["segment_name", "n_customers", "cust_share_pct", "rev_share_pct", "median_recency_days", "median_order_days", "mean_return_rate_pct", "mean_p_alive"]].to_string(index=False))
    print("\n=== ML BAKE-OFF (5-Fold OOF on Holdout Target) ===")
    print(ml_df.to_string(index=False))
    print("\n=== TOP 8 FEATURES (Permutation Importance) ===")
    print(imp_df.head(8).to_string(index=False))
    print("\n=== DECILE LIFT ===")
    print(lift_tbl.to_string(index=False))


if __name__ == "__main__":
    main()

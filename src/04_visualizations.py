"""
04_visualizations.py
Generates 8 crisp, publication-grade 300-DPI PNG figures for Project 3
(UCI Online Retail II, Dec 2009 to Dec 2011). Uses editorial light theme
palette matching Projects 1 & 2, and avoids Unicode arrows missing in Helvetica Neue.
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from matplotlib.colors import LinearSegmentedColormap

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "outputs" / "data"
TABLES_DIR = BASE_DIR / "outputs" / "tables"
FIG_DIR = BASE_DIR / "outputs" / "figures"

NAVY = "#1B365D"
TEAL = "#0F766E"
AMBER = "#D97706"
CORAL = "#C2410C"
SLATE = "#64748B"
LIGHT = "#CBD5E1"

plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
    "axes.edgecolor": LIGHT,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.facecolor": "white",
    "figure.facecolor": "white",
})


def fig1_cleaning_and_revenue_trends() -> None:
    mo = pd.read_csv(DATA_DIR / "monthly_summary.csv")
    wf = pd.read_csv(TABLES_DIR / "01_cleaning_waterfall.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.2), gridspec_kw={"width_ratios": [1.22, 1.0]})

    x = np.arange(len(mo))
    known_m = mo["net_known_gbp"] / 1e6
    guest_m = mo["guest_gbp"] / 1e6
    # Show full months solid, partial 2011-12 hatched
    ax1.bar(x[:-1], known_m[:-1], color=NAVY, width=0.72, label="Identified Customers (Net GBP)")
    ax1.bar(x[:-1], guest_m[:-1], bottom=known_m[:-1], color=AMBER, width=0.72, alpha=0.88, label="Anonymous / Guest Sales (GBP)")
    ax1.bar(x[-1:], known_m[-1:], color=NAVY, width=0.72, alpha=0.42, hatch="//", edgecolor=NAVY, label="Partial Dec 2011 (1 to 9 Dec)")
    ax1.bar(x[-1:], guest_m[-1:], bottom=known_m[-1:], color=AMBER, width=0.72, alpha=0.42, hatch="//", edgecolor=AMBER)

    # Mark calibration cut (2011-05 is index 17)
    ax1.axvline(17.5, color=CORAL, linestyle="--", linewidth=1.3)
    ax1.text(17.2, 1.48, "Holdout split\nJun to Dec 2011", ha="right", fontsize=7.8, fontweight="bold", color=CORAL)

    tick_idx = [0, 3, 6, 9, 11, 14, 17, 20, 23, 24]
    tick_lbl = [mo["year_month"].iloc[i] for i in tick_idx]
    ax1.set_xticks(tick_idx)
    ax1.set_xticklabels(tick_lbl, rotation=28, ha="right", fontsize=7.8)
    ax1.set_ylabel("Monthly Revenue (GBP Millions)", fontsize=9.5)
    ax1.set_ylim(0, 1.68)
    ax1.set_title("A. Monthly Revenue Mix & Q4 Holiday Spikes", fontsize=11.0, fontweight="bold", loc="left", pad=8)
    ax1.legend(loc="upper left", frameon=False, fontsize=7.9)
    ax1.grid(axis="y", linestyle="--", alpha=0.3)

    # Right: Row-cleaning audit waterfall (compact horizontal bar breakdown)
    labels = [
        "Raw Combined Sheets",
        "Exact Duplicates\n(incl. Dec 2010 overlap)",
        "Non-Product SKUs\n(POST/M/fees)",
        "Zero / Neg. Price\nWrite-Offs",
        "Returns Ledger\n(C-invoices, 7,405)",
        "Anonymous / Guest\n(no Customer ID)",
        "Known-Customer\nCLV/Cohort Base",
    ]
    vals = [
        wf.loc[0, "rows"],
        wf.loc[1, "rows"],
        wf.loc[2, "rows"],
        wf.loc[3, "rows"],
        wf.loc[4, "rows"],
        wf.loc[6, "rows"],
        wf.loc[7, "rows"],
    ]
    colors = [SLATE, CORAL, AMBER, AMBER, CORAL, AMBER, TEAL]
    y = np.arange(len(labels))[::-1]
    bars = ax2.barh(y, [v / 1e3 for v in vals], color=colors, height=0.62, alpha=0.92)
    ax2.set_yticks(y)
    ax2.set_yticklabels(labels, fontsize=8.0)
    ax2.set_xlabel("Transaction Line Items (Thousands)", fontsize=9.5)
    ax2.set_xlim(0, 1320)
    for bar, v in zip(bars, vals):
        ax2.text(bar.get_width() + 18, bar.get_y() + bar.get_height() / 2, f"{v:,.0f}", va="center", fontsize=8.0, fontweight="bold", color="#1e293b")
    ax2.set_title("B. Auditable Line-Item Cleaning Pipeline", fontsize=11.0, fontweight="bold", loc="left", pad=8)
    ax2.grid(axis="x", linestyle="--", alpha=0.3)

    fig.suptitle("UCI Online Retail II (Dec 2009 to Dec 2011): 1.07M Rows Cleaned to GBP 18.93M Net Product Sales", fontsize=12.6, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig1_cleaning_and_revenue_trends.png", bbox_inches="tight")
    plt.close(fig)


def fig2_pareto_and_buyer_economics() -> None:
    lorenz = pd.read_csv(TABLES_DIR / "02_lorenz_curve.csv")
    econ = pd.read_csv(TABLES_DIR / "02_buyer_type_economics.csv")
    summary = json.loads((TABLES_DIR / "02_summary_metrics.json").read_text(encoding="utf-8"))
    freq = econ[econ["dimension"] == "Order frequency"].copy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.2))

    # Left: Lorenz curve (cumulative lowest to highest)
    ax1.plot([0, 100], [0, 100], color=SLATE, linestyle="--", linewidth=1.2, label="Perfect Equality Line")
    ax1.plot(lorenz["cum_cust_pct"], lorenz["cum_rev_pct"], color=NAVY, linewidth=2.6, label=f"Net Revenue Curve (Gini = {summary['gini_net']:.3f})")
    ax1.fill_between(lorenz["cum_cust_pct"], lorenz["cum_rev_pct"], lorenz["cum_cust_pct"], color=NAVY, alpha=0.10)

    # Annotate Top 20% and Top 10%
    p80 = float(lorenz.loc[lorenz["cum_cust_pct"] == 80, "cum_rev_pct"].iloc[0])
    p90 = float(lorenz.loc[lorenz["cum_cust_pct"] == 90, "cum_rev_pct"].iloc[0])
    p99 = float(lorenz.loc[lorenz["cum_cust_pct"] == 99, "cum_rev_pct"].iloc[0])
    ax1.scatter([80, 90, 99], [p80, p90, p99], color=CORAL, zorder=5, s=42)
    ax1.annotate(f"Top 20% = {100-p80:.1f}%\nof net revenue", xy=(80, p80), xytext=(48, 34), arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.0), fontsize=8.2, fontweight="bold", color=CORAL)
    ax1.annotate(f"Top 10% = {100-p90:.1f}%", xy=(90, p90), xytext=(52, 50), arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.0), fontsize=8.0, color=CORAL)
    ax1.annotate(f"Top 1% (59)\n= {summary['top1_net_rev_pct']:.1f}%", xy=(99, p99), xytext=(63, 73), arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.0), fontsize=8.0, fontweight="bold", color=NAVY)
    ax1.set_xlabel("Cumulative Share of Customers (Lowest to Highest Spend, %)", fontsize=9.2)
    ax1.set_ylabel("Cumulative Share of Net Revenue (%)", fontsize=9.2)
    ax1.set_xlim(0, 100)
    ax1.set_ylim(0, 100)
    ax1.xaxis.set_major_formatter(mtick.PercentFormatter())
    ax1.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax1.set_title("A. Lorenz Curve: Extreme Customer Concentration", fontsize=11.0, fontweight="bold", loc="left", pad=8)
    ax1.legend(loc="upper left", frameon=False, fontsize=8.3)
    ax1.grid(linestyle="--", alpha=0.28)

    # Right: Customer share vs Net Revenue share by frequency tier
    short_lbls = ["One-time\n(1 order)", "Light repeat\n(2 to 4)", "Core repeat\n(5 to 9)", "Power buyer\n(10+ orders)"]
    x = np.arange(len(freq))
    w = 0.36
    b1 = ax2.bar(x - w / 2, freq["cust_share_pct"], width=w, color=SLATE, alpha=0.82, label="Share of Customers (%)")
    b2 = ax2.bar(x + w / 2, freq["net_rev_share_pct"], width=w, color=TEAL, label="Share of Net Revenue (%)")
    for b in b1:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{b.get_height():.1f}%", ha="center", fontsize=8.0, color="#334155")
    for b in b2:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{b.get_height():.1f}%", ha="center", fontsize=8.2, fontweight="bold", color=TEAL)
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_lbls, fontsize=8.7)
    ax2.set_ylabel("Share of Total (%)", fontsize=9.2)
    ax2.set_ylim(0, 82)
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax2.set_title("B. Repeat Buyers Drive 96.7% of Net Revenue", fontsize=11.0, fontweight="bold", loc="left", pad=8)
    ax2.legend(loc="upper left", frameon=False, fontsize=8.3)
    ax2.grid(axis="y", linestyle="--", alpha=0.28)

    fig.suptitle("Revenue Concentration & Repeat Economics Across 5,852 Identified Customers", fontsize=12.6, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig2_pareto_and_buyer_economics.png", bbox_inches="tight")
    plt.close(fig)


def fig3_cohorts_and_purchase_gaps() -> None:
    coh = pd.read_csv(TABLES_DIR / "02_cohort_retention_active.csv", index_col=0)
    gaps_tbl = pd.read_csv(TABLES_DIR / "02_interpurchase_gaps.csv")
    gap_hist = pd.read_csv(TABLES_DIR / "02_gap_histogram.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.6), gridspec_kw={"width_ratios": [1.3, 1.0]})

    # Heatmap for cohorts 2009-12..2010-12 (13 cohorts x Months 1..12) so cells are crisp and readable
    coh_sub = coh.loc[[c for c in coh.index if c <= "2010-12"], [str(m) for m in range(1, 13)]].copy()
    sizes = coh.loc[coh_sub.index, "cohort_size"].astype(int).values
    vals = coh_sub.values.astype(float)
    cmap = LinearSegmentedColormap.from_list("navy_teal", ["#f8fafc", "#bae6fd", "#0f766e", "#1b365d"])
    im = ax1.imshow(vals, cmap=cmap, aspect="auto", vmin=0, vmax=50)
    ax1.set_xticks(np.arange(12))
    ax1.set_xticklabels([f"M+{i}" for i in range(1, 13)], fontsize=8.0)
    ax1.set_yticks(np.arange(len(coh_sub)))
    ax1.set_yticklabels([f"{idx} (n={n})" for idx, n in zip(coh_sub.index, sizes)], fontsize=7.6)
    for r in range(vals.shape[0]):
        for c in range(vals.shape[1]):
            v = vals[r, c]
            if np.isfinite(v):
                txt_col = "white" if v >= 30 else "#0f172a"
                ax1.text(c, r, f"{v:.0f}%", ha="center", va="center", fontsize=6.9, color=txt_col, fontweight="bold" if v >= 28 else "normal")
    cbar = fig.colorbar(im, ax=ax1, fraction=0.036, pad=0.025)
    cbar.set_label("Active Buyers (% of Month 0 Cohort)", fontsize=8.2)
    cbar.ax.tick_params(labelsize=7.5)
    ax1.set_title("A. Monthly Acquisition Cohort Retention (Active %)", fontsize=10.8, fontweight="bold", loc="left", pad=8)
    ax1.spines["top"].set_visible(True)
    ax1.spines["right"].set_visible(True)

    # Right: Inter-purchase gap histogram + transition medians inset box
    x = np.arange(len(gap_hist))
    cols = [TEAL if i <= 5 else (AMBER if i == 6 else SLATE) for i in range(len(gap_hist))]
    bars = ax2.bar(x, gap_hist["share_pct"], color=cols, width=0.72, alpha=0.92)
    for b in bars:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.45, f"{b.get_height():.1f}%", ha="center", fontsize=7.2, color="#1e293b")
    ax2.axvline(6.5, color=CORAL, linestyle="--", linewidth=1.3)
    ax2.text(6.65, 22.8, "92.7% of gaps\n<= 180 days", fontsize=7.8, fontweight="bold", color=CORAL)
    ax2.set_xticks(x)
    ax2.set_xticklabels(gap_hist["bin"], rotation=32, ha="right", fontsize=7.8)
    ax2.set_ylabel("Share of Repeat Gaps (%)", fontsize=9.2)
    ax2.set_ylim(0, 27)
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax2.set_title("B. Days Between Consecutive Order Days", fontsize=10.8, fontweight="bold", loc="left", pad=8)
    ax2.grid(axis="y", linestyle="--", alpha=0.28)

    # Clean text box showing median gap decay
    m_lines = ["Median Gap by Stage:"]
    for row in gaps_tbl.iloc[1:].itertuples():
        lbl = row.transition.replace(" order day", "")
        m_lines.append(f"  {lbl}: {row.median_days:.0f} days")
    ax2.text(
        0.54, 0.56, "\n".join(m_lines), transform=ax2.transAxes,
        fontsize=7.8, va="center", color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#f8fafc", edgecolor=LIGHT, lw=0.8),
    )

    fig.suptitle("Cohort Stability & Purchase Cadence (Justifying the 6-Month Holdout Window)", fontsize=12.6, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig3_cohorts_and_purchase_gaps.png", bbox_inches="tight")
    plt.close(fig)


def fig4_clv_holdout_calibration() -> None:
    cal = pd.read_csv(TABLES_DIR / "03_clv_calibration_by_freq.csv")
    audit = json.loads((TABLES_DIR / "03_clv_ml_audit.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.1), gridspec_kw={"width_ratios": [1.28, 1.0]})

    x = np.arange(len(cal))
    w = 0.26
    ax1.bar(x - w, cal["actual_avg_orders"], width=w, color=NAVY, label="Actual Holdout (192 days)")
    ax1.bar(x, cal["pred_avg_orders_bgnbd"], width=w, color=TEAL, label="BG/NBD Predicted")
    ax1.bar(x + w, cal["pred_avg_orders_naive"], width=w, color=CORAL, alpha=0.82, label="Naive Run-Rate Baseline")
    ax1.set_xticks(x)
    ax1.set_xticklabels(cal["x_bin"], fontsize=8.1, rotation=15)
    ax1.set_ylabel("Mean Repeat Purchase Days (Holdout)", fontsize=9.3)
    ax1.set_ylim(0, 9.2)
    ax1.set_title("A. Out-of-Time Order Calibration by Prior Repeat Bin", fontsize=10.8, fontweight="bold", loc="left", pad=8)
    ax1.legend(loc="upper left", frameon=False, fontsize=8.1)
    ax1.grid(axis="y", linestyle="--", alpha=0.28)

    # Annotate exact totals ratio inside Panel A upper-middle
    ax1.text(
        0.03, 0.62,
        f"Holdout MAE:\n  BG/NBD: {audit['orders_bgnbd']['mae']:.3f} orders\n  Naive: {audit['orders_naive_runrate']['mae']:.3f} orders\nSpearman r: {audit['orders_bgnbd']['spearman_rho']:.3f}",
        transform=ax1.transAxes, fontsize=7.9,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#f0fdfa", edgecolor="#99f6e4", lw=0.8),
        color="#0f172a",
    )

    # Right: Normalized aggregate bias comparison (% of actual holdout)
    cats = ["Repeat Order Days\n(Actual = 8,092)", "Holdout Revenue\n(Actual = GBP 4.70M)"]
    xx = np.arange(len(cats))
    ww = 0.25
    act_bars = [100.0, 100.0]
    bg_bars = [
        audit["orders_bgnbd"]["pred_total"] / audit["orders_bgnbd"]["actual_total"] * 100,
        audit["revenue_clv"]["pred_total"] / audit["revenue_clv"]["actual_total"] * 100,
    ]
    nv_bars = [
        audit["orders_naive_runrate"]["pred_total"] / audit["orders_naive_runrate"]["actual_total"] * 100,
        audit["revenue_naive_runrate"]["pred_total"] / audit["revenue_naive_runrate"]["actual_total"] * 100,
    ]
    b1 = ax2.bar(xx - ww, act_bars, width=ww, color=NAVY, label="Actual Holdout (= 100%)")
    b2 = ax2.bar(xx, bg_bars, width=ww, color=TEAL, label="BG/NBD + Gamma-Gamma")
    b3 = ax2.bar(xx + ww, nv_bars, width=ww, color=CORAL, alpha=0.82, label="Naive Historical Run-Rate")
    ax2.axhline(100, color=NAVY, linestyle="--", linewidth=1.0, alpha=0.6)
    for b, lbl in [(b2, [f"{bg_bars[0]:.1f}%\n(-1.6%)", f"{bg_bars[1]:.1f}%\n(-16.2%)"]),
                   (b3, [f"{nv_bars[0]:.1f}%\n(+57.8%)", f"{nv_bars[1]:.1f}%\n(+27.0%)"])]:
        for bar, t in zip(b, lbl):
            ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 4.2, t, ha="center", fontsize=7.6, fontweight="bold", color="#1e293b", bbox=dict(facecolor="white", edgecolor="none", pad=0.8, alpha=0.85))
    ax2.set_xticks(xx)
    ax2.set_xticklabels(cats, fontsize=8.8)
    ax2.set_ylabel("Predicted / Actual Holdout Total (%)", fontsize=9.3)
    ax2.set_ylim(0, 185)
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax2.set_title("B. Aggregate Forecast Accuracy vs Naive Run-Rate", fontsize=10.8, fontweight="bold", loc="left", pad=8)
    ax2.legend(loc="upper right", frameon=False, fontsize=7.9)
    ax2.grid(axis="y", linestyle="--", alpha=0.28)

    fig.suptitle("BG/NBD + Gamma-Gamma Out-of-Time Validation (Cal: Dec 2009 to May 2011; Holdout: Jun to Dec 2011)", fontsize=12.4, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig4_clv_holdout_calibration.png", bbox_inches="tight")
    plt.close(fig)


def fig5_segments_and_rfm() -> None:
    seg = pd.read_csv(TABLES_DIR / "03_segment_profiles.csv").sort_values("rev_share_pct", ascending=True)
    sweep = pd.read_csv(TABLES_DIR / "03_kmeans_sweep.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.1), gridspec_kw={"width_ratios": [1.3, 0.95]})

    y = np.arange(len(seg))
    h = 0.36
    b1 = ax1.barh(y + h / 2, seg["cust_share_pct"], height=h, color=SLATE, alpha=0.82, label="Share of Customers (%)")
    b2 = ax1.barh(y - h / 2, seg["rev_share_pct"], height=h, color=NAVY, label="Share of Net Revenue (%)")
    for idx, row in enumerate(seg.itertuples()):
        ax1.text(row.cust_share_pct + 0.9, y[idx] + h / 2, f"{row.cust_share_pct:.1f}% ({row.n_customers:,})", va="center", fontsize=7.6, color="#334155")
        ret_note = f"  |  ret: {row.mean_return_rate_pct:.1f}%" if row.mean_return_rate_pct >= 5 else ""
        ax1.text(row.rev_share_pct + 0.9, y[idx] - h / 2, f"{row.rev_share_pct:.1f}%{ret_note}", va="center", fontsize=7.8, fontweight="bold", color=CORAL if row.mean_return_rate_pct >= 10 else NAVY)

    ax1.set_yticks(y)
    ax1.set_yticklabels(seg["segment_name"], fontsize=8.8)
    ax1.set_xlabel("Share of Base / Net Revenue (%)", fontsize=9.3)
    ax1.set_xlim(0, 96)
    ax1.xaxis.set_major_formatter(mtick.PercentFormatter())
    ax1.set_title("A. Five Behavioral Segments (RFM + Return Rate)", fontsize=10.8, fontweight="bold", loc="left", pad=8)
    ax1.legend(loc="lower right", frameon=False, fontsize=8.1)
    ax1.grid(axis="x", linestyle="--", alpha=0.28)

    # Right: k-sweep validation (Silhouette & ARI vs Ward)
    ax2.plot(sweep["k"], sweep["silhouette"], color=NAVY, marker="o", linewidth=2.4, label="Silhouette Score (higher = tighter)")
    ax2.plot(sweep["k"], sweep["ari_vs_ward"], color=TEAL, marker="s", linewidth=2.1, linestyle="--", label="ARI vs Ward Clustering (stability)")
    ax2.axvline(5, color=CORAL, linestyle=":", linewidth=1.4)
    ax2.text(5.12, 0.56, "Chosen k = 5\n(splits out\nreturn-heavy\n3% cluster)", fontsize=7.7, color=CORAL, fontweight="bold")
    ax2.set_xticks(sweep["k"])
    ax2.set_xlabel("Number of Clusters (k)", fontsize=9.3)
    ax2.set_ylabel("Validation Score", fontsize=9.3)
    ax2.set_ylim(0.18, 0.72)
    ax2.set_title("B. K-Means Cluster Validation Sweep (k = 2 to 8)", fontsize=10.8, fontweight="bold", loc="left", pad=8)
    ax2.legend(loc="lower left", frameon=False, fontsize=7.9)
    ax2.grid(linestyle="--", alpha=0.28)

    fig.suptitle("K-Means Customer Segmentation Isolates Both VIP Growth Drivers & 177 Return-Heavy Accounts", fontsize=12.4, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig5_segments_and_rfm.png", bbox_inches="tight")
    plt.close(fig)


def fig6_propensity_ml_and_lift() -> None:
    rc = json.loads((TABLES_DIR / "03_roc_and_calib.json").read_text(encoding="utf-8"))
    ml = pd.read_csv(TABLES_DIR / "03_ml_model_comparison.csv")
    lift = pd.read_csv(TABLES_DIR / "03_ml_decile_lift.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.1))

    palette = {
        "Random Forest": (NAVY, "-", 2.3),
        "Gradient Boosting (HistGBM)": (TEAL, "--", 2.0),
        "BG/NBD (Unsupervised Baseline)": (CORAL, "-.", 2.0),
        "Logistic Regression": (AMBER, ":", 2.1),
    }
    ax1.plot([0, 1], [0, 1], color=LIGHT, linestyle="--", linewidth=1.1, label="Random Chance (AUC = 0.500)")
    for row in ml.itertuples():
        pts = rc["roc"][row.model]
        c, ls, lw = palette.get(row.model, (SLATE, "-", 1.8))
        short = row.model.replace(" (Unsupervised Baseline)", " (4 params)").replace(" (HistGBM)", "")
        ax1.plot([p["fpr"] for p in pts], [p["tpr"] for p in pts], color=c, linestyle=ls, linewidth=lw, label=f"{short}: {row.roc_auc:.3f}")
    ax1.set_xlabel("False Positive Rate", fontsize=9.3)
    ax1.set_ylabel("True Positive Rate", fontsize=9.3)
    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1.02)
    ax1.set_title("A. 5-Fold Out-of-Fold ROC Curves (Holdout Purchase)", fontsize=10.8, fontweight="bold", loc="left", pad=8)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor=LIGHT, fontsize=7.9)
    ax1.grid(linestyle="--", alpha=0.25)

    # Right: Decile bar = actual reorder %, line = cumulative holdout revenue capture %
    x = lift["decile"].values
    bars = ax2.bar(x, lift["actual_reorder_pct"], color=NAVY, alpha=0.86, width=0.66, label="Actual Reorder Rate % (left)")
    for b in bars:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.4, f"{b.get_height():.0f}%", ha="center", fontsize=7.2, color="#1e293b")
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"D{d}" for d in x], fontsize=8.3)
    ax2.set_xlabel("Propensity Decile (D1 = Highest Ranked 10%, Random Forest)", fontsize=9.1)
    ax2.set_ylabel("Actual Holdout Reorder Rate (%)", fontsize=9.2, color=NAVY)
    ax2.set_ylim(0, 132)
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax2.grid(axis="y", linestyle="--", alpha=0.25)

    ax2b = ax2.twinx()
    ax2b.spines["top"].set_visible(False)
    ax2b.spines["right"].set_color(LIGHT)
    ax2b.plot(x, lift["cum_rev_capture_pct"], color=CORAL, marker="o", linewidth=2.4, markersize=5, label="Cum. Holdout Revenue % (right)")
    ax2b.set_ylabel("Cumulative Holdout Revenue Captured (%)", fontsize=9.2, color=CORAL)
    ax2b.tick_params(axis="y", labelcolor=CORAL)
    ax2b.set_ylim(0, 124)
    ax2b.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax2b.annotate(
        "Top 20% = 69.9%\nof holdout revenue",
        xy=(2, float(lift.loc[1, "cum_rev_capture_pct"])),
        xytext=(5.8, 60),
        arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.1, connectionstyle="arc3,rad=-0.12"),
        fontsize=8.0, fontweight="bold", color=CORAL,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fff7ed", edgecolor="#fdba74", lw=0.9),
    )

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2b.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", frameon=False, fontsize=7.7)
    ax2.set_title("B. Decile Targeting Lift & Revenue Capture", fontsize=10.8, fontweight="bold", loc="left", pad=8)

    fig.suptitle("Repeat-Buyer Propensity Bake-Off: 4-Parameter BG/NBD Matches 20-Feature Tree Models (AUC 0.807 vs 0.809)", fontsize=12.1, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig6_propensity_ml_and_lift.png", bbox_inches="tight")
    plt.close(fig)


def fig7_returns_audit_and_elasticity() -> None:
    q_ret = pd.read_csv(TABLES_DIR / "02_returns_by_qty_bucket.csv")
    el = pd.read_csv(TABLES_DIR / "03b_elasticity_models.csv")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.2), gridspec_kw={"width_ratios": [1.0, 1.25]})

    # Left: Return rate by line quantity bucket (GBP value %)
    x = np.arange(len(q_ret))
    cols = [TEAL if v < 4 else (AMBER if v < 8 else CORAL) for v in q_ret["return_rate_val_pct"]]
    bars = ax1.bar(x, q_ret["return_rate_val_pct"], color=cols, width=0.66, alpha=0.92)
    for b in bars:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.45, f"{b.get_height():.1f}%", ha="center", fontsize=7.8, fontweight="bold", color="#1e293b")
    ax1.axhline(3.65, color=NAVY, linestyle="--", linewidth=1.2, label="Overall return rate (3.65%)")
    ax1.axhline(2.17, color=TEAL, linestyle=":", linewidth=1.3, label="Ex-top 5 mega-reversals (2.17%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(q_ret["qty_bin"], rotation=26, ha="right", fontsize=7.9)
    ax1.set_ylabel("Return Value / Gross Sales (%)", fontsize=9.2)
    ax1.set_ylim(0, max(q_ret["return_rate_val_pct"]) * 1.25)
    ax1.yaxis.set_major_formatter(mtick.PercentFormatter())
    ax1.set_title("A. Bulk Orders Drive Returns (Top 5 = 40.5% of Total)", fontsize=10.6, fontweight="bold", loc="left", pad=8)
    ax1.legend(loc="upper left", frameon=False, fontsize=7.8)
    ax1.grid(axis="y", linestyle="--", alpha=0.28)

    # Right: Elasticity robustness ladder forest plot
    short_m = [
        "1. Pooled OLS\n(wavg price)",
        "2. SKU FE only\n(wavg price)",
        "3. Two-Way FE\n(wavg price)",
        "4. Two-Way FE\n(modal price)",
        "5. Two-Way FE\n(qty<=24, modal)",
        "6. Two-Way FE\n(order count)",
    ]
    yy = np.arange(len(el))[::-1]
    e_cols = [SLATE, CORAL, CORAL, AMBER, TEAL, NAVY]
    for yi, row, c in zip(yy, el.itertuples(), e_cols):
        ax2.errorbar(row.elasticity, yi, xerr=[[row.elasticity - row.ci95_low], [row.ci95_high - row.elasticity]], fmt="o", color=c, ecolor=c, elinewidth=2.2, capsize=4, markersize=7.2, zorder=3)
        ax2.text(row.ci95_high + 0.06, yi, f"{row.elasticity:.2f} (n={row.n_skus:,} SKUs)", va="center", fontsize=7.9, fontweight="bold", color="#1e293b", zorder=4, bbox=dict(facecolor="white", edgecolor="none", pad=0.8, alpha=0.9))
    ax2.axvline(0, color=LIGHT, linewidth=1.1, zorder=1)
    ax2.axvline(-1, color=SLATE, linestyle="--", linewidth=1.0, alpha=0.75, zorder=1)
    ax2.set_ylim(-0.6, 5.75)
    ax2.text(-1.0, 5.48, "Unit elastic (-1.0)", ha="center", va="center", fontsize=7.5, color=SLATE, fontweight="bold", bbox=dict(facecolor="white", edgecolor="none", pad=0.8))
    ax2.set_yticks(yy)
    ax2.set_yticklabels(short_m, fontsize=8.2)
    ax2.set_xlabel("Price Elasticity Coefficient (95% SKU-Clustered CI)", fontsize=9.2)
    ax2.set_xlim(-2.45, 0.35)
    ax2.set_title("B. Observational Price Elasticity Shrinks Under Bias Checks", fontsize=10.6, fontweight="bold", loc="left", pad=8)
    ax2.grid(axis="x", linestyle="--", alpha=0.28)

    fig.suptitle("Return Risk Diagnostics & Within-SKU Price Elasticity Robustness Ladder", fontsize=12.4, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig7_returns_audit_and_elasticity.png", bbox_inches="tight")
    plt.close(fig)


def fig8_bundles_and_feature_importance() -> None:
    bund = pd.read_csv(TABLES_DIR / "03b_bundle_rules_by_count.csv").head(10).iloc[::-1]
    imp = pd.read_csv(TABLES_DIR / "03_feature_importance.csv").head(10).iloc[::-1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.6, 5.4), gridspec_kw={"width_ratios": [1.35, 1.0]})

    def trim(s: str, n: int = 23) -> str:
        s = s.title().replace("T-Light", "T-Light")
        return s if len(s) <= n else s[: n - 2] + ".."

    b_labels = [f"{trim(r.desc_a)} + {trim(r.desc_b)}" for r in bund.itertuples()]
    y = np.arange(len(bund))
    bars = ax1.barh(y, bund["co_baskets"], color=TEAL, height=0.64, alpha=0.90)
    for bar, r in zip(bars, bund.itertuples()):
        ax1.text(bar.get_width() + 18, bar.get_y() + bar.get_height() / 2, f"{r.co_baskets:,} baskets | {r.lift:.1f}x lift", va="center", fontsize=7.4, fontweight="bold", color="#1e293b")
    ax1.set_yticks(y)
    ax1.set_yticklabels(b_labels, fontsize=7.6)
    ax1.set_xlabel("Co-Purchased Baskets (out of 35,134 multi-item orders)", fontsize=9.0)
    ax1.set_xlim(0, 1650)
    ax1.set_title("A. Top 10 High-Volume Co-Purchase Bundle Pairs", fontsize=10.8, fontweight="bold", loc="left", pad=8)
    ax1.grid(axis="x", linestyle="--", alpha=0.28)

    feat_pretty = {
        "recency_cal_days": "Recency (days since last order)",
        "total_qty_cal": "Total units bought (cal)",
        "freq_rate_per_30d": "Order frequency per 30 days",
        "sum_daily_skus_cal": "Total SKU-day breadth (cal)",
        "cv_gap_cal": "Order-gap regularity (CV)",
        "avg_skus_per_day": "Avg SKUs per order day",
        "max_day_val_cal": "Peak single-day spend (GBP)",
        "avg_gap_cal": "Avg days between orders",
        "gross_rev_cal": "Gross spend (cal, GBP)",
        "tenure_cal_days": "Customer tenure (days)",
        "avg_day_val_cal": "Avg order-day spend (GBP)",
        "net_rev_cal": "Net spend (cal, GBP)",
        "n_days": "Active purchase days (cal)",
        "n_invoices_cal": "Invoice count (cal)",
        "q4_rev_share": "Q4 revenue share",
        "return_rate_cal_pct": "Return rate (cal %)",
    }
    yi = np.arange(len(imp))
    ic = [CORAL if f == "recency_cal_days" else NAVY for f in imp["feature"]]
    ib = ax2.barh(yi, imp["importance_mean"], xerr=imp["importance_std"], color=ic, height=0.62, alpha=0.90, ecolor=SLATE, capsize=2.5)
    for bar, v, sd in zip(ib, imp["importance_mean"], imp["importance_std"]):
        ax2.text(bar.get_width() + sd + 0.003, bar.get_y() + bar.get_height() / 2, f"{v:.3f}", va="center", fontsize=7.6, fontweight="bold", color="#1e293b")
    ax2.set_yticks(yi)
    ax2.set_yticklabels([feat_pretty.get(f, f) for f in imp["feature"]], fontsize=8.0)
    ax2.set_xlabel("Permutation Importance (AUC Drop, 8 Repeats)", fontsize=9.0)
    ax2.set_xlim(0, 0.16)
    ax2.set_title("B. What Drives Repeat-Buyer Propensity (HistGBM)", fontsize=10.8, fontweight="bold", loc="left", pad=8)
    ax2.grid(axis="x", linestyle="--", alpha=0.28)

    fig.suptitle("Actionable Merchandising Bundles & Top Drivers of Customer Reordering", fontsize=12.4, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig8_bundles_and_feature_importance.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig1_cleaning_and_revenue_trends()
    fig2_pareto_and_buyer_economics()
    fig3_cohorts_and_purchase_gaps()
    fig4_clv_holdout_calibration()
    fig5_segments_and_rfm()
    fig6_propensity_ml_and_lift()
    fig7_returns_audit_and_elasticity()
    fig8_bundles_and_feature_importance()
    print(f"Saved 8 300-DPI figures to {FIG_DIR}")


if __name__ == "__main__":
    main()

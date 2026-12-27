"""
05_build_html_dashboard.py
Builds a 100% self-contained, offline-ready, light-theme HTML/CSS/JS dashboard
for Project 3 (UCI Online Retail II, Dec 2009 to Dec 2011).
Zero external CDNs, zero server required, explicit All/checkmark filter UX.
"""

import json
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "outputs" / "data"
TABLES_DIR = BASE_DIR / "outputs" / "tables"
OUT_HTML = BASE_DIR / "dashboard" / "index.html"


def build_payload() -> dict:
    etl_audit = json.loads((TABLES_DIR / "00_etl_audit.json").read_text(encoding="utf-8"))
    wf = pd.read_csv(TABLES_DIR / "01_cleaning_waterfall.csv").to_dict(orient="records")
    mo = pd.read_csv(DATA_DIR / "monthly_summary.csv").to_dict(orient="records")

    p2_sum = json.loads((TABLES_DIR / "02_summary_metrics.json").read_text(encoding="utf-8"))
    pareto = pd.read_csv(TABLES_DIR / "02_pareto_summary.csv").to_dict(orient="records")
    lorenz = pd.read_csv(TABLES_DIR / "02_lorenz_curve.csv").to_dict(orient="records")
    econ = pd.read_csv(TABLES_DIR / "02_buyer_type_economics.csv").to_dict(orient="records")
    countries = pd.read_csv(TABLES_DIR / "02_top_countries.csv").to_dict(orient="records")
    gaps = pd.read_csv(TABLES_DIR / "02_interpurchase_gaps.csv").to_dict(orient="records")
    gap_hist = pd.read_csv(TABLES_DIR / "02_gap_histogram.csv").to_dict(orient="records")

    def cohort_to_json(csv_name: str, val_col_name: str):
        df = pd.read_csv(TABLES_DIR / csv_name, index_col=0)
        df = df.loc[[c for c in df.index if c <= "2010-12"]]
        rows = []
        for idx, r in df.iterrows():
            vals = []
            for m in range(1, 13):
                v = r.get(str(m), None)
                vals.append(None if pd.isna(v) else round(float(v), 1))
            rows.append({"cohort": str(idx), "size": round(float(r[val_col_name]), 0), "vals": vals})
        return rows

    coh_act = cohort_to_json("02_cohort_retention_active.csv", "cohort_size")
    coh_rev = cohort_to_json("02_cohort_retention_revenue.csv", "m0_gross_gbp")

    top_ret_inv = pd.read_csv(TABLES_DIR / "02_top_single_returns.csv").astype(object).fillna("Guest").to_dict(orient="records")
    ret_qty = pd.read_csv(TABLES_DIR / "02_returns_by_qty_bucket.csv").to_dict(orient="records")
    ret_geo = pd.read_csv(TABLES_DIR / "02_returns_by_geo.csv").to_dict(orient="records")
    ret_sku_val = pd.read_csv(TABLES_DIR / "02_returns_by_sku_value.csv").head(15).to_dict(orient="records")

    clv_audit = json.loads((TABLES_DIR / "03_clv_ml_audit.json").read_text(encoding="utf-8"))
    clv_freq = pd.read_csv(TABLES_DIR / "03_clv_calibration_by_freq.csv").to_dict(orient="records")
    kmeans_sweep = pd.read_csv(TABLES_DIR / "03_kmeans_sweep.csv").to_dict(orient="records")
    segments = pd.read_csv(TABLES_DIR / "03_segment_profiles.csv").to_dict(orient="records")
    ml_comp = pd.read_csv(TABLES_DIR / "03_ml_model_comparison.csv").to_dict(orient="records")
    decile_lift = pd.read_csv(TABLES_DIR / "03_ml_decile_lift.csv").to_dict(orient="records")
    feat_imp = pd.read_csv(TABLES_DIR / "03_feature_importance.csv").head(12).to_dict(orient="records")
    roc_calib = json.loads((TABLES_DIR / "03_roc_and_calib.json").read_text(encoding="utf-8"))

    # Pool presets for interactive A/B calculator
    ab_raw = pd.read_csv(TABLES_DIR / "03_ab_winback_roi.csv")
    pools = []
    for strat, g in ab_raw.groupby("strategy", sort=False):
        r0 = g.iloc[0]
        pools.append({
            "strategy": strat,
            "pool_n": int(r0["pool_customers"]),
            "n_per_arm": int(r0["n_per_arm"]),
            "baseline_pct": float(r0["baseline_reorder_pct"]),
            "mde_pp": float(r0["mde_80pct_pp"]),
            "avg_rev_gbp": float(r0["avg_rev_per_buyer_p95cap_gbp"]),
        })

    elast = pd.read_csv(TABLES_DIR / "03b_elasticity_models.csv").to_dict(orient="records")
    b_sum = json.loads((TABLES_DIR / "03b_basket_summary.json").read_text(encoding="utf-8"))
    b_count = pd.read_csv(TABLES_DIR / "03b_bundle_rules_by_count.csv").head(25).to_dict(orient="records")
    b_lift = pd.read_csv(TABLES_DIR / "03b_bundle_rules_by_lift.csv").head(25).to_dict(orient="records")

    return {
        "etl": etl_audit,
        "wf": wf,
        "mo": mo,
        "p2": p2_sum,
        "pareto": pareto,
        "lorenz": lorenz,
        "econ": econ,
        "countries": countries,
        "gaps": gaps,
        "gap_hist": gap_hist,
        "coh_act": coh_act,
        "coh_rev": coh_rev,
        "top_ret_inv": top_ret_inv,
        "ret_qty": ret_qty,
        "ret_geo": ret_geo,
        "ret_sku_val": ret_sku_val,
        "clv_audit": clv_audit,
        "clv_freq": clv_freq,
        "sweep": kmeans_sweep,
        "segments": segments,
        "ml_comp": ml_comp,
        "lift": decile_lift,
        "feat_imp": feat_imp,
        "roc_calib": roc_calib,
        "pools": pools,
        "elast": elast,
        "b_sum": b_sum,
        "b_count": b_count,
        "b_lift": b_lift,
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Online Retail II Analytics · Customer Value, Retention &amp; Basket Explorer</title>
<style>
  :root {
    --bg: #f5f7fb; --surface: #fff; --subtle: #f8fafc;
    --border: #e2e8f0; --border-s: #cbd5e1;
    --text: #0f172a; --text2: #334155; --muted: #64748b;
    --navy: #1b365d; --navy-l: #eff4fb;
    --teal: #0f766e; --teal-l: #f0fdfa;
    --coral: #c2410c; --coral-l: #fff7ed;
    --amber: #d97706; --slate: #94a3b8;
    --shadow: 0 1px 3px rgba(15,23,42,0.04);
    --radius: 14px; --rsm: 10px;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, Arial, sans-serif; background: var(--bg); color: var(--text); line-height: 1.5; }

  .topbar { background: rgba(255,255,255,0.95); backdrop-filter: blur(10px); border-bottom: 1px solid var(--border); position: sticky; top: 0; z-index: 40; }
  .topbar-inner { max-width: 1380px; margin: 0 auto; padding: 15px 24px 0; }
  .header-row { display: flex; justify-content: space-between; align-items: flex-start; gap: 14px; flex-wrap: wrap; padding-bottom: 12px; }
  .header-row h1 { font-size: 1.28rem; font-weight: 750; color: var(--navy); letter-spacing: -0.02em; }
  .header-row p { font-size: 0.82rem; color: var(--muted); margin-top: 2px; }
  .badges { display: flex; gap: 8px; flex-wrap: wrap; }
  .badge { padding: 4px 10px; border-radius: 999px; font-size: 0.72rem; font-weight: 600; background: var(--navy-l); color: var(--navy); border: 1px solid #d4e0f0; }
  .badge.teal { background: var(--teal-l); color: var(--teal); border-color: #99f6e4; }
  .badge.amber { background: #fffbeb; color: #92400e; border-color: #fde68a; }

  .tab-bar { display: flex; gap: 4px; overflow-x: auto; scrollbar-width: none; }
  .tab-btn { border: none; background: transparent; padding: 10px 15px 12px; font-size: 0.85rem; font-weight: 600; color: var(--muted); cursor: pointer; border-bottom: 2.5px solid transparent; white-space: nowrap; }
  .tab-btn:hover { color: var(--navy); }
  .tab-btn.active { color: var(--navy); border-bottom-color: var(--navy); }

  .wrap { max-width: 1380px; margin: 0 auto; padding: 18px 24px 52px; }
  .tab-panel { display: none; animation: fadeIn 0.16s ease; }
  .tab-panel.active { display: block; }
  @keyframes fadeIn { from { opacity: 0; transform: translateY(2px); } to { opacity: 1; transform: translateY(0); } }

  /* Explicit filter UX matching P1 redesign: white unselected chips, dark navy + checkmark when active */
  .filter-bar { background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius); padding: 12px 16px; margin-bottom: 14px; box-shadow: var(--shadow); display: flex; align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap; }
  .filter-group { display: flex; align-items: center; gap: 7px; flex-wrap: wrap; }
  .filter-lbl { font-size: 0.72rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); margin-right: 4px; }
  .chip { display: inline-flex; align-items: center; gap: 5px; padding: 5px 11px; border-radius: 999px; font-size: 0.78rem; font-weight: 600; background: #ffffff; color: var(--text2); border: 1px solid var(--border-s); cursor: pointer; transition: all 0.12s ease; }
  .chip:hover { border-color: var(--navy); color: var(--navy); }
  .chip.active { background: var(--navy); color: #ffffff; border-color: var(--navy); }
  .chip.active::before { content: "\2713"; font-size: 0.75rem; font-weight: 800; }
  .chip-reset { padding: 5px 10px; border-radius: 8px; font-size: 0.75rem; font-weight: 600; border: 1px solid var(--border); background: var(--subtle); color: var(--slate); cursor: default; }
  .chip-reset.enabled { background: var(--coral-l); color: var(--coral); border-color: #fdba74; cursor: pointer; }
  .active-summary { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; font-size: 0.79rem; color: var(--text2); background: var(--subtle); border: 1px solid var(--border); border-radius: var(--rsm); padding: 8px 13px; margin-bottom: 14px; }
  .summary-tag { display: inline-flex; align-items: center; gap: 5px; background: var(--navy-l); color: var(--navy); border: 1px solid #cbd5e1; border-radius: 999px; padding: 2px 9px; font-size: 0.74rem; font-weight: 600; }
  .summary-tag button { border: none; background: transparent; color: var(--navy); font-weight: 800; cursor: pointer; font-size: 0.85rem; line-height: 1; }

  .kpi-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 13px; margin-bottom: 15px; }
  .kpi { background: var(--surface); border: 1px solid var(--border); border-left: 4px solid var(--navy); border-radius: var(--radius); padding: 14px 16px; box-shadow: var(--shadow); }
  .kpi.teal { border-left-color: var(--teal); }
  .kpi.coral { border-left-color: var(--coral); }
  .kpi.amber { border-left-color: var(--amber); }
  .kpi .k { font-size: 0.71rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); }
  .kpi .v { font-size: 1.56rem; font-weight: 800; color: var(--text); margin: 3px 0 2px; letter-spacing: -0.02em; }
  .kpi .s { font-size: 0.76rem; color: var(--muted); }

  .grid-2 { display: grid; grid-template-columns: repeat(2, 1fr); gap: 15px; margin-bottom: 15px; }
  .grid-2-wide { display: grid; grid-template-columns: 1.32fr 0.95fr; gap: 15px; margin-bottom: 15px; }
  .card { background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius); padding: 17px 19px; box-shadow: var(--shadow); margin-bottom: 15px; }
  .grid-2 .card, .grid-2-wide .card { margin-bottom: 0; }
  .card h2 { font-size: 0.98rem; font-weight: 750; color: var(--navy); margin-bottom: 3px; }
  .card .sub { font-size: 0.79rem; color: var(--muted); margin-bottom: 12px; }
  .note-box { background: var(--subtle); border: 1px solid var(--border); border-left: 3.5px solid var(--amber); border-radius: 9px; padding: 9px 12px; font-size: 0.78rem; color: var(--text2); margin-top: 10px; }
  .note-box.teal { border-left-color: var(--teal); background: var(--teal-l); border-color: #99f6e4; }

  .tbl-wrap { overflow-x: auto; }
  table { width: 100%; border-collapse: collapse; font-size: 0.79rem; }
  th { text-align: left; font-weight: 700; color: var(--navy); background: var(--subtle); padding: 8px 9px; border-bottom: 1.5px solid var(--border-s); white-space: nowrap; }
  td { padding: 7px 9px; border-bottom: 1px solid var(--border); color: var(--text2); }
  tr:last-child td { border-bottom: none; }
  td.num, th.num { text-align: right; font-variant-numeric: tabular-nums; }
  tr.hl td { background: #eff6ff; font-weight: 600; color: var(--navy); }

  .svg-box { width: 100%; overflow-x: auto; }
  .svg-box svg { display: block; width: 100%; height: auto; }

  .cohort-tbl { font-size: 0.71rem; }
  .cohort-tbl th, .cohort-tbl td { text-align: center; padding: 5px 4px; border: 1px solid #ffffff; }
  .cohort-tbl td.clbl { text-align: left; font-weight: 650; color: var(--navy); background: var(--subtle); white-space: nowrap; padding-left: 7px; padding-right: 7px; }

  .search-input { padding: 6px 11px; border: 1px solid var(--border-s); border-radius: 8px; font-size: 0.8rem; width: 220px; color: var(--text); outline: none; }
  .search-input:focus { border-color: var(--navy); }

  .sim-grid { display: grid; grid-template-columns: 1fr 1.15fr; gap: 18px; align-items: start; }
  .slider-row { margin-bottom: 13px; }
  .slider-row label { display: flex; justify-content: space-between; font-size: 0.8rem; font-weight: 650; color: var(--text2); margin-bottom: 4px; }
  .slider-row input[type="range"] { width: 100%; accent-color: var(--navy); }
  .sim-out { display: grid; grid-template-columns: repeat(2, 1fr); gap: 10px; }
  .sim-stat { background: var(--subtle); border: 1px solid var(--border); border-radius: 10px; padding: 11px 13px; }
  .sim-stat .sk { font-size: 0.69rem; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); font-weight: 700; }
  .sim-stat .sv { font-size: 1.32rem; font-weight: 800; color: var(--navy); margin-top: 2px; }
  .sim-stat.pos .sv { color: var(--teal); }
  .sim-stat.neg .sv { color: var(--coral); }

  .legend-row { display: flex; gap: 14px; flex-wrap: wrap; font-size: 0.74rem; color: var(--text2); margin-top: 7px; }
  .ldot { display: inline-block; width: 10px; height: 10px; border-radius: 2px; margin-right: 4px; vertical-align: -1px; }

  #tooltip { position: fixed; pointer-events: none; background: #0f172a; color: #f8fafc; font-size: 0.74rem; padding: 7px 10px; border-radius: 8px; box-shadow: 0 8px 24px rgba(15,23,42,0.22); z-index: 99; display: none; max-width: 260px; line-height: 1.35; }

  .footer-note { font-size: 0.74rem; color: var(--muted); text-align: center; padding-top: 12px; border-top: 1px solid var(--border); margin-top: 18px; }
  @media (max-width: 960px) {
    .kpi-grid { grid-template-columns: repeat(2, 1fr); }
    .grid-2, .grid-2-wide, .sim-grid { grid-template-columns: 1fr; }
  }
</style>
</head>
<body>
<div id="tooltip"></div>
<header class="topbar">
  <div class="topbar-inner">
    <div class="header-row">
      <div>
        <h1>Online Retail II: Customer Value, Retention &amp; Basket Analytics</h1>
        <p>UCI Online Retail II (UK online gift &amp; wholesale retailer, Dec 2009 to Dec 2011)</p>
      </div>
      <div class="badges">
        <span class="badge">1.07M Rows Cleaned</span>
        <span class="badge teal">BG/NBD + Gamma-Gamma CLV</span>
        <span class="badge amber">UK Online Proxy (Not Indian Kirana)</span>
      </div>
    </div>
    <nav class="tab-bar" role="tablist">
      <button class="tab-btn active" data-tab="tab1">1. Sales &amp; Cleaning Audit</button>
      <button class="tab-btn" data-tab="tab2">2. Cohorts &amp; Pareto Value</button>
      <button class="tab-btn" data-tab="tab3">3. CLV, Segments &amp; Propensity</button>
      <button class="tab-btn" data-tab="tab4">4. Returns, Pricing, Bundles &amp; A/B Lab</button>
    </nav>
  </div>
</header>

<main class="wrap">
  <!-- TAB 1 -->
  <section id="tab1" class="tab-panel active">
    <div class="filter-bar">
      <div class="filter-group">
        <span class="filter-lbl">Monthly view</span>
        <button class="chip active" data-moview="all" id="mvAll">All (Known + Guest)</button>
        <button class="chip" data-moview="known" id="mvKnown">Known Customers (UK vs Export)</button>
        <button class="chip" data-moview="returns" id="mvRet">Return Rate %</button>
      </div>
      <button class="chip-reset" id="mvReset">Reset View</button>
    </div>
    <div class="active-summary" id="t1Summary">Viewing: <strong>All product sales (identified net + guest checkouts)</strong> · Partial Dec 2011 hatched</div>

    <div class="kpi-grid">
      <div class="kpi"><div class="k">Gross Product Sales</div><div class="v" id="kGross">£19.64M</div><div class="s">1,003,214 clean sale rows</div></div>
      <div class="kpi coral"><div class="k">Returns &amp; Cancellations</div><div class="v" id="kRet">£0.72M</div><div class="s">3.65% gross · 2.17% ex-top 5</div></div>
      <div class="kpi amber"><div class="k">Guest / Missing ID Share</div><div class="v" id="kGuest">13.1%</div><div class="s">£2.57M (22.6% of rows)</div></div>
      <div class="kpi teal"><div class="k">Identified Customers</div><div class="v" id="kCust">5,852</div><div class="s">36,594 orders · 83.7% UK rev</div></div>
    </div>

    <div class="grid-2-wide">
      <div class="card">
        <h2 id="moChartTitle">Monthly Net Revenue Mix (Dec 2009 to Dec 2011)</h2>
        <div class="sub" id="moChartSub">Hover any month bar for exact GBP breakdown. Dashed line marks the Jun 2011 holdout split.</div>
        <div class="svg-box" id="svgMonthly"></div>
        <div class="legend-row" id="moLegend"></div>
      </div>
      <div class="card">
        <h2>Top 10 Markets (Identified Net Revenue)</h2>
        <div class="sub">Export buyers are 8.9% of customers but 16.5% of net revenue.</div>
        <div class="svg-box" id="svgCountries"></div>
      </div>
    </div>

    <div class="card">
      <h2>Auditable Line-Item Cleaning Waterfall</h2>
      <div class="sub">Every row removed from raw sheets is logged with its exact GBP value so revenue reconciles cleanly. Note: 23 return-only IDs account for -£1,406 in standalone credits.</div>
      <div class="tbl-wrap"><table id="tblWaterfall"></table></div>
    </div>
  </section>

  <!-- TAB 2 -->
  <section id="tab2" class="tab-panel">
    <div class="filter-bar">
      <div class="filter-group">
        <span class="filter-lbl">Buyer breakdown</span>
        <button class="chip active" data-edim="All" id="edAll">All dimensions</button>
        <button class="chip" data-edim="Order frequency">Order frequency</button>
        <button class="chip" data-edim="Geography">Geography</button>
        <button class="chip" data-edim="Order scale proxy">Order scale proxy</button>
      </div>
      <div class="filter-group">
        <span class="filter-lbl">Cohort metric</span>
        <button class="chip active" data-cmet="active" id="cmAct">Active buyer %</button>
        <button class="chip" data-cmet="rev" id="cmRev">Revenue % of M0</button>
      </div>
      <button class="chip-reset" id="t2Reset">Reset</button>
    </div>
    <div class="active-summary" id="t2Summary">Viewing: <strong>All buyer dimensions</strong> · Cohort heatmap: Active buyer % · No filters applied</div>

    <div class="kpi-grid">
      <div class="kpi"><div class="k">Top 1% Revenue Share</div><div class="v">31.2%</div><div class="s">59 accounts (£5.11M net)</div></div>
      <div class="kpi teal"><div class="k">Top 20% Revenue Share</div><div class="v">76.8%</div><div class="s">Net Gini = 0.737</div></div>
      <div class="kpi amber"><div class="k">Repeat Buyer Share</div><div class="v">72.4%</div><div class="s">Drives 96.7% of net revenue</div></div>
      <div class="kpi coral"><div class="k">Median Repeat Gap</div><div class="v">32 days</div><div class="s">92.7% reorder within 180 days</div></div>
    </div>

    <div class="grid-2">
      <div class="card">
        <h2>Lorenz Curve: Net Revenue Concentration</h2>
        <div class="sub">Hover along the curve to read cumulative revenue share vs customer percentile.</div>
        <div class="svg-box" id="svgLorenz"></div>
      </div>
      <div class="card">
        <h2>Inter-Purchase Day Gap Distribution</h2>
        <div class="sub">Collapsed to unique active order days (n = 27,026 repeat gaps). Median falls from 63d (1st to 2nd) to 22d (4th+).</div>
        <div class="svg-box" id="svgGaps"></div>
      </div>
    </div>

    <div class="card">
      <h2>Buyer-Type Economics &amp; Return Rates</h2>
      <div class="sub">Wholesale-proxy buyers (avg order &ge; £1,000 or avg daily qty &ge; 300) are 21.2% of accounts but generate 58.6% of net revenue.</div>
      <div class="tbl-wrap"><table id="tblEcon"></table></div>
    </div>

    <div class="card">
      <h2 id="cohTitle">Monthly Acquisition Cohort Retention (Active Buyers %)</h2>
      <div class="sub">Cohorts Dec 2009 to Dec 2010 tracked for 12 follow-up months (M+1 to M+12). Darker cells indicate stronger repeat purchasing.</div>
      <div class="tbl-wrap"><table class="cohort-tbl" id="tblCohort"></table></div>
    </div>
  </section>

  <!-- TAB 3 -->
  <section id="tab3" class="tab-panel">
    <div class="filter-bar">
      <div class="filter-group" id="segFilterGroup">
        <span class="filter-lbl">Highlight segment</span>
        <button class="chip active" data-seg="All">All segments</button>
      </div>
      <button class="chip-reset" id="segReset">Reset</button>
    </div>
    <div class="active-summary" id="t3Summary">Viewing: <strong>All 5,852 identified customers</strong> · Calibration: Dec 2009 to May 2011 · Holdout: Jun to Dec 2011 (192 days)</div>

    <div class="kpi-grid" id="t3Kpis"></div>

    <div class="grid-2">
      <div class="card">
        <h2>BG/NBD Out-of-Time Calibration (192-Day Holdout)</h2>
        <div class="sub">Mean repeat purchase days per customer by prior repeat bin. BG/NBD total: 7,959 vs actual 8,092 (-1.6% error) vs naive 12,765 (+57.8%).</div>
        <div class="svg-box" id="svgClvCalib"></div>
        <div class="legend-row">
          <span><span class="ldot" style="background:#1b365d"></span>Actual Holdout</span>
          <span><span class="ldot" style="background:#0f766e"></span>BG/NBD Predicted</span>
          <span><span class="ldot" style="background:#c2410c"></span>Naive Run-Rate</span>
        </div>
      </div>
      <div class="card">
        <h2>K-Means Validation Sweep (k = 2 to 8)</h2>
        <div class="sub">k = 5 preserves strong separation while isolating the 177-account Return-Heavy cluster (41.1% mean return rate).</div>
        <div class="svg-box" id="svgSweep"></div>
        <div class="legend-row">
          <span><span class="ldot" style="background:#1b365d"></span>Silhouette Score</span>
          <span><span class="ldot" style="background:#0f766e"></span>ARI vs Ward Hierarchical</span>
        </div>
      </div>
    </div>

    <div class="card">
      <h2>Customer Segment Profiles (K-Means, k = 5)</h2>
      <div class="sub">Click any segment pill above to isolate its KPIs and highlight its row. Note: one-time buyers carry P(alive) near 1.0 in BG/NBD because dropout only applies after a repeat order.</div>
      <div class="tbl-wrap"><table id="tblSegments"></table></div>
    </div>

    <div class="grid-2">
      <div class="card">
        <h2>5-Fold OOF ROC Curves (Repeat-Buyer Propensity)</h2>
        <div class="sub">4-parameter BG/NBD (AUC 0.807) nearly matches 20-feature Random Forest (0.809) and HistGBM (0.807).</div>
        <div class="svg-box" id="svgRoc"></div>
        <div class="tbl-wrap" style="margin-top:10px;"><table id="tblMl"></table></div>
      </div>
      <div class="card">
        <h2>Decile Targeting Lift &amp; Holdout Revenue Capture</h2>
        <div class="sub">Top 20% ranked buyers (D1+D2) account for 35.2% of repeat buyers and 69.9% (£3.28M) of all holdout revenue.</div>
        <div class="svg-box" id="svgLift"></div>
        <div class="note-box teal"><strong>Top predictor:</strong> Recency drives 0.127 AUC drop in permutation importance, more than 5x the second strongest feature (total units bought, 0.025). That is why adding deep learning or LLMs was unnecessary on tabular RFM data.</div>
      </div>
    </div>
  </section>

  <!-- TAB 4 -->
  <section id="tab4" class="tab-panel">
    <div class="filter-bar">
      <div class="filter-group">
        <span class="filter-lbl">Returns view</span>
        <button class="chip active" data-rview="all" id="rvAll">All Returns (3.65%)</button>
        <button class="chip" data-rview="ex5" id="rvEx5">Exclude Top 5 Mega-Reversals (2.17%)</button>
      </div>
      <div class="filter-group">
        <span class="filter-lbl">Bundle sort</span>
        <button class="chip active" data-bsort="count" id="bsCnt">By Co-Basket Volume</button>
        <button class="chip" data-bsort="lift" id="bsLift">By Highest Lift</button>
      </div>
      <button class="chip-reset" id="t4Reset">Reset</button>
    </div>
    <div class="active-summary" id="t4Summary">Viewing: <strong>All returns included (3.65% gross)</strong> · Bundles sorted by co-basket count</div>

    <div class="grid-2">
      <div class="card">
        <h2>Return Rate by Line Quantity Bucket</h2>
        <div class="sub">Large bulk lines show far higher reversal rates. No return-reason text column exists in the raw file.</div>
        <div class="svg-box" id="svgRetQty"></div>
        <div class="note-box" id="retNote"><strong>Mega-reversal audit:</strong> Just 5 single C-invoices account for 40.5% (£290k) of all product returns (£716k). Two invoices alone total £245.7k (PAPER CRAFT LITTLE BIRDIE &amp; MEDIUM CERAMIC TOP STORAGE JAR).</div>
      </div>
      <div class="card">
        <h2>Within-SKU Price Elasticity Robustness Ladder</h2>
        <div class="sub">Observational log-log regression with 95% SKU-clustered CIs. Bulk tier discounts inflate raw estimates.</div>
        <div class="svg-box" id="svgElast"></div>
        <div class="note-box"><strong>Why observational elasticity is not causal:</strong> Moving from weighted-average price (-2.17) to modal monthly price (-1.48), non-bulk lines (-1.25), and order count (-0.47) shows order-size discounts drive most of the apparent sensitivity. Run a controlled price test before changing list prices.</div>
      </div>
    </div>

    <div class="card">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;margin-bottom:8px;">
        <div>
          <h2 id="bundTitle">Market Basket Bundle Rules (Top Co-Purchase Pairs)</h2>
          <div class="sub" style="margin-bottom:0;">Computed on 35,134 multi-item baskets (2 to 100 SKUs) across 1,795 SKUs appearing in &ge; 100 orders.</div>
        </div>
        <input type="text" class="search-input" id="bundSearch" placeholder="Filter product name (e.g. jumbo, heart)...">
      </div>
      <div class="tbl-wrap"><table id="tblBundles"></table></div>
    </div>

    <div class="card">
      <h2>Interactive Win-Back A/B Experiment Power &amp; ROI Calculator</h2>
      <div class="sub">Test statistical power and illustrative profit under different gross margin, lift, and contact cost assumptions. COGS is not in the dataset, so margin figures are illustrative.</div>
      <div class="sim-grid">
        <div>
          <div class="filter-group" style="margin-bottom:13px;" id="poolChips"></div>
          <div class="slider-row">
            <label><span>Illustrative gross margin (%)</span><strong id="lblMargin">40%</strong></label>
            <input type="range" id="slMargin" min="20" max="60" step="5" value="40">
          </div>
          <div class="slider-row">
            <label><span>Assumed causal lift in reorder rate (pp)</span><strong id="lblLift">+5.0 pp</strong></label>
            <input type="range" id="slLift" min="1" max="15" step="0.5" value="5">
          </div>
          <div class="slider-row">
            <label><span>Incentive + outreach cost per customer (£)</span><strong id="lblCost">£3.00</strong></label>
            <input type="range" id="slCost" min="1" max="10" step="0.5" value="3">
          </div>
        </div>
        <div>
          <div class="sim-out" id="simOut"></div>
          <div class="note-box" id="simPowerNote" style="margin-top:11px;"></div>
        </div>
      </div>
    </div>

    <div class="card">
      <h2>Top 10 Single Cancellation Invoices (Mega-Reversal Audit)</h2>
      <div class="sub">100% of return rows (17,914 / 17,914) carry C-prefixed invoice IDs with no explicit link to an original invoice ID.</div>
      <div class="tbl-wrap"><table id="tblTopRet"></table></div>
    </div>
  </section>

  <div class="footer-note">
    Data source: UCI Machine Learning Repository, Online Retail II (CC BY 4.0). Analysis excludes anonymous guest checkouts from CLV/cohorts, uses no deep learning or LLMs, and treats price elasticity as observational.
  </div>
</main>

<script>
const DATA = __PAYLOAD__;
const fmtGBP = (n, d=0) => "£" + Number(n).toLocaleString("en-GB", {minimumFractionDigits:d, maximumFractionDigits:d});
const fmtNum = (n) => Number(n).toLocaleString("en-GB");
const tt = document.getElementById("tooltip");
function showTip(evt, html) {
  tt.innerHTML = html;
  tt.style.display = "block";
  const x = Math.min(window.innerWidth - 275, evt.clientX + 12);
  const y = Math.max(10, evt.clientY - 12);
  tt.style.left = x + "px";
  tt.style.top = y + "px";
}
function hideTip() { tt.style.display = "none"; }

// Tabs
document.querySelectorAll(".tab-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach(p => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(btn.dataset.tab).classList.add("active");
  });
});

// ================= TAB 1 =================
let moView = "all";
function renderTab1() {
  document.querySelectorAll("[data-moview]").forEach(b => b.classList.toggle("active", b.dataset.moview === moView));
  const reset = document.getElementById("mvReset");
  reset.classList.toggle("enabled", moView !== "all");
  const labels = {
    all: "All product sales (identified net + guest checkouts)",
    known: "Identified customers split (UK vs Export)",
    returns: "Monthly return rate (% of gross product sales)"
  };
  document.getElementById("t1Summary").innerHTML = "Viewing: <strong>" + labels[moView] + "</strong>" + (moView !== "all" ? ' <span class="summary-tag">' + moView + ' <button onclick="setMoView(\'all\')">&times;</button></span>' : " · No filter applied");

  const W = 720, H = 280, m = {t:20, r:16, b:46, l:50};
  const iw = W - m.l - m.r, ih = H - m.t - m.b;
  const rows = DATA.mo;
  const bw = iw / rows.length * 0.72;
  const step = iw / rows.length;
  let maxY = 1.65;
  if (moView === "known") maxY = 1.40;
  if (moView === "returns") maxY = Math.max(10, ...rows.map(r => r.return_rate_pct)) * 1.15;

  let s = `<svg viewBox="0 0 ${W} ${H}">`;
  for (let i = 0; i <= 4; i++) {
    const val = maxY * i / 4;
    const y = m.t + ih - (val / maxY) * ih;
    s += `<line x1="${m.l}" y1="${y}" x2="${W-m.r}" y2="${y}" stroke="#e2e8f0" stroke-dasharray="3,3"/>`;
    const lbl = moView === "returns" ? val.toFixed(0) + "%" : "£" + val.toFixed(1) + "M";
    s += `<text x="${m.l-7}" y="${y+3}" text-anchor="end" font-size="10" fill="#64748b">${lbl}</text>`;
  }
  rows.forEach((r, idx) => {
    const x = m.l + idx * step + (step - bw) / 2;
    const partial = idx === rows.length - 1;
    const op = partial ? 0.45 : 0.92;
    if (moView === "all") {
      const k = r.net_known_gbp / 1e6, g = r.guest_gbp / 1e6;
      const kh = (k / maxY) * ih, gh = (g / maxY) * ih;
      s += `<rect x="${x}" y="${m.t+ih-kh}" width="${bw}" height="${Math.max(0,kh)}" fill="#1b365d" opacity="${op}" rx="1.5" onmousemove="showTip(evt,'<b>${r.year_month}${partial?' (partial)':''}</b><br>Known net: ${fmtGBP(r.net_known_gbp)}<br>Guest sales: ${fmtGBP(r.guest_gbp)}')" onmouseleave="hideTip()"/>`;
      s += `<rect x="${x}" y="${m.t+ih-kh-gh}" width="${bw}" height="${Math.max(0,gh)}" fill="#d97706" opacity="${op}" rx="1.5" onmousemove="showTip(evt,'<b>${r.year_month}${partial?' (partial)':''}</b><br>Known net: ${fmtGBP(r.net_known_gbp)}<br>Guest sales: ${fmtGBP(r.guest_gbp)}')" onmouseleave="hideTip()"/>`;
    } else if (moView === "known") {
      const uk = r.uk_known_gbp / 1e6, ex = r.export_known_gbp / 1e6;
      const uh = (uk / maxY) * ih, eh = (ex / maxY) * ih;
      s += `<rect x="${x}" y="${m.t+ih-uh}" width="${bw}" height="${Math.max(0,uh)}" fill="#1b365d" opacity="${op}" rx="1.5" onmousemove="showTip(evt,'<b>${r.year_month}</b><br>UK gross: ${fmtGBP(r.uk_known_gbp)}<br>Export gross: ${fmtGBP(r.export_known_gbp)}')" onmouseleave="hideTip()"/>`;
      s += `<rect x="${x}" y="${m.t+ih-uh-eh}" width="${bw}" height="${Math.max(0,eh)}" fill="#0f766e" opacity="${op}" rx="1.5" onmousemove="showTip(evt,'<b>${r.year_month}</b><br>UK gross: ${fmtGBP(r.uk_known_gbp)}<br>Export gross: ${fmtGBP(r.export_known_gbp)}')" onmouseleave="hideTip()"/>`;
    } else {
      const v = r.return_rate_pct;
      const vh = (v / maxY) * ih;
      const col = v > 5 ? "#c2410c" : "#0f766e";
      s += `<rect x="${x}" y="${m.t+ih-vh}" width="${bw}" height="${Math.max(0,vh)}" fill="${col}" opacity="${op}" rx="1.5" onmousemove="showTip(evt,'<b>${r.year_month}</b><br>Return rate: ${v.toFixed(2)}%<br>Returns: ${fmtGBP(r.returns_all_gbp)}')" onmouseleave="hideTip()"/>`;
    }
    if (idx % 3 === 0 || idx === rows.length - 1) {
      s += `<text x="${x+bw/2}" y="${H-m.b+14}" text-anchor="end" transform="rotate(-28 ${x+bw/2} ${H-m.b+14})" font-size="9" fill="#475569">${r.year_month}</text>`;
    }
  });
  // Holdout line after 2011-05 (idx 17)
  const hx = m.l + 18 * step;
  s += `<line x1="${hx}" y1="${m.t}" x2="${hx}" y2="${m.t+ih}" stroke="#c2410c" stroke-dasharray="4,3" stroke-width="1.3"/>`;
  s += `<text x="${hx-4}" y="${m.t+10}" text-anchor="end" font-size="9" font-weight="700" fill="#c2410c">Holdout split (Jun 2011)</text>`;
  s += `</svg>`;
  document.getElementById("svgMonthly").innerHTML = s;
  document.getElementById("moLegend").innerHTML = moView === "all"
    ? '<span><span class="ldot" style="background:#1b365d"></span>Identified Customers (Net GBP)</span><span><span class="ldot" style="background:#d97706"></span>Anonymous Guest Sales</span><span>Faded bar = Dec 1 to 9, 2011</span>'
    : moView === "known"
      ? '<span><span class="ldot" style="background:#1b365d"></span>United Kingdom</span><span><span class="ldot" style="background:#0f766e"></span>Export (Non-UK)</span>'
      : '<span><span class="ldot" style="background:#0f766e"></span>Under 5%</span><span><span class="ldot" style="background:#c2410c"></span>Spike (&gt;5%, driven by mega-reversals)</span>';

  // Top 10 countries SVG
  const ctop = DATA.countries.slice(0, 10);
  const cW = 470, cH = 280, cm = {t:10, r:64, b:20, l:105};
  const ciw = cW - cm.l - cm.r, cih = cH - cm.t - cm.b;
  const maxC = ctop[0].net_rev_gbp;
  let cs = `<svg viewBox="0 0 ${cW} ${cH}">`;
  const ch = cih / ctop.length;
  ctop.forEach((c, i) => {
    const y = cm.t + i * ch + 4;
    const bh = ch - 8;
    const w = Math.max(3, (c.net_rev_gbp / maxC) * ciw);
    const col = c.country === "United Kingdom" ? "#1b365d" : "#0f766e";
    cs += `<text x="${cm.l-7}" y="${y+bh/2+3}" text-anchor="end" font-size="10" fill="#334155">${c.country}</text>`;
    cs += `<rect x="${cm.l}" y="${y}" width="${w}" height="${bh}" fill="${col}" rx="3" onmousemove="showTip(evt,'<b>${c.country}</b><br>Net rev: ${fmtGBP(c.net_rev_gbp)} (${c.rev_share_pct}%)<br>Customers: ${fmtNum(c.n_customers)}<br>Return rate: ${c.return_rate_pct}%')" onmouseleave="hideTip()"/>`;
    cs += `<text x="${cm.l+w+5}" y="${y+bh/2+3}" font-size="9.5" font-weight="700" fill="#1e293b">£${(c.net_rev_gbp/1e6).toFixed(2)}M</text>`;
  });
  cs += `</svg>`;
  document.getElementById("svgCountries").innerHTML = cs;

  // Waterfall table
  let wt = `<thead><tr><th>Cleaning step</th><th class="num">Rows</th><th class="num">Gross Value (GBP)</th><th>Audit note</th></tr></thead><tbody>`;
  DATA.wf.forEach(r => {
    wt += `<tr><td><strong>${r.step}</strong></td><td class="num">${fmtNum(r.rows)}</td><td class="num">${fmtGBP(r.gross_value_gbp, 2)}</td><td>${r.note}</td></tr>`;
  });
  wt += `</tbody>`;
  document.getElementById("tblWaterfall").innerHTML = wt;
}
function setMoView(v) { moView = v; renderTab1(); }
document.querySelectorAll("[data-moview]").forEach(b => b.addEventListener("click", () => setMoView(b.dataset.moview)));
document.getElementById("mvReset").addEventListener("click", () => setMoView("all"));

// ================= TAB 2 =================
let edim = "All", cmet = "active";
function renderTab2() {
  document.querySelectorAll("[data-edim]").forEach(b => b.classList.toggle("active", b.dataset.edim === edim));
  document.querySelectorAll("[data-cmet]").forEach(b => b.classList.toggle("active", b.dataset.cmet === cmet));
  const changed = edim !== "All" || cmet !== "active";
  document.getElementById("t2Reset").classList.toggle("enabled", changed);
  let tags = "";
  if (edim !== "All") tags += ` <span class="summary-tag">${edim} <button onclick="edim='All';renderTab2()">&times;</button></span>`;
  if (cmet !== "active") tags += ` <span class="summary-tag">Cohort: Revenue % <button onclick="cmet='active';renderTab2()">&times;</button></span>`;
  document.getElementById("t2Summary").innerHTML = `Viewing: <strong>${edim === "All" ? "All buyer dimensions" : edim}</strong> · Cohort metric: <strong>${cmet === "active" ? "Active buyer %" : "Revenue % of Month 0"}</strong>` + (tags || " · No filters applied");

  // Lorenz SVG
  const W = 560, H = 270, m = {t:16, r:20, b:40, l:48};
  const iw = W - m.l - m.r, ih = H - m.t - m.b;
  const px = p => m.l + (p/100)*iw, py = p => m.t + ih - (p/100)*ih;
  const pts = DATA.lorenz.map(d => `${px(d.cum_cust_pct)},${py(d.cum_rev_pct)}`).join(" ");
  let ls = `<svg viewBox="0 0 ${W} ${H}">`;
  for (let i = 0; i <= 4; i++) {
    const v = i*25;
    ls += `<line x1="${m.l}" y1="${py(v)}" x2="${W-m.r}" y2="${py(v)}" stroke="#e2e8f0" stroke-dasharray="3,3"/>`;
    ls += `<text x="${m.l-6}" y="${py(v)+3}" text-anchor="end" font-size="9.5" fill="#64748b">${v}%</text>`;
    ls += `<text x="${px(v)}" y="${H-m.b+15}" text-anchor="middle" font-size="9.5" fill="#64748b">${v}%</text>`;
  }
  ls += `<line x1="${px(0)}" y1="${py(0)}" x2="${px(100)}" y2="${py(100)}" stroke="#94a3b8" stroke-dasharray="4,3"/>`;
  ls += `<polygon points="${pts} ${px(100)},${py(100)} ${px(0)},${py(0)}" fill="#1b365d" opacity="0.10"/>`;
  ls += `<polyline points="${pts}" fill="none" stroke="#1b365d" stroke-width="2.5"/>`;
  const p80 = DATA.lorenz[80].cum_rev_pct;
  ls += `<circle cx="${px(80)}" cy="${py(p80)}" r="4.5" fill="#c2410c"/>`;
  ls += `<text x="${px(76)}" y="${py(p80)-10}" text-anchor="end" font-size="10" font-weight="700" fill="#c2410c">Top 20% = ${(100-p80).toFixed(1)}% of rev</text>`;
  ls += `<text x="${m.l+iw/2}" y="${H-6}" text-anchor="middle" font-size="10" fill="#475569">Cumulative customers (lowest to highest spend)</text>`;
  ls += `<text x="${m.l+10}" y="${m.t+16}" font-size="10.5" font-weight="700" fill="#1b365d">Net Gini = ${DATA.p2.gini_net.toFixed(3)}</text>`;
  DATA.lorenz.filter((d,i)=>i%5===0).forEach(d=>{
    ls += `<circle cx="${px(d.cum_cust_pct)}" cy="${py(d.cum_rev_pct)}" r="6" fill="transparent" onmousemove="showTip(evt,'Bottom ${d.cum_cust_pct}% of customers = ${d.cum_rev_pct.toFixed(1)}% of rev<br>Top ${100-d.cum_cust_pct}% = ${(100-d.cum_rev_pct).toFixed(1)}%')" onmouseleave="hideTip()"/>`;
  });
  ls += `</svg>`;
  document.getElementById("svgLorenz").innerHTML = ls;

  // Gaps SVG
  const gh = DATA.gap_hist, gm = {t:18, r:16, b:46, l:42};
  const giw = W - gm.l - gm.r, gih = H - gm.t - gm.b;
  const gmax = Math.max(...gh.map(d=>d.share_pct)) * 1.18;
  const gst = giw / gh.length, gbw = gst * 0.72;
  let gs = `<svg viewBox="0 0 ${W} ${H}">`;
  gh.forEach((d,i)=>{
    const x = gm.l + i*gst + (gst-gbw)/2;
    const h = (d.share_pct/gmax)*gih;
    const col = i <= 6 ? "#0f766e" : (i === 7 ? "#d97706" : "#94a3b8");
    gs += `<rect x="${x}" y="${gm.t+gih-h}" width="${gbw}" height="${h}" fill="${col}" rx="2" onmousemove="showTip(evt,'<b>${d.bin}</b><br>${fmtNum(d.n_gaps)} gaps (${d.share_pct.toFixed(1)}%)')" onmouseleave="hideTip()"/>`;
    gs += `<text x="${x+gbw/2}" y="${gm.t+gih-h-4}" text-anchor="middle" font-size="8.5" font-weight="600" fill="#1e293b">${d.share_pct.toFixed(0)}%</text>`;
    gs += `<text x="${x+gbw/2}" y="${H-gm.b+13}" text-anchor="end" transform="rotate(-26 ${x+gbw/2} ${H-gm.b+13})" font-size="8.5" fill="#475569">${d.bin}</text>`;
  });
  const lx = gm.l + 7*gst;
  gs += `<line x1="${lx}" y1="${gm.t}" x2="${lx}" y2="${gm.t+gih}" stroke="#c2410c" stroke-dasharray="4,3" stroke-width="1.3"/>`;
  gs += `<text x="${lx+4}" y="${gm.t+14}" font-size="9.5" font-weight="700" fill="#c2410c">92.7% &le; 180d</text>`;
  gs += `</svg>`;
  document.getElementById("svgGaps").innerHTML = gs;

  // Econ table
  const eRows = edim === "All" ? DATA.econ : DATA.econ.filter(r => r.dimension === edim);
  let et = `<thead><tr><th>Dimension</th><th>Segment</th><th class="num">Customers</th><th class="num">Cust %</th><th class="num">Net Rev (GBP)</th><th class="num">Rev %</th><th class="num">Avg Orders</th><th class="num">Return %</th></tr></thead><tbody>`;
  eRows.forEach(r => {
    et += `<tr><td>${r.dimension}</td><td><strong>${r.segment}</strong></td><td class="num">${fmtNum(r.n_customers)}</td><td class="num">${r.cust_share_pct.toFixed(1)}%</td><td class="num">${fmtGBP(r.net_rev_gbp)}</td><td class="num">${r.net_rev_share_pct.toFixed(1)}%</td><td class="num">${r.avg_orders.toFixed(1)}</td><td class="num" style="color:${r.return_rate_pct>8?'#c2410c':'inherit'};font-weight:${r.return_rate_pct>8?'700':'400'}">${r.return_rate_pct.toFixed(2)}%</td></tr>`;
  });
  et += `</tbody>`;
  document.getElementById("tblEcon").innerHTML = et;

  // Cohort heatmap
  const cData = cmet === "active" ? DATA.coh_act : DATA.coh_rev;
  document.getElementById("cohTitle").textContent = cmet === "active"
    ? "Monthly Acquisition Cohort Retention (Active Buyers %)"
    : "Monthly Acquisition Cohort Revenue Retention (% of Month 0 Gross)";
  const maxC = cmet === "active" ? 50 : 120;
  let ct = `<thead><tr><th>Cohort (${cmet==="active"?"n":"M0 £"})</th>` + Array.from({length:12},(_,i)=>`<th>M+${i+1}</th>`).join("") + `</tr></thead><tbody>`;
  cData.forEach(row => {
    const lbl = cmet === "active" ? `${row.cohort} (n=${fmtNum(row.size)})` : `${row.cohort} (£${Math.round(row.size/1000)}k)`;
    ct += `<tr><td class="clbl">${lbl}</td>`;
    row.vals.forEach((v, mIdx) => {
      if (v === null) { ct += `<td style="background:#f8fafc;color:#cbd5e1">-</td>`; return; }
      const t = Math.min(1, v / maxC);
      const r = Math.round(240 - t * 213), g = Math.round(249 - t * 195), b = Math.round(255 - t * 162);
      const txt = t > 0.52 ? "#fff" : "#0f172a";
      ct += `<td style="background:rgb(${r},${g},${b});color:${txt}" onmousemove="showTip(evt,'Cohort ${row.cohort} · M+${mIdx+1}<br><strong>${v.toFixed(1)}%</strong>')" onmouseleave="hideTip()">${v.toFixed(0)}%</td>`;
    });
    ct += `</tr>`;
  });
  ct += `</tbody>`;
  document.getElementById("tblCohort").innerHTML = ct;
}
document.querySelectorAll("[data-edim]").forEach(b => b.addEventListener("click", () => { edim = b.dataset.edim; renderTab2(); }));
document.querySelectorAll("[data-cmet]").forEach(b => b.addEventListener("click", () => { cmet = b.dataset.cmet; renderTab2(); }));
document.getElementById("t2Reset").addEventListener("click", () => { edim = "All"; cmet = "active"; renderTab2(); });

// ================= TAB 3 =================
let activeSeg = "All";
(function initSegButtons() {
  const grp = document.getElementById("segFilterGroup");
  DATA.segments.forEach(s => {
    const btn = document.createElement("button");
    btn.className = "chip";
    btn.dataset.seg = s.segment_name;
    btn.textContent = s.segment_name;
    grp.appendChild(btn);
  });
  grp.addEventListener("click", e => {
    if (e.target.dataset && e.target.dataset.seg) { activeSeg = e.target.dataset.seg; renderTab3(); }
  });
})();
document.getElementById("segReset").addEventListener("click", () => { activeSeg = "All"; renderTab3(); });

function renderTab3() {
  document.querySelectorAll("[data-seg]").forEach(b => b.classList.toggle("active", b.dataset.seg === activeSeg));
  document.getElementById("segReset").classList.toggle("enabled", activeSeg !== "All");
  document.getElementById("t3Summary").innerHTML = activeSeg === "All"
    ? "Viewing: <strong>All 5,852 identified customers</strong> · Calibration: Dec 2009 to May 2011 · Holdout: Jun to Dec 2011 (192 days)"
    : `Viewing segment: <strong>${activeSeg}</strong> <span class="summary-tag">${activeSeg} <button onclick="activeSeg='All';renderTab3()">&times;</button></span>`;

  const ca = DATA.clv_audit;
  let kpiHtml = "";
  if (activeSeg === "All") {
    kpiHtml = `
      <div class="kpi teal"><div class="k">BG/NBD Order Forecast</div><div class="v">${fmtNum(Math.round(ca.orders_bgnbd.pred_total))}</div><div class="s">Actual: ${fmtNum(Math.round(ca.orders_bgnbd.actual_total))} (${ca.orders_bgnbd.agg_bias_pct}% error)</div></div>
      <div class="kpi"><div class="k">CLV Revenue Forecast</div><div class="v">£${(ca.revenue_clv.pred_total/1e6).toFixed(2)}M</div><div class="s">Actual: £${(ca.revenue_clv.actual_total/1e6).toFixed(2)}M (Q4 spike)</div></div>
      <div class="kpi amber"><div class="k">Best ML AUC (RF)</div><div class="v">${DATA.ml_comp[0].roc_auc.toFixed(3)}</div><div class="s">BG/NBD alone: 0.807</div></div>
      <div class="kpi coral"><div class="k">Top 20% Rev Capture</div><div class="v">${DATA.lift[1].cum_rev_capture_pct.toFixed(1)}%</div><div class="s">Of all holdout revenue</div></div>`;
  } else {
    const s = DATA.segments.find(x => x.segment_name === activeSeg);
    kpiHtml = `
      <div class="kpi"><div class="k">Customers in Segment</div><div class="v">${fmtNum(s.n_customers)}</div><div class="s">${s.cust_share_pct.toFixed(1)}% of known base</div></div>
      <div class="kpi teal"><div class="k">Historical Net Revenue</div><div class="v">£${(s.total_net_rev_gbp/1e6).toFixed(2)}M</div><div class="s">${s.rev_share_pct.toFixed(1)}% of total net rev</div></div>
      <div class="kpi amber"><div class="k">Median Recency / Days</div><div class="v">${Math.round(s.median_recency_days)}d</div><div class="s">Median ${s.median_order_days} active order days</div></div>
      <div class="kpi coral"><div class="k">Mean Return Rate</div><div class="v">${s.mean_return_rate_pct.toFixed(1)}%</div><div class="s">Next 6m CLV: £${(s.pred_next6m_rev_gbp/1e6).toFixed(2)}M</div></div>`;
  }
  document.getElementById("t3Kpis").innerHTML = kpiHtml;

  // CLV calibration chart
  const cf = DATA.clv_freq, W = 560, H = 260, m = {t:18, r:14, b:44, l:42};
  const iw = W-m.l-m.r, ih = H-m.t-m.b;
  const maxO = 9.0, st = iw/cf.length, bw = st*0.24;
  let cs = `<svg viewBox="0 0 ${W} ${H}">`;
  for (let i=0;i<=4;i++){
    const v = maxO*i/4, y = m.t+ih-(v/maxO)*ih;
    cs += `<line x1="${m.l}" y1="${y}" x2="${W-m.r}" y2="${y}" stroke="#e2e8f0" stroke-dasharray="3,3"/>`;
    cs += `<text x="${m.l-6}" y="${y+3}" text-anchor="end" font-size="9.5" fill="#64748b">${v.toFixed(1)}</text>`;
  }
  cf.forEach((d,i)=>{
    const cx = m.l + i*st + st/2;
    const vals = [
      {v:d.actual_avg_orders, col:"#1b365d", nm:"Actual"},
      {v:d.pred_avg_orders_bgnbd, col:"#0f766e", nm:"BG/NBD"},
      {v:d.pred_avg_orders_naive, col:"#c2410c", nm:"Naive"}
    ];
    vals.forEach((o,j)=>{
      const h = (o.v/maxO)*ih;
      cs += `<rect x="${cx + (j-1.5)*bw}" y="${m.t+ih-h}" width="${bw-1}" height="${h}" fill="${o.col}" rx="1.5" onmousemove="showTip(evt,'<b>${d.x_bin}</b><br>${o.nm}: ${o.v.toFixed(2)} orders<br>n = ${fmtNum(d.n_customers)}')" onmouseleave="hideTip()"/>`;
    });
    cs += `<text x="${cx}" y="${H-m.b+15}" text-anchor="middle" font-size="8.6" fill="#475569">${d.x_bin.replace(" repeats","").replace(" repeat","")}</text>`;
  });
  cs += `</svg>`;
  document.getElementById("svgClvCalib").innerHTML = cs;

  // K-Means sweep SVG
  const sw = DATA.sweep, sm = {t:18, r:16, b:38, l:42};
  const siw = W-sm.l-sm.r, sih = H-sm.t-sm.b;
  const kx = k => sm.l + ((k-2)/6)*siw, sy = v => sm.t+sih-((v-0.18)/0.54)*sih;
  let ss = `<svg viewBox="0 0 ${W} ${H}">`;
  [0.2,0.3,0.4,0.5,0.6,0.7].forEach(v=>{
    ss += `<line x1="${sm.l}" y1="${sy(v)}" x2="${W-sm.r}" y2="${sy(v)}" stroke="#e2e8f0" stroke-dasharray="3,3"/>`;
    ss += `<text x="${sm.l-6}" y="${sy(v)+3}" text-anchor="end" font-size="9.5" fill="#64748b">${v.toFixed(1)}</text>`;
  });
  ss += `<line x1="${kx(5)}" y1="${sm.t}" x2="${kx(5)}" y2="${sm.t+sih}" stroke="#c2410c" stroke-dasharray="3,3" stroke-width="1.4"/>`;
  ss += `<text x="${kx(5)+5}" y="${sm.t+14}" font-size="9.5" font-weight="700" fill="#c2410c">Chosen k = 5</text>`;
  ss += `<polyline points="${sw.map(d=>`${kx(d.k)},${sy(d.silhouette)}`).join(" ")}" fill="none" stroke="#1b365d" stroke-width="2.4"/>`;
  ss += `<polyline points="${sw.map(d=>`${kx(d.k)},${sy(d.ari_vs_ward)}`).join(" ")}" fill="none" stroke="#0f766e" stroke-width="2.1" stroke-dasharray="5,3"/>`;
  sw.forEach(d=>{
    ss += `<circle cx="${kx(d.k)}" cy="${sy(d.silhouette)}" r="4" fill="#1b365d" onmousemove="showTip(evt,'k=${d.k}<br>Silhouette: ${d.silhouette.toFixed(3)}<br>ARI vs Ward: ${d.ari_vs_ward.toFixed(3)}')" onmouseleave="hideTip()"/>`;
    ss += `<circle cx="${kx(d.k)}" cy="${sy(d.ari_vs_ward)}" r="4" fill="#0f766e" onmousemove="showTip(evt,'k=${d.k}<br>ARI vs Ward: ${d.ari_vs_ward.toFixed(3)}<br>Min cluster: ${d.min_cluster_pct}%')" onmouseleave="hideTip()"/>`;
    ss += `<text x="${kx(d.k)}" y="${H-sm.b+15}" text-anchor="middle" font-size="9.5" fill="#475569">k=${d.k}</text>`;
  });
  ss += `</svg>`;
  document.getElementById("svgSweep").innerHTML = ss;

  // Segments table
  let stbl = `<thead><tr><th>Segment</th><th class="num">Customers</th><th class="num">Cust %</th><th class="num">Rev %</th><th class="num">Med. Recency</th><th class="num">Med. Days</th><th class="num">Mean AOV</th><th class="num">Return %</th><th class="num">Next 6m CLV</th></tr></thead><tbody>`;
  DATA.segments.forEach(s => {
    const hl = s.segment_name === activeSeg ? "hl" : "";
    stbl += `<tr class="${hl}" style="cursor:pointer" onclick="activeSeg='${s.segment_name}';renderTab3()"><td><strong>${s.segment_name}</strong></td><td class="num">${fmtNum(s.n_customers)}</td><td class="num">${s.cust_share_pct.toFixed(1)}%</td><td class="num">${s.rev_share_pct.toFixed(1)}%</td><td class="num">${Math.round(s.median_recency_days)}d</td><td class="num">${s.median_order_days}</td><td class="num">${fmtGBP(s.mean_aov_gbp)}</td><td class="num" style="color:${s.mean_return_rate_pct>10?'#c2410c':'inherit'};font-weight:${s.mean_return_rate_pct>10?'700':'400'}">${s.mean_return_rate_pct.toFixed(1)}%</td><td class="num">£${(s.pred_next6m_rev_gbp/1e6).toFixed(2)}M</td></tr>`;
  });
  stbl += `</tbody>`;
  document.getElementById("tblSegments").innerHTML = stbl;

  // ROC SVG
  const rm = {t:14, r:16, b:36, l:40}, riw = W-rm.l-rm.r, rih = 220-rm.t-rm.b;
  const rx = v => rm.l + v*riw, ry = v => rm.t+rih - v*rih;
  const rCols = {
    "Random Forest":"#1b365d", "Gradient Boosting (HistGBM)":"#0f766e",
    "BG/NBD (Unsupervised Baseline)":"#c2410c", "Logistic Regression":"#d97706"
  };
  let rs = `<svg viewBox="0 0 ${W} 220">`;
  rs += `<line x1="${rx(0)}" y1="${ry(0)}" x2="${rx(1)}" y2="${ry(1)}" stroke="#cbd5e1" stroke-dasharray="4,3"/>`;
  [0,0.5,1].forEach(v=>{
    rs += `<text x="${rm.l-6}" y="${ry(v)+3}" text-anchor="end" font-size="9" fill="#64748b">${v.toFixed(1)}</text>`;
    rs += `<text x="${rx(v)}" y="${220-rm.b+13}" text-anchor="middle" font-size="9" fill="#64748b">${v.toFixed(1)}</text>`;
  });
  DATA.ml_comp.forEach(row=>{
    const pts = DATA.roc_calib.roc[row.model].map(p=>`${rx(p.fpr)},${ry(p.tpr)}`).join(" ");
    rs += `<polyline points="${pts}" fill="none" stroke="${rCols[row.model]||'#64748b'}" stroke-width="2.1"/>`;
  });
  rs += `</svg>`;
  document.getElementById("svgRoc").innerHTML = rs;

  let mlt = `<thead><tr><th>Model (5-Fold OOF)</th><th class="num">ROC-AUC</th><th class="num">Brier</th><th class="num">Top 20% Lift</th></tr></thead><tbody>`;
  DATA.ml_comp.forEach(r => {
    mlt += `<tr><td><span class="ldot" style="background:${rCols[r.model]||'#64748b'}"></span><strong>${r.model.replace(" (Unsupervised Baseline)"," (4 params)")}</strong></td><td class="num">${r.roc_auc.toFixed(4)}</td><td class="num">${r.brier_score.toFixed(4)}</td><td class="num">${r.top20_lift.toFixed(2)}x</td></tr>`;
  });
  mlt += `</tbody>`;
  document.getElementById("tblMl").innerHTML = mlt;

  // Decile lift SVG
  const lf = DATA.lift, lm = {t:18, r:42, b:36, l:40}, liw = W-lm.l-lm.r, lih = 245-lm.t-lm.b;
  const lst = liw/lf.length, lbw = lst*0.64;
  let lfs = `<svg viewBox="0 0 ${W} 245">`;
  lf.forEach((d,i)=>{
    const x = lm.l + i*lst + (lst-lbw)/2;
    const h = (d.actual_reorder_pct/105)*lih;
    lfs += `<rect x="${x}" y="${lm.t+lih-h}" width="${lbw}" height="${h}" fill="#1b365d" opacity="0.88" rx="2" onmousemove="showTip(evt,'<b>Decile ${d.decile}</b><br>Actual reorder: ${d.actual_reorder_pct.toFixed(1)}%<br>Cum. revenue captured: ${d.cum_rev_capture_pct.toFixed(1)}%')" onmouseleave="hideTip()"/>`;
    lfs += `<text x="${x+lbw/2}" y="${lm.t+lih-h-4}" text-anchor="middle" font-size="8.2" fill="#1e293b">${Math.round(d.actual_reorder_pct)}%</text>`;
    lfs += `<text x="${x+lbw/2}" y="${245-lm.b+13}" text-anchor="middle" font-size="8.6" fill="#475569">D${d.decile}</text>`;
  });
  const cpts = lf.map((d,i)=>`${lm.l+i*lst+lst/2},${lm.t+lih-(d.cum_rev_capture_pct/105)*lih}`).join(" ");
  lfs += `<polyline points="${cpts}" fill="none" stroke="#c2410c" stroke-width="2.4"/>`;
  lf.forEach((d,i)=>{
    lfs += `<circle cx="${lm.l+i*lst+lst/2}" cy="${lm.t+lih-(d.cum_rev_capture_pct/105)*lih}" r="3.5" fill="#c2410c"/>`;
  });
  lfs += `<text x="${lm.l+1.5*lst+12}" y="${lm.t+lih-(lf[1].cum_rev_capture_pct/105)*lih+14}" font-size="9.5" font-weight="700" fill="#c2410c">Top 20% = ${lf[1].cum_rev_capture_pct.toFixed(1)}% rev</text>`;
  lfs += `</svg>`;
  document.getElementById("svgLift").innerHTML = lfs;
}

// ================= TAB 4 =================
let retView = "all", bundSort = "count", bundQuery = "", poolIdx = 1;
function renderTab4() {
  document.querySelectorAll("[data-rview]").forEach(b => b.classList.toggle("active", b.dataset.rview === retView));
  document.querySelectorAll("[data-bsort]").forEach(b => b.classList.toggle("active", b.dataset.bsort === bundSort));
  document.getElementById("t4Reset").classList.toggle("enabled", retView !== "all" || bundSort !== "count" || bundQuery !== "");
  document.getElementById("t4Summary").innerHTML = `Viewing: <strong>${retView==="all"?"All returns included (3.65% gross)":"Excluding Top 5 mega-reversals (2.17% gross)"}</strong> · Bundles: <strong>${bundSort==="count"?"Co-basket volume":"Highest lift"}</strong>`;

  // Returns by qty bucket SVG
  const W = 540, H = 240, m = {t:18, r:16, b:46, l:42}, iw = W-m.l-m.r, ih = H-m.t-m.b;
  const rq = DATA.ret_qty, maxR = Math.max(...rq.map(d=>d.return_rate_val_pct)) * 1.22;
  const st = iw/rq.length, bw = st*0.66;
  let rqs = `<svg viewBox="0 0 ${W} ${H}">`;
  const refLine = retView === "all" ? 3.65 : 2.17;
  const ry = m.t + ih - (refLine/maxR)*ih;
  rq.forEach((d,i)=>{
    const x = m.l+i*st+(st-bw)/2, h = (d.return_rate_val_pct/maxR)*ih;
    const col = d.return_rate_val_pct < 4 ? "#0f766e" : (d.return_rate_val_pct < 8 ? "#d97706" : "#c2410c");
    rqs += `<rect x="${x}" y="${m.t+ih-h}" width="${bw}" height="${h}" fill="${col}" rx="2" onmousemove="showTip(evt,'<b>${d.qty_bin}</b><br>Return rate: ${d.return_rate_val_pct.toFixed(1)}%<br>Return £: ${fmtGBP(d.ret_gbp)}')" onmouseleave="hideTip()"/>`;
    rqs += `<text x="${x+bw/2}" y="${m.t+ih-h-4}" text-anchor="middle" font-size="8.6" font-weight="700" fill="#1e293b">${d.return_rate_val_pct.toFixed(1)}%</text>`;
    rqs += `<text x="${x+bw/2}" y="${H-m.b+13}" text-anchor="end" transform="rotate(-24 ${x+bw/2} ${H-m.b+13})" font-size="8.3" fill="#475569">${d.qty_bin}</text>`;
  });
  rqs += `<line x1="${m.l}" y1="${ry}" x2="${W-m.r}" y2="${ry}" stroke="#1b365d" stroke-dasharray="4,3" stroke-width="1.3"/>`;
  rqs += `<text x="${m.l+6}" y="${ry-5}" font-size="9" font-weight="700" fill="#1b365d">${retView==="all"?"Overall avg: 3.65%":"Ex-top 5 avg: 2.17%"}</text>`;
  rqs += `</svg>`;
  document.getElementById("svgRetQty").innerHTML = rqs;

  // Elasticity forest plot SVG
  const el = DATA.elast, em = {t:14, r:90, b:32, l:155}, eiw = W-em.l-em.r, eih = H-em.t-em.b;
  const ex = v => em.l + ((v - (-2.4)) / 2.65) * eiw;
  const shortM = ["Pooled OLS (wavg)","SKU FE only (wavg)","Two-Way FE (wavg)","Two-Way FE (modal)","2W FE (qty<=24)","2W FE (order count)"];
  const eCols = ["#64748b","#c2410c","#c2410c","#d97706","#0f766e","#1b365d"];
  let es = `<svg viewBox="0 0 ${W} ${H}">`;
  [-2,-1,0].forEach(v=>{
    es += `<line x1="${ex(v)}" y1="${em.t}" x2="${ex(v)}" y2="${H-em.b}" stroke="${v===0?'#cbd5e1':'#e2e8f0'}" stroke-dasharray="${v===-1?'4,3':'none'}"/>`;
    es += `<text x="${ex(v)}" y="${H-em.b+14}" text-anchor="middle" font-size="9" fill="#64748b">${v.toFixed(1)}</text>`;
  });
  el.forEach((d,i)=>{
    const y = em.t + (i+0.5)*(eih/el.length);
    es += `<text x="${em.l-8}" y="${y+3}" text-anchor="end" font-size="9" fill="#334155">${shortM[i]}</text>`;
    es += `<line x1="${ex(d.ci95_low)}" y1="${y}" x2="${ex(d.ci95_high)}" y2="${y}" stroke="${eCols[i]}" stroke-width="2.4"/>`;
    es += `<circle cx="${ex(d.elasticity)}" cy="${y}" r="4.5" fill="${eCols[i]}" onmousemove="showTip(evt,'<b>${d.model}</b><br>Elasticity: ${d.elasticity.toFixed(3)}<br>95% CI: [${d.ci95_low.toFixed(2)}, ${d.ci95_high.toFixed(2)}]<br>${fmtNum(d.n_skus)} SKUs')" onmouseleave="hideTip()"/>`;
    es += `<text x="${ex(d.ci95_high)+6}" y="${y+3}" font-size="9" font-weight="700" fill="#1e293b">${d.elasticity.toFixed(2)}</text>`;
  });
  es += `</svg>`;
  document.getElementById("svgElast").innerHTML = es;

  // Bundles table
  const baseRows = bundSort === "count" ? DATA.b_count : DATA.b_lift;
  const q = bundQuery.trim().toLowerCase();
  const filt = q ? baseRows.filter(r => r.desc_a.toLowerCase().includes(q) || r.desc_b.toLowerCase().includes(q)) : baseRows;
  document.getElementById("bundTitle").textContent = bundSort === "count"
    ? "Market Basket Bundle Rules (Top Co-Purchase Volume)"
    : "Market Basket Bundle Rules (Highest Lift Matching Sets)";
  let bt = `<thead><tr><th>Product A</th><th>Product B</th><th class="num">Co-Baskets</th><th class="num">Support</th><th class="num">Conf A&rarr;B</th><th class="num">Lift</th><th class="num">Avg Basket</th></tr></thead><tbody>`;
  filt.slice(0, 15).forEach(r => {
    bt += `<tr><td>${r.desc_a}</td><td>${r.desc_b}</td><td class="num">${fmtNum(r.co_baskets)}</td><td class="num">${r.support_pct.toFixed(2)}%</td><td class="num">${r.conf_a_to_b_pct.toFixed(1)}%</td><td class="num"><strong>${r.lift.toFixed(1)}x</strong></td><td class="num">${fmtGBP(r.avg_basket_val_gbp)}</td></tr>`;
  });
  bt += `</tbody>`;
  document.getElementById("tblBundles").innerHTML = bt;

  // Top return invoices table
  const rRows = retView === "all" ? DATA.top_ret_inv.slice(0, 10) : DATA.top_ret_inv.slice(5, 15);
  let rt = `<thead><tr><th>Invoice</th><th>Month</th><th>Country</th><th>Customer ID</th><th>Primary SKU</th><th class="num">Qty</th><th class="num">Value (GBP)</th></tr></thead><tbody>`;
  rRows.forEach(r => {
    rt += `<tr><td><code>${r.invoice}</code></td><td>${r.year_month}</td><td>${r.country}</td><td>${String(r.customer_id).replace(".0","")}</td><td>${r.top_item}</td><td class="num">${fmtNum(r.abs_qty)}</td><td class="num" style="color:#c2410c;font-weight:700">${fmtGBP(r.abs_val_gbp)}</td></tr>`;
  });
  rt += `</tbody>`;
  document.getElementById("tblTopRet").innerHTML = rt;
}

// Win-Back Simulator
function initSim() {
  const pc = document.getElementById("poolChips");
  pc.innerHTML = '<span class="filter-lbl">Target pool</span>';
  DATA.pools.forEach((p, idx) => {
    const b = document.createElement("button");
    b.className = "chip" + (idx === poolIdx ? " active" : "");
    b.textContent = p.strategy.split("(")[0].trim() + ` (n=${fmtNum(p.pool_n)})`;
    b.onclick = () => { poolIdx = idx; updateSim(); };
    pc.appendChild(b);
  });
  ["slMargin", "slLift", "slCost"].forEach(id => document.getElementById(id).addEventListener("input", updateSim));
  updateSim();
}
function updateSim() {
  const p = DATA.pools[poolIdx];
  document.querySelectorAll("#poolChips .chip").forEach((b,i)=>b.classList.toggle("active", i===poolIdx));
  const mg = Number(document.getElementById("slMargin").value);
  const lift = Number(document.getElementById("slLift").value);
  const cost = Number(document.getElementById("slCost").value);
  document.getElementById("lblMargin").textContent = mg + "%";
  document.getElementById("lblLift").textContent = "+" + lift.toFixed(1) + " pp";
  document.getElementById("lblCost").textContent = "£" + cost.toFixed(2);

  const incOrders = p.pool_n * (lift / 100);
  const incGp = incOrders * p.avg_rev_gbp * (mg / 100);
  const totCost = p.pool_n * cost;
  const netProfit = incGp - totCost;
  const roi = (netProfit / totCost) * 100;
  const powered = lift >= p.mde_pp;

  document.getElementById("simOut").innerHTML = `
    <div class="sim-stat"><div class="sk">80% Power MDE (50/50 split)</div><div class="sv">${p.mde_pp.toFixed(1)} pp</div><div class="s" style="font-size:0.72rem;color:var(--muted)">${fmtNum(p.n_per_arm)} per arm · base ${p.baseline_pct}%</div></div>
    <div class="sim-stat"><div class="sk">Incremental Gross Profit</div><div class="sv">${fmtGBP(incGp)}</div><div class="s" style="font-size:0.72rem;color:var(--muted)">~${Math.round(incOrders)} extra buyers @ £${Math.round(p.avg_rev_gbp)} cap</div></div>
    <div class="sim-stat ${netProfit>=0?'pos':'neg'}"><div class="sk">Net Profit (after cost)</div><div class="sv">${netProfit>=0?'+':''}${fmtGBP(netProfit)}</div><div class="s" style="font-size:0.72rem;color:var(--muted)">Campaign cost: ${fmtGBP(totCost)}</div></div>
    <div class="sim-stat ${roi>=0?'pos':'neg'}"><div class="sk">Illustrative ROI</div><div class="sv">${roi>=0?'+':''}${Math.round(roi)}%</div><div class="s" style="font-size:0.72rem;color:var(--muted)">COGS not in dataset</div></div>`;
  document.getElementById("simPowerNote").innerHTML = powered
    ? `<strong>Powered to detect +${lift.toFixed(1)} pp:</strong> Because assumed lift exceeds the MDE (${p.mde_pp.toFixed(1)} pp), a 50/50 experiment on this pool can reliably detect it at 80% power (alpha = 0.05).`
    : `<strong>Under-powered warning:</strong> This pool (n=${fmtNum(p.pool_n)}) needs at least <strong>+${p.mde_pp.toFixed(1)} pp</strong> lift to detect reliably at 80% power. Detecting a realistic +${lift.toFixed(1)} pp lift requires a larger pool (e.g., Lapsed Repeat or Blanket).`;
}

document.querySelectorAll("[data-rview]").forEach(b => b.addEventListener("click", () => { retView = b.dataset.rview; renderTab4(); }));
document.querySelectorAll("[data-bsort]").forEach(b => b.addEventListener("click", () => { bundSort = b.dataset.bsort; renderTab4(); }));
document.getElementById("bundSearch").addEventListener("input", e => { bundQuery = e.target.value; renderTab4(); });
document.getElementById("t4Reset").addEventListener("click", () => { retView = "all"; bundSort = "count"; bundQuery = ""; document.getElementById("bundSearch").value = ""; renderTab4(); });

renderTab1();
renderTab2();
renderTab3();
renderTab4();
initSim();
</script>
</body>
</html>
"""


def main() -> None:
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    payload = build_payload()
    payload_json = json.dumps(payload, separators=(",", ":"))
    html_out = HTML_TEMPLATE.replace("__PAYLOAD__", payload_json)
    OUT_HTML.write_text(html_out, encoding="utf-8")
    print(f"Built self-contained dashboard: {OUT_HTML} ({len(html_out)/1024:.1f} KB)")


if __name__ == "__main__":
    main()

# Retail transaction analytics, customer lifetime value, and basket analysis

**Dataset:** UCI Online Retail II (`data/online_retail_II.xlsx`, Dec 1, 2009 to Dec 9, 2011; 1,067,371 raw rows)  
**Scope note:** This dataset comes from a UK-based online gift and wholesale retailer (not an Indian offline kirana shop). The analysis covers reproducible transaction cleaning, customer lifetime value modeling, propensity testing, observational-vs-causal price checks, and field-experiment power design.

**Deliverables:** [Research Brief (PDF)](report/Online_Retail_II_Brief.pdf) · [Markdown Brief](report/Online_Retail_II_Brief.md) · [Interactive Dashboard (Live)](https://neilsaxena.github.io/online-retail-clv-basket/dashboard/index.html)

---

## Key findings

- **Cleaning audit:** Removing 34,335 exact duplicates (including early Dec 2010 sheet overlap), 5,978 non-product fee/postage lines, and 5,930 zero/negative-price rows leaves 1,003,214 valid sale lines (£19.64M gross) and 17,914 return lines (7,405 C-prefixed invoices, -£0.72M, 3.65%). Guest checkouts represent 22.6% of lines but only 13.1% of gross revenue (£2.57M).
- **Concentration:** Across 5,852 identified purchasing customers, the top 1% (59 accounts) drive 31.2% of net revenue, and the top 20% drive 76.8% (net Gini = 0.737). Repeat buyers (72.4%) generate 96.7% of net revenue.
- **CLV holdout validation (Dec 2009 to May 2011 cal -> Jun to Dec 2011 holdout, 192 days):** BG/NBD predicted 7,959 repeat order days vs 8,092 actual (-1.6% error, MAE 1.09), beating a naive run-rate baseline (12,765, +57.8% error, MAE 1.58). Combined CLV predicted £3.94M vs £4.70M actual (-16.2%, largely reflecting Q4 holiday spikes and modest frequency-spend correlation).
- **Propensity bake-off (5-fold out-of-fold):** 4-parameter BG/NBD (ROC-AUC 0.807) nearly matches 20-feature Random Forest (0.809), HistGBM (0.807), and Logistic Regression (0.805). Recency alone drives 0.127 AUC drop in permutation importance. The top 20% ranked buyers capture 69.9% (£3.28M) of all holdout revenue.
- **Return risk and pricing:** Excluding the 5 largest single cancellation invoices (40.5% of all return value) cuts the overall return rate from 3.65% to 2.17%. Within-SKU two-way fixed-effects price elasticity falls from -2.17 (weighted avg price) to -1.48 (modal monthly price), -1.25 (qty <= 24), and -0.47 (order count), showing bulk volume discounts inflate naive estimates.
- **Bundles:** Out of 35,134 multi-item baskets (2 to 100 SKUs), Jumbo Bag Pink Polkadot + Jumbo Bag Red Retrospot lead volume (1,190 baskets, 6.5x lift), while matching gift sets reach >200x lift.

![BG/NBD out-of-time calibration by prior repeat bin and aggregate forecast accuracy](outputs/figures/fig4_clv_holdout_calibration.png)

![5-fold out-of-fold ROC curves and decile targeting lift](outputs/figures/fig6_propensity_ml_and_lift.png)

---

## Key outputs

- `report/Online_Retail_II_Brief.pdf` — plain-language analytical brief with all 8 figures embedded.
- `report/Online_Retail_II_Brief.md` — humanized markdown source of the brief.
- `dashboard/index.html` — interactive light-theme HTML/CSS/JS dashboard (zero CDNs, zero server required).
- `outputs/figures/` — 8 publication-grade 300-DPI PNG charts.
- `outputs/tables/` — 22 CSV/JSON audit, modeling, elasticity, bundle, and A/B power tables.
- `outputs/data/` — cleaned line-item gzip caches, order-level, customer-level, and CLV-scored datasets.

---

## Pipeline (run in order)

```bash
pip install -r requirements.txt
python src/01_etl_clean_retail.py         # Stream Excel, dedup overlap, separate fees/returns/guests
python src/02_cohorts_pareto_and_returns.py # Lorenz/Gini, cohorts, purchase gaps, mega-reversal audit
python src/03_clv_segments_and_ml.py      # BG/NBD + Gamma-Gamma, K-Means k=5, 5-fold ML bake-off, A/B power
python src/03b_elasticity_and_bundles.py  # Two-way FE price elasticity + pairwise Market Basket rules
python src/04_visualizations.py           # Generate 8 300-DPI PNG figures
python src/05_build_html_dashboard.py     # Build interactive dashboard/index.html
python src/06_export_pdf.py               # Export report/Online_Retail_II_Brief.pdf via headless Chrome
```

---

## Data source

- **Dataset:** Chen, D. (2019). *Online Retail II*. UCI Machine Learning Repository (`CC BY 4.0`)
- **Download:** https://archive.ics.uci.edu/dataset/502/online+retail+ii

# Customer value, repeat buying, and return risk in two years of UK online retail transactions

Analytical brief using UCI Online Retail II (December 2009 to December 2011)

## Summary

Most small and mid-sized retailers do not lose money evenly across their catalog or customer base. In this study of 1,067,371 raw transaction lines from a UK-based online gift and wholesale retailer (UCI Online Retail II, December 1, 2009 to December 9, 2011), revenue is heavily skewed toward repeat buyers, returns are dominated by a handful of huge cancelled bulk orders, and simple statistical models match complex tree ensembles at predicting who will buy again.

After cleaning duplicate overlap rows, postage and fee codes, zero-price write-offs, and cancellations, net product sales total £18.93 million across 1,003,214 valid sale lines. Anonymous guest checkouts make up 22.6% of rows but only 13.1% of gross revenue (£2.57 million). Across the 5,852 identified purchasing customers, the top 1% (59 buyers) generate 31.2% of net revenue, and the top 20% generate 76.8% (net Gini coefficient = 0.737). Repeat customers make up 72.4% of identified accounts and bring in 96.7% of net revenue.

Four practical findings stand out for retention, merchandising, and experiment design. First, a 4-parameter Buy-Till-You-Die model (BG/NBD) trained on the first 18 months predicts 7,959 repeat order days in the next 192 days, compared with 8,092 actual days (-1.6% error, MAE 1.09). A naive historical run-rate baseline over-predicts by 57.8% (12,765 days, MAE 1.58). Second, in a 5-fold cross-validated bake-off, BG/NBD alone (ROC-AUC 0.807) nearly ties 20-feature Random Forest (0.809), gradient boosting (0.807), and logistic regression (0.805). Recency alone accounts for more than five times the predictive power of any other variable. Third, 5 single cancellation invoices account for 40.5% (£290,000) of all product returns (£716,426). Dropping just those 5 invoices lowers the overall return rate from 3.65% to 2.17%. Fourth, naive price elasticity estimates (-2.17 on weighted average monthly price) shrink dramatically once bulk discounts are stripped out, dropping to -1.25 on small retail lines and -0.47 on order count.

This dataset comes from a UK online gift wholesaler, not an Indian offline retail shop. It serves as an empirical methods study covering transaction cleaning, out-of-time customer value forecasting, model comparison, bias checks on observational pricing, and statistical power planning for field experiments.

---

## 1. Data cleaning and revenue reconciliation

Raw transaction exports rarely add up cleanly on the first pass. The UCI Online Retail II workbook contains two Excel sheets (`Year 2009-2010` with 525,461 rows and `Year 2010-2011` with 541,910 rows) that overlap during December 1 to 9, 2010. Combining both sheets blindly double-counts those days and mixes postage, bank charges, and accounting write-offs into product sales.

| Cleaning step | Rows | Gross value (GBP) | Audit note |
| --- | ---: | ---: | --- |
| 1. Raw combined sheets | 1,067,371 | 19,287,251 | Both Excel tabs stacked before deduplication |
| 2. Exact duplicate rows removed | 34,335 | 431,717 | Overlapping Dec 2010 dates plus repeated lines |
| 3. Non-product SKUs separated | 5,978 | -70,732 | Postage, manual adjustments, bank fees, gift codes |
| 4. Zero or negative price rows | 5,930 | 0 | Damaged stock markers and free replacements |
| 5. Product cancellations/returns | 17,914 | -716,426 | 7,405 C-prefixed invoices kept in returns ledger |
| 6. Valid gross product sales | 1,003,214 | 19,642,692 | All valid product sales (known plus guest) |
| 7a. Guest sales (no Customer ID) | 226,637 | 2,574,124 | 13.1% of gross revenue; excluded from CLV/cohorts |
| 7b. Known-customer gross sales | 776,577 | 17,068,568 | 5,852 purchasing customers, 36,594 orders |
| 7c. Known-customer returns | 17,586 | -709,953 | Matched to accounts for net revenue and return rate |

Every row removed is logged in the cleaning table above. One subtle edge case shows up when matching returns to buyers: 23 identified customer IDs have return credits (-£1,406 total) but no purchase rows inside the window, so identified buyer net revenue reconciles exactly as £17,068,568 minus £709,953 plus £1,406 = £16,360,021. UK accounts generate 83.7% of known gross revenue (83.5% net), while export accounts across 40+ countries make up the remaining 16.5%. December 2011 is a partial month covering only December 1 to 9, so all monthly trend charts mark it as incomplete and all elasticity models exclude it.

![Monthly revenue mix showing Q4 holiday spikes and the auditable line-item cleaning pipeline](../outputs/figures/fig1_cleaning_and_revenue_trends.png)

Seasonality is sharp. In both 2010 and 2011, revenue surges in September through November ahead of Christmas (peaking around £1.4 million per month including guest checkouts), then drops sharply in January and February. That Q4 wave matters when interpreting holdout forecasts later in this brief.

---

## 2. Revenue concentration, cohorts, and repeat rhythm

Online retail data often hides a wholesale tier inside regular consumer orders. To measure how uneven the buyer base is, a Lorenz curve is computed on net customer revenue and buyers are split three ways: by total orders, by geography, and by an order-scale proxy (wholesale-proxy accounts average at least £1,000 per order or at least 300 units per active purchase day).

| Buyer group | Customers | Customer share | Net revenue share | Avg orders | Return rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| One-time (1 order) | 1,618 | 27.7% | 3.3% | 1.0 | 2.41% |
| Light repeat (2 to 4 orders) | 2,093 | 35.8% | 11.8% | 2.8 | 14.49% |
| Core repeat (5 to 9 orders) | 1,180 | 20.2% | 17.1% | 6.6 | 2.42% |
| Power buyer (10+ orders) | 961 | 16.4% | 67.7% | 22.3 | 2.61% |
| United Kingdom | 5,334 | 91.2% | 83.5% | 6.3 | 4.38% |
| Export (non-UK) | 518 | 8.9% | 16.5% | 6.2 | 2.96% |
| Regular retail-proxy | 4,612 | 78.8% | 41.4% | 5.5 | 2.19% |
| Wholesale-proxy | 1,240 | 21.2% | 58.6% | 9.1 | 5.49% |

Two patterns jump out immediately. First, power buyers (16.4% of identified accounts) bring in more than two-thirds of net revenue (67.7%), and the top 5% (293 customers) alone bring in 51.2%. Second, light repeat buyers show an eye-catching 14.49% return rate, nearly six times higher than every other frequency tier. That spike does not come from typical shoppers sending back small gifts. It comes from two giant cancelled bulk orders placed by 2-order accounts, covered in Section 5.

![Lorenz curve showing net revenue Gini of 0.737 and repeat-buyer share vs customer share](../outputs/figures/fig2_pareto_and_buyer_economics.png)

Looking at monthly acquisition cohorts confirms that the business behaves like a steady restocking supplier rather than a typical consumer app with steep decay. Across all full months through November 2011, average active retention sits at 23.3% in Month 1, 22.2% in Month 6, and 22.7% in Month 12. The diagonal bright bands in Figure 3A line up with October and November 2010 and November 2011, showing older cohorts waking back up for holiday inventory orders.

![Monthly acquisition cohort retention heatmap and inter-purchase day gap distribution](../outputs/figures/fig3_cohorts_and_purchase_gaps.png)

Collapsing same-day invoices into unique active purchase days produces 27,026 repeat purchase gaps. Overall, the median gap between consecutive order days is 32 days, and 92.7% of all gaps fall inside 180 days. More interesting is how fast buyers settle into a habit: the median gap drops from 63 days between the 1st and 2nd order day, to 52 days for the 2nd to 3rd, to 47 days for the 3rd to 4th, and finally to 22 days after the 4th order. Because more than 92% of returning buyers reappear within six months, a 192-day holdout window gives a fair test of who stays active.

---

## 3. Customer lifetime value: calibration and out-of-time check

To evaluate future demand without leaking future information, the timeline is split at May 31, 2011. All customer models observe only the first 18 months (December 2009 to May 2011, 4,908 active calibration customers) and are evaluated on actual activity during the next 192 days (June 1 to December 9, 2011).

A Buy-Till-You-Die model (BG/NBD, Fader, Hardie, and Lee 2005) for purchase frequency and dropout probability is fit via maximum likelihood estimation, paired with a Gamma-Gamma monetary model for average spend per active purchase day. Both converged cleanly (`r = 0.688`, `alpha = 9.57`, `a = 0.149`, `b = 3.214` in weekly units; `p = 4.27`, `q = 3.34`, `v = 225.7`, population mean spend £411.57). Both models are benchmarked against a naive run-rate rule that projects each customer's past average speed straight forward.

| Holdout metric (192 days) | Actual total | BG/NBD + Gamma-Gamma | Bias vs actual | MAE | Naive run-rate | Naive bias | Naive MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Repeat purchase days | 8,092 | 7,959 | -1.6% | 1.087 | 12,765 | +57.8% | 1.575 |
| Revenue (GBP) | 4,696,708 | 3,937,266 | -16.2% | 631.1 | 5,962,522 | +27.0% | 808.6 |

BG/NBD cuts order forecast error by 31% in MAE and slashes total volume bias from +57.8% down to -1.6%. Figure 4A shows why: naive run-rate projection assumes a one-time buyer who ordered recently will keep buying at that burst speed forever (predicting 1.45 orders vs 0.49 actual), whereas BG/NBD shrinks noisy early histories toward the group average and discounts inactive accounts for silent churn.

![BG/NBD out-of-time calibration by prior repeat bin and aggregate forecast accuracy vs naive run-rate](../outputs/figures/fig4_clv_holdout_calibration.png)

Why does the revenue model under-predict holdout revenue by 16.2% (£3.94M predicted vs £4.70M actual) even while getting order counts almost spot on? Two real-world reasons show up directly in the diagnostics. First, the holdout window contains the entire October to December 2011 Christmas buying surge, while standard BG/NBD assumes flat buying rates year-round. Second, Gamma-Gamma assumes spend per order is independent of order frequency. In this dataset, frequency and average order value have a modest positive link (Pearson `r = 0.094`, Spearman `rho = 0.211`, `p < 0.001`), meaning the busiest wholesale buyers also place slightly larger orders. Flagging that assumption check matters more than hiding a 16% miss.

Refitting both models on the full two-year window produces an expected baseline of £4.62 million in orders from the existing 5,852 identified customers over the next six months (excluding newly acquired customers and guest checkouts).

---

## 4. Behavioral segments and repeat-buyer propensity

A single lifetime value score helps rank accounts, but operations teams handle active VIPs, quiet mid-value buyers, and heavy returners differently. K-Means clustering is applied to five winsorized, standardized customer traits: log-transformed recency, active purchase days, net revenue, average order value, and return rate percentage. Sweeping `k = 2` to `8` shows silhouette peaking at `k = 3` (0.349) and flattening from `k = 4` (0.267) to `k = 5` (0.265). Selecting `k = 5` (Adjusted Rand Index vs Ward hierarchical clustering = 0.387) separates a distinct 177-account return-heavy group that would otherwise be masked inside healthy revenue segments.

| Segment (K-Means, k = 5) | Customers | Share of base | Net rev share | Median recency | Median days | Mean AOV | Mean return rate | Next 6m CLV |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Champions & VIP Buyers | 1,161 | 19.8% | 75.2% | 17 days | 12 | £542 | 1.9% | £3.05M |
| Lapsed Mid-Value Buyers | 1,674 | 28.6% | 11.8% | 297 days | 2 | £521 | 1.1% | £0.45M |
| Growing Loyal Buyers | 1,418 | 24.2% | 10.1% | 25 days | 4 | £252 | 1.2% | £0.76M |
| Dormant / One-Time | 1,422 | 24.3% | 1.9% | 378 days | 1 | £144 | 0.6% | £0.23M |
| Return-Heavy Accounts | 177 | 3.0% | 1.0% | 280 days | 2 | £1,053 | 41.1% | £0.13M |

One important technical quirk sits inside the BG/NBD `P(alive)` scores: one-time buyers (`x = 0`) mathematically receive `P(alive) = 1.0` because BG/NBD only models dropout after a repeat order. That explains why Dormant / One-Time accounts carry a higher mean `P(alive)` (0.915) than Lapsed Mid-Value Buyers (0.858) despite being quiet longer. Operations teams should read recency alongside `P(alive)` rather than treating `P(alive) = 1.0` as guaranteed loyalty for one-time shoppers.

![Five K-Means customer segments vs net revenue share and validation sweep from k = 2 to 8](../outputs/figures/fig5_segments_and_rfm.png)

Next, a repeat-buyer prediction bake-off ranks which customers are most likely to place at least one order during the 192-day holdout. Every feature uses data strictly up to May 31, 2011 (20 behavioral features including recency, frequency rate, tenure, order-gap variation, Q4 share, SKU breadth, and return rate). All three supervised classifiers use 5-fold stratified out-of-fold validation to prevent overfitting, compared directly against the unsupervised 4-parameter BG/NBD baseline.

| Model (5-fold out-of-fold) | ROC-AUC | PR-AUC | Brier score | Top 10% lift | Top 20% buyer capture |
| --- | ---: | ---: | ---: | ---: | ---: |
| Random Forest | 0.8085 | 0.8392 | 0.1772 | 1.82x | 35.2% |
| Gradient Boosting (HistGBM) | 0.8074 | 0.8360 | 0.1783 | 1.82x | 34.9% |
| BG/NBD (4 params, unsupervised) | 0.8070 | 0.8356 | 0.1860 | 1.82x | 34.8% |
| Logistic Regression | 0.8047 | 0.8307 | 0.1801 | 1.81x | 34.7% |

The gap between the simplest model and the strongest tree ensemble is just 0.0038 ROC-AUC (0.8047 to 0.8085). In permutation importance (Figure 8B), customer recency alone triggers a 0.127 AUC drop when shuffled, more than five times higher than the second strongest feature (total units purchased, 0.025). That empirical result indicates why deep learning or large language models are unnecessary on this dataset: with roughly 4,900 tabular customer histories dominated by recency and order cadence, heavier architectures add complexity without meaningful lift. Random Forest still edges out BG/NBD on probability calibration (Brier 0.177 vs 0.186), and its top 20% ranked customers (D1 + D2) capture 35.2% of repeat buyers and 69.9% (£3.28M) of all holdout revenue.

![5-fold out-of-fold ROC curves across four models and decile targeting lift with cumulative holdout revenue](../outputs/figures/fig6_propensity_ml_and_lift.png)

---

## 5. Returns audit, price elasticity checks, and bundle ideas

All 17,914 return lines carry C-prefixed invoice IDs. The raw file has no text reason for why an item was cancelled and no foreign-key link pointing back to the original sales invoice, so buyer remorse cannot be separated from shipping damage or order-entry errors. Still, aggregating the ledger by invoice and quantity exposes where the financial impact sits.

| Invoice | Month | Country | Primary SKU | Units | Return value (GBP) |
| --- | --- | --- | --- | ---: | ---: |
| `C581484` | 2011-12 | UK | PAPER CRAFT , LITTLE BIRDIE | 80,995 | 168,470 |
| `C541433` | 2011-01 | UK | MEDIUM CERAMIC TOP STORAGE JAR | 74,215 | 77,184 |
| `C550456` | 2011-04 | UK | DOORMAT FAIRY CAKE | 9,014 | 22,998 |
| `C524235` | 2010-09 | France | POP ART PEN CASE & PENS | 87,167 | 11,881 |
| `C570556` | 2011-10 | UK | FELTCRAFT CUSHION RABBIT | 4,896 | 9,467 |

Those 5 single invoices equal £290,000, or 40.5% of every pound returned across two years. Excluding just those 5 bulk reversals drops the overall return rate from 3.65% to 2.17%. That also explains Figure 7A: normal retail line sizes (2 to 99 units) stay near 1.4% to 2.0%, whereas 500+ unit bulk lines hit 29.3%. A simple operational control, such as manual phone confirmation or deposit rules on orders above 500 units, addresses a much bigger share of margin leakage than tweaking everyday retail checkout policies.

![Return rate by line-quantity bucket and within-SKU price elasticity robustness ladder](../outputs/figures/fig7_returns_audit_and_elasticity.png)

Price elasticity is equally sensitive to measurement traps. Because merchants often give lower unit prices to customers who buy larger quantities, a naive regression of `log(quantity)` on `log(weighted average price)` mixes two opposite effects: price cuts driving sales, and big orders earning volume discounts. Figure 7B walks down six specifications on full months (`Dec 2009 to Nov 2011`) with SKU-clustered standard errors.

| Model specification | Observations | SKUs | Elasticity | 95% CI | Within R2 |
| --- | ---: | ---: | ---: | --- | ---: |
| 1. Pooled OLS (weighted avg price) | 48,673 | 2,475 | -0.74 | [-0.79, -0.69] | 0.147 |
| 2. SKU FE only (weighted avg price) | 48,673 | 2,475 | -2.08 | [-2.15, -2.01] | 0.298 |
| 3. Two-Way FE: SKU + Month (wavg) | 48,673 | 2,475 | -2.17 | [-2.23, -2.11] | 0.331 |
| 4. Two-Way FE (modal monthly price) | 26,654 | 1,345 | -1.48 | [-1.54, -1.42] | 0.227 |
| 5. Two-Way FE (qty <= 24, modal price) | 25,303 | 1,276 | -1.25 | [-1.31, -1.19] | 0.198 |
| 6. Two-Way FE (order count, modal price) | 26,654 | 1,345 | -0.47 | [-0.51, -0.43] | 0.064 |

Using SKU and month fixed effects with weighted average price gives an aggressive -2.17 elasticity, suggesting a 10% price cut boosts quantity sold by ~22%. Switching to the modal unit price of the month strips out bulk-discount averaging and pulls the number to -1.48. Limiting the sample to small retail lines (24 units or fewer) moves it to -1.25. Counting separate orders instead of units drops it all the way to -0.47 (inelastic order incidence). Even with fixed effects, these numbers remain observational associations, not causal effects. Changing list prices based on -2.17 could seriously erode margin; a randomized price test on a handful of non-seasonal SKUs is the right next step.

For cross-selling, exact pairwise counting across 35,134 multi-item baskets (2 to 100 SKUs, filtering out giant 100+ SKU wholesale pallets) identifies clear bundle opportunities. High-volume pairs move revenue directly: `JUMBO BAG PINK POLKADOT` + `JUMBO BAG RED RETROSPOT` appear together in 1,190 baskets (3.39% support, 61.7% confidence from Pink to Red, 6.5x lift), `RED` + `WHITE HANGING HEART T-LIGHT HOLDER` co-occur in 1,081 baskets (69.4% confidence, 5.2x lift), and `WOODEN PICTURE FRAME WHITE FINISH` + `WOODEN FRAME ANTIQUE WHITE` appear in 946 baskets (11.5x lift). High-lift pairs highlight matching sets such as `DOLLY GIRL CHILDRENS BOWL` + `CUP` (221.1x lift, 84.3% confidence) and `CAST IRON HOOK GARDEN FORK` + `TROWEL` (220.7x lift, 88.6% confidence).

![Top 10 high-volume co-purchase bundle pairs and HistGBM permutation feature importance](../outputs/figures/fig8_bundles_and_feature_importance.png)

---

## 6. Designing a powered win-back A/B test

Because observational sales logs cannot prove whether a discount or reminder email actually causes a quiet customer to reorder, the right recommendation is a randomized 50/50 holdout test. Power calculations turn that idea into a realistic decision about sample size and budget. Note that cost of goods sold (COGS) is absent from this dataset, so the margin column below shows illustrative scenarios using P95-capped holdout revenue per buyer (preventing single wholesale whales from skewing ROI).

| Test pool (50/50 split) | Pool size | Per arm | Baseline reorder | 80% power MDE | Avg rev (P95 cap) | Net profit (40% mg, +5 pp, £3 cost) | ROI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Narrow at-risk (0.30 <= P(alive) <= 0.75, repeat) | 408 | 204 | 38.2% | 13.5 pp | £703 | +£4,508 | +368% |
| Lapsed repeat (90+ days inactive, repeat) | 1,636 | 818 | 48.8% | 6.9 pp | £697 | +£17,894 | +365% |
| Blanket all calibration customers | 4,908 | 2,454 | 52.9% | 4.0 pp | £1,127 | +£95,892 | +651% |

That power column catches an easy operational mistake. Targeting only the 408 narrow at-risk accounts looks neat on paper, yet at 204 customers per arm, the experiment can only detect an implausibly massive 13.5 percentage-point jump at 80% power (alpha = 0.05). Running a realistic +3 to +5 pp reminder test requires widening the pool to lapsed repeat buyers (`n = 1,636`, 6.9 pp MDE) or the full base (`n = 4,908`, 4.0 pp MDE), or pooling waves across multiple quarters. Note also that sending £3 vouchers to Champions who already have a 95%+ reorder probability risks subsidizing purchases that would happen anyway, so uplift testing should measure net profit minus cannibalized margin, not headline conversion alone.

---

## 7. Limitations and next steps

This study has five clear limits to keep in mind when reading the numbers:

- Setting transferability: The source file records a UK online gift and wholesale store from 2009 to 2011, not offline Indian kirana retailers. Specific revenue shares, return rates, and £ basket sizes do not describe Indian markets; only the analytical workflow transfers.
- Missing customer and cost fields: Guest checkouts (13.1% of revenue) lack IDs and stay outside CLV and cohorts. The file contains no COGS, shipping expenses, marketing spend, return reasons, or customer demographics.
- Stationary CLV assumptions: Standard BG/NBD ignores Q4 holiday seasonality and assumes frequency is independent of order size, which explains the -16.2% revenue gap during the Jun to Dec 2011 holdout.
- Observational price estimates: Fixed-effects regressions narrow bulk-discount confounding but cannot rule out unmeasured promotions or stockouts.
- Historical snapshot: Both data years end on December 9, 2011.

Practical next steps if this retailer were running today include adding order confirmation controls on 500+ unit wholesale lines to prevent mega-reversals, testing automated restock reminders for 4th+ buyers around day 22 (and day 63 for first-time buyers), bundling high-volume matching bags and frames online, and piloting a powered randomized test on lapsed repeat buyers before rolling out discounts broadly.

---

## Data source

Chen, D. (2019). *Online Retail II*. UCI Machine Learning Repository (CC BY 4.0): https://archive.ics.uci.edu/dataset/502/online+retail+ii

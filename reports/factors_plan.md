# Price-only factors: pre-declared plan (written before any variant was run)

Question: do well-documented price-only equity factors make the ranked top-10 better than the current
score + 12-1 momentum blend, in BOTH India (nse_mirror) and the US (world_us), after costs?

## Data and method (fixed in advance)

- Rows: the current main out-of-sample rows `r6_in_oos.parquet` / `r6_us_oos.parquet` (walk-forward predictions,
  last 12 months locked and never touched). Portfolio: `simulate_ranked` with the current defaults (top 10, re-rank
  every 20 trading days, buffer 2, cost 0.4% round trip, equal weight), score `fwd_mid`.
- Factor columns are computed by `ce.features.factors.price_factors` from prices up to each row's close only
  (rolling windows restart per stock; residual momentum uses the beta known at t-21).
- Blending: `rank_blend` now takes several signed columns; the rank score is the plain average of the date's
  percentile ranks of `fwd_mid`, `mom_12_1` and the factor (sign: "-" = lower is better). Weights all 1, nothing tuned.

## The six variants (no others will be run on the portfolio)

| id | rank_blend | factor |
|----|------------|--------|
| F1 | `mom_12_1,-vol_250` | low volatility (250-day) |
| F2 | `mom_12_1,-beta_250` | low beta (250-day, vs the market index) |
| F3 | `mom_12_1,amihud_250` | Amihud illiquidity (higher = less liquid) |
| F4 | `mom_12_1,-ret_20` | 1-month short-term reversal |
| F5 | `mom_12_1,dist_hi252` | 52-week-high proximity |
| F6 | `resmom_12_1` | residual momentum replaces raw 12-1 momentum |

Baseline: `mom_12_1` (current default; India 10.7%/yr, worst fall -53%, vs basket +0.2% t 0.04).

## Decision rule (fixed in advance)

A variant "wins" only if, in BOTH markets: (1) CAGR vs the equal-weight basket (beta-1 hedged) is higher than the
baseline's; (2) the worst fall is no more than 2 points deeper than the baseline's; and (3) the paired test of
20-day block returns (variant minus baseline) has t > 0 in each market and t >= 2 on the blocks of both markets pooled.
Then the deflated Sharpe ratio of the best variant's hedged-vs-basket 20-day blocks, counting these 12 trials plus 28
earlier trials on the same years (their Sharpe spread taken from the earlier compare reports), must be >= 0.95 for the
factor to become a default. Otherwise nothing changes by default and the factor stays available as a setting.

Step (b), only if some factor clearly helps in (a): add the factor columns as model features behind
`factor_features` (default off) and run one walk-forward per market (2 of the 4-backtest budget).

## Results (all six run once, nothing else run; after 0.4% round-trip costs)

Run with `scripts/factor_portfolio.py` then `scripts/factor_stats.py base ...` on r6 rows (India 2015-06 to 2025-11,
US 2015 to 2025). "vs basket" = CAGR of the portfolio hedged 1:1 with the equal-weight basket of the same stocks, t on
20-day blocks; "paired t" = variant minus baseline, 20-day blocks.

| variant | IN CAGR | IN worst fall | IN vs basket (t) | IN paired t | US CAGR | US worst fall | US vs basket (t) | US paired t | pooled t |
|---|---|---|---|---|---|---|---|---|---|
| base `mom_12_1` | 10.7% | -53.1% | +0.2% (0.04) | - | 33.5% | -40.3% | +15.1% (1.92) | - | - |
| F1 low vol 250 | 13.2% | -34.8% | +1.3% (0.32) | +0.26 | 10.0% | -36.6% | -7.3% (-1.83) | -2.52 | -2.20 |
| F2 low beta 250 | 13.2% | -37.3% | +1.3% (0.29) | +0.32 | 24.6% | -39.3% | +5.4% (0.73) | -1.67 | -1.20 |
| F3 Amihud illiquidity | 13.7% | -53.0% | +3.2% (0.71) | +0.85 | 35.1% | -40.8% | +17.1% (2.12) | +0.54 | +0.98 |
| F4 1-month reversal | 10.7% | -36.4% | +0.1% (0.03) | -0.02 | 13.7% | -40.6% | -2.1% (-0.47) | -2.23 | -2.01 |
| F5 52-week high | 12.5% | -51.2% | +1.5% (0.38) | +0.46 | 23.0% | -37.2% | +4.8% (0.70) | -1.76 | -1.37 |
| F6 residual momentum | 12.0% | -46.8% | +0.9% (0.21) | +0.28 | 27.9% | -38.9% | +9.8% (1.43) | -1.18 | -0.88 |

Basket: India 10.5%/yr (worst -55%), US 17.1%/yr. Deflated Sharpe of the best (F3, hedged vs basket), 40 trials
(these 12 + 28 earlier): India 0.26, US 0.80 (bar 0.95).

Verdict: no variant passes. Only F3 (Amihud) improves the vs-basket return in both markets, but the gain over the
baseline is noise (pooled paired t 0.98, needed 2) and its deflated Sharpe is below the bar in both markets; in the
US it is also suspect, since the US rows are survivors only and illiquid survivors are exactly where that bias lives.
Low volatility and low beta (F1, F2) cut India's worst fall from -53% to -35%/-37% and add 2.5 points a year, but the
India gain is not distinguishable from luck (paired t 0.26/0.32) and both lose clearly in the US (F1 paired t -2.5).
Nothing becomes default; the factors stay available through `rank_blend` (e.g. `"mom_12_1,-vol_250"`). Step (b), the
model-feature walk-forward, was not run because no factor clearly helped in step (a), as declared above.

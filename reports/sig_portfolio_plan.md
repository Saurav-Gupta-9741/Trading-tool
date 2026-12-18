# Portfolio rules plan (pre-declared before any run, 2026-12-18)

Base: ranked top 10 by `fwd_mid`, re-rank every 20 trading days, buffer 2 (keep while in top 20), equal weight,
0.4% round-trip cost, fill at the next open. Data: existing walk-forward OOS rows only
(India r5_in_base_oos, US r3_us_base_oos); nothing after them (holdout locked). No retraining.

Exactly six variants, each changing one thing from the base, each run on BOTH markets and all reported:

1. **slow40**: re-rank every 40 trading days (twice the 20-day label horizon) instead of 20. Aim: half the turnover/cost.
2. **hold50**: keep a holding until it falls out of the top 50 (buffer 5) instead of the top 20. Aim: lower turnover
   while still re-ranking every 20 days.
3. **mom_blend**: score = average of the date's cross-sectional percentile ranks of `fwd_mid` and `mom_12_1`
   (12-1 momentum, known at the close). Equal weights, no tuning.
4. **inv_vol**: same top 10, weights proportional to 1 / `vol_20` (naive risk parity) instead of equal.
5. **sector_cap**: at most 3 names (30% of the book) per known sector; UNKNOWN is not a sector and is not capped.
   30% is a conventional single-sector limit, set a priori as a config setting.
6. **regime_learned**: when the index closes below its 200-day average (idx_above_ma200 = 0) hold cash until the next
   re-rank, but only if, in completed past windows only, the equal-weight basket's next-period return after such
   risk-off dates has averaged below zero (cash). The threshold is cash (0), not tuned; the rule is re-learned at
   every re-rank from windows that ended before that date.

Win rule: a variant counts only if it beats the base after costs in BOTH markets on BOTH CAGR and the hedged return
vs the equal-weight basket. Deflated Sharpe for the best variant counts all 7 runs (base + 6) per market plus the
~14 earlier portfolio/model versions tried on the same years.

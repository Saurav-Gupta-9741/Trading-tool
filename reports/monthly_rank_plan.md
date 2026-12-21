# Monthly cross-sectional ranking model: pre-declared plan (written 21 Dec 2026, before any run)

Why: the 20-day up/down triple-barrier classifier scores AUC 0.51-0.53 and its ranked top 10 does not beat its own
basket in India or on US point-in-time members. A review recommended predicting *which stocks beat the others over
the next month* (a cross-sectional rank) and judging the book market-neutral. This plan fixes everything before the
first number is seen. One model version, run once per market. Nothing tuned on test results.

## Data and universe
- India: `clean/nse_mirror`. US: `clean/world_us` restricted to that day's S&P 500 members
  (`universe_members_file` / `universe_members_changes` from the louissll point-in-time list, as in `us2_pit`).
- Universe each day: top 100 by 60-day mean traded value with at least 260 bars of history (the existing
  `point_in_time_universe`), so the same universe rule as the current default book.
- The last 12 months of prices are the locked holdout: no row whose decision date or outcome window reaches it is
  built, trained, scored or traded. `ce final-check` is not run.

## Target
- `fwd_21`: return from the open of t+1 to the open of t+22 (21 trading days), trades at the next open.
- Training target: its percentile rank within the day's universe (0..1), i.e. the return in excess of the
  cross-sectional median, as a rank. Rows whose window is cut short (stock stops trading) have no target and are
  not trained on; they are still scored and traded (the backtest sells a stopped stock at its last close).

## Features (all known at the close of t, each turned into its percentile rank within the day's universe)
- Factors: 12-1 momentum `mom_12_1`, frog-in-the-pan `id_12_1`, residual momentum `resmom_12_1`, 1-month reversal
  `ret_20`, volatility `vol_60` and `vol_250`, beta `beta_250`, Amihud illiquidity `amihud_250`, 52-week-high
  distance `dist_hi252`.
- Existing stock technicals: `ret_1, ret_5, ret_60, ret_120, vol_20, vol_ratio, atr_pct, rsi_14, dist_ma50,
  dist_ma200, volume_z, deliv_z, gap_1`. No market-level, sector-map or calendar features (sector map is today's
  members: a look-ahead).

## Model (small, fixed)
- LightGBM regressor on the rank target (L2), 200 trees, learning rate 0.03, 15 leaves, min 500 rows per leaf,
  row and column subsample 0.7, L2 penalty 5, seed 7. Training rows sampled every 5th trading day to limit
  overlap and cost.
- Walk-forward: expanding window, first 4 years train, 6-month test blocks (the settings defaults). Purge: a
  training row's outcome window must end before the test block starts. Embargo: 21 trading days
  (max(embargo_days 20, horizon 21)). Every test-block day is scored.

## Portfolio (existing `simulate_ranked`, research only)
- Monthly rebalance (every 21 trading days), top decile = top 10 of the 100, equal weight, buffer: a holding is
  kept while it ranks in the top 20. Trades at the open after the decision close.
- Costs: 0.4% round trip (settings default, stricter than the 0.3% floor) charged on every traded amount;
  0.3% also reported.
- Views: long top decile; market-neutral = long top decile minus the equal-weight basket of the same universe
  (beta 1, daily) = "vs basket"; and vs the index (rolling past beta). t on non-overlapping 20-day blocks.

## Baselines (same markets, same date window, same costs)
1. Current default ranked book: the existing out-of-sample rows (India `r6_in_oos`, US `us2_pit_oos`) through
   `simulate_ranked` with the current defaults (model score blended with 12-1 momentum, top 10, every 20 days,
   buffer 2).
2. Plain 12-1 momentum ranking: `mom_12_1` alone on this plan's rows, same monthly top-10 book as the new model.
All three books are cut to the common date window of the new model's and the default book's out-of-sample rows.

## Reported
Rank IC (Spearman of score vs `fwd_21`, every 21st trading day so the windows do not overlap; mean and t) for the
model and both baselines; top-decile CAGR, worst fall, vs basket and vs index after costs, turnover.
Deflated Sharpe ratio of the model's hedged-vs-basket 20-day blocks, counting this round's trials plus the earlier
ones recorded in `reports/compare`.

## Pass rule (all must hold, at 0.4% costs)
1. In India AND in US point-in-time members, the model's market-neutral (vs basket) CAGR beats BOTH baselines'.
2. Pooled over India and the US, the t of the model's market-neutral 20-day blocks is above 2.
3. The deflated Sharpe is reported (it is not a gate, but a value below 0.95 is stated plainly).
If it passes, the ranked book uses the monthly model by default; otherwise it stays an option (`monthly_rank`
setting / `scripts/monthly_rank.py`) and the defaults do not change.

Budget: one queued run per market (India, US), one full test suite run.

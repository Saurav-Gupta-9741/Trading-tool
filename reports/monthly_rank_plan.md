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

## Result (run once per market, 21 Dec 2026; after 0.4% round-trip costs)

Out-of-sample: India 22 Jun 2015 to 31 Oct 2025 (21 folds), US point-in-time S&P 500 members 12 Jan 2015 to 7 Nov 2025
(22 folds); 100 names a day in both, the same window for all three books. Numbers: `reports/compare/mr_in.json`,
`reports/compare/mr_us_pit.json`; scripts `scripts/monthly_rank.py`, `scripts/monthly_rank_stats.py`.

| | Rank IC (t) | Top 10 a year | Worst fall | vs basket a year (t) | vs index a year | Turnover per rebalance |
|---|---|---|---|---|---|---|
| India: monthly rank model | 0.037 (2.2) | 13.4% | -37% | +1.8% (0.45) | +0.6% | 43% |
| India: 12-1 momentum, monthly | 0.034 (1.6) | 11.6% | -50% | +1.6% (0.33) | -1.2% | 24% |
| India: current default book | 0.052 (3.1) | 10.7% | -53% | +0.2% (0.04) | -2.1% | 53% |
| US PIT: monthly rank model | -0.002 (-0.2) | 13.8% | -42% | +0.3% (0.10) | +5.5% | 46% |
| US PIT: 12-1 momentum, monthly | -0.002 (-0.1) | 11.3% | -37% | -2.1% (-0.52) | +3.0% | 18% |
| US PIT: current default book | 0.015 (1.0) | 11.2% | -38% | -2.9% (-0.82) | +2.4% | 58% |

Baskets (equal weight, same names): India 10.5% a year (worst -55%), US members 14.1% (worst -36%). Index: Nifty
(NIFTYBEES) 12.7% a year; the US index is the repo's own, built from the price files (8.3% over the same window). Rank IC on every 21st
trading day against the next 21-day return; t across those dates. At 0.3% costs every book gains about 0.3-0.8 points a
year and no conclusion changes.

Paired 20-day blocks, model minus baseline: India vs momentum t -0.11, vs default t +0.29; US vs momentum t +0.39,
vs default t +0.76. Pooled market-neutral t (model vs basket, India + US 20-day blocks): **0.79** (bar: above 2).
Deflated Sharpe (50 trials: 46 earlier ranked-book versions in the compare reports + this round's model and momentum
books in each market): India 0.17, US 0.08, pooled 0.05 (usual bar 0.95).

Verdict: **does not pass.** Rule 1 holds (the model's vs-basket CAGR is above both baselines' in both markets) but
rule 2 fails by a wide margin: pooled t 0.79, and the deflated Sharpe says the small edge is well within what luck
across 50 tried versions would give. In the US its rank IC is zero; its higher return there is mostly being fully
invested with beta about 1 in a rising market, not stock picking. In India it has the best worst fall (-37% against
-50% and -53%) and a significant-looking IC (t 2.2), but the default book's own ranking has a higher IC (0.052) and
neither turns into a book that beats its basket with confidence. Defaults do not change; the model stays available
as `ce.models.monthly_rank` with `scripts/monthly_rank.py` (no setting was wired in, since it did not pass).
Largest feature gains in the last fold: 250-day volatility, Amihud illiquidity, beta, residual momentum (India);
Amihud, beta, 250-day volatility (US): it mostly learns size, liquidity and risk tilts.

## Addendum, 21 Dec 2026, before the run: Brazil as a third, unseen market

The monthly rank model was designed and judged on India and US members only; Brazil (B3, BovDB v1, CC BY-NC 4.0,
2000-2020, delisted stocks included, 435 names) was loaded afterwards and never used for any choice. One run, same
code and parameters, no tuning: `scripts/monthly_rank_br.py world_br br reports/compare/mr_br.json`.
Pass rule for this check: at 0.4% round-trip cost the model's top 10 must beat both the equal-weight basket and plain
12-1 momentum, with market-neutral t vs the basket above 2 on 20-day blocks. The paired t vs momentum and the rank IC
are reported. If it fails, the model stays an option. Benchmark is the engine's own equal-weight index (no Ibovespa
series is loaded); dividends are not in the prices.

### Brazil result (21 Dec 2026, one run, 2005-01 to 2019-12 out of sample, after costs)

| 0.4% cost | Top 10 a year | Worst fall | Basket a year | vs basket (t) | vs engine index | Turnover |
|---|---|---|---|---|---|---|
| Model | 19.8% | -45% | 21.8% | t 0.99 | +12.6% | 44% |
| 12-1 momentum | 12.1% | -66% | 21.8% | t -0.60 | +5.0% | 19% |

Rank IC: model 0.055 (t 4.0, positive on 67% of dates), momentum 0.041 (t 2.6). Paired model minus momentum: t 1.2.
**Fails the pre-declared rule**: the top 10 trails the equal-weight basket and its market-neutral t is 0.99, not
above 2. The ranking skill is clearer in Brazil than anywhere else (IC t 4.0), but a 10-stock book does not turn it
into returns over the basket. The hedged CAGR prints as NaN in this run (the t is computed), to be checked; the
basket is flattered by penny-stock jumps noted in the data checks (981 opening gaps above 35%).

## Addendum 2, 21 Dec 2026, before the runs: Brazil data fix and wider books

1. **Data fix.** The Brazil file's factor missed reverse splits and unit changes (25 one-day jumps above x4, e.g. ELPL4
   x302 on 21 Dec 2010), which put a +163% day into the basket. `fix_level_shifts` (world_bovdb.py) back-adjusts a
   jump of at least x5 whose level persists over the next 10 days; one-day spikes that revert are left alone. After
   it, 2 jumps above x4 remain (CTNM3, ENMA3B). The Brazil check is re-run once on the fixed data, same code.
2. **Wider books.** Rank IC is positive in all three markets while the top 10 does not beat its basket, so the
   ranking may be wasted on 10 names. Two variants only, declared now: top 20 and top 30 (of about 100), same monthly
   rebalance and buffer, on the saved out-of-sample rows (no retraining) for India, US members and Brazil. Same rule:
   at 0.4% cost beat the basket and 12-1 momentum (same book size) in all three markets, pooled market-neutral t above
   2; deflated Sharpe reported with the trial count raised to 52.

### Addendum 2 results (21 Dec 2026, after costs at 0.4%, holdout untouched)

Brazil re-run on the fixed data (2005-01 to 2019-12): the basket falls from 21.8% to 13.3% a year (the +163% bad day
is gone). Model top 10 15.2% (worst -46%), vs basket t 0.15; 12-1 momentum 12.8% (worst -66%), t -0.23. Rank IC still
0.055 (t 4.1). Paired model minus momentum t 0.02. **Fails** (t well below 2).

Wider books (a year, worst fall, market-neutral t vs basket):

| | Model top 10 | Model top 20 | Model top 30 | Momentum top 30 | Basket |
|---|---|---|---|---|---|
| India | 13.4%, -37%, t 0.45 | 11.6%, -35%, t 0.11 | 11.3%, -43%, t 0.01 | 13.6%, -51%, t 1.00 | 10.5% |
| US members | 13.8%, -42%, t 0.10 | 13.5%, -40%, t -0.09 | 13.2%, -39%, t -0.37 | 13.3%, -36%, t -0.26 | 14.1% |
| Brazil | 15.2%, -46%, t 0.15 | 15.8%, -44%, t 0.39 | 16.0%, -48%, t 0.59 | 13.9%, -60%, t 0.11 | 13.3% |

**Fails**: wider books help in Brazil only, hurt in India and do nothing in the US; no market-neutral t near 2.
Trials so far: about 52. Conclusion: on free daily prices alone, no ranking we have tried beats its basket by more
than luck in all markets. The rank IC is real but small (0.04 to 0.055), and 0.4% costs plus monthly turnover take it.

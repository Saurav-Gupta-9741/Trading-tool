# Other targets and horizons: pre-declared plan (written before any run)

Baselines (Jun 2015 - Nov 2025, after 0.4% round-trip costs): India `r5_in_base`, US `r3_us_base`.
Budget: 4 walk-forward backtests (2 variants x 2 markets). The last 12 months stay locked.

## Why these two
The earlier finding is that the model mostly times the market: the barrier classifier and the `fwd_mid` regressor
both learn absolute outcomes, and most importance sits in VIX / index features. The ranked portfolio then picks
whatever the market-wide features favour (beta about 1.2, stock-picking part not significant), and it re-ranks every
20 days with about 63% one-way turnover (about 3% a year of costs). Two changes attack those two problems.

Already tried and NOT repeated: `train_target=relative` (binary beat-the-median on raw return) and `rank_model`
(separate regressor on raw return minus the day's mean, used only by the ranked portfolio).

## Variant A: `st_xs20` (cross-sectional, volatility-normalised rank target, 20 days)
`train_target=xs_rank`: the primary model is a LightGBM regressor on each stock's within-day percentile rank of its
volatility-normalised forward return, fwd_ret / (ATR% at t x sqrt(horizon)). The day's market move drops out of the
target entirely, and normalising by the stock's own volatility stops the ranker from simply buying the most volatile
names (the flaw seen in the US `rank_model` run). Its prediction (expected percentile) is the primary score: it picks
the daily candidates, feeds the stacker (odds are still calibrated to the barrier label), and is the ranked
portfolio's score (`rank_score`). Horizon, barriers, embargo unchanged.

## Variant B: `st_xs60` (same target, 60-day horizon, re-rank every 60 days)
`train_target=xs_rank horizon=60 rank_every=60`. Slower, lower-turnover version: the target is the 60-day
normalised rank, the ranked book re-ranks every 60 trading days (cuts costs roughly by two thirds), the barrier time
limit is 60 days (barriers stay +2 / -1 ATR so avg R stays in the same units). Purge already follows each row's
label end; the embargo becomes max(embargo_days, horizon) = 60 days (new: `effective_embargo`).
Caveat declared in advance: a longer time limit mechanically lets more trades reach the target, so the HIGH hit rate is
not like-for-like with the 20-day baseline; avg R per trade and the ranked portfolio are the main comparisons.

## Merge rule (from the brief)
Default on only if a variant improves BOTH India and the US after costs: ranked top-10 vs equal-weight basket (excess
and market-neutral t), and either HIGH hit rate or avg R, by more than noise (outside the baseline's bootstrap CI or
t > 2). Also reported: odds error (ECE), worst fall, daily rank IC of the ranking score vs the realised forward return.

## Results (added after the runs; see README "Other targets and horizons")
Ranked top-10 a year vs equal-weight basket (market-neutral t), HIGH hit / avg R:
- India base 8.1% vs 9.7% (t -0.4); 37.1%, -0.06R. A (st_xs20_in) 11.9% vs 9.7% (t 0.3); 36.5%, -0.07R.
  B (st_xs60_in) 8.8% vs 9.1% (t -0.4); 32.0%, -0.21R.
- US base 21.9% vs 17.2% (t 1.0); 35.8%, -0.09R. A (st_xs20_us) 18.5% vs 17.2% (t 0.0); 36.9%, -0.05R.
  B (st_xs60_us) 15.6% vs 16.2% (t -0.4); 43.2% on 190 signals, +0.18R (CI -0.52..+0.47).
Verdict: neither variant improves both markets beyond noise. Both stay off.
Found during the runs: the ranked portfolio put the whole book into the few dying stocks left at the end of the
research window (worse with a 60-day horizon); fixed with `rank_min_coverage` and st_xs60_in's ranked block recomputed.

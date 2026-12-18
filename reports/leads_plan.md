# Round 2 leads: pre-declared plan (written before any run)

Date: 18 Dec 2026. Branch loop2/leads-r2, based on main 8ead666. Clean rebuilt data, current defaults
(xs_features on, momentum blend `rank_blend="mom_12_1"`, `rank_min_coverage=0.5`).
Baselines: India `r6_in`, US `r6_us` (reports/compare on main). Budget: 4 walk-forward backtests (2 leads x 2 markets).
The last 12 months stay locked; costs 0.4% round trip in every number.

## Lead 1: `l1_xs60r20` (xs_rank target, 60-day horizon, re-rank every 20 days)
Settings: `train_target="xs_rank" horizon=60 rank_every=20`, everything else default.
The primary model is the LightGBM regressor on the within-day rank of the volatility-normalised 60-day forward return
(features/relative.py); its prediction (`rank_score`) ranks the ranked portfolio, blended with 12-1 momentum (default).
The book re-ranks every 20 days (with the usual hold buffer) instead of every 60.
Round 1 recomputed this from saved rows (India 11.0%/yr, US 21.7%/yr) without pre-declaring it; this is the proper run.
Also reported, from the same out-of-sample rows (no new backtest): the ranked portfolio with the blend off
(`rank_blend=""`, score alone).
Caveat declared in advance: the barrier time limit becomes 60 days, so the HIGH hit rate is not like-for-like with the
20-day baseline; avg R and the ranked portfolio are the main comparisons. Embargo becomes 60 days.

## Lead 2: `l2_seeds_raw` (5 LightGBM seeds, no per-member calibration)
Settings: `ensemble=("lgbm","lgbm","lgbm","lgbm","lgbm") ensemble_calibrate=False`, everything else default.
Round 1 found per-member Platt calibration pulled each fold's odds toward last year's hit rate and lowered the pooled
AUC by about 0.015; this tests the raw average of five seeds (the stacker / final calibration still apply as usual).

## Merge rule (fixed now)
A lead becomes the default only if it beats the r6 baseline in BOTH India and the US on (a) ranked top-10 vs the
equal-weight basket (excess CAGR and market-neutral t; gain must not be inside noise: hedged t improves by > 1 or
reaches t > 2) and (b) HIGH hit rate or avg R by more than noise (outside the baseline's 90% bootstrap CI).
Also reported: pooled AUC of p_primary, odds error (ECE), ranked CAGR, worst fall. US data is survivor-only, so US
excess over the basket is treated with suspicion. Otherwise defaults stay, results go here and in the README.

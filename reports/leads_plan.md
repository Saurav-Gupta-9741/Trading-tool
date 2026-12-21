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

## Results (added after the runs; 18 Dec 2026, after costs, holdout untouched)

| run | AUC (pooled) | HIGH n | HIGH hit (90% CI) | HIGH avg R | odds error pp | ranked top-10 /yr | worst fall | vs basket /yr (hedged t) |
|---|---|---|---|---|---|---|---|---|
| India base r6_in | 0.526 | 3862 | 36.1% (32.2-40.0) | -0.09 | 3.3 | 10.7% | -53% | +0.2% (t 0.04) |
| India L1 l1_xs60r20_in | 0.513 | 949 | 31.5% (24.1-39.9)* | -0.23 | 4.7 | 8.9% | -46% | -1.7% (t -0.43) |
| India L1, blend off | | | | | | 7.4% | -47% | -3.2% (t -1.06) |
| India L2 l2_seeds_raw_in | 0.527 | 2711 | 37.5% (32.9-42.2) | -0.04 | 3.0 | 11.6% | -53% | +1.1% (t 0.22) |
| US base r6_us | 0.507 | 6616 | 37.5% (33.7-41.0) | -0.02 | 4.4 | 33.5% | -40% | +16.4% (t 1.92) |
| US L1 l1_xs60r20_us | 0.509 | 1035 | 34.3% (26.0-41.1)* | -0.20 | 3.2 | 13.8% | -39% | -3.7% (t -0.89) |
| US L1, blend off | | | | | | 17.2% | -32% | -0.3% (t -0.34) |
| US L2 l2_seeds_raw_us | 0.507 | 7250 | 36.6% (32.8-40.0) | -0.06 | 5.1 | 30.7% | -44% | +13.6% (t 1.67) |

*60-day barrier time limit, not like-for-like with the 20-day baseline (declared above).
Basket: India 10.5-10.6% a year, US 17.1-17.5% a year. "Blend off" = same out-of-sample rows, ranked by `rank_score` alone.

**Lead 1 fails in both markets.** The round-1 figures recomputed from saved rows (India 11.0%, US 21.7% a year) do not
hold on the clean data with the proper run: the ranked top 10 trails the basket in both markets with the blend on or
off, and avg R per HIGH signal is worse (-0.23R / -0.20R vs -0.09R / -0.02R).

**Lead 2 fails the merge rule.** Dropping the per-member calibration did remove the AUC loss seen in round 1
(se_seeds 0.510 -> 0.527 India, 0.496 -> 0.507 US), which confirms that diagnosis, but it only matches the single
model: India is slightly better on every line, all inside noise (ranked t 0.22); the US is slightly worse (ranked
30.7% vs 33.5%, odds error 5.1 vs 4.4 pts). It costs about 5x the model-fitting time. Defaults unchanged.

# Model ensembles: pre-declared plan (written before any backtest)

Date: 18 Dec 2026. Branch loop/sig-ensemble, based on main 984f350.

## What changes
New setting `ensemble` (tuple of member names, default `()` = today's single LightGBM, unchanged).
When set, both the primary classifier (p_primary: candidates, odds, HIGH/LOW) and the forward-return
regressor behind `fwd_mid` (price range and the ranked top-10 portfolio) become averages of several models.
A name may repeat; each repeat gets its own seed (different row/feature subsamples).

* Classifier members: `lgbm` (today's parameters), `catboost` (300 trees, depth 6, L2 10),
  `logit` (L2 logistic regression on the within-day ranked features `*_xr` / `*_rank`).
* Each classifier member is Platt-calibrated on the fold's calibration block (scored by members fitted on the
  earlier `fit` part only), and the calibrated probabilities are averaged (`ensemble_calibrate`, default on).
  The test block is scored by members refit on all training rows, with the calibrators learned on the cal block.
  Calibration never sees test rows.
* Regressor members: same names (`lgbm` with today's price-range parameters, `catboost`, `ridge`-style linear on
  ranked features for `logit`), plain average.

## Two variants (and only these)
1. **se_seeds**: `ensemble=("lgbm","lgbm","lgbm","lgbm","lgbm")`: five LightGBM seeds, same parameters.
   Pure variance reduction.
2. **se_mixed**: `ensemble=("lgbm","lgbm","catboost","logit")`: two LightGBM seeds + CatBoost + ranked logistic.
   Different model families, per-model calibration, then averaged.

Each run once on nse_mirror (India) and world_us (US): 4 backtests in all, same costs, folds and settings as the
baselines (India r5_in_base, US r3_us_base). Last 12 months stay locked.

## Merge rule (fixed now)
A variant becomes the default only if it improves BOTH India and the US on (a) AUC of p_primary or HIGH hit
rate / avg R, and (b) ranked top-10 vs the universe basket (excess CAGR and hedged t), by more than noise
(AUC gain >= 0.005 and the ranked excess gain not reversed in either market). Otherwise it is committed as an
option, default off, and reported honestly.

## Results (18 Dec 2026, after costs, Jun 2015 / Jan 2015 to Nov 2025; holdout untouched)

| run | AUC (pooled) | AUC within day | HIGH n | HIGH hit (90% CI) | HIGH avg R | odds error pp | ranked top-10 /yr | worst fall | vs basket /yr (hedged t) | runtime |
|---|---|---|---|---|---|---|---|---|---|---|
| India base r5_in_base | 0.527 | 0.534 | 5516 | 37.1% (33.1-41.3) | -0.06 | 2.3 | 8.1% | -43% | -1.6% (t -0.40) | 6 min* |
| India se_mixed | 0.512 | 0.533 | 3272 | 36.7% (32.4-40.6) | -0.07 | 3.1 | 7.1% | -41% | -2.6% (t -0.72) | 21 min |
| India se_seeds | 0.510 | 0.532 | 1661 | 36.2% (26.9-45.6) | -0.05 | 2.8 | 8.1% | -43% | -1.7% (t -0.43) | 22 min |
| US base r3_us_base | 0.513 | 0.518 | 5269 | 35.8% (32.1-39.6) | -0.09 | 3.4 | 21.9% | -45% | +4.7% (t 0.95) | 15 min* |
| US se_mixed | 0.499 | 0.510 | 4476 | 37.0% (32.6-41.2) | -0.08 | 3.8 | 22.9% | -51% | +5.7% (t 1.06) | 22 min |
| US se_seeds | 0.496 | 0.504 | 2577 | 33.0% (28.0-38.3) | -0.15 | 2.7 | 21.1% | -50% | +3.9% (t 0.85) | 22 min |

*baseline runtimes were measured on an idle machine; the ensemble runs shared it with other jobs.
"vs basket" = ranked top-10 CAGR minus the equal-weight universe basket; t from the beta-hedged series.

**Verdict: neither variant passes the merge rule.** AUC fell in both markets for both variants; HIGH results
moved inside their (wide) confidence intervals; ranked top-10 vs the basket did not improve in India for either and
improved in the US only for se_mixed, well inside noise (t 1.06 vs 0.95). `ensemble` stays an option, default off.

What the numbers suggest (not tested further; the 4-run budget is spent): the within-day AUC barely moved
(0.534 -> 0.532 India), while the pooled AUC fell ~0.015. Ranking stocks against each other is unchanged; what got
worse is the level of the odds from one period to the next. The per-member Platt maps are re-fitted every fold on
the previous year's calibration block, which pulls each fold's odds towards last year's hit rate and erases part of
the model's timing signal. Even five LightGBM seeds (which should only cut noise) lost the same amount, which points
at the per-member calibration rather than at the extra model families. The forward-return regressor ensemble gave
the same within-day rank skill (IC of fwd_mid 0.044 vs 0.044 India, 0.020 vs 0.020 US), so bagging the regressor
buys nothing. A follow-up worth one run per market: `ensemble=("lgbm",)*5, ensemble_calibrate=False` (raw average).

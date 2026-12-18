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

# One-time test on the locked last 12 months: plan written before any run (24 Dec 2026)

This can be run once. Nothing is tuned on it afterwards, and the result is reported whatever it says.

## What is frozen
Code as of commit 8a0fd8b (main), default settings, no changes:
1. **Default engine** (20-day triple-barrier classifier, HIGH / LOW / NO TRADE, ranked top 10 blended with 12-1
   momentum), via `engine.run(data, holdout_months=0, test_from=<lock start>)`, the same path as `ce final-check`.
2. **Monthly rank model** (`ce.models.monthly_rank`, LightGBM on 21-day excess return ranks, top 10 of about 100,
   monthly rebalance), walk-forward with holdout_months=0, scored rows kept only from the lock start on.
Both retrain walk-forward exactly as in research, so each fold trains only on data before its test block.

## Markets and windows
| Market | Universe | Lock start (fixed when research was done) | Data used to |
|---|---|---|---|
| India | nse_mirror point-in-time top names | 4 Dec 2025 | 25 Nov 2026 |
| US | world_us, that day's S&P 500 members (louissll list) | 11 Dec 2025 | 11 Dec 2026 |
| Brazil | world_br (monthly rank model only; prices end 2020) | 30 Dec 2019 | 30 Dec 2020 |

Data checks done before the run: US has every trading day. India's mirror is missing 26 Nov and 30 Nov to 2 Dec
2026 (the other missing weekdays are NSE holidays), so India prices are cut at 25 Nov 2026; trades whose 20-day
window is not finished by then are left out, not guessed. Brazil has every trading day bar two holiday weeks.

## Costs and baselines
0.4% round trip (0.3% also shown). Baselines: the equal-weight basket of the same stocks, plain 12-1 momentum
(monthly model) and the market index (India NIFTYBEES, which includes dividends; US and Brazil the engine's own
equal-weight index, rebuilt with the 22 Dec fix).

## Pass rules (as already declared)
- Default engine: the plan's v1.0 and v1.1 success gates in `ce.backtest.report.gate` (HIGH hit rate at least 55%,
  beats the index after costs, smaller worst fall, odds error under 5 points, at least 30 HIGH signals; v1.1 the
  trading-portfolio version).
- Monthly rank model: its top 10 beats the basket and plain momentum in every market, market-neutral t above 2.
  Twelve months is short, so t above 2 is unlikely even for a real edge; the honest reading is the sign and size.

The result goes to each market's ledger as a `final_check` event and to `reports/final_check_*.json`.

## Results (run once, 24 Dec 2026, after 0.4% costs; nothing tuned afterwards)

Default engine (20-day classifier, ranked top 10 with momentum):

| Market | HIGH signals | HIGH hit rate | Signal portfolio | Ranked top 10 | Basket | Index | Top 10 vs basket (t) | v1.0 gate | v1.1 gate |
|---|---|---|---|---|---|---|---|---|---|
| India (4 Dec 2025 to 25 Nov 2026) | 0 | n/a | -11.7% a year (LOW only, 85 trades, 22% hit) | +17.9% a year (worst -17%) | +4.4% | -0.5% | +13.7% (t 0.99) | fail | fail |
| US members (11 Dec 2025 to 11 Dec 2026) | 8 | 38% | -1.8% a year | -16.2% a year (worst -17%) | +3.1% | +8.6% | -19.0% (t -2.24) | fail | fail |

Monthly rank model (top 10, total return over the window):

| Market | Window | Model | 12-1 momentum | Basket | Index | Model vs basket (t) | Rank IC (t) | Model vs momentum, paired t |
|---|---|---|---|---|---|---|---|---|
| India | Dec 2025 to Oct 2026 | -1.5% | +10.2% | +3.6% | -1.3% | -5.4% a year (t -0.53) | -0.006 (-0.13) | -0.91 |
| US members | Dec 2025 to Dec 2026 | +28.6% | +0.8% | +9.2% | +13.2% | +20.5% a year (t 1.22) | -0.011 (-0.31) | 0.31 |
| Brazil | Dec 2019 to Nov 2020 | -5.1% | -6.1% | -5.2% | -0.6% | -1.6% a year (t -0.11) | 0.047 (0.64) | -0.18 |

**Verdict: both models fail their pass rules in every market.** The default engine made no HIGH signals in India
and its ranked book was far ahead in India but far behind in the US; the monthly model did the opposite. Results that
swing this much between markets and models, with rank IC near zero in India and the US, are luck, not skill. This
matches the research years: no edge over holding the market after costs. The holdout is now spent; each result is a
`final_check` event in /mnt/project-files/confidence-engine-live/ledger/ledger_<market>.jsonl.

**Review corrections (reports/final_check_review.md).** The engine rows' headers overstate the window: the engine
scored from 22 Dec 2025 (India) and 12 Jan 2026 (US), because only folds starting on or after the lock were kept; its
books ran 22 Dec to 20 Nov and 12 Jan to 25 Nov. Its ranked, basket and index figures are annualised (totals: India
+16.2%, +4.0%, -0.5%; US -14.2%, +2.6%, +7.4%). India's signal portfolio made 55 trades with a 20% hit rate (85 and 22%
are the LOW signals). India's empty HIGH book no longer counts as beating the index in the v1.0 gate. Verdict unchanged.

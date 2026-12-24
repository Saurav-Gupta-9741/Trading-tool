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

# Intraday crypto and forex carry: results (24 Dec 2026)

Plan: reports/intraday_fx_plan.md (committed before any test). Runner: scripts/intraday_fx.py. Raw numbers:
reports/compare/intraday_fx.json. One run, no settings changed. Research only, paper only, not advice.

## Data

| | Crypto intraday | FX carry |
|---|---|---|
| Prices | Binance spot 1-hour klines, USDT pairs (data.binance.vision) | ECB reference rates via api.frankfurter.dev, re-based to USD |
| Interest rates | none | BIS central bank policy rates (WS_CBPOL), daily, via github.com/datasets/central-bank-policy-rates |
| Terms | Binance public market-data archive; Binance terms of use | ECB rates public, "for information purposes only". BIS: free use if the BIS is cited as source, no implied endorsement, no extra charge in a commercial product (package labelled CC-BY-4.0) |
| Universe | 11 coins from the 1 Jan 2020 top list (EOS pair ends May 2025, kept) | G10: USD, EUR, JPY, GBP, CHF, AUD, NZD, CAD, SEK, NOK |
| Test window | 1 Jan 2020 to 30 Nov 2025 (2,146 days) | 2 Feb 2001 to 23 Dec 2025 (6,372 rows, 299 months) |
| Locked holdout (never computed) | Dec 2025 to Nov 2026 | 24 Dec 2025 to 23 Dec 2026 |
| Cost | 0.25% round trip per trade (0.20% fee + 0.05% slippage allowance) | 0.05% round trip |

## Crypto: per trade

| Rule | Trades | Hit rate after cost | Avg trade gross | Avg trade after cost | Always-long baseline, avg after cost |
|---|---|---|---|---|---|
| A: 00-12h return sets 12-24h side | 23,284 | 44.4% | +0.051% | -0.199% | -0.133% |
| B: Monday against the weekend | 3,302 | 47.9% | -0.041% | -0.291% | -0.096% |

## Book results (equal weight, after costs)

| Idea | CAGR | Worst fall | Gross CAGR | Simple baseline CAGR | Buy-and-hold CAGR (worst fall) | vs basket t | vs baseline t | Deflated Sharpe (N=60) | Pass |
|---|---|---|---|---|---|---|---|---|---|
| Crypto rule A | -56.2% | -99.6% | +8.6% | -47.7% (always long 12-24h) | +49.7% (-81.6%) | -3.52 | -0.76 | 0.00 | **Fail** |
| Crypto rule B | -16.6% | -70.2% | -5.1% | -10.1% (long Mondays) | +49.7% (-81.6%) | -1.79 | -0.67 | 0.00 | **Fail** |
| FX carry, G10 3x3 | +3.0% | -36.5% | n/a | 0.0% (12-1 momentum) | +0.8% (-38.7%) | +1.79 | +1.30 | 0.35 | **Fail** |
| FX same positions, spot only (info) | 0.0% | -40.9% | | | | | | | info |

FX carry detail: months up 59.2%, average month +0.28% after cost, average rate gap long minus short 3.0 points,
interest earned 3.0% a year (all of the return: the spot part is flat), turnover 1.4 a year (momentum 10.6).
Earlier spot-only monthly rank model on FX: -2.7% a year.

## Reading

- **Rule A:** the early-day signal has a small real edge before cost (+0.05% a trade, +8.6% a year gross), but a
  trade every coin every day pays 0.25% each time; after cost it is ruinous. Not usable at retail fees.
- **Rule B:** no edge even before cost in 2020-2025.
- **Carry:** adding interest turns the FX result from about zero to +3% a year with a 0.38 Sharpe, as the
  literature says, but it is not enough: t 1.79 vs the basket, 1.30 vs momentum, deflated Sharpe 0.35. It also
  fell 36% at its worst (2008 unwind). Fail at the pre-declared bar.
- Nothing passes; no challenger is eligible. Idea count now 60.

## Limits

One exchange; free shorting assumed (perpetual funding not charged); bar prices, not order-book fills; policy
rates stand in for deposit/forward rates; ECB reference rates are not tradeable quotes.

# Crypto and FX check of the monthly rank model (pre-declared 24 Dec 2026, before any run)

Research only. Paper only. Not investment advice.

## Question

Does the monthly rank model (src/ce/models/monthly_rank.py, unchanged) pick better coins / currencies than plain
12-1 momentum and than simply holding the whole pool, after costs, walk-forward, in two new markets?

## Data (loaders: ce.data.world_crypto, ce.data.world_fx)

- Crypto: Binance public bulk daily klines (data.binance.vision), USDT pairs, Aug 2017 onwards. Candidates are coins
  that were large on Binance at some point since 2017, delisted ones included where the archive keeps them
  (survivorship); stablecoins, fiat pairs and leveraged tokens are excluded. Pool = coins with at least 3 years of rows
  that ranked in the trailing top 40 by traded value on some day (point in time). Weekends are folded into Monday's
  open (weekday bars only) so that 21 bars stay about one month and 252 bars about one year, as the model assumes; no
  return is lost (Friday close to Monday 00:00 UTC open is the weekend gap).
- FX: ECB euro foreign exchange reference rates via api.frankfurter.dev, re-based to USD. Each currency's price is its
  value in USD (1 / units per USD); a long position is long that currency against USD. Daily closes only; no carry
  (interest) is included, so results are spot returns only.

## Fixed settings (no tuning after the first run)

| Setting | Crypto | FX |
|---|---|---|
| Universe (point in time, by trailing traded value) | 40 | all pairs (no volume: equal) |
| Book | top 5 | top 5 |
| Rebalance | every 21 bars, buffer 2 x n, next-open trades | same |
| Cost, round trip on traded amount | 0.4% (main), 0.2% (floor) | 0.1% (main), 0.05% (floor) |
| First training window | 3 years (young market) | 4 years |
| Test blocks | 6 months, expanding window, purge + embargo >= 21 bars | same |
| Locked holdout | last 12 months, never built into research rows, never evaluated | same |

FX runs only if the pool has about 20 or more pairs.

## Comparisons and pass rule

Three books on the same out-of-sample rows: the model score, plain 12-1 momentum, and the equal-weight basket of the
whole pool (all rebalanced the same way, same costs).

**Pass (per market) = the model beats BOTH momentum and the basket on CAGR at the main cost, AND its market-neutral
return against the basket (beta fixed at 1) has t above 2.** Anything else is a fail. Reported: CAGR of model,
momentum and basket, worst fall (max drawdown), model vs basket (excess CAGR, t), turnover, rank IC, paired
model-minus-momentum t on 20-day blocks.

## Known limits, stated up front

- Crypto pool selection uses a candidate list written from knowledge of which coins were big at some time; delisted
  coins are kept where the archive has them, but coins that were never on Binance are not covered.
- Binance archive volumes are exchange volumes, possibly inflated by wash trading for small coins.
- ECB rates are reference rates (a 14:15 CET concertation), not tradeable quotes. With no open/high/low, the FX open is
  set to the same day's close (a trade decided at close t fills at close t+1, a full day later: conservative), and
  high/low are the max/min of the previous and current close.
- The engine's bad-tick filter (unexplained jumps above 35% in log terms) was built for stocks; real crypto jumps may
  be treated as bad prints.

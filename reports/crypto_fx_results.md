# Crypto and FX check of the monthly rank model: results (24 Dec 2026)

Plan: reports/crypto_fx_plan.md (pre-declared and amended before any run). Runner: scripts/monthly_rank_cfx.py.
Raw numbers: reports/compare/mr_crypto.json, reports/compare/mr_fx.json. Research only, paper only, not advice.

## Data

| | Crypto | FX |
|---|---|---|
| Source | Binance public bulk daily klines (data.binance.vision), USDT pairs | ECB euro reference rates via api.frankfurter.dev, re-based to USD |
| Terms | Binance's public market-data archive (github.com/binance/binance-public-data); Binance terms of use apply | ECB reference rates are public, "for information purposes only"; Frankfurter is open source, no key |
| History | Aug 2017 to Nov 2026 | Jan 2000 to 23 Dec 2026 |
| Candidates found | 113 series (111 pairs; FTT split at a 10-month hole) | 46 series (ISK and ARS split at long pauses) |
| Ended early (delisted / no longer quoted) | 26 found, 21 of them in the pool (LUNA, FTT, MATIC, FTM, XMR, WAVES, ...) | 17 ended (euro joiners, RUB, HRK, BGN, ...), 15 in the pool |
| Pool / universe per day | 104 coins over time; daily top 40 by trailing traded value (about 16 in 2018) | 44 series over time; about 36 per day (all quoted pairs) |
| Locked holdout (never built) | Dec 2025 to Nov 2026 | 23 Dec 2025 to 23 Dec 2026 |
| Out-of-sample window | 16 Aug 2021 to 29 Oct 2025 (9 folds, 53 rebalances) | 10 Jan 2005 to 20 Nov 2025 (42 folds) |

## Results at the main cost (crypto 0.4%, FX 0.1% round trip), top 5, monthly

| Market | Model CAGR | Momentum 12-1 CAGR | Basket CAGR | Model worst fall | Momentum worst fall | Basket worst fall | Model vs basket (t) | Turnover model / mom | Pass? |
|---|---|---|---|---|---|---|---|---|---|
| Crypto | +32.1% | -26.4% | -22.3% | -79.3% | -91.7% | -85.5% | +45.2% a year (t 1.96) | 0.32 / 0.19 | **Fail** (t below 2) |
| FX | -2.7% | -1.7% | -1.8% | -59.3% | -47.9% | -47.2% | -0.8% a year (t -0.61) | 0.37 / 0.15 | **Fail** |

At the floor cost (crypto 0.2%, FX 0.05%) nothing changes: crypto model +33.2%, vs basket t 1.98; FX model -2.5%,
t -0.44. Rank IC (21-day, non-overlapping): crypto model 0.112 (t 3.4) vs momentum 0.062 (t 1.6); FX model 0.021
(t 1.3) vs momentum 0.025 (t 1.2). Paired model minus momentum on 20-day blocks: crypto t 1.45, FX t -0.50.

## Reading

- **Crypto: fail, narrowly.** The model beat both momentum and the basket by a wide margin in CAGR, but its
  market-neutral edge over the basket has t 1.96, under the pre-declared 2. It is also only one window of about four
  years (53 monthly decisions) and the gap is likely a tilt towards big, calmer coins (top features: ATR %, Amihud
  illiquidity, 60-day volatility, beta) in a period when most altcoins fell hard; it still lost 79% at its worst. Worth
  watching, not trusting: a real-money style test would need the locked year (not touched) and a live paper record.
- **FX: fail clearly.** Spot-only currency ranking adds nothing over holding all currencies or over momentum, and
  falls deeper. Without carry (interest differentials) this is the expected result.
- Plain 12-1 momentum lost to the basket in both markets.

## Limits

Candidate coins were written from knowledge of what was big on Binance (coins never listed there are missing);
exchange volumes may be inflated for small coins; ECB rates are reference rates, not tradeable quotes, and FX
results exclude carry; FX fills are a full day after the signal (open = same-day close); hedged returns charge no
hedge cost.

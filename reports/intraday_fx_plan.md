# Intraday crypto and forex carry (pre-declared 24 Dec 2026, before any test)

Research only. Paper only. Not investment advice. Written after the data sources were found and before any return
was computed. Nothing below is changed after the first run; any change goes in a dated amendment and counts as a
new idea.

## Idea count

57 ideas counted before this plan. This plan adds 3: intraday rule A, weekend rule B, G10 carry. **New count: 60.**
The deflated-Sharpe bar of every test below is taken at N = 60. Info-only lines (gross results, long-only sides,
spot-only carry) are reported but can never pass, and are part of the idea they belong to.

## Part 1: intraday crypto (hourly bars)

**Data.** Binance public spot klines, 1-hour bars (data.binance.vision, `data/spot/monthly/klines/<SYM>/1h/`),
USDT pairs, Jan 2020 to the newest monthly file. Bar times are UTC; a "day" is 00:00 to 24:00 UTC.

**Coins (written down from memory of the market-cap table on 1 Jan 2020, not from later winners).** BTC, ETH, XRP,
LTC, EOS, BNB, XTZ, ADA, LINK, XLM, TRX: the 11 non-stablecoin coins among the top ~15 then that trade as a USDT
pair on Binance (BCH is left out because Binance renamed its pair mid-2020; BSV was delisted in 2019). A coin
whose pair stops is simply dropped from that day on (no survivorship cut). SOL, DOGE and others that became big
later are deliberately NOT included (they would be hindsight).

**Rule A, intraday time-series momentum.** Published evidence: Gao, Han, Li and Zhou (2018, J. Financial
Economics) for US stocks; Wen, Bouri, Xu and Zhao (2022, N. American J. of Economics and Finance) for crypto
(early-day return predicts late-day return). Hourly version fixed here: signal = coin's return from 00:00 to
12:00 UTC; at 12:00 go long if positive, short if negative (zero: no trade); close at 24:00 UTC. Every day of the
week. Equal weight across the coins trading that day, each 1/N of capital.

**Rule B, weekend reversal.** Published evidence on crypto day-of-week effects and short-term reversal (e.g.
Caporale and Plastun 2019, Finance Research Letters; reversal literature summarised in Liu, Tsyvinski and Wu
2022, J. Finance). Fixed here: weekend return = Saturday 00:00 to Monday 00:00 UTC; on Monday take the OPPOSITE
position (short after a weekend rise, long after a fall) from Monday 00:00 to Tuesday 00:00 UTC, closed at day's
end. Equal weight, 1/N each.

**Costs.** 0.20% round trip per trade (Binance spot taker fee 0.1% each way) **plus 0.05% slippage allowance per
round trip** (large coins, fills at the bar's open/close price): **0.25% per round trip**, charged on every trade.
Shorting needs margin or perpetual futures (borrow / funding cost not charged: stated limit).

**Baselines (same days, same costs).**
- Buy-and-hold basket: equal weight in all the coins, held throughout (daily close-to-close, no trading cost).
- Simple baseline: always long in the same window (A: long every coin 12:00 to 24:00 every day; B: long every
  coin every Monday 00:00 to 24:00), so timing is the only difference.

**No look-ahead.** The signal uses only bars that closed before the entry hour. The rules have no fitted
parameters, so walk-forward means only that each day's decision uses past bars; nothing is estimated on the test
period except the hedge beta of the market-neutral statistic (a diagnostic).

**Windows.** Test: 1 Jan 2020 to 30 Nov 2025. Locked holdout: the last 12 months of data (Dec 2025 to Nov 2026),
never computed.

## Part 2: forex carry

**Data.**
- Spot: ECB euro reference rates via api.frankfurter.dev, re-based to USD (same as ce.data.world_fx), 2000 on.
- Interest rates: Bank for International Settlements, central bank policy rates (dataflow WS_CBPOL), daily, via
  the open data package github.com/datasets/central-bank-policy-rates (`data/daily.csv`, rebuilt weekly from the
  BIS bulk file). BIS terms: use unrestricted if the BIS is cited as source; no implied endorsement; no extra charge
  for it in a commercial product. Package labelled CC-BY-4.0. Credit: Bank for International Settlements.
  (BIS, FRED and OECD sites themselves are not reachable from here.)

**Currencies (G10).** USD, EUR (euro area rate), JPY, GBP, CHF, AUD, NZD, CAD, SEK, NOK.

**Returns.** Holding currency i against USD from close t-1 to close t earns its spot change plus
(rate_i - rate_US) / 100 x calendar days / 365, with both rates as of day t-1 (policy rates stand in for deposit
rates; the interbank spread is ignored, a stated limit). USD itself earns 0.

**Carry rule (classic, Lustig-Roussanov-Verdelhan 2011; Koijen-Moskowitz-Pedersen-Vrugt 2018).** On the last ECB
business day of each month, rank the 10 currencies by policy rate known the day before (ties broken by symbol);
long the top 3, short the bottom 3, 1/3 each (dollar neutral, gross 2). Trade at the next row's close (ECB data
have no open: a full day after the signal). Hold to the next month.

**Costs.** 0.05% round trip: 0.025% on every unit traded each way, on each rebalance.

**Comparisons (same rows, same costs).**
- Plain FX result: the same carry positions earning spot only (shows how much is interest). Info.
- Buy-and-hold basket: equal weight long the 9 non-USD currencies vs USD, with interest, held.
- Simple baseline: 12-1 momentum on the same 10 currencies (with interest), long top 3 / short bottom 3, monthly,
  same costs.

**Windows.** Test: first month-end with 12 months of momentum history (Jan 2001) to 23 Dec 2025. Locked holdout:
24 Dec 2025 to 23 Dec 2026, never computed. No fitted parameters.

## Pass rule (each of the three ideas on its own)

All three must hold, on the test window, after costs:
1. Market-neutral vs the buy-and-hold basket: OLS of the strategy's daily return on the basket's daily return,
   intercept t above 2 (Newey-West, 5 lags).
2. Vs the simple baseline: mean of the daily difference (strategy minus baseline) with t above 2 (Newey-West,
   5 lags).
3. Deflated Sharpe ratio of the market-neutral returns (strategy minus beta x basket) on non-overlapping 20-row
   blocks at N = 60 ideas: at least 0.95 (ce.autopilot.models.pass_bar).

Reported per idea: hit rate (share of trades with a positive result after costs), average result per trade after
costs, number of trades, CAGR, worst fall (max drawdown), and the same for the baselines. Gross (before cost)
results reported as info.

## Known limits, stated up front

- Coin list from memory of a 2020 table; Binance volumes and prices only (one exchange).
- Short side assumes free borrowing; perpetual funding and margin costs are not charged.
- Hourly bar prices, not order-book fills; the 0.05% slippage allowance is a guess for large coins.
- ECB rates are reference rates, not tradeable quotes; policy rates are not the exact rates in forward points.
- 2000-2025 carry is a famous, already-published result: it is a check of the tool's plumbing as much as an idea.

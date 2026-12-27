# Confidence Engine

> **Start here: [docs/VERDICT.md](docs/VERDICT.md)** — what this tool can and cannot claim after every test so far
> (India, US, Brazil). Short version: a disciplined, leak-checked research and paper-trading system with a small
> ranking signal; no edge over holding the market after costs has been shown.

A personal research and **paper-trading** tool for Indian large-cap stocks. Each night it scores the most liquid NSE
stocks and writes signal cards: **HIGH / LOW / NO TRADE**, entry zone, stop, target, a 20-day price range, how long to
hold, calibrated odds, which checks agree, and why. Every prediction is written to a tamper-evident ledger **before** the
outcome is known, and the system re-weights its checks from those outcomes over time.

> **Research only. Not investment advice. Paper trading only; no real money, no orders, no F&O, no intraday.**
> Odds are estimates from past data. Nothing here is a promise.

The original build plan was reviewed first; the changes and the reasons are in [PLAN_REVIEW.md](PLAN_REVIEW.md).

## How it works (v1.1)

1. **Data**: NSE bhavcopy, back-adjusted for splits and bonuses, point-in-time top-100 universe by traded value (no
   survivorship bias). Two routes: `ce download` fetches from NSE and yfinance directly; `ce download --mirror PATH`
   builds the same panel from a local clone of a public GitHub copy of NSE's daily bhavcopy files (used for the
   results below, because the test machine could not reach NSE). With the mirror, splits and bonuses are found from
   NSE's own previous-close column, funds and ETFs are kept out of the universe, NIFTYBEES stands in for the Nifty 50,
   and its 20-day realised volatility stands in for India VIX. Trades whose 20-day window crosses an unexplained
   overnight jump of more than 35% that looks like a bad print (it reverts, or volume does not react) are left out of
   training and scoring rather than trusted. Real crashes are kept (see "Data-cleaning fixes" below).
2. **Primary model**: LightGBM on ~23 technical, relative-strength and market features, trained walk-forward.
3. **Cascade**: only the top 15 stocks a day by the primary model go through the expensive checks:
   - *paths*: 200-1000 simulated 20-day paths (adaptive), share that hit target before stop (Kronos optional)
   - *look-alikes*: 50 nearest past setups (FAISS), their win rate
   - *LLM judge*: news + bull/bear debate with adaptive self-consistency (**off** unless `CE_USE_LLM=1`)
   - *smart money*: delivery % and volume anomalies (bulk deals / insider / OI if you add them)
   - *cross-market*: index trend, sector strength, VIX regime, USD/INR, crude
4. **Stacker**: a small logistic model learns how much each check is worth; a smooth (Platt) calibration turns scores
   into odds, so every stock gets its own number; MAPIE conformal intervals give the price range. Once there are
   1,000 or more resolved past signals, the odds are re-mapped to that real record (rolling recalibration).
5. **Signal**: break-even comes from the realised win and loss sizes. The rules for HIGH and LOW (how far above
   break-even, and what share of the active checks must agree) are **not fixed**: before each test block they are
   picked from a small grid by the lower confidence bound of the average result on past signals whose outcomes were
   already known at that time (`learning/tuning.py`). With too little history the defaults in `config.py` are used.
   The same rule-picking runs in the live loop at each retrain.
6. **Risk**: 1% of capital at risk per trade, max 8 positions, max 2 per sector, pause when VIX is above its 90th
   percentile. A HIGH or LOW signal becomes NO TRADE when the company's results are due on the decision day or
   within the next 2 trading days (`risk/filters.py`); the card keeps the model's original level so the ledger shows
   what was skipped. The NSE results calendar is downloaded with the prices. Results board meetings must be announced
   at least two working days ahead, so this window uses only dates that were public at decision time.
7. **Learning loop**: resolve outcomes nightly, weekly metrics, pre-registered monthly retrain, a beta-binomial test that
   drops a check whose live hit rate is credibly 5+ points below its backtest (and restores it if it recovers), and a
   post-mortem on every wrong HIGH signal. All of it is logged in the ledger.

## Other targets and horizons (18 Dec 2026): tried, off by default

The model mostly times the market, so two new targets were tried (plan written before the runs:
`reports/sig_targets_plan.md`). `train_target=xs_rank` makes the main model learn each stock's rank within the day on
its forward return divided by its own volatility, so the market's move drops out and sheer volatility is not rewarded;
its score also ranks the top-10 portfolio. The second variant does the same over 60 days and re-ranks every 60 days
to cut trading costs. Same years and 0.4% costs; ranges are 95% intervals; "t" is the market-neutral test against the
equal-weight basket of the same stocks.

| | HIGH hit rate | Average per HIGH | Odds error | Top-10 a year (worst fall) | vs basket a year (t) | Rank correlation |
|---|---|---|---|---|---|---|
| India now | 37.1% (33.1-41.3) | -0.06R | 2.3 pts | 8.1% (-43%) | -1.6% (-0.4) | 0.044 |
| India, 20-day rank target | 36.5% (29.6-42.2) | -0.07R | 2.8 pts | 11.9% (-30%) | +2.2% (0.3) | 0.050 |
| India, 60-day rank target | 32.0% (26.5-42.2) | -0.21R | 4.2 pts | 8.8% (-31%) | -0.3% (-0.4) | 0.069* |
| US now | 35.8% (32.1-39.6) | -0.09R | 3.4 pts | 21.9% (-45%) | +4.7% (1.0) | 0.020 |
| US, 20-day rank target | 36.9% (32.9-40.7) | -0.05R | 2.8 pts | 18.5% (-39%) | +1.4% (0.0) | 0.009 |
| US, 60-day rank target | 43.2% (23.7-50.5), 190 signals | +0.18R | 3.5 pts | 15.6% (-38%) | -0.6% (-0.4) | -0.005* |

\* over 60 days, so not directly comparable with the 20-day figures. A 60-day time limit also lets more trades
reach the target, so its hit rate is not like-for-like either.

Neither passes the bar (better in both markets, after costs, beyond chance). The 20-day rank target took the India top
10 from trailing the basket to beating it, with a smaller worst fall and market sensitivity down from 1.15 to 1.0,
but the gain is well inside luck (t 0.3), and in the US it did worse than now against the basket. HIGH signals barely
changed. The 60-day version was worse in India and no better in the US. Both stay off (`train_target="barrier"`).
A lead for a later round, found after the fact and not tested as a plan: the 60-day score re-ranked every 20 days
gave 11.0% in India and 21.7% in the US (worst falls -33% and -34%, market sensitivity 1.0 and 0.7).

Two fixes from this round are on for everyone. The embargo between training and test is now at least one full label
horizon (`walkforward.effective_embargo`), so a longer horizon cannot leak. And the ranked portfolio skips decision
dates where only a few stocks still have a score (`rank_min_coverage`): at the very end of the research window only
stocks that stopped trading are left, and the book was being put into one or two dying stocks (with 60-day labels
this cost the India basket about 6 points a year). Earlier results are unchanged by it.

## Improvement loop, round 1 (18 Dec 2026)

Seven helpers worked side by side, each on its own branch: two bug hunters, four idea testers, one on speed.

- **Data fixes:** India now finds splits, bonuses and demergers from NSE's price bands (365 more), links 501 renamed
  tickers (e.g. ZOMATO to ETERNAL), keeps days traded in the BE/BZ series, drops ETFs and broken daily files. The US
  stock pool is now picked from trailing traded value only (it was picked with each file's last-year value, a
  look-ahead), and the US index uses only that day's top 500.
- **Look-ahead removed:** `rs_sector_60` came from a map of today's Nifty 100, so having a value at all told the model
  a stock later joined the index. It is out of the model (`static_sector_feature=False`).
- **Backtest fixes:** outcome timing on each stock's own bars, days per year taken from the data, an embargo of at
  least one horizon, and the ranked book skips the thin last dates where only dying stocks still have a score.
- **New default:** the ranked top 10 is chosen by the average of the model score's and 12-1 momentum's percentile
  (`rank_blend="mom_12_1"`), the only one of six pre-declared portfolio rules that helped in both markets.
- **Tried, no gain in both markets (kept as options, off):** peer-group strength and market breadth, a cross-sectional
  rank target, a 60-day horizon, LightGBM/CatBoost/logit ensembles, slower rebalancing, hold buffers, inverse-vol
  weights, sector caps, a learned regime filter.
- **Speed:** a backtest takes about half the time and half the memory, with identical results.

Walk-forward on the rebuilt data, after costs (HIGH columns updated 21 Dec 2026 after the round-2 fix that keeps the
sector map out of the cross-market check; the ranked columns did not change):

| | HIGH signals | HIGH hit rate | Average per HIGH | Odds error | Top-10 a year (worst fall) | Basket a year | Index a year |
|---|---|---|---|---|---|---|---|
| India, Jun 2015 to Nov 2025 | 2,155 | 35.3% (30.1-40.1) | -0.10R | 3.3 pts | 10.7% (-53%) | 10.5% | Nifty 12.7% (-36%) |
| US, Jan 2015 to Nov 2025 | 6,438 | 37.1% (33.4-40.5) | -0.03R | 3.9 pts | 33.5% (-40%) | 17.1% | 8.9% (equal-weight) |

India: the top 10 matches the basket (+0.2% a year, t 0.04) and trails the Nifty, so there is no edge. US: +15.1% a
year over the basket (t 1.9), but the US files hold only stocks still listed today, and momentum among survivors is
flattered by that bias. Re-tested on point-in-time index members it is gone (-2.9% a year vs the basket, see "US
survivorship check" below). The success gate
fails in both markets. The locked last 12 months are untouched.

## Review loop, 27 Dec 2026: flaws found and fixed

Two reviewers who did not write the code checked the live path and the data path. 12 real flaws were fixed, each
with a test that failed first; 2 weak tests were made real. Full suite: 498 passed, 1 expected failure.

India walk-forward on the fixed data (Jun 2015 to Dec 2025, after costs; same code, data before vs after the fix
for renames the mirror skipped, such as Cadila to Zydus):

| | HIGH signals | HIGH hit rate | Ranked top 10 a year (worst fall) | Basket | Nifty |
|---|---|---|---|---|---|
| Before the data fix | 1,999 | 35.9% | 13.8% (-45%) | 10.1% | 12.6% |
| After the data fix | 1,940 | 38.7% | 8.5% (-49%) | 10.1% | 12.6% |

Only 0.3% of the rows changed, yet the ranked book moved 5 points a year: that number is fragile and not evidence of
skill either way. The success gate still fails. The monthly rank model barely moved (rank IC 0.039 to 0.041).
Results files: reports/compare/rvd_*.json.

## Monthly cross-sectional rank model (21 Dec 2026): tried, does not pass, stays an option

A review found the 20-day up/down classifier mostly learns noise and suggested ranking stocks against each other over
the next month instead, judged market-neutral. Pre-declared in `reports/monthly_rank_plan.md` (target: next 21-day
open-to-open return ranked within the day's 100 names; factors + technicals ranked within the day; small LightGBM
regressor; purge + 21-day embargo; monthly top 10 with a buffer). Pass rule: beat both the current default book and
plain 12-1 momentum on the vs-basket return in India AND US point-in-time members, with pooled market-neutral t above 2.

After 0.4% round-trip costs, same window for all books:

| | Rank IC (t) | Top 10 a year (worst fall) | vs basket (t) | Turnover |
|---|---|---|---|---|
| India: monthly rank model | 0.037 (2.2) | 13.4% (-37%) | +1.8% (0.45) | 43% |
| India: 12-1 momentum | 0.034 (1.6) | 11.6% (-50%) | +1.6% (0.33) | 24% |
| India: current default | 0.052 (3.1) | 10.7% (-53%) | +0.2% (0.04) | 53% |
| US members: monthly rank model | -0.002 (-0.2) | 13.8% (-42%) | +0.3% (0.10) | 46% |
| US members: 12-1 momentum | -0.002 (-0.1) | 11.3% (-37%) | -2.1% (-0.52) | 18% |
| US members: current default | 0.015 (1.0) | 11.2% (-38%) | -2.9% (-0.82) | 58% |

It is ahead of both baselines in both markets, but the pooled market-neutral t is 0.79 (needed 2) and the deflated
Sharpe is 0.17 (India) / 0.08 (US) after 50 tried versions, so the edge is not distinguishable from luck. Defaults do
not change. Code: `ce.models.monthly_rank`, `scripts/monthly_rank.py`, `scripts/monthly_rank_stats.py`.

## SEC fundamentals in the monthly rank model, US (24 Dec 2026): tried, does not pass, stays an option

Five classic accounting factors from SEC XBRL filings, strictly point in time (a value counts only from the trading
day after its filing date; restatements from their own filing): book-to-market, earnings yield, gross profitability,
asset growth, accruals. Market value = filed public float rescaled by the adjusted price (the prices are
split-adjusted). Pre-declared in `reports/sec_fund_plan.md`; US point-in-time S&P 500 members, 2015-01 to 2025-11,
after 0.4% costs:

| | Top 10 a year (worst fall) | vs basket (t) | Rank IC (t) |
|---|---|---|---|
| Plain model + SEC fundamentals | 17.1% (-35%) | +2.9% (0.93) | 0.008 (0.66) |
| Plain model (re-run) | 12.9% (-41%) | -0.4% (-0.13) | 0.001 (0.08) |
| 12-1 momentum | 11.3% (-37%) | -2.1% (-0.52) | -0.002 (-0.08) |

Ahead of both, but market-neutral t 0.93 (needed 2) and paired t against the plain model 0.92: not distinguishable
from luck. Off by default. Code: `ce.data.sec_fundamentals`, `scripts/sec_fetch.py`, `scripts/sec_build.py`,
`scripts/sec_fund_rank.py`. Raw SEC files are not shipped.

## Improvement loop, round 2: two leads re-tested (18 Dec 2026)

Two leads left open by round 1 were pre-declared (reports/leads_plan.md) and run once per market on the clean data,
after costs. Neither beats the baseline in both markets, so the defaults stay.

| | AUC | HIGH hit rate | Average per HIGH | Odds error | Top-10 a year (worst fall) | vs basket (t) |
|---|---|---|---|---|---|---|
| India baseline | 0.526 | 36.1% | -0.09R | 3.3 pts | 10.7% (-53%) | +0.2% (0.04) |
| India: rank target, 60 days, re-rank every 20 | 0.513 | 31.5%* | -0.23R | 4.7 pts | 8.9% (-46%) | -1.7% (-0.43) |
| India: 5 LightGBM seeds, no per-seed calibration | 0.527 | 37.5% | -0.04R | 3.0 pts | 11.6% (-53%) | +1.1% (0.22) |
| US baseline | 0.507 | 37.5% | -0.02R | 4.4 pts | 33.5% (-40%) | +16.4% (1.92) |
| US: rank target, 60 days, re-rank every 20 | 0.509 | 34.3%* | -0.20R | 3.2 pts | 13.8% (-39%) | -3.7% (-0.89) |
| US: 5 LightGBM seeds, no per-seed calibration | 0.507 | 36.6% | -0.06R | 5.1 pts | 30.7% (-44%) | +13.6% (1.67) |

*60-day time limit, so not like-for-like. With the momentum blend off the 60-day rank model's top 10 is 7.4% (India)
and 17.2% (US) a year, still below the basket. The 5-seed ensemble without per-seed calibration wins back the AUC that
calibrated ensembles lost (confirming that diagnosis) but only matches the single model, at about five times the cost.

**Dividends (checked 18 Dec 2026).** India stock prices come straight from the bhavcopy, adjusted for splits, bonuses
and rights only: dividends are left out, so each ex-date shows as a small loss for the stocks, the top 10 and the
basket. The benchmark, NIFTYBEES, is an ETF whose price keeps the dividends it receives (it ran about 1% a year
ahead of the Nifty 50 price index from Jun 2015 to Nov 2025, about the Nifty's dividend yield less fees). So "Index a
year" for India is close to a total return while the top 10 and the basket are price only: against the Nifty, the
stock books are understated by roughly their dividend yield (about 1% a year). Top 10 against basket is like for like
(both price only). US files are pre-adjusted (dividends included) and the US index is built from them, so all US
comparisons are like for like.

## US survivorship check (18 Dec 2026)

The US files hold only stocks still listed today, and the US top 10 (model score blended with 12-1 momentum) beat its
basket by +15.1% a year (t 1.9). Is that skill or survivorship? Plan: `reports/us_survivor_plan.md`; numbers:
`reports/us_placebo.json`, `reports/us_placebo_pit.json`, `reports/compare/us2_pit.json`; script
`scripts/us_placebo.py`.

**1. Placebos on the same out-of-sample rows** (r6_us, no retraining; top 10 vs the equal-weight basket of the same
rows, hedged, after costs; t on 20-day blocks):

| Ranking | All 2015-25 | 2015-18 | 2019-21 | 2022-25 | Listed by 2012 | Only that day's S&P 500 members |
|---|---|---|---|---|---|---|
| Model + momentum (default) | +15.1% (t 1.9) | +4.1% | +55.5% (t 2.0) | +6.6% | +13.1% | -0.9% (t -0.3) |
| Model alone | +3.4% (t 0.6) | +1.5% | +7.1% | +5.8% | +14.3% | +5.1% (t 1.4) |
| 12-1 momentum alone | +3.2% (t 0.5) | +2.6% | +4.9% | +1.1% | +7.8% | -1.7% |
| Highest volatility (placebo) | +13.8% (t 1.4) | +3.5% | +59.4% | -1.6% | +12.4% | -1.0% |
| Default without GME, MSTR, AMC | +3.9% (t 0.9) | +4.2% | +12.8% | +3.5% | +4.0% | -0.8% |
| Random, fixed per stock (50 seeds) | -1.3% (95th pct +4.4%) | -0.8% | -5.4% | -0.6% | -1.7% | +0.2% |
| Random, redrawn monthly (50 seeds) | -5.5% (cost drag) | -3.8% | -8.1% | -4.5% | -4.5% | -4.2% |

Almost all of the default's edge is one period (2019-21) and three names: GME, MSTR and AMC made over half of its
profit, and without them it is +3.9% (t 0.9). Simply buying the most volatile names earns almost as much. None of
the three was an S&P 500 member then (GME left in 2016); keeping only that day's members removes the edge.

**2. Point-in-time data.** Found: daily S&P 500 membership 1996-2026 with the ticker used at the time, from
github.com/louissll/sp500-historical-constituents (CC BY-SA 4.0; built on github.com/fja05680/sp500, MIT, and
Wikipedia), and its ticker-change list (FB to META etc.). Not found: a free, licensed US price file that includes
delisted stocks (github.com/Johnbrick123/sp500-data claims one but states no licence and includes CRSP-derived
prices, so it is not used). The data is not committed; download it yourself for personal research. Our US price file
holds only 17% (2015) to 29% (2025) of each day's members; of 725 names that were members in 2015-25, 559 are
missing (220 of them have since left the index: bought out, shrunk or bust). So membership fixes the "joined the
index after it rallied" part of the bias, not the missing-losers part.

New settings: `universe_members_file` (and `universe_members_changes` for renames) rank only that day's members
(as of the last list dated on or before the day; off by default).

**3. Re-run with point-in-time members** (us2_pit, retrained walk-forward, 2015 to Nov 2025, after costs): HIGH
signals 4,506, hit 36.8% (32.9-40.8), -0.03R, odds error 3.4 pts; top 10 **11.2% a year** (worst -38%) against
**14.7%** for the members basket: **-2.9% a year vs the basket (t -0.8)**. No ranking beats the basket on these rows
(model alone +2.2%, t 0.6; momentum -2.4%; random fixed-per-stock 95th pct +6.1%), in any sub-period.

**Verdict:** the +15% US edge is survivorship and concentration, not skill. It comes from small and mid caps that
were not index members and are in the file because they later boomed (GME, AMC, MSTR in 2020-21). On point-in-time
index members the model and the blend both trail their basket, and these members are still survivors (the losers
are missing), so the true result is likely worse. The US basket's own 15-17% a year is flattered too. Treat the US
as "no edge shown", same as India.

## Data fix (17 Dec 2026): splits and bonuses left in the India prices

While drawing the charts, Reliance's 1:1 bonus on 28 Oct 2024 showed up as a one-day 50% "crash". NSE's own
previous close was not adjusted that day and volume rose only 30%, so the old volume test missed it.
`detect_corporate_actions` now has a second test for halvings or bigger: the open lands within 2.5% of an exact
ratio, the price was steady before and holds for 20 sessions after, and the ex-date shows no heavy selling. It
adjusts 84 more splits and bonuses (Reliance 2024, ICICI Bank 2014, ONGC 2011 among them). A one-third fall stays
unadjusted unless volume confirms it, because that size of fall can be a real crash (test kits cover both cases).

India walk-forward on the corrected prices, same years (Jun 2015 to Nov 2025) and costs:

| | HIGH signals | HIGH hit rate | Average per HIGH | Odds error | Signal portfolio a year | Top-10 ranked a year (worst fall) |
|---|---|---|---|---|---|---|
| Before the fix | 3,600 | 36.1% (31.5-40.6) | -0.11R | 3.0 pts | -3.5% | 11.5% (-47%) |
| After the fix | 5,516 | 37.1% (33.1-41.3) | -0.06R | 2.3 pts | -4.0% | 8.1% (-43%) |

Same years, corrected data: Nifty 50 12.8% a year (worst fall -36%), a simple 12-1 month momentum top 10 11.3%
(-44%), the equal-weight basket of the 100 stocks 9.7% (-55%). The odds are better calibrated and the hit rate is a
little higher, but the ranked top 10 now trails the basket by 1.6% a year and the Nifty by 4.6%, so part of the
earlier 11.5% came from bad prices. The success gate still fails. The older tables below were made before this fix.

## Earlier round (17 Dec 2026): tricky-case kits, event features

- 37 more tricky-case tests (trading halts, unusual corporate actions, market closures, new listings, a stock going
  to near zero, messy raw input, a market-wide gap day). They found 5 bugs; 4 are fixed (duplicate dates in mixed
  formats, a corporate action listed twice, the exit half of the cost charged on the entry price, and the bad-print
  rule treating a missed split as a real move). The fifth, an unrecorded 2:1 bonus on the same day as a real crash,
  can't be told apart from a 75% crash with the data alone and stays a known limit.
- New optional features (`event_features`, off by default): the stock's biggest volume spike in the last 20 days
  (size, return that day, age), and for US stocks the reaction to and drift after the last quarterly result.
  US result dates come from SEC 8-K filings via the PyPI package `stocks-earnings-dates` (no licence stated:
  personal research only; it covers 148 of the 500 test stocks). No free source of Indian result dates was reachable.

Walk-forward, same years and costs as above, all with the fixes:

| | HIGH signals | HIGH hit rate | Average per HIGH | Odds error | Signal portfolio a year | Top-10 ranked a year | Top-10 vs equal-weight basket |
|---|---|---|---|---|---|---|---|
| India, without | 3,600 | 36.1% (31.5-40.6) | -0.11R | 3.0 pts | -3.5% | 11.5% | +2.0% (t 0.4) |
| India, with | 2,777 | 37.8% (32.3-43.5) | -0.04R | 3.7 pts | -2.1% | 13.2% | +3.5% (t 0.8) |
| US, without | 5,269 | 35.8% (32.1-39.6) | -0.09R | 3.4 pts | -2.8% | 21.9% | +5.3% (t 1.0) |
| US, with | 4,102 | 36.1% (31.7-40.0) | -0.09R | 3.3 pts | -0.2% | 19.5% | +3.3% (t 0.6) |

India improves a little on most measures, but every change sits well inside the confidence ranges and the odds error
got worse; the US is mixed. That is no real gain, and it is the second round in a row without one, so the
improvement loop stops here and the features stay off. The tool still shows no proven edge over the index after
costs. The locked last 12 months are untouched.

Round 4 (same day): three portfolio choices fixed in advance, run on the same out-of-sample rows with no retraining:
a combined score (model odds plus predicted return), holding for 40 days instead of 20, and the combined score over
20 stocks. None beat the current top-10 in both markets (India 10.9%, 9.1%, 10.0% a year vs 11.5%; US 23.0%, 17.3%,
16.7% vs 21.9%). The combined score cut India's worst fall from -47% to -33% but earned less than the basket, so
nothing changed. Three rounds in a row without a real gain: further gains likely need new information (licensed
results, fundamentals, order-book data), not more tuning of the same prices.

## Results on real NSE data (research only)

Walk-forward, out of sample, 22 June 2015 to 4 November 2025 (the last 12 months stay locked), 0.4% cost per round
trip, entry at the next day's open. Source: NSE full bhavcopy via a public GitHub mirror, June 2010 to 4 December 2026.
Benchmark: the Nifty 50 ETF (NIFTYBEES), +12.7% a year, worst fall -36%.

| Version | HIGH signals | HIGH hit rate | Average result per HIGH | Odds error | Portfolio a year | Worst fall |
|---|---|---|---|---|---|---|
| v3 learned rules | 2,897 | 38.0% | -0.03R | 8.0 pts | -4.9% | -51% |
| v5 + rolling recalibration | 5,127 | 36.8% | -0.07R | 4.1 pts | -7.7% | -64% |
| v6 + smooth odds | 3,614 | 40.7% (39.1-42.3) | +0.04R (-0.01 to +0.09) | 3.4 pts | -3.3% | -46% |
| v7 + learned checks (off) | 2,153 | 33.0% | -0.19R | 3.8 pts | -4.9% | -47% |
| v8 + data fixes | 4,196 | 36.5% | -0.07R | 3.7 pts | -6.9% | -55% |
| v9 = v8 + skill gate | 1,126 | 39.3% (36.4-42.1) | -0.02R (-0.11 to +0.07) | 3.7 pts | -2.7% | -27% |

The ranges in this table and the earlier round below were computed before the audit fixes and are 2-4 times too
narrow; the current numbers are under "Latest" below.

v8 looks worse than v6 mainly because it is more honest: real crashes and delisted stocks are now scored instead of
quietly dropped. The skill gate (v9) cuts the number of trades by about three quarters and halves the worst fall, but
it still loses money and does not beat the Nifty.

Break-even hit rate is about 36-37% with a 2:1 target-to-stop. Against the plan's success gate v1.0: hit rate 55% or
more **fails**, beats the Nifty after costs **fails**, smaller worst fall than the Nifty **fails**, odds error under 5
points **passes**, at least 30 HIGH signals **passes**. Gate v1.1 also **fails** (the lower bound of the average result
is not above zero).

In plain words: the odds are now honest to within about 3 points, and HIGH signals did slightly better than the stocks
it passed over, but the system has **not** shown an edge that beats simply holding the Nifty after costs. These versions
were chosen after looking at 2015-2025, so even the small improvement is not proven. Only the locked last 12 months
(`ce final-check`, run once) and live paper trading can confirm or reject it. Do not put money behind it.

Full reports: `reports/compare/*.json`.

### Latest: audit, bug fixes and honest re-run (17 December 2026)

**Current numbers (v10).** An independent audit of the code found five problems that made results look better than
they were. All five are fixed, with a test each under `tests/audit/`:

1. Confidence ranges treated overlapping 20-day trades as independent, so they were 2-4 times too narrow.
2. The paper portfolio sized trades at the open using that day's closing prices.
3. Rows next to suspected bad prices were judged using prices from the following days, and left out of the test.
4. The Indian stock pool kept only stocks that stayed liquid for 120 days over the whole file, which removed many
   short-lived stocks that later collapsed (pool now 1,961 stocks instead of 507; each day's top 100 is still picked
   from that day's data only).
5. The ranked portfolio could sell a halted stock at its last price.

Re-run on 2015-2025 with the fixes (last 12 months still locked):

| Market | HIGH signals | HIGH hit rate | Average result per HIGH | Odds error | Signal portfolio a year | Ranked top-10 a year | Benchmark a year |
|---|---|---|---|---|---|---|---|
| India (v10) | 3,611 | 36.1% (31.5-40.6) | -0.11R (-0.24 to +0.03) | 3.0 pts | -3.7% | 11.5%, worst fall -47% | Nifty 12.8%, worst fall -36% |
| US, survivors only | 5,209 | 35.9% (31.9-39.8) | -0.08R (-0.22 to +0.05) | 3.7 pts | -3.8% | 21.1% | index 11.4%, same-stock basket 17.2% |

With the market's own move taken out (beta sized from past days only), the India ranked portfolio makes **-3.4% a
year** (t -0.7). Against an equal-weight basket of the same stocks it makes +2.0% a year (t 0.4). The model still ranks
Indian stocks slightly better than chance (daily rank correlation about 0.05, top fifth minus bottom fifth about 1.9%
per 20 days before costs), but most of that gap is in avoiding the worst stocks, which a buy-only portfolio cannot use.

**Tried after the fixes, all no better** (India ranked portfolio, a year): plain top 10: 11.5%; top 20: 12.3%; top 30:
11.6%; everything but the bottom fifth: 10.6%; ranked by expected move per unit of risk: lower; lowest-risk stocks:
lower; cash while the Nifty is below its 200-day average: 5.4% (smaller worst fall, -37%, but much less return).
None beats the Nifty's 12.8% or its risk-adjusted return (Sharpe about 0.9 against 0.6-0.7).

**Overfitting check.** Across about 14 versions tried on the same years, the best one's chance of having real skill
after allowing for that many tries (deflated Sharpe ratio, `ce.backtest.overfit`) is **0.16**. The usual bar is 0.95.

**Where this leaves it.** Two rounds in a row (bug fixes plus three portfolio ideas, then three more portfolio ideas)
brought no real gain, so this round stopped there. The odds are honest to within about 3 points, and the success gate
still **fails**: no version beats the Nifty after costs, risk-adjusted or not. Do not put money behind it. The next
step that could change this is new information the model does not have (for example quarterly results surprises,
which need a licensed data source), not more tuning on the same prices.

### Earlier round of 17 December 2026 (before the bug fixes): ideas from the research on short-term signals

Five ideas from published work were tried, each walk-forward on 2015-2025 (holdout still locked):

| Idea | India HIGH result | India portfolio a year | US HIGH result | US portfolio a year | Kept? |
|---|---|---|---|---|---|
| Baseline (v8 India, us_v2 US) | -0.07R, odds error 3.7 | -6.9% | +0.03R, odds error 4.4 | -1.2% | |
| Within-day ranks, net-of-index reversal, 12-1 momentum (`xs_features`) | -0.00R, odds error 3.4 | +0.3% | -0.01R, odds error 3.7 | -0.6% | **yes, now default** |
| Train on "beat the market" instead of the barrier label (`train_target=relative`) | not run | | -0.05R | -9.5%, worst fall -70% | no |
| Trade only when expected move beats costs (`ev_filter`) | -0.15R | -4.6% | +0.05R, odds error 4.4 | -1.5% | no |
| Separate ranker on market-relative returns (`rank_model`) | ranked portfolio 8.1% | | ranked portfolio 34.2% (see below) | | no |

**Ranked top-10 portfolio.** The model's daily ranking was also tested directly: hold the 10 stocks with the highest
expected move, rebalance every 20 trading days, keep a stock while it stays in the top 20, cost charged on turnover
(`ce.backtest.ranked`, now in every report as `ranked_portfolio`). In India with the new features this made **16.0% a
year against 12.7% for the Nifty** and 10.1% for an equal-weight basket of the same stocks, worst fall -38.5% against
-36%. The daily rank correlation of the expected move with the real move is about 0.05 in India and about 0.015 in the US.

**Where that beat comes from.** Split into market exposure and the rest, the ranked portfolio moves 1.22 times as much as
the Nifty (beta 1.22, yearly swings 24% against 15%). What is left after that, the stock-picking part, is about +1.9% a
year with a t-statistic of 0.4, which is well inside luck. In the US the market-relative ranker's portfolio made 34.2% a year (beta 1.24, stock-picking part +20% a year, t 2.3),
but it holds mostly very volatile stocks (yearly swings 40%) and the US data contains only stocks that survived to today.
Picking volatile survivors looks brilliant in hindsight, so this number is not trusted. The same ranker did worse than
the default in India, where the data does include delisted stocks.

In plain words: the new features made the signals a little less bad in both markets, and the model does rank Indian
stocks slightly better than chance. But the extra return of the ranked portfolio comes mostly from taking more market
risk, not from proven skill, and many ideas were tried on the same years, which makes a lucky result more likely. There
is still no proven edge after costs.

One cost of the new features: on a synthetic market where each stock simply keeps its own 60-day trend, they make that
trend harder to find (ranking skill about 0.53 instead of 0.55 on 80 stocks, and close to chance on 40). Real markets
did better with them, so they stay on, and the positive-control test now checks both settings.

### Stress kit: how the model does in real past crises

`ce stress --oos PATH --out PATH.json` takes a backtest's out-of-sample rows (for example `data/v6_oos.parquet`) and
scores them separately in known hard periods: the 2015-16 slide, IL&FS 2018, the COVID crash of 2020, 2022, Adani
2023, the 2024 election and the 2024-25 correction.

What it found on the current model:

- In most crises the model gave **no HIGH signals** at all.
- **Adani 2023 was the worst window**: 11 HIGH signals, only 18% hit, and the odds were about 19 points too high.
- **LOW signals lose money in downtrends.** Do not read a LOW card as "safe to sell short" in a falling market.

### Learned specialist checks (tried, off by default)

Setting `learned_checks` in `config.py`. Instead of hand-set rules, the smart-money and cross-market checks and every
check's vote margin were learned from past data. Out of sample it did **worse**: the average HIGH signal fell from
+0.04R to -0.19R. So it stays off.

### Skill gate (off by default for now)

Setting `skill_gate` in `config.py`. Before each test block it asks one question, using only past out-of-sample signals
whose outcomes were already known: do higher odds really hit more often? It measures this with AUC (0.5 means a coin
flip) and takes the cautious lower bound. If that lower bound is not above 0.5, the model has not shown skill, and every
HIGH and LOW in that block becomes NO TRADE.

Results: in India it helped (v9 above: worst fall -27% instead of -55%, -2.7% a year instead of -6.9%). In the US it
hurt (HIGH average -0.16R with the gate vs +0.03R without), because skill seen in the past did not carry into the next
block. So it stays **off** by default: neither setting has an edge after costs.

### World hard test: 500 US stocks

To check the method outside India, it was run on 500 US stocks from a public GitHub dataset
(github.com/eshaanmattoo/us_stocks). Prices there are adjusted by yfinance. The dataset states no licence, so it is for
personal research only. It holds only stocks that survived to today, which makes results look better than they
really were.

Build the panel with `python -I -m ce.data.world FOLDER --source world_us --top 500`.

First result, 2015 to 2025, **before** this round's fixes:

- HIGH signals hit 37.5%, about break-even (-0.01R).
- Paper portfolio **-8.3% a year**, against **+11.6% a year** for simply holding an equal-weight basket of the same
  stocks.
- The odds ranked **backwards** in the US: the group with the highest odds hit least often.

After the fixes (us_v2): HIGH signals hit 38.8%, +0.03R (-0.04 to +0.09), portfolio -1.2% a year, worst fall -34%
(the basket's was -42%). With the skill gate (us_v3): -0.16R, -2.8% a year. The odds still rank backwards out of
sample (highest-odds group hit 31.8%, lowest-odds group 40.6%).

In plain words: what little the model learned in India did not carry over to the US. The data is survivors only, which
flatters every number above, so the real result would be somewhat worse.

### Data-cleaning fixes this round

- **Delisted or renamed stocks** now get a closed-out result instead of being dropped (dropping them hid losses).
- **Splits on quiet days** (little volume) are now detected and adjusted.
- **One bad price** no longer distorts the volatility reading for the next few weeks.
- **Real crashes are kept.** A big jump counts as a bad print only if it reverts or volume does not react; otherwise it
  is treated as a real move, not thrown out.
- **Circuit-locked days** (no trading possible at the limit price) now delay exits in the paper portfolio, as they
  would in real life.
- **The results-date blackout** now counts real trading days, so holidays no longer shorten it.

### Test kits for tricky cases

`tests/kits/` holds 58 small tests on made-up price data, each built around one tricky case: price gaps, delistings,
crashes, low liquidity, splits and bonuses, trading halts and flat days, bad price ticks, look-ahead checks,
circuit-locked days, the results-date blackout over holidays, and telling a real crash from a bad print. Run them with:

```bash
python -m pytest tests/kits
```

## Use it on TradingView or other charts

TradingView indicators can't read files, so the tool writes the signals into a small indicator script for one stock:

    python -m ce.export.tradingview --input reports/backtest_nse_mirror_oos.parquet --symbol RELIANCE --out exports/

Open TradingView, open the NSE daily chart of that stock, open the Pine Editor, paste `exports/tradingview_RELIANCE.pine`,
and press "Add to chart". Each HIGH/LOW signal shows as a label with its odds, a green dashed target line and a red
dashed stop line. `exports/signals.csv` has the same signals for a spreadsheet. Re-export after each nightly run.
Signal prices follow NSE's prices on that day; if a stock later had a split or bonus, TradingView's adjusted chart
shows older bars at the adjusted price, so old levels can sit off the candles. `scripts/make_charts.py` draws the
same view as a picture.

## Compared with Indian screener and signal tools

Chartink, StockEdge, Trendlyne, Tickertape, Screener.in, Sharpely and Tapetide (and the AI assistants inside broker
apps) offer scans, screens, fundamentals and alerts. As far as their public pages show (checked December 2026), none
publishes the hit rate of its own signals.

- **Ahead**: every prediction is hash-logged before the outcome; accuracy is measured walk-forward with costs and
  published as it is; odds are calibrated; rules are learned from past outcomes, not set by hand.
- **Behind**: no proven edge yet; no fundamentals or news unless the optional AI layer is switched on; the free data
  path is a third-party copy of NSE files; no mobile app or alerts; a public product would need a licensed data
  vendor and SEBI registration.

## Hard rules and where they are enforced

| Rule | Enforced by |
|---|---|
| No look-ahead; trade at next open | `features/technical.py`, `labels/triple_barrier.py`; `tests/test_no_lookahead.py`, `tests/test_labels.py`, `tests/test_canary.py` |
| Costs in every test (0.4% base, 0.3% floor) | `backtest/costs.py` refuses anything below 0.3%; `tests/test_costs.py` |
| Walk-forward, purged and embargoed (20 days) | `backtest/walkforward.py`; `tests/test_walkforward.py` |
| Last 12 months locked | `research_mask` + `HoldoutViolation`; `ce final-check` runs once and is recorded in the ledger |
| Append-only ledger | `ledger/ledger.py` (hash chain); `tests/test_ledger.py` catches edits, deletions, reordering |
| No real money / orders / F&O / intraday | there is no broker code at all |
| Wording | cards show odds and the disclaimer; model-written text containing "guaranteed", "sure shot", "buy now" and similar is thrown away and the template is used (`llm/explain.py`, `tests/test_llm.py`) |
| Secrets only in `.env` | `.env` is git-ignored; see `.env.example` |
| One heavy job at a time | `jobs/nightly.py` lock file |
| Risk limits (1% risk, 8 positions, 2 per sector, VIX pause, results blackout) | `backtest/portfolio.py`, `risk/`; `tests/test_risk.py` |
| Free data is personal-use only | a public product needs a licensed data vendor and SEBI registration first |

## Run it on your laptop

Needs Python 3.11 and [uv](https://docs.astral.sh/uv/).

```bash
uv venv --python 3.11 && source .venv/bin/activate
uv pip install -e ".[dev,data,app]"
pytest -q                      # 75 tests, about a minute and a half ("-m 'not slow'" skips the engine runs)
ce demo                        # synthetic markets end to end, writes reports/*.html
ce download                    # NSE bhavcopy + corporate actions + yfinance macro (first run takes a while)
ce backtest --source real      # walk-forward backtest, holdout locked
ce nightly --source real --download   # tonight's cards in reports/cards/, logged to the ledger
ce app                         # dashboard in your browser
ce verify-ledger
python -m pytest tests/kits    # tricky-case test kits only
ce stress --oos data/v6_oos.parquet --out reports/stress.json   # results in past crises
```

**Autopilot** (`ce autopilot --live-dir <folder>`, pretend money only): the daily run against a live folder, a
challenger model with its own pretend account, a switch rule (30+ closed live trades beating the current model and the
index after costs), switch back, and a running idea count that makes the backtest bar stricter. Setup from a new
machine, weekly steps, safety rules and the ordered idea list: [docs/AUTOPILOT.md](docs/AUTOPILOT.md).

**Daily run with the mirrors**: see [docs/DAILY_RUN.md](docs/DAILY_RUN.md) for the commands in order, the times and
what each step writes. In short: clone the India bhavcopy mirror and the US stocks mirror once, set `CE_MIRROR` and
`CE_US_MIRROR`, and run `scripts/daily.sh` (the same as `ce daily`) each weekday morning IST. Per market it rebuilds the panel, resolves older
predictions and ranked lists on real prices, retrains monthly (on research data only, never the locked last 12 months),
writes the day's HIGH / LOW / NO TRADE cards and the ranked top 10 to that market's own hash-chained ledger
(`data/ledger/ledger_<market>.jsonl`) before any outcome is known, and rebuilds `reports/today.html`, a one-page view
for a phone with a tab per market (India, US, and Brazil as a past test only). Each tab opens with a one-line honest headline and the live record of the logged top 10 lists, kept apart from the past-test numbers, which are labelled "Past test, not live" (`ce page` rebuilds just the page, `ce paper --source <market>` prints the running
paper scoreboard, `ce verify-ledger` checks every ledger). A day is predicted only once, so a retried job adds
nothing twice. Or schedule `ce nightly --source real --download` to fetch from NSE directly. Run
`ce final-check --i-understand-this-uses-the-holdout` **once**, only when you are done changing the system.

Optional modules (all off by default, see `.env.example`): `CE_USE_LLM=1` with an API key, `CE_USE_KRONOS=1` with a
Kronos clone, `CE_USE_CHRONOS=1`. Install the extras with `uv pip install -e ".[llm,foundation]"`.

Sectors come from `config/nifty100_sectors.csv` (or `data/sectors.csv` if you add one). It was written from memory
as of 2025, so check it against NSE's official constituent list before relying on the sector cap.

## Layout

```
src/ce/data        download (NSE, yfinance), cleaning, corporate actions, universe, synthetic test markets
src/ce/features    technical, relative-strength and market features
src/ce/labels      triple-barrier labels
src/ce/models      LightGBM, path sampler, Kronos and Chronos-2 adapters
src/ce/confidence  checks, look-alikes, stacker, calibration, conformal ranges
src/ce/llm         AI API client, news score, debate, self-consistency, explanations
src/ce/risk        position sizing and filters
src/ce/backtest    walk-forward engine, portfolio simulation, costs, reports
src/ce/ledger      hash-chained prediction ledger
src/ce/learning    nightly learning loop, decay test
src/ce/jobs        nightly job (per market), phone page and replay
docs/DAILY_RUN.md  what a scheduled daily run needs
docs/AUTOPILOT.md  `ce autopilot`: daily run plus a once-a-week improvement step, challenger model, idea counter
src/ce/app         Streamlit dashboard
config/            Nifty 100 sector map (verify against NSE's list; see config/README.md)
tests/             leakage canary, look-ahead, labels, walk-forward, costs, ledger, risk limits, nightly loop,
                   AI layer with a stand-in client, dashboard, holdout guard
tests/kits/        tricky-case test kits on synthetic data (gaps, delistings, splits, halts, bad ticks, crashes)
```

## Licences of what it uses

LightGBM MIT · scikit-learn BSD-3 · MAPIE BSD-3 · faiss MIT · DuckDB MIT · pandas BSD-3 · Streamlit Apache-2.0 ·
Plotly MIT · yfinance Apache-2.0 · Chronos Apache-2.0 · anthropic SDK Apache-2.0 · nselib (licence not listed on
PyPI; check before any non-personal use) · Kronos (check the repo's licence before use). Data from NSE and Yahoo is for
personal research only. The US results dates (PyPI `stocks-earnings-dates`, read as data, not imported)
state no licence: personal research only. Point-in-time S&P 500 members (optional, not shipped):
louissll/sp500-historical-constituents CC BY-SA 4.0, built on fja05680/sp500 MIT and Wikipedia. SEC EDGAR XBRL data
(public, US government); ticker to CIK map jadchaar/sec-cik-mapper MIT (optional, not shipped).

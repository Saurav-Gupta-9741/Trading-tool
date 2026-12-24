# SEC fundamentals in the monthly rank model, US members — pre-declared plan (24 Dec 2026, written before any test)

Question: do classic, published accounting factors, taken from SEC filings strictly point in time, make the monthly
cross-sectional rank model (`ce.models.monthly_rank`) pick better US stocks than the plain price-only model?
Research only, paper only.

## Data
- Source: SEC EDGAR XBRL `companyfacts` (data.sec.gov/api/xbrl/companyfacts/CIK##########.json), fetched once with a
  generic client name at about 4 requests a second, raw files outside the repo (never committed).
- Ticker to CIK: jadchaar/sec-cik-mapper (MIT), its daily-built `mappings/stocks/mappings.csv` from GitHub (EDGAR's
  own ticker list, current tickers). Names in it are matched to the world_us symbols that were S&P 500 members at any
  time since 2009 (louissll point-in-time files); misses fixed by hand from EDGAR, named in the result.
- Point in time: a fact is usable only on trading days strictly after its `filed` date (never its period end). At each
  date the value used is the one for the latest period end filed before that day, and for that period the latest
  filing before that day (so a restatement counts only from its own filing). Values whose period ended more than
  18 months before the day are dropped (stale). Forms used: 10-K, 10-Q and their amendments / transition reports.

## Features (five, each as its within-day percentile rank, appended to the plain model's 22 features)
- `bm` book-to-market (Fama and French 1992): latest StockholdersEquity (incl. noncontrolling interest as fallback) /
  market value; negative book is missing.
- `ep` earnings yield (Basu 1977): latest annual NetIncomeLoss / market value.
- `gpa` gross profitability (Novy-Marx 2013): latest annual (revenue - cost of revenue, or GrossProfit) / total assets
  at that fiscal year end.
- `ag` asset growth (Cooper, Gulen and Schill 2008): latest annual total assets / the prior fiscal year's - 1.
- `acc` accruals (Sloan 1996): latest annual (net income - operating cash flow) / average total assets of the two
  fiscal year ends.
- Market value: the price files are split- and dividend-adjusted, so shares x price would be wrong across splits.
  Market value at day t = the latest filed `dei:EntityPublicFloat` (dollars, as of the float date in the 10-K) x
  adjusted close at t / adjusted close on the float date (both prices known at t). Public float leaves out insider
  holdings; that only shifts levels, ranks within a day are what the model sees.

## Test (one queued run, `scripts/sec_fund_rank.py`)
Same US setup as `reports/compare/mr_us_pit.json`: world_us, point-in-time S&P 500 members (louissll files), top 100
by traded value, 21-day horizon, the same walk-forward folds, purge and embargo, seed 7, holdout (last 12 months)
never built into research rows. On the identical panel and out-of-sample rows: (a) the plain model (22 features),
(b) the plain model + the five fundamentals (27 features), (c) 12-1 momentum. Monthly top-10 books through the
existing ranked engine at 0.4% round-trip cost (0.3% also reported).

**Pass** (all of): at 0.4% cost the fundamentals model's top 10 has a higher market-neutral (vs equal-weight basket)
CAGR than both the plain model and 12-1 momentum, and its market-neutral t on 20-day blocks is above 2. Reported but
not gates: paired 20-day-block t of fundamentals model minus plain model, rank IC (t) of each model and of each of the
five factors alone, coverage (names and share of rows with each factor by year), deflated Sharpe with the trial count
raised by one. If it passes, a setting turns it on; otherwise the code stays as an option, off by default.

Budget: this one run, plus one full test-suite run. A third run only to fix a bug found in this run, labelled as such.

## Result (24 Dec 2026, run once; after costs, holdout untouched)

Ticker to CIK: 177 world_us symbols that were S&P 500 members at some point since 2009; 175 matched in
jadchaar/sec-cik-mapper (MIT), 2 added by hand from EDGAR (FISV 798354, P = Pandora Media 1230276). All 176 CIKs were
checked against each company's EDGAR submissions record (its ticker list; Pandora has none, being delisted, name
matched). Filings used: 2009-06 to 2026-12 (11,036 filing-date snapshots). Out of sample: 12 Jan 2015 to 7 Nov 2025,
22 folds, 100 names a day, 165 names in all, 164 with at least one factor. Share of rows with a value: book-to-market
89-92%, earnings yield, asset growth and accruals 90-99%, gross profitability 61-72% (banks and insurers report none).
Numbers: `reports/compare/sec_fund_us.json`; script `scripts/sec_fund_rank.py`.

| 0.4% cost, US members | Rank IC (t) | Top 10 a year | Worst fall | vs basket a year (t) | vs index | Turnover |
|---|---|---|---|---|---|---|
| Plain model + SEC fundamentals | 0.008 (0.66) | 17.1% | -35% | +2.9% (0.93) | +1.7% | 32% |
| Plain model (re-run, same rows) | 0.001 (0.08) | 12.9% | -41% | -0.4% (-0.13) | -2.5% | 47% |
| 12-1 momentum | -0.002 (-0.08) | 11.3% | -37% | -2.1% (-0.52) | -4.1% | 18% |

Basket (equal weight, same names) 14.1% a year. At 0.3% cost: +3.3% (t 1.04), +0.1% (0.02), -1.9% (-0.48).
Paired 20-day blocks, fundamentals model minus plain: +0.23% per 20 days, t 0.92; minus momentum: t 0.86.
Each factor alone (rank IC vs the next 21-day return, t): book-to-market -0.028 (-1.43), earnings yield -0.008 (-0.46),
gross profitability +0.009 (0.66), asset growth +0.006 (0.39), accruals -0.017 (-1.60). Deflated Sharpe 0.27 with 29
counted trials (bar 0.95). Largest gains in the last fold: Amihud 9.2%, book-to-market 8.7%, gross profitability 8.1%,
accruals 8.0%.

**Does not pass.** It beats the plain model and momentum on the vs-basket return (+2.9% against -0.4% and -2.1%),
with a smaller worst fall and lower turnover, but its market-neutral t is 0.93 (bar 2) and the paired t against the
plain model 0.92: not distinguishable from luck over 136 twenty-day blocks. Value worked against it in this window
(book-to-market IC negative, the 2015-2025 growth decade), as widely reported. The plain model re-run here gives 12.9%
a year, not the 13.8% of `mr_us_pit.json` (same window; the repo's code and index changed since that run; all three
books here share the same rows). Stays an option, off by default (`X_COLS_FUND`, `add_fundamentals`).

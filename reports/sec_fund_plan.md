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

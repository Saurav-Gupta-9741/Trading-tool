# New free, dated information: search and pre-declared test plan (24 Dec 2026, written before any test)

Research only, paper only. Strict point in time. The spent locked year is never evidence (holdout_months = 12, the
holdout is never built into research rows). Search capped at about 15 minutes. Raw files outside the repo
(`/home/claude/newinfo/`), never committed. Idea count before this round: 57.

## What was looked for, and what was found

| # | Wanted | Source looked at | Terms | Coverage | Result |
|---|---|---|---|---|---|
| 1 | US daily prices newer than 11 Dec 2026 | eshaanmattoo/us_stocks (the current US source), upstream HEAD | none stated | upstream HEAD is the same commit as our copy (15 Dec 2026), last bar 11 Dec 2026 | **not found**: nothing newer |
| 1 | same | Pubmarks/datasets (GitHub) | none stated | 15 tickers only | no: too few names |
| 1 | same | SteelCerberus/us-market-data (GitHub) | MIT | S&P 500 index / SPY only | no: index, not stocks |
| 1 | same | huggingface: THULab/timeseries_daily_sp500, mospira/sp500-daily-candles-2025, younginpiniti/us-stocks-daily-all, vessel888/us-stocks-daily-all | none / MIT | last updates 12 Nov 2026 or earlier | no: none newer than 11 Dec |
| 1 | same | huggingface: paperswithbacktest/Stocks-Daily-Price | "other", gated (manual approval) | - | no: gated; approving terms is the user's step |
| 1 | same | stooq.com CSVs | - | - | **blocked** by this machine's network settings |
| 2 | India results dates / quarterly results with filing dates, 2015+ | Mendeley 10.17632/nxjrs5ttg8 (BSE 200) | CC BY 4.0 | 2007 to Mar 2015 only | no: ends before the India out-of-sample window |
| 2 | same | PyPI nselib, NseKit, bharat-sm-data, niftyterminal, aynse, nse-bse-api | various | they fetch live from nseindia.com / bseindia.com | no: those hosts are **blocked** here; no shipped history |
| 2 | same | tilak999/nse-data-bank, eod2_data (GitHub) | - | prices / delivery only | no results dates |
| 2 | same | NSE / BSE / screener / moneycontrol | - | - | **blocked** (not tried, per instructions) |
| 3 | Dated news since 2015, India or US, usable licence | **FNSPID** (Dong, Fan, Peng 2024, arXiv 2402.06698), huggingface `Zihan1004/FNSPID`, `Stock_news/All_external.csv` (5.7 GB: date, headline, ticker, publisher, url) | **CC BY-NC 4.0** (non-commercial research only; a commercial product would need the authors' permission) | US-listed stocks (Nasdaq.com / Benzinga feeds), 1999 to 2023 | **found, tested below** |
| 3 | same | raeidsaqur/NIFTY (huggingface) | MIT | market-level US headlines per day | no: market-level, cannot rank stocks |
| 3 | same | Brianferrell787/financial-news-multisource, paperswithbacktest/All-Daily-News | "other", gated | - | no: gated |
| 3 | India news | GDELT | free | - | **blocked** here |

So one test this round: US headline sentiment. No India test (no source). No US price update (no source).

## Test: FinBERT headline sentiment in the US monthly rank model (idea 58, one variant)

**Data.** FNSPID `All_external.csv`, streamed once; kept: date, headline, ticker, publisher for the 677 world_us
symbols, 2013 on. Headlines that appear for 3 or more different tickers on the same date (market round-ups like
"Stocks That Hit 52-Week Highs") are dropped as not about one company. Exact duplicate (ticker, headline) pairs are
kept once, at their earliest date.

**Scoring.** ProsusAI/finbert from huggingface, CPU, headline only (max 64 tokens). Score = P(positive) -
P(negative). FinBERT was trained on the Financial PhraseBank and TRC2 (news from before 2013), so the scorer itself
carries no knowledge of the 2015+ test window.

**Point in time.** FNSPID time stamps are labelled UTC but some feeds may be US Eastern. Either way the true US date
is on or before the labelled calendar date, so a headline labelled with calendar date D is used only on trading days
whose date is strictly after D (the first use is the close of the first trading day after D; the book trades at the
next open). Nothing else is shifted or tuned.

**Features (three, one idea, each as its within-day percentile rank, appended to the plain model's 22):**
- `nsent_30`: mean score of the stock's headlines dated in the 30 calendar days before day t (strictly before t);
  missing if none.
- `nsent_7`: the same over 7 calendar days.
- `ncount_30`: log(1 + number of headlines) over the 30 days (0 if none, once the stock has any coverage at all).

**Run (one queued run, `scripts/news_rank.py`).** Same US setup as `reports/compare/sec_fund_us.json`: world_us,
point-in-time S&P 500 members (louissll files), top 100 by traded value, 21-day horizon, the same walk-forward folds,
purge and embargo, seed 7, holdout never built. On the identical panel: (a) plain model (22 features), (b) plain +
news (25 features). Monthly top-10 books through the existing ranked engine at 0.4% round-trip cost (0.3% reported).

**Evaluation window (fixed before the run).** FNSPID ends in 2023. Both models are judged only on out-of-sample rows
dated up to the last calendar month in which at least 50% of the day's universe rows have `ncount_30 > 0` (the same
rows for both models). Rows after that are reported separately as "news gone" and are not evidence.

**Pass (all of):** at 0.4% cost, inside the evaluation window,
1. the news model's market-neutral return (top 10 vs the equal-weight basket of the same names) is higher than the
   plain model's;
2. the news model's market-neutral t on 20-day blocks is above 2;
3. its 20-day market-neutral block returns clear the deflated-Sharpe bar (`ce.autopilot.models.pass_bar`, bar 0.95)
   at 58 ideas tried.
Reported, not gates: paired t of news minus plain on 20-day blocks; rank IC (t) of each model and of each news
feature alone; coverage by year; feature gain in the last fold.

If it passes, it becomes an option (off by default) and an autopilot candidate only through the normal challenger
route. If it fails, the code stays as an option, off by default. Budget: this one heavy run (plus the FinBERT scoring
job), then one full test-suite run.

## Result (24 Dec 2026, run once; after costs, holdout untouched)

Data actually used: FNSPID `All_external.csv` (12.96 million rows read) gave 392,856 headlines for 500 of the 677
world_us symbols, 1 Jan 2013 to 11 Jun 2020 (this file ends in June 2020, not 2023). After dropping round-ups and
duplicates: 306,616. FinBERT scored the 136,665 distinct headlines of the 142 symbols that were S&P 500 members at any
time since mid-2012 (a superset of the model's universe; the rest can never enter it), CPU, 68 minutes, mean score
+0.108. Out of sample 12 Jan 2015 to 7 Nov 2025, 22 folds, 100 names a day. Pre-declared evaluation window: 12 Jan 2015
to 30 Jun 2020 (share of rows with a headline in the last 30 days: 72-78% a year 2015-2019, at least 70% in every month
of the window; 0% from 2021). Numbers: `reports/compare/news_us.json`; script `scripts/news_rank.py`.

| 0.4% cost, US members, Jan 2015 to Jun 2020 | Rank IC (t) | Top 10 a year | Worst fall | vs basket a year (t) | Turnover |
|---|---|---|---|---|---|
| Plain model + FinBERT news (25 features) | -0.010 (-0.67) | 8.3% | -39% | -4.8% (-1.13) | 58% |
| Plain model (same rows) | -0.012 (-0.85) | 10.8% | -40% | -2.9% (-0.79) | 49% |

Basket (equal weight, same names) 14.3% a year. At 0.3% cost: -4.2% (t -0.98) and -2.4% (t -0.63). Paired 20-day
blocks, news minus plain: -0.17% per 20 days, t -0.71 (69 blocks). Deflated Sharpe at 58 ideas: 0.001 (bar 0.95).
Each feature alone (rank IC vs the next 21-day return, t): 30-day sentiment +0.011 (0.64), 7-day sentiment -0.011
(-0.57), 30-day headline count -0.042 (-3.03). In the last fold the headline count carried 7% of the gain.
"News gone" rows (Jul 2020 to Nov 2025, not evidence): news model +5.2% a year vs basket (t 0.95), plain +8.3% (1.56).

**Does not pass** (fails all three gates): the news model trails the plain model, its market-neutral t is negative,
and the deflated Sharpe is far below the bar. Headline sentiment adds nothing here. The one notable number, heavier
news coverage going with weaker next-month returns (count IC t -3.0), was a reported item, not a gate; it would need
its own plan and a fresh window to count. Stays an option, off by default (`ce.data.news_fnspid`). Idea count: 58.

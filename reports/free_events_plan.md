# Free, keyless information beyond prices: pre-declared plan (written 22 Dec 2026, before any test)

Question: does free information that is not in the price file add to the monthly rank model's top 10? Research only,
paper only. Nothing here is tuned on test results; the last 12 months stay locked (`ce final-check` is not run).

## Sources looked at (search capped at about 15 minutes)

| Source | Licence | Coverage | Used? |
|---|---|---|---|
| US results dates: SEC 8-K Item 2.02 filing dates from the PyPI package `stocks-earnings-dates` (already in `data/clean/world_us/results_calendar.parquet`) | none stated: personal research only, not redistributed, not committed | 149 current S&P 500 / Nasdaq-100 stocks, 15 Jan 2015 to 31 Jul 2025; 147 of the 165 names in the US out-of-sample rows (90% of rows in 2015, 99% in 2025) | **yes** |
| India results dates, S&P BSE 200 (Mendeley data 10.17632/nxjrs5ttg8, from BSE) | CC BY 4.0 | Apr 2007 to Mar 2015 only: ends before the India out-of-sample window (Jun 2015 on) | no: no overlap |
| eod2_data (GitHub mirror of NSE daily files) | - | prices and delivery only, no results dates | no |
| GDELT event/tone counts | free | global, 2015 on | no: its file host is outside this machine's allowed network, and company-name matching would need a mapping we do not have |
| FRED macro series | public domain | US macro | no: a market-level input cannot change a cross-sectional top 10 vs its own basket, which is what the pass rule judges |

So one source, one market (US point-in-time S&P 500 members). India and Brazil have no free results dates reachable
from here; nothing below claims anything for them.

## Features (two, both from the US results dates; each is one trial)

1. **EAR, earnings-announcement return (post-earnings drift).** Published evidence: Bernard and Thomas (1989), Chan,
   Jegadeesh and Lakonishok (1996), Brandt, Kishore, Santa-Clara and Venkatachalam (2008: the 3-day announcement return
   predicts the next quarter's return, about as strongly as the earnings surprise). For a filing on day D (mapped to the
   first trading day on or after it): stock log return from the close two sessions before D to the close of the session
   after D, minus the same for the engine's US index (a press release can come the day before the filing, and a
   filing after the close moves the price only the next day; the window covers both).
   **Point-in-time rule:** the value exists only from the close of the session after D (D+1), i.e. from the day after
   the date is public; it is held for 63 trading days after that and is missing otherwise. The book decides at that
   close and trades at the next open, so the first trade on it is at the open of D+2.
2. **EAP, earnings-announcement premium.** Frazzini and Lamont (2007), Barber, De George, Lehavy and Trueman (2013,
   across 20+ countries): stocks earn more in months when they are expected to report. Expected = a past filing on date
   D with D + 364 days falling in the next 30 calendar days (about the 21-day holding window). Value 1 if so, 0 if the
   stock has a filing at least 300 days old but none projects into the window, missing if it has no filing that old.
   **Point-in-time rule:** only filings at least 300 days before the decision date are read; the real next date is
   never read.

## How it is added (fixed now)
On each decision date, among that day's 100 names: new score = average of the percentile rank of the plain model's
score and the percentile rank of the feature (higher EAR / EAP = 1 is better); a missing feature gets the middle
rank 0.5. Same monthly top-10 book as the plain model (`mr.book`, n = 10, every 21 days, buffer as before), saved US
out-of-sample rows (`mr_us_oos.parquet`, 12 Jan 2015 to 7 Nov 2025), no retraining. Cost 0.4% round trip.

## Pass rule (per feature; all must hold)
1. In every market the source covers (US members only), the blended top 10 beats the equal-weight basket market-neutral
   with t above 2 on non-overlapping 20-day blocks (pooled over covered markets = the US alone), and its vs-basket CAGR
   is above the plain model's.
2. Reported, not gates: paired t of blended minus plain model (20-day blocks); rank IC of the feature alone and of the
   blend (every 21st day); deflated Sharpe of the blended hedged blocks with trial count 55 (52 earlier + these 2 + 1
   spare); a value below 0.95 is stated plainly.
If a feature passes it becomes an option of the monthly rank model, documented, and is still not made the engine's
default book (one market, survivor-biased dates). If it fails, nothing changes.

Caveats declared now: the dates cover today's index members only (names that left the index get the middle rank);
dividends are not in the US prices; one market only.

## Result (22 Dec 2026, one run, US point-in-time S&P 500 members, 12 Jan 2015 to 7 Nov 2025, 0.4% round trip)

Script `scripts/free_events.py`; numbers in `reports/compare/fe_us.json`. Coverage: EAR exists on 92% of rows, EAP on
88% (flag = 1 on a third of those). No retraining; the plain model's rows are the saved out-of-sample rows.

| | Top 10 a year | Worst fall | Basket a year | vs basket a year (t) | Paired vs plain model (t) | Rank IC (t) | Deflated Sharpe (55 trials) |
|---|---|---|---|---|---|---|---|
| Plain monthly rank model | 13.8% | -42% | 14.1% | +0.3% (0.10) | - | -0.002 (-0.19) | - |
| Model + EAR (drift) | 13.1% | -42% | 14.1% | -0.5% (-0.17) | -0.09% per 20 days (-0.35) | blend 0.008 (0.70); EAR alone 0.006 (0.57) | 0.03 |
| Model + EAP (premium) | 12.0% | -40% | 14.1% | -1.5% (-0.47) | -0.16% per 20 days (-0.79) | blend -0.002 (-0.14); EAP alone -0.003 (-0.28) | 0.02 |

**Both fail the pre-declared rule** (market-neutral t far below 2; both lower the vs-basket CAGR). Nothing changes; the
features stay in `ce.features.earnings_events` for research. The drift sign is right but tiny (IC 0.006), which fits
later published work finding post-earnings drift has largely faded in large US stocks since the 2000s. The
announcement premium adds turnover (66% vs 46% per rebalance) and no return. The deflated-Sharpe luck bar uses the
variance of the 29 trial Sharpe ratios on file with the trial count set to 55. Trials so far: 54.

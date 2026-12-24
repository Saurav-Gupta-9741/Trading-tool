# Verdict: what Confidence Engine can and cannot claim (22 Dec 2026)

Research and paper trading only. Not investment advice. Nothing here is a promise.

## What was tested

About 53 versions of the stock-ranking book, on daily prices in three markets: India (top 100 NSE stocks,
2015-2025), the US (that day's S&P 500 members, 2015-2025) and Brazil (B3, delisted stocks included, 2005-2019).
Every test was walk-forward: only past data, trades at the next day's open, 0.4% cost per round trip. The last
12 months stay locked. The best candidate, the monthly rank model, holds the 10 stocks it expects to beat the rest.

## The honest numbers (after 0.4% costs)

| Market | Top 10 a year | Worst fall | Same stocks, equal weight | Difference (t) |
|---|---|---|---|---|
| India | 13.4% | -37% | 10.5% | +1.8% (0.45) |
| US members | 13.8% | -42% | 14.1% | +0.3% (0.10) |
| Brazil | 14.9% | -46% | 13.3% | +0.2% (0.05) |

A t below 2 means the difference is within luck. The older default book did worse: India +0.2%, US -2.9%.

Checks (`reports/compare/final_audit.json`, `scripts/final_audit.py`):
- **Costs.** At 0.2% the differences are +2.6%, +1.3%, +1.1% (t all below 0.7); at 0.8%, +0.3%, -1.6%, -1.7%.
- **Years.** It beat its basket in 7 of 11 years in India, 6 of 11 in the US, 10 of 15 in Brazil.
- **Three stocks.** In the US, NVIDIA, Broadcom and Tesla made 46% of the profit; without them it trails its basket
  by 3.4% a year. Without their top three, India trails by 0.7% and Brazil by 1.3%.
- **Luck across 53 tries.** Deflated Sharpe ratio 0.005 (the usual bar is 0.95).
- **Leaks.** Outcomes start at the next open, features use only day t's close, training ends before each test block.
  Two bugs were fixed: the engine peeked at the next day's bar to avoid stocks about to halt (worth 0.3 points a
  year in Brazil), and the self-built US and Brazil indices ran 4 to 6 points a year too low, so ignore earlier "beats the index" figures
  there. After rebuilding the data with the fix (22 Dec 2026), the US equal-weight index made 16.9% a year
  (2010 to 2025, was 9.9%) and Brazil's 20.1% (2000 to 2020, was 10.9%): neither top 10 beats its index.

## What the tool CAN claim

- A disciplined, leak-checked research and paper-trading system: walk-forward tests, a locked final year, realistic
  costs, a tamper-evident ledger, rules written before each test, failures reported as failures.
- A small, real ranking signal in India and Brazil: its picks beat the rest beyond chance (rank correlation
  0.037, t 2.2; 0.055, t 4.1). None in the US.
- Honest odds: stated chances match outcomes to within about 3 points.

## What it CANNOT claim

- An edge over simply holding the market after costs. In no market does it beat its own basket beyond luck.
- Professional-firm level.

## Why

- **Free daily prices only.** The US file misses most past index members and every company that went bust.
- **Costs eat the signal.** The ranking edge is worth 1 to 3% a year at low costs; trading monthly at 0.4% costs
  about 2% a year.
- **No fundamentals, news or order-book data.** Price-only signals are crowded.

## What would be needed to go further

1. Licensed point-in-time data, including delisted stocks, for every market.
2. Point-in-time fundamentals and dated news.
3. Cheaper execution: lower costs or less trading.
4. A live forward record: 6 to 12 months of paper trades logged before outcomes are known, then the locked year
   checked once. Only that can show whether the small signal is real.

Until then, treat it as a research tool, not a money-maker.

**Update, 22 Dec 2026.** Each pick now has a risk plan (fixed stop and target, shares sized to your own maximum loss).
Its target-first odds were checked on unseen years and were no better than the base rate (India Brier 0.242 vs 0.228,
US 0.247 vs 0.234), and the page says so. The offline news layer could not be tested on unseen years with the news
history reachable here, so it is not used (reports/news_layer_plan.md).

**One-time test on the locked last 12 months (24 Dec 2026, reports/final_check_plan.md).** Rules were written and
pushed before the run. Both models failed in every market. Total returns over the scored part of the year
(engine 22 Dec 2025 to 20 Nov 2026 in India, 12 Jan to 25 Nov 2026 in the US): the default engine's ranked top 10
made +16.2% in India (Nifty -0.5%) but -14.2% in the US (index +7.4%); the monthly model made -1.5% in India, +28.6%
in the US and -5.1% in Brazil, with rank IC near zero. Opposite swings like these are luck. The holdout is now spent.
Independent review: reports/final_check_review.md.


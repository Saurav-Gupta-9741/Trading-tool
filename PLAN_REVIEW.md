# Plan review: Confidence Engine v1.0 → v1.1

Reviewed 15 Dec 2026, before any code was written. The plan is sound in spirit: no look-ahead, costs in every test,
walk-forward with purge and embargo, a locked holdout, an append-only ledger and paper trading only. Those rules are
kept word for word. The changes below fix places where the plan would have produced misleading numbers, and cut
compute and LLM cost without losing anything the success gate measures.

## A. Things that would have given wrong or misleading results

| # | Issue in v1.0 | Why it matters | Change in v1.1 |
|---|---|---|---|
| A1 | Universe = today's Nifty 100, applied back to 2010 | **Survivorship bias.** Stocks that fell out of the index (often after crashing) are missing, so every backtest looks better than reality. | Universe is chosen **point-in-time**: on each date, the 100 most liquid NSE equities by trailing 60-day traded value, computed from bhavcopy. With yfinance fallback (ticker list only) the report is stamped "survivorship-biased". |
| A2 | Gate: hit rate ≥ 55% on HIGH signals | With a 2×ATR target and 1×ATR stop, a trade breaks even at roughly a **38% hit rate** after costs. Hit rate alone says little; a 45% hit rate can make money and a 60% one can lose (time exits). | Primary gate metric is **expectancy per trade in R after costs**, with hit rate shown next to it. |
| A3 | Gate: ≥ 30 HIGH signals in 3 months | 30 trades at 55% gives a 95% interval of roughly **37%–73%**. That cannot tell skill from luck, and a calibration error under 5 points cannot be measured on 30 trades. | Gate needs **n ≥ 100 resolved signals** (HIGH + LOW, scored separately) and a **bootstrap lower bound of expectancy > 0**. If 3 months gives fewer, paper trading simply runs longer. |
| A4 | "Beats Nifty 50 over 3 months" | 3 months of index return is mostly noise. | Kept, but judged on risk-adjusted terms (return per unit drawdown) and reported over the whole paper period. |
| A5 | 7 checks, "5–6 agree = HIGH" | Check #7 (calibration) is not a vote, and check #4 (self-consistency) is just a repeat of check #3, so the LLM would vote twice. With LLM switched off only 4 votes exist and HIGH is impossible. | **5 voting checks** (paths, look-alikes, LLM judge with self-consistency inside it, smart money, cross-market) + the primary model + calibration. Thresholds are **proportional to the checks that are switched on**. |
| A6 | "Conformal calibration (MAPIE) → honest probability" | Conformal prediction gives **intervals and sets**, not probabilities. "70% comes true 70% of the time" is probability calibration, a different tool. | Probabilities: **isotonic calibration fit only on earlier walk-forward folds**. Price ranges: **MAPIE conformal intervals**. |
| A7 | Cost 0.3% per round trip | Delivery STT alone is 0.1% on each side (0.2%), plus stamp duty, exchange fees, GST and slippage. 0.3% is optimistic. | Base case **0.4%**, with 0.3% and 0.5% shown as a sensitivity band. The plan's 0.3% stays as the floor; nothing is tested with less. |
| A8 | Daily bars, triple barrier | When target and stop both fall inside one day's range, the order is unknown. Gaps can jump past the stop. | Same-day touch = **stop first** (conservative). Gap through the stop exits at the open, not at the stop price. |
| A9 | Bhavcopy prices | Bhavcopy is **not adjusted** for splits and bonuses; a 1:5 split looks like an 80% crash and poisons labels. | Corporate-action adjustment step with split/bonus detection and a data check that fails loudly on unexplained gaps. |
| A10 | "Skip 2 days before results" | Needs a results calendar the plan has no source for. | Source: NSE board-meeting announcements. Until wired, the filter is off and the report says so. |
| A11 | Auto-drop: live hit rate 5 points below backtest over 3 months | On small samples this drops good checks by chance and keeps bad ones. | **Beta-binomial test**: drop (weight 0) when P(live rate < backtest − 5 pts) > 90% with at least 30 live outcomes. |
| A12 | "No model changes during paper trading" vs "monthly retrain" | These contradict each other. | Monthly retrain and reweighting are a **pre-registered, automatic procedure** (allowed, and logged in the ledger). Hand-made code or parameter changes are not. |

## B. Efficiency (same answers, much less compute and LLM spend)

| # | v1.0 | v1.1 | Effect |
|---|---|---|---|
| B1 | All 7 checks on all 100 stocks every night | **Cascade**: cheap stage on all stocks (features, LightGBM, cross-market, smart money, look-alikes via FAISS), then path sampling only on the top ~10–15 candidates, then the LLM only on candidates still in play | GPU and LLM work drops by roughly **85–90%** |
| B2 | 1,000 Kronos paths per stock | **Adaptive sampling**: start with 200 paths (standard error ≈ 3.5 pts), add more only when the estimate sits near a threshold, up to 1,000 | Most stocks settle at 200 |
| B3 | 20 self-consistency runs | **Adaptive**: 5 runs, stop if 5/5 agree, extend to 10 only if split | 2–4× fewer LLM calls |
| B4 | Kronos + Chronos-2 + TimesFM | **Kronos** is the path model. Chronos-2 is an optional benchmark. **TimesFM dropped** from v1 | Saves 2–3 build days |
| B5 | Ledger and nightly job in Phase 5 | **Ledger from Phase 1**, so every prediction made during development is logged too | Track record starts on day one |
| B6 | Count of agreeing checks decides the signal | A small **stacked model learns the weight of each check** from resolved outcomes; the count stays on the card for readability | This is the "learns over time" part, done measurably |

## C. "Learns over time" and "full precision", made concrete

* **The learning agent loop** (nightly): observe new data → predict and log to the ledger → resolve matured predictions →
  score every model and check → adapt (reweight checks, auto-drop decayed ones, monthly walk-forward retrain and
  recalibration) → explain. Every adaptation is written to the ledger as a `model_change` event, so improvement is
  provable, not claimed.
* **Precision** in this system means: of the signals marked HIGH, how many worked. No method reaches 100%. What it can do
  is **trade coverage for precision**: you set a target (say 60%), and the engine picks the HIGH threshold on past
  walk-forward data so that the *lower confidence bound* of precision meets it. Higher target → fewer, better signals.

## D. Best form for the tool

| Option | Verdict |
|---|---|
| Browser extension | **No.** Extensions can't run model training, backtests or nightly jobs (Chrome's background workers are killed after seconds), and scraping NSE pages from a browser is fragile and against the site's terms. |
| Hosted web app / SaaS | Not for v1: free data is for personal use only, and publishing signals needs SEBI Research Analyst registration. |
| Telegram/WhatsApp bot | Later, as a private digest only. Sharing signals with others raises the same SEBI question. |
| **Python engine + CLI + nightly job + local dashboard** | **Chosen.** Runs on your laptop or a small cloud box, does the heavy work at night, and writes a static HTML report plus a Streamlit dashboard you open in the browser. |

So you still look at it in your browser, but the brain runs as a scheduled Python job.

## E. Timeline (trimmed scope)

| Phase | What | Time |
|---|---|---|
| 0 | Repo, data download, point-in-time universe, corporate actions, data checks | 2–3 days |
| 1 | Features, labels, walk-forward with purge/embargo, costs, LightGBM, **leakage suite, ledger, nightly job** | 4–5 days |
| 2 | Calibration, conformal ranges, look-alikes, cross-market, smart money, stacker, **learning loop** | 4–5 days |
| 3 | Kronos paths (adaptive), optional Chronos-2 benchmark | 3 days |
| 4 | LLM judge with adaptive self-consistency, "why" text, post-mortems (only if it improves backtest precision) | 1 week |
| 5 | Dashboard polish, weekly report | 2 days |
| **Total** | | **~4–5 weeks** (was 5–6) |

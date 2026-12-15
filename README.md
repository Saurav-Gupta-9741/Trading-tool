# Confidence Engine

A personal research and **paper-trading** tool for Indian large-cap stocks. Each night it scores the most liquid NSE
stocks and writes signal cards: **HIGH / LOW / NO TRADE**, entry zone, stop, target, a 20-day price range, how long to
hold, calibrated odds, which checks agree, and why. Every prediction is written to a tamper-evident ledger **before** the
outcome is known, and the system re-weights its checks from those outcomes over time.

> **Research only. Not investment advice. Paper trading only; no real money, no orders, no F&O, no intraday.**
> Odds are estimates from past data. Nothing here is a promise.

The original build plan was reviewed first; the changes and the reasons are in [PLAN_REVIEW.md](PLAN_REVIEW.md).

## How it works (v1.1)

1. **Data**: NSE bhavcopy with delivery %, back-adjusted for splits and bonuses, point-in-time top-100 universe by
   traded value (no survivorship bias). Index, VIX, USD/INR, crude from yfinance.
2. **Primary model**: LightGBM on ~23 technical, relative-strength and market features, trained walk-forward.
3. **Cascade**: only the top 15 stocks a day by the primary model go through the expensive checks:
   - *paths*: 200-1000 simulated 20-day paths (adaptive), share that hit target before stop (Kronos optional)
   - *look-alikes*: 50 nearest past setups (FAISS), their win rate
   - *LLM judge*: news + bull/bear debate with adaptive self-consistency (**off** unless `CE_USE_LLM=1`)
   - *smart money*: delivery % and volume anomalies (bulk deals / insider / OI if you add them)
   - *cross-market*: index trend, sector strength, VIX regime, USD/INR, crude
4. **Stacker**: a small logistic model learns how much each check is worth; isotonic calibration turns scores into
   honest odds; MAPIE conformal intervals give the price range.
5. **Signal**: HIGH needs calibrated odds above break-even + 10 pts and 5 of 6 active checks agreeing (thresholds scale
   with how many checks are switched on). LOW is above break-even with 3 of 6.
6. **Risk**: 1% of capital at risk per trade, max 8 positions, max 2 per sector, pause when VIX is above its 90th
   percentile. A HIGH or LOW signal becomes NO TRADE when the company's results are due on the decision day or
   within the next 2 trading days (`risk/filters.py`); the card keeps the model's original level so the ledger shows
   what was skipped. The NSE results calendar is downloaded with the prices. Results board meetings must be announced
   at least two working days ahead, so this window uses only dates that were public at decision time.
7. **Learning loop**: resolve outcomes nightly, weekly metrics, pre-registered monthly retrain, a beta-binomial test that
   drops a check whose live hit rate is credibly 5+ points below its backtest (and restores it if it recovers), and a
   post-mortem on every wrong HIGH signal. All of it is logged in the ledger.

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
pytest -q                      # 60 tests, about a minute and a half ("-m 'not slow'" skips the engine runs)
ce demo                        # synthetic markets end to end, writes reports/*.html
ce download                    # NSE bhavcopy + corporate actions + yfinance macro (first run takes a while)
ce backtest --source real      # walk-forward backtest, holdout locked
ce nightly --source real --download   # tonight's cards in reports/cards/, logged to the ledger
ce app                         # dashboard in your browser
ce verify-ledger
```

Schedule `ce nightly --source real --download` after market close (for example 19:30 IST, Monday to Friday) with
cron or Task Scheduler. Run `ce final-check --i-understand-this-uses-the-holdout` **once**, only when you are done
changing the system.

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
src/ce/llm         Claude API client, news score, debate, self-consistency, explanations
src/ce/risk        position sizing and filters
src/ce/backtest    walk-forward engine, portfolio simulation, costs, reports
src/ce/ledger      hash-chained prediction ledger
src/ce/learning    nightly learning loop, decay test
src/ce/jobs        nightly job and replay
src/ce/app         Streamlit dashboard
config/            Nifty 100 sector map (verify against NSE's list; see config/README.md)
tests/             leakage canary, look-ahead, labels, walk-forward, costs, ledger, risk limits, nightly loop,
                   AI layer with a stand-in client, dashboard, holdout guard
```

## Licences of what it uses

LightGBM MIT · scikit-learn BSD-3 · MAPIE BSD-3 · faiss MIT · DuckDB MIT · pandas BSD-3 · Streamlit Apache-2.0 ·
Plotly MIT · yfinance Apache-2.0 · Chronos Apache-2.0 · anthropic SDK Apache-2.0 · nselib (licence not listed on
PyPI; check before any non-personal use) · Kronos (check the repo's licence before use). Data from NSE and Yahoo is for
personal research only.

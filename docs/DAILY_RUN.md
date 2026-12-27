# The daily paper-trading run

What a scheduled daily run needs, in order, and what it writes. Research only, not investment advice. Paper trading
only: there is no broker code and no real money anywhere in this project. To run it against a live folder with a
challenger model and a weekly improvement step, use `ce autopilot` (docs/AUTOPILOT.md).

## Every day, in 5 steps

1. **Once only:** do the one-time setup below (install, clone the two mirrors, set `CE_MIRROR` and `CE_US_MIRROR`).
2. **Run one command** after the India mirror's evening update (about 05:30 IST, Monday to Friday):
   `scripts/daily.sh` (or `ce daily`). It refreshes both markets' data, runs India and the US, logs today's picks to
   each market's ledger before anyone knows how they turn out, rebuilds `reports/today.html` and checks the ledgers.
   It takes about 4 to 5 minutes. If a mirror is not set it uses the data already on disk; `--no-update` forces that.
3. **Check it finished:** the last line says `Page: .../reports/today.html` and the exit code is 0. Exit code 1 means
   a market failed or a ledger check failed: the output names which (the other market still ran).
4. **Open the page on a phone.** Either send `reports/today.html` to yourself (email, AirDrop or a cloud drive) and
   open it in the phone's browser, or, on your home Wi-Fi only, run
   `python -m http.server 8000 --bind 0.0.0.0 --directory reports` on the computer and open
   `http://<the computer's local IP>:8000/today.html` on the phone; stop the server (Ctrl+C) when done. The page is
   one file with no scripts and no outside fonts, so it works offline and in light or dark mode.
5. **Read it top down:** the one-line honest headline, then the **Live record** (picks logged since the first run:
   closed, open, how many made money after costs, the top 10 against the index; it says "Too early to judge" until
   about 30 picks have closed), then today's picks, then the **Past test, not live** numbers. Brazil is a past test
   only (its prices end in December 2020) and never gets live picks.

## Your risk plan: account size and maximum loss per trade

Every pick card on the page has a risk plan: the stop and target fixed before entry, simulated odds of target first /
stop first / neither within 20 trading days (with one line on how well those odds matched real results in past
tests), and, once you set two values, how many shares keep a stop-out within your own limit. Both are unset by
default; until then the card says "Set your account size and maximum loss per trade to see how many shares".

* `account_size`: the money in your paper account, in that market's own currency (rupees for India, dollars for the US).
* `max_loss_per_trade`: the most one stop-out may lose, as an amount (`"500"`) or a share of the account (`"1%"`).

Set them once in a file (amounts differ by currency, so set them per market):

```bash
cp config/risk.example.toml config/risk.toml     # then edit config/risk.toml (it is not committed)
```

```toml
[nse_mirror]                 # India, rupees
account_size = 500000
max_loss_per_trade = "1%"
[world_us]                   # US, dollars
account_size = 10000
max_loss_per_trade = "1%"
```

Or for one run: `ce daily --account-size 10000 --max-loss 1%` (also on `ce page`; the flags apply to every market and
win over the file). `CE_RISK_FILE` points to another file. The share count is rounded down, includes 0.3% round-trip
costs (`risk_cost_round_trip` in `src/ce/config.py`) and is sized at the top of the entry zone, the worst entry the
paper rules allow. A card is flagged "Too big" when even 1 share would lose more than your limit or cost more than
your account; when the account, not the loss limit, sets the size, the card says so. The odds check is in
`reports/risk_calibration.json`, made by `python scripts/risk_check.py --oos-dir <folder with r6_*_oos.parquet>`.
Paper trading only.

## One-time setup

```bash
source .venv/bin/activate                     # or: uv pip install -e ".[dev,data,app]"
git clone https://github.com/tilak999/nse-data-bank   ~/mirrors/nse-data-bank   # India: NSE full bhavcopy, daily
git clone https://github.com/eshaanmattoo/us_stocks   ~/mirrors/us_stocks       # US: per-stock daily CSVs
export CE_MIRROR=~/mirrors/nse-data-bank CE_US_MIRROR=~/mirrors/us_stocks
# optional: CE_DATA_DIR (default ./data) and CE_REPORTS_DIR (default ./reports)
```

Both mirrors are public GitHub copies with no stated licence: personal research only. This machine cannot reach
nseindia.com, so the India mirror is the only India source here.

## Commands, in order

`scripts/daily.sh` runs `ce daily`, which does exactly this (one market's failure does not stop the other):

| # | Step | What it does | Time here (4 CPUs) |
|---|---|---|---|
| 1 | `git -C $CE_MIRROR pull --ff-only` (only if `CE_MIRROR` is set) | fetch the new bhavcopy files | seconds |
| 2 | rebuild `data/clean/nse_mirror/` (same as `ce download --mirror $CE_MIRROR/data`) | splits, bonuses, renames, universe | 1.5 min |
| 3 | `ce nightly --source nse_mirror` | India: resolve, (re)train if due, predict, rank, log, page | see below |
| 4 | `git -C $CE_US_MIRROR pull --ff-only` (only if `CE_US_MIRROR` is set) | fetch the new US files | seconds |
| 5 | rebuild `data/clean/world_us/` (same as `python -I -m ce.data.world $CE_US_MIRROR --source world_us --top 500`) | US data | 0.5 min |
| 6 | `ce nightly --source world_us` | US: same as step 3 | see below |
| 7 | `ce page` | rebuild `reports/today.html`: India, US, and Brazil as a past test only | seconds |
| 8 | `ce verify-ledger` | check the hash chain of every ledger file; exit code 1 if any is broken | seconds |

Steps 2 and 5 were checked on 18 Dec 2026: rebuilding from the same mirror files gives byte-for-byte the same tables as
the ones in `data/clean/`.

`ce nightly` run time, measured on 18 Dec 2026 with a first-time model training included (the monthly retrain day
looks the same; other days skip the training): India 80 s, US 58 s. A day with no training (or a rerun of a day
already predicted) took 37 s for India. Peak memory is about 5 GB (India panel), so keep other heavy jobs off the
machine while it runs. The whole script, with both data rebuilds, takes about 4 to 5 minutes.

Schedule: India after the mirror's evening update, Monday to Friday (its GitHub Action has committed between about
18:00 and 23:30 UTC, i.e. 23:30 to 05:00 IST, so start at about 05:30 IST). The US mirror has updated about once a week; on days with no new US file the US step finds the
day already predicted and only rebuilds the scoreboard. Run the steps one after another, not in parallel: `ce nightly`
takes a lock (`data/.heavy.lock`) and refuses to start while another heavy job runs. It is an OS lock, freed when the
process ends, so a crashed run does not leave it stuck (a file left by a crash is simply taken over).

## What `ce nightly --source X` does

1. Loads `data/clean/X/`, builds the feature panel; the decision day is the last date in the data.
2. **Model**: loads `data/models/X/current.txt`. It retrains on the first run of each calendar month (by data date)
   or when there is no model yet. **The live model learns only from research data**: rows whose 20-day outcome ends
   before the locked holdout (the last 12 months of data) are used, the rest are not, and the look-alike library is
   limited the same way. Only after `ce final-check` has been run once (recorded in that market's ledger) may the live
   model use the holdout. On 18 Dec 2026 that means both models have learned from outcomes up to Nov 2025 (India to 4 Nov,
   US to 11 Nov); each card shows `model_trained_until`. The price features of the decision day itself are
   of course the latest ones.
3. **Resolve**: every earlier prediction whose 20 trading days are complete in the data gets an `outcome` event
   (hit target first or not, net return and R after 0.4% round-trip costs, exit date, whether the next open was
   inside the entry zone, and the longest run of missing weekdays inside the window). A stock that stops trading is
   closed at its last bar once the market has gone 20 sessions past it, as in the backtest labels. Every earlier ranked list whose
   holding window is complete gets a `ranking_outcome` (top-10 return after costs against the equal-weight basket of
   that day's whole universe, and against the market's index over the same window when the data has one).
4. **Learn**: decay test on each check (drops or restores a check), post-mortems on wrong HIGH signals.
5. **Predict**: the top 15 stocks by the model go through the checks and become HIGH / LOW / NO TRADE cards with entry
   zone (next open), stop (1 ATR), target (2 ATR), odds and a plain reason. Each card is appended to the ledger.
6. **Rank**: the top 10 of the whole universe by the average of two within-day percentile ranks, the model's expected
   20-day move and 12-1 month momentum (`rank_blend="mom_12_1"`), appended to the ledger as one `ranking` event.
7. A day is predicted once. A rerun for the same data date (a retried job) adds no predictions and no ranking; it
   still resolves and rewrites the scoreboard. If the data ends **before** the last predicted day (a rebuild from
   fewer files), nothing is predicted either: a card for an older day would be logged long after its next open.
8. Rebuilds the page and verifies the ledger; a broken chain makes the job fail.

**Paper scoreboard rules** (`ce paper --source X`, and the page): HIGH and LOW cards are the paper trades. They count
whether or not the next open was inside the entry zone (as in the backtest; the number that opened outside is shown).
Cards made within 6 sessions after a hole in the data, and outcome windows that span a hole (3 or more weekdays with
no prices), are left out of the hit rate and average R and counted separately. NO TRADE cards are scored too, as a
yardstick. The ranked top 10 is scored per daily list: average return after costs from the next open to the open 20
sessions later, against the equal-weight basket of that day's universe without costs. Daily lists overlap, so their
results are not independent.

## What it writes

| Path | What |
|---|---|
| `data/ledger/ledger_nse_mirror.jsonl`, `data/ledger/ledger_world_us.jsonl` | one append-only, hash-chained ledger per market: `model_change`, `prediction`, `ranking`, `outcome`, `ranking_outcome`, `postmortem` |
| `data/models/<market>/model_<sha>.pkl`, `current.txt` | the live model per market (hash logged in the ledger) |
| `reports/cards/<market>/cards_<date>.json` / `.txt` | the day's cards (the `.txt` lists only HIGH and LOW) |
| `reports/cards/<market>/ranked_<date>.json` | the day's ranked top 10 |
| `reports/cards/<market>/paper_<date>.json` | the running paper scoreboard from the ledger (also `ce paper --source <market>`) |
| `reports/weekly_<market>_<date>.json` | weekly metrics, written on Fridays |
| `reports/today.html` | the phone page for non-experts: one tab per market (India, US, and Brazil marked historical), a one-sentence honest headline, the **live record** of the logged top 10 lists (from the ledger's `ranking` and `ranking_outcome` events only: since when, closed and open picks, share that made money after costs, average result after costs, top 10 against the index; "Too early to judge" below 30 closed picks), the price date (with a warning when stale), today's top 10 as plain cards (Strong / Watch / Skip = HIGH / LOW / NO TRADE), the **Past test, not live** numbers with a plain verdict, and "How to use this". Static HTML, no scripts, works offline; technical numbers sit behind Details toggles |

`data/` and `reports/cards/` are git-ignored and must never be committed. Back up `data/ledger/` and
`data/models/`: the ledger is the paper-trading record and cannot be recreated.

Before 18 Dec 2026 both markets shared one ledger and one model folder, so a US run would have used the India model
and the India retrain date. `data/ledger/ledger.jsonl` (15 India NO TRADE cards for 4 Dec 2026, made on 15 Dec with
the old data and model) is kept as it was and still verifies; the per-market ledgers start fresh. `--source real`
(direct NSE download) still uses the old paths.

## Known limits of the daily data (18 Dec 2026)

- **India mirror holes.** The mirror has no files for 30 Nov to 2 Dec 2026 and 7 to 15 Dec 2026. Upstream now has 16
  and 17 Dec, but a rebuild would jump from 4 Dec to 16 Dec as if it were one session: 1- and 5-day returns, volume
  z-scores and the 20-bar outcome windows would all span the hole. The page warns whenever the last 60 sessions have a
  run of 3 or more missing weekdays. The run of 18 Dec kept the data at 4 Dec.
- **Stale data.** India ends 4 Dec, US 11 Dec. The cards are "as of" that close, so their next open is already in the
  past. The page says so in red when the data is more than 4 days older than the page.
- **No upcoming results dates.** The India mirror has no results calendar and the US one (SEC 8-K filing dates, past
  only) ends in Jul 2025, so the "results due soon" hold-back cannot fire in the live run. The page tells the reader
  to check results dates themselves.
- **US survivorship.** The US files hold only stocks still listed when the dataset was made.
- **Paper record is young.** No card or ranked list has finished its 20 sessions yet; the first can be scored once the
  data passes about 4 Jan 2027 (India) and 11 Jan 2027 (US). A meaningful record needs a few hundred finished trades.

## Pretend account (paper money, no real orders)

`ce daily` also runs a pretend account per market (`ce.paper.account`, `ce.paper.run`). There is no broker
connection and no order code that talks to any exchange or broker: an order is a `paper_order` line in the market's
ledger, written before its result is known, and a fill is a price read back from the daily file.

* Start: `paper_start_cash` in config/risk.toml (default 100,000 in the market's currency), logged once.
* Each run: equal-weight orders for the day's top 10 names not already held (account value / 10, capped by free
  cash), cut to the user's `max_loss_per_trade` if set. Stop and target from the card, else 1 and 2 average daily
  ranges around the close. Fill at the first open after the order line was logged (plus half of 0.3% costs; crypto
  0.4%); no fill if that open is already past the stop or the target. Exit at the stop, the target (one day touching
  both counts as the stop) or the open 20 sessions after the fill. `paper_fill` and `paper_close` lines follow.
* A second run on the same day adds nothing. Prices more than 4 days old get no new live picks (and so no orders).
* Index SIP: start cash / 12 into the index on the first session of each month (`paper_sip`), compared on the page
  with the tool's account and with holding the index from the same start. Below 30 closed trades: "Too early to judge".
* Crypto is watch only: the monthly rank model's top 5 (fitted on research rows; the last 12 months stay locked)
  with its own pretend account in ledger_world_crypto.jsonl, shown in the "Crypto (watch only)" tab, never as picks.
  `python -m ce.data.world_crypto RAW_DIR --daily` adds the newest daily Binance files before the monthly file exists.

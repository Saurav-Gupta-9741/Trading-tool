# Autopilot: run and improve from a cold start, on pretend money only

`ce autopilot` is the daily paper run plus a once-a-week improvement step, with a challenger model running beside the
current one. **Pretend money only:** there is no broker code, no exchange order code and no real money anywhere in this
project. An "order" is a line in an append-only ledger; a "fill" is a price read back from the day's price file.
Research only, not investment advice. The one-time locked-year test is spent (24 Dec 2026, `reports/final_check_plan.md`):
nothing may be tuned on that year, and it is never evidence for a new idea.

## 1. Setup on a new machine (only Python 3.11 and git)

```bash
git clone https://github.com/Saurav-Gupta-9741/Trading-tool.git confidence-engine && cd confidence-engine
python3.11 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
# price mirrors (public GitHub copies, no stated licence: personal research only)
git clone https://github.com/tilak999/nse-data-bank ~/mirrors/nse-data-bank        # India, NSE full bhavcopy
git clone https://github.com/eshaanmattoo/us_stocks ~/mirrors/us_stocks            # US, per-stock daily CSVs
export CE_DATA_DIR=$PWD/data                     # clean price tables go here
export CE_MIRROR=~/mirrors/nse-data-bank CE_US_MIRROR=~/mirrors/us_stocks
export CE_CRYPTO_RAW=~/mirrors/binance           # crypto: Binance public daily files (data.binance.vision)
export CE_LIVE_DIR=/path/to/confidence-engine-live   # ledgers, models, cards, today.html, autopilot_state.json
# build clean data once (the daily run rebuilds it from then on)
ce download --mirror $CE_MIRROR/data             # India -> data/clean/nse_mirror (about 1.5 min)
python -I -m ce.data.world $CE_US_MIRROR --source world_us --top 500           # US -> data/clean/world_us
python -I -m ce.data.world_crypto $CE_CRYPTO_RAW --download --daily            # crypto -> data/clean/world_crypto
python -m pytest -q                              # the full suite must pass before the first live run
```

A new, empty live folder: `mkdir -p $CE_LIVE_DIR && ce autopilot init`. That writes `autopilot_state.json` with
today's date, the idea count (57 on 24 Dec 2026, section 6) and the original models as current. The first daily run
trains each market's model (research rows only, the last 12 months of data are not learned from until a final
check is recorded in that market's ledger), starts each pretend account and logs the first lists.

## 2. The daily command (India, US, crypto)

```bash
ce autopilot --live-dir $CE_LIVE_DIR                 # same as: ce autopilot run
```

One command, after the India mirror's evening update (about 05:30 IST, Monday to Friday; crypto trades every day, the
model uses weekday bars). It reads and writes only the live folder (plus the clean price data in `CE_DATA_DIR`):

1. Refreshes crypto prices when `CE_CRYPTO_RAW` is set, then runs `ce daily` against the live folder: pulls the India
   and US mirrors when set, rebuilds clean data, resolves older picks, logs today's cards and top 10 per market
   before any result is known, runs the pretend accounts (India, US; crypto watch only), rebuilds `today.html` and
   verifies every ledger. Details: `docs/DAILY_RUN.md`.
2. If a market's current model or challenger is not the original model, runs that model's day: its list goes into
   the market's ledger as a `model_ranking` line tagged with its model id, and it trades in its own pretend account
   (`model:<id>`), side by side with the original's `tool` account in the same ledger.
3. Updates the failure counter (section 7) and `last_daily` in the state file.
4. Runs the weekly part if 7 or more days have passed since `last_improvement` (section 3); `--daily-only` skips it.

Exit code 0 = every step worked; 1 = something failed (the output and the state file's `last_failure` say what).
`ce autopilot status --live-dir $CE_LIVE_DIR` prints the state and whether the weekly part is due.

To run it every day the person schedules it (cron, a task scheduler, or the project's scheduled tasks); nothing
schedules itself. Example cron line (00:00 UTC = 05:30 IST):
`0 0 * * 1-5 cd ~/confidence-engine && .venv/bin/ce autopilot --live-dir $CE_LIVE_DIR >> autopilot.log 2>&1`.

## 3. The weekly improvement steps (at most once a week)

The automatic part (`ce autopilot` does it when due):

1. Verify every ledger's hash chain.
2. If fewer than 3 daily runs in a row failed and every ledger is intact: check each challenger against the switch
   rule (section 5) and switch when it holds.
3. Write `autopilot/weekly_<date>.json` in the live folder (models, switch numbers, the idea count and the luck bar the
   next idea faces) and set `last_improvement` to today. This is the gate: the weekly part never runs twice in 7 days.

The improvement work that follows it, done by a person or an agent, in this order and no more per week:

1. **Fix bugs** found in the week's runs (failures in the state file, odd numbers on the page). A fix that changes
   what the model would have picked is a new model version: it goes through steps 2 to 4, never straight live.
2. **Test at most one new idea**, the top open one in section 9. Write its plan in `reports/<idea>_plan.md` first:
   the data, the exact variants (as few as possible), the pass rule, and the backtest window (2015 up to the start
   of the spent locked year; never the locked year). Commit the plan, then count it:
   `ce autopilot record-idea --plan reports/<idea>_plan.md --variants <n> --live-dir $CE_LIVE_DIR`.
   Only then run the test, once. Record the result in the plan file, pass or fail.
3. **Add it as challenger only if it passes**: its pre-declared rule on unseen (out-of-sample) data, AND the
   deflated-Sharpe bar at the running idea count (section 6). Register it in `ce.autopilot.models.CANDIDATES` with
   its plan, result and out-of-sample 20-day block returns, then
   `ce autopilot set-challenger --market <m> --model <id> --live-dir $CE_LIVE_DIR`. The command refuses anything
   else and logs a `model_change` line (`challenger_added`). One challenger per market at a time.
4. Run the full test suite; commit.

## 4. Commands

| Command | What it does |
|---|---|
| `ce autopilot [run]` | daily part, then the weekly part if due |
| `ce autopilot run --daily-only` | daily part only |
| `ce autopilot status` | the state file and whether the weekly part is due |
| `ce autopilot init` | create `autopilot_state.json` in an empty live folder (never overwrites one) |
| `ce autopilot record-idea --plan P --variants N` | count a new idea before its test runs (the plan must exist) |
| `ce autopilot set-challenger --market M --model ID` | start a registered, eligible idea as M's challenger |
| `ce autopilot switch-back --market M --reason "..."` | restore the model the last switch replaced (logged) |

All take `--live-dir` (default `$CE_LIVE_DIR`).

## 5. Challenger and switch rule

* A challenger has its own pretend account in the market's ledger: `paper_start`, `paper_order`, `paper_fill` and
  `paper_close` lines with `account: "model:<id>"` and `model_id: <id>`, under the same rules as the original account
  (fills at the first open after the order was logged, stops and targets, costs, once a day). Its daily list is a
  `model_ranking` line. The original model's `ranking` lines and `tool` account are untouched.
* **Switch rule** (checked in the weekly part): the challenger becomes the current model only after **at least 30
  closed live pretend trades** whose **average result after costs beats both** (a) the current model's average closed
  trade over the same period (trades filled on or after the challenger started) and (b) the market index over the
  same holding windows (index close on each trade's fill day to its exit day, with no index cost, which makes the
  index harder to beat). The switch is a `model_change` line, event `model_switch`, with the numbers; the old model
  goes to `previous` in the state file.
* **Switch back:** `ce autopilot switch-back --market M` restores the last replaced model and logs a `model_change`
  line, event `model_switch_back`. The original model keeps running in its `tool` account after a switch, so its
  record has no gap if it comes back.
* No switch while 3 or more daily runs in a row have failed, or while any ledger fails its check.

## 6. The idea counter and the stricter bar

`ideas_tried` in the state file counts every pre-declared variant ever tried on the same history. It only goes up.
On 24 Dec 2026 it is **57**: the project's own running tally of 54 recorded in `reports/free_events_plan.md` (22 Dec,
covering README.md and every plan up to then, each market a variant ran on counted as its own trial where the plan
counted it so), plus the SEC fundamentals model (1) and the monthly rank model on crypto and on FX (2). Not counted:
the news layer (closed before any run), the locked-year test (frozen models re-tested, no new idea), the SIP plan and
pretend account, placebo and survivorship checks, and baselines. The full breakdown is in the state file
(`ideas_tried_how`). When in doubt round up: a higher count only makes the bar stricter.

**The bar** (Bailey and Lopez de Prado, "The Deflated Sharpe Ratio", 2014; code: `ce.autopilot.models.pass_bar`,
maths in `ce.backtest.overfit`):

* T = non-overlapping 20-day blocks of the idea's out-of-sample return against its basket, after costs
* SR = mean / standard deviation of those blocks
* V = variance of the Sharpe ratios of the versions tried when known, else 1 / (T - 1)
* N = `ideas_tried`, this idea included
* SR0 = sqrt(V) x ((1 - g) x z(1 - 1/N) + g x z(1 - 1/(N x e))), g = 0.5772 (Euler's constant), z = normal quantile
* DSR = Phi((SR - SR0) x sqrt(T - 1) / sqrt(1 - skew x SR + (kurtosis - 1) / 4 x SR^2))
* **pass = DSR >= 0.95**

SR0 is the Sharpe ratio the best of N ideas with no skill would show by luck. It rises with every idea tried: over
136 blocks (2015 to 2025) it is about 0.20 per block at N = 58, against about 0.04 at N = 2. A challenger also needs
its plan written before the run, its pre-declared rule passed on unseen data, and no use of the locked year
(`ce.autopilot.models.eligible`).

## 7. Safety rules

* **Append-only ledgers.** Ledger files are only ever opened for appending; every line is hash-chained to the one
  before. Never edit, delete or reorder a line; a wrong line is corrected by a new line. Every run verifies every
  ledger; a broken chain fails the run and blocks model switches.
* **Stale-price guard.** Prices older than 4 calendar days get no new picks, lists or orders (their next open has
  already happened); resolving and exits still run. A day is predicted once; data that goes back in time predicts
  nothing. Orders are refused if any later price is already known.
* **Pretend money only.** No broker, no exchange order system, no API keys. A test checks that no broker or exchange
  trading library or order endpoint appears anywhere in the code and that the paper code makes no network calls.
  Auto-trading with real money is out of scope.
* **No tuning on the spent locked year.** The last 12 months tested on 24 Dec 2026 are spent: never used to choose,
  tune or justify anything. New ideas are tested on 2015 up to the start of that year, and then live on paper.
* **One idea a week, plan first, counted first.** The count never goes down.
* **Model changes are logged** in the market's ledger (`challenger_added`, `model_switch`, `model_switch_back`).
* The state file is the only file the autopilot rewrites whole; it is never reset (`init` refuses if it exists).

## 8. When something fails

* Each daily run with any failure (a market, the crypto refresh, a challenger step, a broken ledger) adds 1 to
  `failures` (in a row) and `failures_total`, and records `last_failure` (date, where, error). The other markets still
  run: a failing step is skipped and logged, never retried in a loop. A clean run sets `failures` back to 0.
* 3 or more failures in a row: the weekly part checks no switches until a person has looked and a run is clean.
* `another heavy job is running`: another run really is going (the lock is an OS lock on `data/.heavy.lock`, freed
  when a process dies, so a crashed run never leaves it stuck); wait for it to finish.
* A mirror that cannot be pulled: the run uses the data on disk; the stale-price guard stops new picks after 4 days.
* A broken ledger: stop, keep the file as it is, find the cause; start a new ledger file only with a note in the
  state file. Never repair lines in place.

## 9. Ideas worth testing, in order (new information first)

Free daily prices alone have been tried about 57 ways without beating the basket by more than luck (docs/VERDICT.md),
so new *information* comes first, and another price-only variant last.

1. **Point-in-time fundamentals for India**, once a source with filing dates exists (quarterly results as filed,
   with their dates; the US SEC version is in `scripts/sec_fund_rank.py` to copy).
2. **Dated news archive since 2015, scored offline with FinBERT** (ProsusAI/finbert, runs on a CPU), e.g. GDELT GKG
   bulk files kept on the user's own computer; news used only from the day after it was published
   (`reports/news_layer_plan.md` says what was missing).
3. **Results (earnings) dates outside the US**: an India results calendar with announcement dates known ahead, for the
   blackout rule and the announcement-premium features already tested on US names.
4. **Crypto watch-only record maturing**: no new test, just the live record; judge it after 30 closed pretend trades,
   and only then consider a crypto challenger.
5. US point-in-time membership for the daily cards (survivorship), then re-run the US checks once.
6. Price-only variants (only with a clear new reason; each one raises the bar for everything after it).

## 10. Files

| Path (live folder) | What |
|---|---|
| `autopilot_state.json` | last improvement date, idea count, failure counter, current / challenger / previous per market |
| `ledger/ledger_<market>.jsonl` | append-only hashed ledgers; challenger lines tagged with their model id |
| `models/<market>/` | the live model files and `current.txt` |
| `cards/<market>/` | cards, ranked lists, pretend account summaries |
| `autopilot/weekly_<date>.json` | the weekly part's review |
| `today.html` | the phone page |

Code: `src/ce/autopilot/` (`run.py` the two parts, `challenger.py` the challenger's day and the switch rule,
`models.py` model ids, registry and the bar, `state.py` the state file); tests in `tests/test_autopilot.py`.

## 11. Dry run (24 Dec 2026)

The live folder was copied to a temporary folder; a fresh clone of this branch ran
`ce autopilot run --daily-only --no-update --live-dir <copy>` end to end (existing virtual environment, clean price data
copied to a temporary `CE_DATA_DIR`). Exit code 0, every ledger intact, no failures. India's 23 Dec day was already
predicted (nothing new logged), the US prices ended 11 Dec (13 days old: the stale-price guard logged nothing new),
crypto's 23 Dec list was already logged. The real live folder's ledgers were checked before and after: identical line
counts and SHA-256 hashes (India 31 lines, US 3, crypto 7, Brazil 1), and its state file was not touched.

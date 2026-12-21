#!/usr/bin/env bash
# Daily paper-trading run for both markets. Full notes: docs/DAILY_RUN.md.
#   India: after NSE's bhavcopy reaches the mirror (the mirror's GitHub Action runs in the evening IST, Mon-Fri).
#   US:    after the us_stocks dataset updates (it has updated about once a week so far).
# 1. Pull the latest daily files into local clones of the public mirrors.
# 2. Rebuild each market's price panel.
# 3. Per market: resolve older predictions, retrain if a new month started, score today's stocks, write the cards
#    and the ranked top 10 to that market's ledger (before outcomes are known), and rebuild reports/today.html.
# 4. Check every ledger's hash chain.
# Research only. Not investment advice. Paper trading only. Free data is for personal use.
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ -n "${CE_MIRROR:-}" ]]; then                  # India: clone of github.com/tilak999/nse-data-bank
  git -C "$CE_MIRROR" pull --ff-only --quiet
  ce download --mirror "$CE_MIRROR/data"
  ce nightly --source nse_mirror
fi
if [[ -n "${CE_US_MIRROR:-}" ]]; then               # US: clone of github.com/eshaanmattoo/us_stocks
  git -C "$CE_US_MIRROR" pull --ff-only --quiet
  python -I -m ce.data.world "$CE_US_MIRROR" --source world_us --top 500
  if [[ -n "${CE_US_EARNINGS_DB:-}" ]]; then        # optional: past US results dates (features only; see the doc)
    python -I -m ce.data.earnings_dates "$CE_US_EARNINGS_DB" world_us
  fi
  ce nightly --source world_us
fi
[[ -n "${CE_MIRROR:-}${CE_US_MIRROR:-}" ]] || { echo "set CE_MIRROR and/or CE_US_MIRROR (see docs/DAILY_RUN.md)"; exit 2; }
ce page
ce verify-ledger
echo "Page: $(pwd)/reports/today.html"

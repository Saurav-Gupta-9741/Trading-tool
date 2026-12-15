#!/usr/bin/env bash
# Daily run, after NSE publishes the day's bhavcopy (around 19:30 IST, Mon-Fri).
# 1. Pull the latest bhavcopy files into a local clone of the public mirror.
# 2. Rebuild the price panel (splits and bonuses back-adjusted).
# 3. Score today's stocks, write the cards to the ledger (before outcomes are known),
#    resolve older predictions, and rebuild reports/today.html.
# Research only. Paper trading only. Free data is for personal use.
set -euo pipefail
MIRROR="${CE_MIRROR:?set CE_MIRROR to your clone of the bhavcopy mirror}"
cd "$(dirname "$0")/.."
git -C "$MIRROR" pull --ff-only --quiet
ce download --mirror "$MIRROR/data"
ce nightly --source nse_mirror
echo "Page: $(pwd)/reports/today.html"

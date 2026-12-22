#!/usr/bin/env bash
# The daily paper-trading run, one command. Full notes: docs/DAILY_RUN.md.
#   Runs `ce daily`: for India (nse_mirror) and the US (world_us), pull the mirror and rebuild the data when
#   CE_MIRROR / CE_US_MIRROR are set (otherwise the data already on disk is used), resolve older picks, score today,
#   log the cards and the top 10 list to that market's ledger before outcomes are known, then rebuild
#   reports/today.html (India, US and Brazil as a past test only) and check every ledger's hash chain.
#   Extra arguments go to `ce daily` (e.g. --no-update).
# Research only, not investment advice. Paper trading only. Free data is for personal use.
set -euo pipefail
cd "$(dirname "$0")/.."
exec ce daily "$@"

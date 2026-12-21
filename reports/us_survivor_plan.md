# US survivorship check — pre-declared plan (round 2, written before any number was looked at)

Question: is the US ranked top-10 excess over its own basket (+15.1%/yr hedged, t 1.9, r6_us) a model edge or a
property of a survivorship-biased sample (only stocks still listed in 2026)?

## Part 1 — placebos on the existing r6_us OOS rows (no retraining)
All through `ce.backtest.ranked.simulate_ranked` with main settings (n=10, every=20, buffer 2, min_coverage 0.5,
cost_round_trip from settings), same rows, same price file. Metric: hedged vs equal-weight basket (beta 1) CAGR and
its 20-day-block t; also plain CAGR and basket CAGR.

Rankings (fixed in advance):
- P1 blend: fwd_mid blended with mom_12_1 (the reported number; sanity re-run)
- P2 model alone: fwd_mid, blend off
- P3 momentum alone: mom_12_1, blend off
- P4 random: uniform random score per row, 50 seeds; report mean, sd, 5th/95th pct of excess and share of seeds whose
  excess >= the blend's
- P5 high volatility: vol_20 (survivors that were volatile are the ones survivorship flatters most)
- P6 low momentum: -mom_12_1 (if losers among survivors also beat the basket, the sample is the cause)

Splits (each ranking P1–P3, P5, P6; random 20 seeds):
- sub-periods by decision date: 2015-01..2018-12, 2019-01..2021-12, 2022-01..end of OOS (2025)
- listing age: drop stocks whose first price bar is after 2012-01-01 (their whole history is conditioned on surviving
  from a recent listing)

Reading: if P3 (plain momentum) earns an excess similar to P1 and/or random/low-momentum books are well above zero,
the edge is a property of the biased sample. If P1 clearly beats P3 and P2 alone has a positive excess while placebos
are near zero, part of it may be real (still on a survivor sample).

## Part 2 — point-in-time data
Search GitHub / PyPI for historical S&P 500 membership and, ideally, delisted-stock prices. If membership is found,
add a setting `pit_members_file` (default "": off) that restricts each decision date's universe to that day's members
(membership known at that date only; no look-ahead), and re-run the US backtest once with it (budget: <= 3 backtests).
Note the source and its licence; personal research only.

## Part 3 — verdict in README under "US survivorship check".

## Addendum (written after part 1's first pass, before any backtest)
- Post-hoc placebos added and labelled as such: static random book (one random score per stock for the whole
  period, low turnover) and the blend without GME, MSTR, AMC (the three names that made over half its profit).
- Point-in-time data found: louissll/sp500-historical-constituents (CC BY-SA 4.0; daily S&P 500 members 1996-2026
  with the ticker at the time, built on fja05680/sp500, MIT, plus Wikipedia) and its ticker-change file. No free,
  licensed price file with delisted stocks was found (Johnbrick123/sp500-data claims one but carries no licence and
  includes CRSP-derived prices, so it is not used). Coverage: the world_us price file holds only 17% (2015) to 29%
  (2025) of each day's S&P 500 members; of 725 names that were members in 2015-2025, 559 are missing (339 still
  members today, 220 gone).
- Cheap check: the r6_us OOS rows filtered to that day's members (model unchanged), all rankings as above.
- Backtest 1 (only one pre-declared; budget allows 3): `us2_pit` = world_us with
  universe_members_file=<louissll>/sp500_historical_components.csv,
  universe_members_changes=<louissll>/sp500_changes.csv, everything else main defaults. The universe becomes the
  top-100 by traded value among that day's members present in the file (~86-146 names). Compare ranked top-10 hedged
  vs basket, HIGH hit rate / avg R, against r6_us. Placebos re-run on its OOS rows.

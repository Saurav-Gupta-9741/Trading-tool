# Sector-relative strength and market breadth: test plan (written before any backtest)

Code: `src/ce/features/sector.py`, settings `sector_features` / `breadth_features` (both default False).

## Why peers, not the sector map
The India sector map (`config/nifty100_sectors.csv`) is today's Nifty 100: 1,858 of 1,961 symbols are UNKNOWN, and in the
point-in-time top-100 universe only 41-67% of stock-days have a sector. Whether a 2015 stock has a sector says it later
made the index, which is future information. So the groups are learned from data known at the time: every 20 trading
days (grid counted from the first date), the 200 most traded stocks over the last 60 days are compared on daily returns
net of the index over the last 250 days; each stock's peers are its 10 most correlated names, used until the next
refresh. Same method in both markets (the US meta sector is static too). On the real data the learned peers share the
stock's labelled sector 45% of the time in the US (random 18%) and 23% in India (random 9%), so they recover industries.
All windows are settings (`sector_windows`, `peer_k`, `peer_lookback`, `peer_every`, `peer_pool`, `breadth_*`).

## Variants (fixed now; default settings otherwise, xs_features on as in the baselines)
- **A `sf_A_*`**: `sector_features=True`. Adds per w in (20, 60): `sec_rel_w` (stock minus peers' median return),
  `sec_mom_w_xr` (peers' median return ranked across stocks that day), `sec_in_rank_w` (rank within the peer group).
- **B `sf_B_*`**: A plus `breadth_features=True`: share of the 300 most traded stocks above their 50- and 200-day
  averages, 20-day mean of the net advance share, cross-sectional SD of 20-day returns.

Runs: `sf_A_in`, `sf_A_us`, `sf_B_in`, `sf_B_us` (nse_mirror, world_us). Four backtests, no others.

## Baselines and decision rule
India `r5_in_base`, US `r3_us_base` (same settings apart from the new flags). A variant counts as better only if in
BOTH markets (1) HIGH hit rate or avg R improves and (2) the ranked top-10 improves vs the equal-weight universe
(excess CAGR and hedged t), with the gain outside noise (HIGH CI half-width is about 4 points, so a hit-rate gain
must be beyond that or backed by a paired check on the same rows). Only then does the flag go on by default. Every
result is reported, good or bad.

## Leakage tests
`tests/test_sector_breadth.py`: scrambling every price and volume after a cut date leaves all features up to the cut
unchanged (peer and map modes), and truncating the data gives the same values; hand-checked values on toy data.

## Results (18 Dec 2026, walk-forward, after 0.4% costs; JSONs in reports/compare/sf_*.json)

| run | HIGH n | hit (95% CI) | avg R | odds error | signal portf./yr | ranked top-10/yr | worst fall | vs basket/yr (hedged t) |
|---|---|---|---|---|---|---|---|---|
| India base r5 | 5516 | 37.1% (33.1-41.3) | -0.06 | 2.3 | -4.0% | 8.1% | -43% | -1.6% (-0.40) |
| India A | 3067 | 36.2% (31.4-41.2) | -0.07 | 3.6 | -3.2% | 8.2% | -48% | -1.6% (-0.37) |
| India B | 405 | 34.1% (23.6-42.2) | -0.17 | 4.0 | -2.0% | 10.7% | -52% | +0.9% (0.15) |
| US base r3 | 5269 | 35.8% (32.1-39.6) | -0.09 | 3.4 | -2.8% | 21.9% | -45% | +4.7% (0.95) |
| US A | 4408 | 36.8% (32.9-40.5) | -0.08 | 4.3 | -4.7% | 20.6% | -49% | +3.5% (0.78) |
| US B | 4976 | 36.1% (32.6-39.4) | -0.12 | 3.9 | -6.3% | 31.3% | -58% | +14.2% (1.63) |

Paired check on the same rows (per-date rank correlation, dates 20 days apart, 4 offsets):
- India A: odds vs outcome +0.009 (t 0.1 to 1.9), return forecast -0.001. India B: odds vs outcome -0.035 (t -0.9 to
  -3.7, worse), return forecast +0.011 (t 0.5 to 1.2).
- US A: +0.000 / +0.002 (t -1.2 to 1.6). US B: +0.001 / -0.006 (t -1.7 to 2.1).

Verdict: neither variant passes. A changes nothing beyond noise and makes the odds error worse in both markets. B's
breadth features become the model's top inputs (market timing): HIGH quality falls in both markets (India drops to
405 signals at -0.17R), and the higher ranked returns come with deeper falls and no better stock ranking (US return
forecast correlation fell), so they look like a market-timing/beta tilt, not stock selection; hedged t stays below 2.
Flags stay off by default.

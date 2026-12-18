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

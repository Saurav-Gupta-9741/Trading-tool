# Frog in the pan (information discreteness): pre-declared plan (written before the run)

Question: does ranking momentum by how *continuously* it was earned (Da, Gurun and Warachka 2014, "Frog in the Pan",
RFS 27(7)) make the ranked top 10 better than the current score + 12-1 momentum blend in BOTH markets?

- One variant only: `rank_blend = "mom_12_1,-id_12_1"` (equal weights, nothing tuned) against the baseline
  `rank_blend = "mom_12_1"`. `id_12_1` = sign(12-1 return) x (share of down days - share of up days) over the same 231
  daily returns as `mom_12_1` (bars t-251..t-21), so it is known at the close of t.
- Rows: existing out-of-sample rows, no retraining: India `r6_in_oos.parquet`; US `r6_us_oos.parquet` and, as the
  honest US test, the point-in-time-members rows `us2_pit_oos.parquet`. Same portfolio as `factors_plan.md` (top 10,
  every 20 days, buffer 2, 0.4% round trip, equal weight). Script: `scripts/factor_portfolio.py`, `scripts/factor_stats.py`.
- Decision rule (as in `factors_plan.md`): wins only if in India AND the US (point-in-time rows) the hedged-vs-basket
  CAGR beats the baseline's, the paired t of 20-day blocks (variant minus baseline) is > 0 in each and >= 2 pooled,
  and the deflated Sharpe (this trial + the 40 earlier ones) is >= 0.95. Otherwise nothing changes by default.

## Result (run once, nothing else run; after 0.4% round-trip costs)

| rows | baseline CAGR / vs basket (t) | frog-in-pan CAGR / vs basket (t) | worst fall base / fip | turnover base / fip | paired t |
|---|---|---|---|---|---|
| India r6 | 10.7% / +0.2% (0.04) | 12.7% / +1.9% (0.44) | -53% / -45% | 0.53 / 0.34 | +0.52 |
| US point-in-time us2_pit | 11.2% / -2.9% (-0.82) | 13.1% / -1.5% (-0.43) | -38% / -38% | 0.58 / 0.35 | +0.50 |
| US survivors r6 (not the test) | 33.5% / +15.1% (1.92) | 17.0% / +0.2% (0.03) | -40% / -45% | 0.58 / 0.43 | -1.91 |

"vs basket" = beta-1 hedge against the equal-weight basket of the same rows, t on 20-day blocks. Pooled paired t
(India + US point-in-time) +0.72 (needed 2). Deflated Sharpe of the hedged blocks, 30 trials counted: India 0.14,
US 0.02 (bar 0.95).

Verdict: does not pass. It moves the right way in both honest markets (about +1.5 points a year, a third less
turnover, India's worst fall 8 points shallower) but the gain is well inside noise and the book still does not beat
its basket with any confidence. On the survivor-only US rows it removes the +15% edge entirely, consistent with that
edge being a few jump stocks (GME, AMC, MSTR), which information discreteness screens out. Nothing changes by
default; `id_12_1` stays available through `rank_blend`.

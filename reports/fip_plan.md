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

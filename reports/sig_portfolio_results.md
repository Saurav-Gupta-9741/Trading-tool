# Portfolio rules: results (variants pre-declared in sig_portfolio_plan.md, commit 935bc63)

Same walk-forward OOS rows (India Jun 2015 to Nov 2025, US Jan 2015 to Nov 2025), 0.4% round trip, fill at the next
open, holdout untouched, no retraining. "vs basket" = daily return minus the equal-weight basket of the same stocks
(beta 1), t on non-overlapping 20-day blocks. Reproduce: `python scripts/portfolio_variants.py <market> <oos> <out.json>`.

| Variant | India CAGR | India worst fall | India vs basket (t) | US CAGR | US worst fall | US vs basket (t) |
|---|---|---|---|---|---|---|
| base (top 10, every 20 d, buffer 2) | 8.1% | -43% | -1.8% (-0.40) | 21.9% | -45% | +5.3% (0.95) |
| slow40 (every 40 d) | 4.5% | -57% | -4.7% (-1.15) | 17.3% | -56% | +3.5% (0.58) |
| hold50 (keep until out of top 50) | 6.5% | -50% | -3.4% (-0.83) | 18.4% | -47% | +2.1% (0.39) |
| **mom_blend (score + 12-1 momentum, rank average)** | **10.0%** | -49% | **+0.2% (0.04)** | **28.4%** | -49% | **+10.6% (1.27)** |
| inv_vol (weights 1/vol_20) | 9.3% | -39% | -0.9% (-0.20) | 17.9% | -38% | +1.2% (0.32) |
| sector_cap (max 3 per known sector) | 8.1% | -43% | -1.8% (-0.41) | 19.3% | -44% | +3.0% (0.56) |
| regime_learned (cash below 200-d avg when past says so) | 7.5% | -43% | -2.4% (-0.53) | 18.6% | -45% | +2.4% (0.44) |

Only **mom_blend** beats the base in both markets on both CAGR and vs-basket return, so it is now the default
(`rank_blend = "mom_12_1"`; set `""` for score alone). The other five are kept as off-by-default options so the table
can be reproduced.

**Caveats.** Its worst fall is deeper (-49% vs -43%/-45%). In India it still trails the Nifty (12.8%) and plain 12-1
momentum alone (11.3%), so the model score adds nothing there on top of momentum; its India edge over the basket is
zero (t 0.04). Deflated Sharpe of its vs-basket 20-day returns, counting 28 trials (these 14 runs plus ~14 earlier
versions on the same years): **India 0.13, US 0.56**, well under the 0.95 bar. Treat it as the better default rule,
not as proof of skill.

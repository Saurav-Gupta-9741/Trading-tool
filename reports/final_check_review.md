# Independent review of the one-time locked-year test (24 Dec 2026)

Code and saved outputs reviewed; the test was not re-run. The run used frozen code (`src/` matched 8a0fd8b), and the
plan and runner were committed before the first ledger event.

| # | Check | Result |
|---|---|---|
| 1 | Each fold trains only on rows whose outcome ended before its test block, with an embargo of at least 20 days | Pass |
| 2a | Test windows start at the lock dates | **Fail (engine)**, pass (monthly) |
| 2b | India cut at 25 Nov 2026; US point-in-time members used | Pass |
| 3a | Totals, CAGR, basket and index arithmetic | Pass, but units are mislabelled |
| 3b | t-stats | Minor bug, fixed |
| 3c | Plan table matches the JSON | Numbers match; window labels and one cell are wrong |
| 4 | Ran as planned | Two differences |

## Findings

**Engine windows start late.** `test_from` keeps only folds that *start* on or after the lock. Folds sit on a fixed
6-month grid, so India was scored from 22 Dec 2025 (not 4 Dec) and the US from 12 Jan 2026 (not 11 Dec). Decision
days scored: 86% of the locked year in India and 84% in the US. Books: 22 Dec to 20 Nov and 12 Jan to 25 Nov. The
monthly model kept the straddling fold (90%, 98%, 93% covered), so the
models were scored on different windows. Days were lost; nothing leaked.

**Engine started cold.** The dropped folds' history was lost with them, so recalibration, level tuning and
check-decay had nothing to learn from. India fold 1 used the default levels without recalibration. This is not
"exactly as in research", as the plan says.

**Mixed units.** The engine's ranked, basket and index figures are annualised from about 11 months. Totals: India
+16.2%, +4.0% and -0.5%; US -14.2%, +2.6% and +7.4%. VERDICT.md mixed them with monthly totals; corrected.

**One wrong cell.** India's signal portfolio made 55 trades with a 20% hit rate; the 85 and 22% are the LOW signals.
The US cell uses the HIGH-only book (-1.8%); its HIGH+LOW book made -4.4%.

**Gate bug (fixed).** India's HIGH book never traded, yet v1.0 passed it on "beats the index" and "smaller worst
fall" (0% against a falling index). Both checks now need at least one trade. Verdict unchanged: fail.

**t-stat bug (fixed).** `hedged()` counted a short trailing block as a full 20-day block. The monthly books ran 231
days (11 blocks plus 11 days), so their t vs basket (-0.53, 1.22, -0.11) carry a small bias. No daily curves were
saved, so they can't be corrected without a re-run. All are far below 2. The engine's 220-day t values are unaffected.

**Minor.** Outputs are in reports/final/, not `reports/final_check_*.json`; engine books show 0.4% cost only.

**Bottom line.** No leak found, and every number traces to its JSON. The fail verdict stands, a little stronger
than reported.

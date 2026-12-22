"""Check the price-path odds against real outcomes on saved out-of-sample rows, write reports/risk_calibration.json,
and optionally rebuild a preview page. Research only. Not investment advice.

    python scripts/risk_check.py --oos-dir DIR [--preview OUT.html --cards-dir DIR [--example-risk FILE OUT2.html]]
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from dataclasses import replace
from pathlib import Path

import pandas as pd

from ce.config import ROOT, SETTINGS
from ce.risk import plan

MARKETS = {"nse_mirror": "r6_in_oos.parquet", "world_us": "r6_us_oos.parquet"}
COLS = ["date", "symbol", "candidate", "label", "p_paths", "entry", "exit", "atr", "bad_window"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--oos-dir", required=True)
    ap.add_argument("--sample", type=int, default=3000)
    ap.add_argument("--preview", default=None)
    ap.add_argument("--cards-dir", default=None)
    ap.add_argument("--example-risk", nargs=2, default=None)
    a = ap.parse_args(argv)
    s = SETTINGS
    res = {"note": ("Simulated price-path odds against real 20-day outcomes (target +2 ATR, stop -1 ATR, entry next "
                    "open) on walk-forward out-of-sample rows: test blocks the models never trained on, candidates "
                    "only, rows across data holes left out. Brier base = the rows' own average rate (flatters the "
                    "base rate). three_way reruns the simulator (400 paths) on a random sample with bars up to each "
                    "decision day only."), "markets": {}}
    for src, f in MARKETS.items():
        oos = pd.read_parquet(Path(a.oos_dir) / f, columns=COLS)
        px = pd.read_parquet(s.data_dir / "clean" / src / "prices.parquet",
                             columns=["date", "symbol", "open", "high", "low", "close"])
        r = plan.check_market(oos, px, s, sample=a.sample)
        res["markets"][src] = r
        t = r["target_first"]
        print(src, r["period"], f"target-first n={t['n']} base={t['base_rate']:.3f} brier={t['brier']:.4f} "
              f"base_brier={t['brier_base']:.4f} skill={t['skill']:+.4f}")
        for b in t["bins"]:
            print(f"   {b['lo']:.1f}-{b['hi']:.1f} n={b['n']:6d} pred={b['pred']:.3f} actual={b['actual']:.3f}")
        if "three_way" in r:
            w = r["three_way"]
            print("   3-way", w["n"], "pred", w["pred_avg"], "actual", w["actual"],
                  f"brier={w['brier']:.4f} base={w['brier_base']:.4f}")
    out = ROOT / "reports" / plan.CAL_FILE
    out.write_text(json.dumps(res, indent=1))
    print("wrote", out)
    if a.preview:
        from ce.jobs.nightly import write_page

        tmp = Path(tempfile.mkdtemp(prefix="ce_preview_"))
        for p in (ROOT / "reports").iterdir():
            if p.name != "cards":
                (tmp / p.name).symlink_to(p)
        (tmp / "cards").symlink_to(Path(a.cards_dir))
        sp = replace(s, reports_dir=tmp)
        print("preview", write_page(sp, out=Path(a.preview)))
        if a.example_risk:
            os.environ["CE_RISK_FILE"] = a.example_risk[0]
            print("preview (example settings)", write_page(sp, out=Path(a.example_risk[1])))


if __name__ == "__main__":
    main()

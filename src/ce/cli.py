"""Command line: `ce <command>`. Research only, not investment advice."""
from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

from ce.config import DISCLAIMER, ROOT, SETTINGS


def _backtest(data, s, title, source_note, stem):
    from ce.backtest import engine, report
    from ce.backtest.html import write_html

    res = engine.run(data, s)
    rep = report.build_report(res, data, s, title, source_note)
    p = report.save(rep, s.reports_dir, stem)
    write_html([rep], s.reports_dir / f"{stem}.html")
    res.oos.to_parquet(s.reports_dir / f"{stem}_oos.parquet", index=False)
    return rep, p


def main(argv=None):
    ap = argparse.ArgumentParser(prog="ce", description=f"Confidence Engine. {DISCLAIMER}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo", help="synthetic end-to-end run: backtests (null + planted) and a replay of the nightly loop")
    d.add_argument("--days", type=int, default=60)
    d.add_argument("--stocks", type=int, default=120)
    dl = sub.add_parser("download", help="download NSE bhavcopy (+ yfinance macro) into data/clean/real, or load a "
                                         "local folder of NSE full-bhavcopy files with --mirror into data/clean/nse_mirror")
    dl.add_argument("--mirror", default=None, help="folder of sec_bhavdata_full_*.csv files (e.g. a git clone)")
    dl.add_argument("--start", default="2010-01-01")
    dl.add_argument("--top", type=int, default=150, help="keep stocks that ranked in the top N by traded value")
    b = sub.add_parser("backtest", help="walk-forward backtest with the locked holdout")
    b.add_argument("--source", default="real")
    b.add_argument("--cost", type=float, default=None)
    b.add_argument("--target-precision", type=float, default=None)
    n = sub.add_parser("nightly", help="nightly run: resolve, learn, predict, log")
    n.add_argument("--source", default="real")
    n.add_argument("--download", action="store_true")
    dy = sub.add_parser("daily", help="the whole daily run: refresh data (if mirrors are set), run India and US, "
                                      "rebuild reports/today.html, check the ledgers")
    dy.add_argument("--no-update", action="store_true", help="use the data already on disk (no mirror pull)")
    dy.add_argument("--markets", nargs="*", default=None, help="default: nse_mirror world_us")
    pg = sub.add_parser("page", help="rebuild the simple phone page reports/today.html (one tab per market with cards)")
    pg.add_argument("--source", default=None, help="market to show first (default: every market with cards on disk)")
    for sp_ in (dy, pg):
        sp_.add_argument("--account-size", type=float, default=None,
                         help="money in the paper account, in each market's own currency (default: config/risk.toml)")
        sp_.add_argument("--max-loss", default=None,
                         help="most one stop-out may lose: an amount (500) or a share of the account (1%%)")
    vl = sub.add_parser("verify-ledger", help="check the hash chain of every ledger file (or one market's)")
    vl.add_argument("--source", default=None, help="only this market's ledger (default: all ledger*.jsonl files)")
    wk = sub.add_parser("weekly")
    wk.add_argument("--source", default="real")
    ps = sub.add_parser("paper", help="running paper-trade scoreboard from a market's ledger")
    ps.add_argument("--source", default="real")
    f = sub.add_parser("final-check", help="ONE-TIME evaluation on the locked 12-month holdout")
    f.add_argument("--source", default="real")
    f.add_argument("--i-understand-this-uses-the-holdout", dest="confirm", action="store_true")
    sub.add_parser("app", help="open the Streamlit dashboard")
    st = sub.add_parser("stress", help="score out-of-sample predictions in known hard market periods")
    st.add_argument("--oos", required=True, help="out-of-sample predictions parquet (e.g. data/v6_oos.parquet)")
    st.add_argument("--out", required=True, help="where to write the JSON report")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    s = SETTINGS
    if getattr(a, "account_size", None) is not None or getattr(a, "max_loss", None) is not None:
        s = replace(s, account_size=a.account_size if a.account_size is not None else s.account_size,
                    max_loss_per_trade=a.max_loss if a.max_loss is not None else s.max_loss_per_trade)

    if a.cmd == "demo":
        from ce.data import store
        from ce.jobs.nightly import replay

        runs = (("null", "null", {"drift": 0.0}, "Synthetic market with NO edge (leakage canary)"),
                ("weak", "planted", {"momentum_strength": 0.06}, "Synthetic market with a WEAK planted momentum effect"),
                ("strong", "planted", {"momentum_strength": 0.15}, "Synthetic market with a STRONG planted momentum effect"))
        reps = []
        for name, mode, kw, title in runs:
            data = store.build_synthetic(mode, n_stocks=a.stocks, **kw)
            store.save(data, f"synthetic_{name}")
            rep, p = _backtest(data, s, title, f"SYNTHETIC {name} ({a.stocks} stocks, 2010-2026, {kw})", f"backtest_synthetic_{name}")
            reps.append(rep)
            print(f"{name}: report {p}")
        from ce.backtest.html import write_html
        write_html(reps, s.reports_dir / "backtest_synthetic_all.html")
        demo_s = replace(s, data_dir=s.data_dir / "demo", ledger_path=s.data_dir / "demo" / "ledger.jsonl",
                         reports_dir=s.reports_dir / "demo")
        data = store.load("synthetic_strong")
        summ = replay(data, demo_s, a.days)
        (demo_s.reports_dir).mkdir(parents=True, exist_ok=True)
        (demo_s.reports_dir / "replay_summary.json").write_text(json.dumps(summ, indent=1, default=str))
        from ce.ledger.ledger import Ledger
        from ce.learning.loop import weekly_metrics

        lg = Ledger(demo_s.ledger_path)
        (demo_s.reports_dir / "learning_metrics.json").write_text(json.dumps(weekly_metrics(lg), indent=1, default=str))
        print("ledger", lg.verify())
    elif a.cmd == "download":
        from ce.data import store

        if a.mirror:
            from ce.data import bhav_mirror

            d = bhav_mirror.build(Path(a.mirror), start=a.start, top=a.top)
            info = d.pop("_info", {})
            store.save(d, "nse_mirror")
            print(json.dumps(info, indent=1, default=str))
        else:
            store.save(store.build_real(fallback_symbols=store.fallback_symbols() or None), "real")
    elif a.cmd == "backtest":
        from ce.data import store

        s2 = replace(s, cost_round_trip=a.cost or s.cost_round_trip, target_precision=a.target_precision)
        data = store.load(a.source)
        note = data.get("source").iloc[0]["source"] if "source" in data else a.source
        rep, p = _backtest(data, s2, f"Backtest: {a.source}", str(note), f"backtest_{a.source}")
        print(json.dumps({"levels": rep["levels"], "gate": rep["gate"]}, indent=1, default=str))
    elif a.cmd == "nightly":
        from ce.jobs.nightly import nightly

        print(json.dumps(nightly(a.source, s, a.download), indent=1, default=str))
    elif a.cmd == "daily":
        from ce.jobs.nightly import LIVE_MARKETS, daily

        res = daily(s, tuple(a.markets or LIVE_MARKETS), update=not a.no_update)
        print(json.dumps(res, indent=1, default=str))
        print(f"Page: {res['page']}")
        sys.exit(0 if res["ok"] else 1)
    elif a.cmd == "page":
        from ce.jobs.nightly import write_page

        print(write_page(s, a.source))
    elif a.cmd == "verify-ledger":
        from ce.ledger.ledger import Ledger

        if a.source:
            paths = [s.for_market(a.source).ledger_path]
        else:
            lp = s.ledger_path
            paths = sorted(lp.parent.glob(f"{lp.stem}*{lp.suffix}")) or [lp]
        ok = True
        for p in paths:
            v = Ledger(p).verify()
            print(p.name, v)
            ok &= v.ok
        sys.exit(0 if ok else 1)
    elif a.cmd == "weekly":
        from ce.learning.loop import weekly_metrics
        from ce.ledger.ledger import Ledger

        print(json.dumps(weekly_metrics(Ledger(s.for_market(a.source).ledger_path)), indent=1, default=str))
    elif a.cmd == "paper":
        from ce.learning.loop import paper_scoreboard
        from ce.ledger.ledger import Ledger

        sm = s.for_market(a.source)
        print(json.dumps(paper_scoreboard(Ledger(sm.ledger_path), sm), indent=1, default=str))
    elif a.cmd == "final-check":
        from ce.backtest import engine, report
        from ce.backtest.walkforward import holdout_start
        from ce.data import store
        from ce.ledger.ledger import Ledger

        lg = Ledger(s.for_market(a.source).ledger_path)   # the market's own ledger, which its live model reads
        if any(True for _ in lg.events("final_check")):
            sys.exit("The final check has already been run once; the holdout is spent. See the ledger.")
        if not a.confirm:
            sys.exit("Refusing: pass --i-understand-this-uses-the-holdout. This can be done once.")
        data = store.load(a.source)
        h = holdout_start(data["prices"]["date"], s.holdout_months)
        s0 = replace(s, holdout_months=0)
        res = engine.run(data, s0, test_from=h)
        rep = report.build_report(res, data, s0, "FINAL CHECK on the locked holdout", a.source)
        report.save(rep, s.reports_dir, "final_check")
        lg.append("final_check", {"holdout_start": str(h.date()), "levels": rep["levels"], "gate": rep["gate"]})
        print(json.dumps({"levels": rep["levels"], "gate": rep["gate"]}, indent=1, default=str))
    elif a.cmd == "app":
        subprocess.run([sys.executable, "-m", "streamlit", "run", str(Path(__file__).parent / "app" / "streamlit_app.py")])
    elif a.cmd == "stress":
        import pandas as pd

        from ce.backtest.stress import stress_report, stress_table_text

        rep = stress_report(pd.read_parquet(a.oos))
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(rep, indent=1, default=str))
        print(stress_table_text(rep))


if __name__ == "__main__":
    main()

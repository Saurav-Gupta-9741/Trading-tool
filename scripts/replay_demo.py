"""Replay the nightly loop over past nights on the strong synthetic market, with its own ledger."""
import json
import sys
from dataclasses import replace

from ce.config import SETTINGS
from ce.data import store
from ce.jobs.nightly import replay
from ce.learning.loop import weekly_metrics
from ce.ledger.ledger import Ledger

days = int(sys.argv[1]) if len(sys.argv) > 1 else 60
s = SETTINGS
demo = replace(s, data_dir=s.data_dir / "demo", ledger_path=s.data_dir / "demo" / "ledger.jsonl", reports_dir=s.reports_dir / "demo")
summ = replay(store.load("synthetic_strong"), demo, days)
demo.reports_dir.mkdir(parents=True, exist_ok=True)
(demo.reports_dir / "replay_summary.json").write_text(json.dumps(summ, indent=1, default=str))
lg = Ledger(demo.ledger_path)
wk = weekly_metrics(lg)
(demo.reports_dir / "learning_metrics.json").write_text(json.dumps(wk, indent=1, default=str))
kinds = {}
for e in lg.events():
    kinds[e["kind"]] = kinds.get(e["kind"], 0) + 1
print("ledger", lg.verify(), kinds)
print(json.dumps(wk, indent=1, default=str)[:1500])
for e in lg.events("model_change"):
    print(e["payload"].get("event"), e["payload"].get("check"), e["payload"].get("when") or e["payload"].get("as_of"), round(e["payload"].get("live_rate", 0), 3), e["payload"].get("n"))

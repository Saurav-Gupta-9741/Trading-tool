"""US survivorship placebos on existing out-of-sample rows (research only).

python scripts/us_placebo.py OOS_PARQUET SOURCE OUT_JSON [n_random_seeds] [members_csv [changes_csv]]

Runs simulate_ranked with several rankings (model+momentum blend, model alone, momentum alone, random, high vol,
low momentum) on the same rows, overall, by sub-period and with recently listed stocks removed. Reports the top-10
book's excess over the equal-weight basket of the same rows (hedged, beta 1) and its 20-day-block t.
"""
import json
import sys
import time

import numpy as np
import pandas as pd

from ce.config import SETTINGS
from ce.data import store
from ce.backtest.ranked import simulate_ranked

oos_path, source, out = sys.argv[1], sys.argv[2], sys.argv[3]
n_seeds = int(sys.argv[4]) if len(sys.argv) > 4 else 50
data = store.load(source)
prices = data["prices"]
cols = ["date", "symbol", "fwd_mid", "mom_12_1", "vol_20", "label_end"]
oos = pd.read_parquet(oos_path, columns=cols)
oos["date"] = pd.to_datetime(oos["date"])
oos["neg_mom"] = -oos["mom_12_1"]
first = prices.groupby("symbol")["date"].min()
old = set(first.index[pd.to_datetime(first) <= "2012-01-01"])


def run(rows, score, blend=""):
    _, _, st = simulate_ranked(rows, prices, SETTINGS, score=score, blend=blend)
    h = st.get("hedged_universe") or {}
    u = st.get("universe_eq") or {}
    return {"cagr": st.get("cagr"), "basket_cagr": u.get("cagr"), "excess_hedged": h.get("cagr"), "t": h.get("t"),
            "max_dd": st.get("max_dd"), "start": st.get("start"), "end": st.get("end")}


# post hoc (added after the first look, labelled as such in the results): the blend without the three names that
# made most of its profit, and a static random book (one random score per stock, kept for the whole period: random
# picks with low turnover, so the cost drag of re-drawing every month does not make random look bad)
DROP3 = {"GME", "MSTR", "AMC"}
RANKINGS = {"blend": ("fwd_mid", "mom_12_1"), "model": ("fwd_mid", ""), "momentum": ("mom_12_1", ""),
            "high_vol": ("vol_20", ""), "low_momentum": ("neg_mom", "")}


def random_runs(rows, seeds, static=False):
    res = []
    syms = sorted(rows["symbol"].unique())
    for s in range(seeds):
        r = rows.copy()
        g = np.random.default_rng(1000 + s)
        r["rnd"] = r["symbol"].map(dict(zip(syms, g.random(len(syms))))) if static else g.random(len(r))
        r.loc[r["fwd_mid"].isna(), "rnd"] = np.nan  # same scored rows as the model
        res.append(run(r, "rnd"))
    ex = np.array([x["excess_hedged"] for x in res if x["excess_hedged"] is not None])
    ts = np.array([x["t"] for x in res if x["t"] is not None])
    return {"seeds": len(res), "excess_mean": float(ex.mean()), "excess_sd": float(ex.std(ddof=1)),
            "excess_p5": float(np.percentile(ex, 5)), "excess_p95": float(np.percentile(ex, 95)),
            "t_mean": float(ts.mean()), "cagr_mean": float(np.mean([x["cagr"] for x in res])),
            "basket_cagr": res[0]["basket_cagr"], "excess_all": ex.round(4).tolist()}


splits = {"all": oos,
          "2015-2018": oos[(oos["date"] >= "2015-01-01") & (oos["date"] < "2019-01-01")],
          "2019-2021": oos[(oos["date"] >= "2019-01-01") & (oos["date"] < "2022-01-01")],
          "2022-2025": oos[oos["date"] >= "2022-01-01"],
          "listed_by_2012": oos[oos["symbol"].isin(old)]}
if len(sys.argv) > 5:  # point-in-time membership: keep a row only if the stock was a member on that date
    from ce.data.members import load_members, member_mask
    m = load_members(sys.argv[5], sys.argv[6] if len(sys.argv) > 6 else None)
    splits["pit_members"] = oos[member_mask(oos, m)]

result = {"oos": oos_path, "source": source, "n_old": len(old), "splits": {}}
for name, rows in splits.items():
    t0 = time.time()
    r = {k: run(rows, *v) for k, v in RANKINGS.items()}
    k = n_seeds if name == "all" else max(10, n_seeds // 2)
    r["random"] = random_runs(rows, k)
    r["random_static"] = random_runs(rows, k, static=True)
    r["blend_drop_gme_mstr_amc"] = run(rows[~rows["symbol"].isin(DROP3)], "fwd_mid", "mom_12_1")
    r["rows"], r["symbols"] = int(len(rows)), int(rows["symbol"].nunique())
    result["splits"][name] = r
    print(name, f"{time.time() - t0:.0f}s", {k: (round(v["excess_hedged"] or np.nan, 3), round(v["t"] or np.nan, 2))
                                            for k, v in r.items() if isinstance(v, dict) and "t" in v},
          "random mean", round(r["random"]["excess_mean"], 3), "sd", round(r["random"]["excess_sd"], 3),
          "static random mean", round(r["random_static"]["excess_mean"], 3), "sd", round(r["random_static"]["excess_sd"], 3),
          "p95", round(r["random_static"]["excess_p95"], 3), flush=True)
    json.dump(result, open(out, "w"), indent=1, default=str)
print("DONE")

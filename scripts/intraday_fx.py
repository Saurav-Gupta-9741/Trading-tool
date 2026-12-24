"""Run the pre-declared intraday crypto and FX carry tests (reports/intraday_fx_plan.md).

Usage: python scripts/intraday_fx.py HOURLY_RAW_DIR FX_RAW_DIR RATES_CSV [--out reports/compare/intraday_fx.json]

The locked holdout (crypto Dec 2025 on; FX 24 Dec 2025 on) is cut off before anything is computed.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from ce.backtest import intraday_fx as ix
from ce.data import crypto_hourly as ch
from ce.data import policy_rates as pr
from ce.data import world_fx as wf

N_TRIALS = 60
CRYPTO_START, CRYPTO_END = "2020-01-01", "2025-11-30"
FX_DATA_START, FX_TEST_START, FX_END = "2000-01-01", "2001-01-01", "2025-12-23"


def fx_spot(raw_dir: Path, currencies, end: str) -> pd.DataFrame:
    r = wf.read_rates(sorted(Path(raw_dir).glob("usd_*.json")))
    r = r[(r["date"] >= FX_DATA_START) & (r["date"] <= end) & r["currency"].isin(currencies)]
    w = 1.0 / r.pivot(index="date", columns="currency", values="rate").sort_index()
    return w[list(currencies)].ffill(limit=3).dropna()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("hourly_dir")
    ap.add_argument("fx_dir")
    ap.add_argument("rates_csv")
    ap.add_argument("--out", default="reports/compare/intraday_fx.json")
    a = ap.parse_args(argv)

    bars = ch.load(Path(a.hourly_dir))
    bars = bars[(bars["time"] >= CRYPTO_START) & (bars["time"] < pd.Timestamp(CRYPTO_END) + pd.Timedelta(days=1))]
    days = ch.day_table(bars)
    coins = days.groupby("symbol")["day"].agg(["min", "max", "size"])
    res = {"idea_count": N_TRIALS, "crypto_coins": {k: {"first": str(v["min"].date()), "last": str(v["max"].date()),
                                                         "days": int(v["size"])} for k, v in coins.iterrows()},
           "crypto_cost_round_trip": ix.CRYPTO_COST, "fx_cost_round_trip": ix.FX_COST_RT}
    res["rule_A_intraday_momentum"] = ix.evaluate_crypto(days, "A", N_TRIALS)
    res["rule_B_weekend_reversal"] = ix.evaluate_crypto(days, "B", N_TRIALS)

    cur = [c for c in pr.G10 if c != "USD"]
    spot = fx_spot(Path(a.fx_dir), cur, FX_END)
    rates = pr.rates_wide(pr.read_daily(Path(a.rates_csv)), end=FX_END)
    rates = rates[rates.index <= FX_END]
    res["fx_carry_g10"] = ix.evaluate_carry(spot, rates, FX_TEST_START, FX_END, N_TRIALS)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()

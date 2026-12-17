"""Put the tool's signals on a TradingView chart.

TradingView indicators (Pine Script) cannot read files or call out to the internet, so the export writes the
signals INTO a small indicator script for one symbol: paste it into TradingView's Pine Editor, add it to the chart
of that stock (NSE, daily) and every HIGH/LOW signal shows with its entry, stop, target and odds. A CSV of the same
signals is written next to it for spreadsheets or other charting tools. Re-export after each nightly run.

    python -m ce.export.tradingview --input reports/backtest_nse_mirror_oos.parquet --symbol RELIANCE --out exports/

Research only, not investment advice.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ce.config import SETTINGS

DISCLAIMER = "Research only, not investment advice"
MAX_SIGNALS = 150          # Pine allows 500 labels/lines per script; 3 drawings per signal


def signals_frame(df: pd.DataFrame, s=SETTINGS, levels=("HIGH", "LOW")) -> pd.DataFrame:
    """Normalise daily cards or backtest rows to: symbol, date (decision), entry_date, level, entry, stop, target,
    odds. Rows without stop/target get them from entry and ATR with the settings' multiples."""
    d = df[df["level"].isin(levels)].copy()
    d["date"] = pd.to_datetime(d["date"])
    if "entry" not in d:
        d["entry"] = d["close"]
    if "stop" not in d:
        d["stop"] = d["entry"] - s.stop_atr * d["atr"]
    if "target" not in d:
        d["target"] = d["entry"] + s.target_atr * d["atr"]
    if "entry_date" not in d:
        d["entry_date"] = d["date"] + pd.offsets.BDay(1)
    d["entry_date"] = pd.to_datetime(d["entry_date"]).fillna(d["date"] + pd.offsets.BDay(1))
    d["odds"] = d["prob"] if "prob" in d else np.nan
    cols = ["symbol", "date", "entry_date", "level", "entry", "stop", "target", "odds"]
    return d[cols].dropna(subset=["entry", "stop", "target"]).sort_values(["symbol", "date"]).reset_index(drop=True)


def _ms(ts: pd.Timestamp) -> int:
    """NSE daily bar time on TradingView: 09:15 IST on that date, as Unix milliseconds."""
    t = pd.Timestamp(ts.date()) + pd.Timedelta(hours=9, minutes=15)
    return int(t.tz_localize("Asia/Kolkata").tz_convert("UTC").value // 1_000_000)


def _arr(vals, fmt) -> str:
    return "array.from(" + ", ".join(fmt(v) for v in vals) + ")"


def pine_script(sig: pd.DataFrame, symbol: str, horizon_days: int = SETTINGS.horizon) -> str:
    g = sig[sig["symbol"] == symbol].tail(MAX_SIGNALS)
    if g.empty:
        raise ValueError(f"no signals for {symbol}")
    span = int(horizon_days * 1.45) * 86_400_000          # about `horizon` trading days in calendar time
    t = _arr([_ms(x) for x in g["entry_date"]], str)
    en = _arr(g["entry"], lambda v: f"{v:.2f}")
    sp = _arr(g["stop"], lambda v: f"{v:.2f}")
    tg = _arr(g["target"], lambda v: f"{v:.2f}")
    od = _arr(g["odds"].fillna(-1), lambda v: f"{v:.3f}")
    hi = _arr((g["level"] == "HIGH").astype(int), str)
    first, last = g["date"].min().date(), g["date"].max().date()
    return f"""//@version=5
// Confidence Engine signals for NSE:{symbol}, {len(g)} signals from {first} to {last}.
// Generated file: re-export after each nightly run. {DISCLAIMER}.
indicator("Confidence Engine: {symbol}", overlay=true, max_labels_count=500, max_lines_count=500)
var t  = {t}
var en = {en}
var sp = {sp}
var tg = {tg}
var od = {od}
var hi = {hi}
showLevels = input.bool(true, "Show stop and target lines")
if barstate.islast
    for i = 0 to array.size(t) - 1
        x = array.get(t, i)
        isHigh = array.get(hi, i) == 1
        o = array.get(od, i)
        txt = (isHigh ? "HIGH" : "LOW") + (o >= 0 ? " " + str.tostring(math.round(o * 100)) + "%" : "")
        label.new(x, array.get(en, i), txt, xloc=xloc.bar_time, yloc=yloc.price,
             style=isHigh ? label.style_label_up : label.style_label_down,
             color=isHigh ? color.new(color.blue, 0) : color.new(color.gray, 0), textcolor=color.white, size=size.small)
        if showLevels
            line.new(x, array.get(tg, i), x + {span}, array.get(tg, i), xloc=xloc.bar_time, color=color.green, style=line.style_dashed)
            line.new(x, array.get(sp, i), x + {span}, array.get(sp, i), xloc=xloc.bar_time, color=color.red, style=line.style_dashed)
"""


def export(df: pd.DataFrame, symbol: str, out: Path, start=None, end=None) -> dict:
    sig = signals_frame(df)
    if start:
        sig = sig[sig["date"] >= pd.Timestamp(start)]
    if end:
        sig = sig[sig["date"] <= pd.Timestamp(end)]
    out.mkdir(parents=True, exist_ok=True)
    csv = out / "signals.csv"
    sig.assign(odds=sig["odds"].round(3)).to_csv(csv, index=False)
    pine = out / f"tradingview_{symbol}.pine"
    pine.write_text(pine_script(sig, symbol))
    return {"csv": str(csv), "pine": str(pine), "signals": int((sig["symbol"] == symbol).sum())}


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m ce.export.tradingview", description=__doc__.split("\n")[0])
    ap.add_argument("--input", required=True, help="daily cards or backtest out-of-sample parquet")
    ap.add_argument("--symbol", required=True)
    ap.add_argument("--out", default="exports")
    ap.add_argument("--start")
    ap.add_argument("--end")
    a = ap.parse_args(argv)
    print(export(pd.read_parquet(a.input), a.symbol, Path(a.out), a.start, a.end))


if __name__ == "__main__":
    main()

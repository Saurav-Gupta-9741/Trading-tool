"""A plain risk plan for each pick on the daily page: the stop and target fixed before entry, how many shares keep a
stop-out within the user's own maximum loss, and the simulated odds of target first / stop first / neither, with an
honest note on how reliable those odds were in past out-of-sample tests.

Two user settings drive the sizing, both unset by default (then the page shows the levels only):
  * account_size: the money in the paper account, in each market's own currency;
  * max_loss_per_trade: the most a single stop-out may lose, as an amount ("500") or a share of the account ("1%").
They come from config/risk.toml (or the file named by CE_RISK_FILE), optionally per market, and `ce daily` / `ce page`
flags override them. Research only. Not investment advice. Paper trading only.
"""
from __future__ import annotations

import json
import math
import os
import tomllib
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ce.config import ROOT, Settings
from ce.models.paths import path_outcomes

CAL_FILE = "risk_calibration.json"
UNSET_MSG = "Set your account size and maximum loss per trade to see how many shares."
BINS = (0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 1.0000001)


# ------------------------------------------------------------------------------------------------ user settings
@dataclass(frozen=True)
class RiskSettings:
    account_size: float | None = None
    max_loss: float | None = None          # resolved amount, in the market's currency
    max_loss_text: str | None = None       # as the user wrote it ("1%" or "500")
    cost_round_trip: float = 0.003

    @property
    def ready(self) -> bool:
        return bool(self.account_size and self.account_size > 0 and self.max_loss and self.max_loss > 0)

    def as_dict(self) -> dict:
        return {"account_size": self.account_size, "max_loss": self.max_loss, "max_loss_text": self.max_loss_text,
                "cost_round_trip": self.cost_round_trip, "ready": self.ready}


def as_settings(r: dict | RiskSettings | None) -> RiskSettings:
    if isinstance(r, RiskSettings):
        return r
    r = r or {}
    return RiskSettings(r.get("account_size"), r.get("max_loss"), r.get("max_loss_text"),
                        float(r.get("cost_round_trip") or 0.003))


def _pos(x) -> float | None:
    try:
        v = float(str(x).replace(",", "").replace("_", "").strip())
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) and v > 0 else None


def parse_max_loss(value, account: float | None) -> float | None:
    """"500" -> 500.0; "1%" -> 1% of the account (None while the account is unset). Anything else -> None."""
    if value is None or str(value).strip() == "":
        return None
    t = str(value).strip()
    if t.endswith("%"):
        pct = _pos(t[:-1])
        return None if pct is None or account is None or pct >= 100 else account * pct / 100
    return _pos(t)


def risk_file() -> Path:
    return Path(os.getenv("CE_RISK_FILE", ROOT / "config" / "risk.toml"))


def load_risk(market: str = "", account_size=None, max_loss=None, s: Settings | None = None,
              path: Path | None = None) -> RiskSettings:
    """The two settings for one market: risk.toml top level < risk.toml [market] < Settings (set by the `ce` flags)
    < arguments."""
    acc = ml = None
    f = path or risk_file()
    if f.exists():
        try:
            d = tomllib.loads(f.read_text(encoding="utf-8"))
        except (tomllib.TOMLDecodeError, OSError):
            d = {}
        for sec in (d, d.get(market) if market and isinstance(d.get(market), dict) else {}):
            acc = sec.get("account_size", acc)
            ml = sec.get("max_loss_per_trade", ml)
    if s is not None:
        acc = s.account_size if s.account_size is not None else acc
        ml = s.max_loss_per_trade if s.max_loss_per_trade is not None else ml
    acc = account_size if account_size is not None else acc
    ml = max_loss if max_loss is not None else ml
    cost = float(s.risk_cost_round_trip) if s is not None else 0.003
    a = _pos(acc)
    return RiskSettings(a, parse_max_loss(ml, a), None if ml is None else str(ml).strip(), cost)


# ------------------------------------------------------------------------------------------------ sizing
def size_position(entry, stop, account: float | None, max_loss: float | None, cost: float = 0.003) -> dict:
    """Shares so that a stop-out (half the round-trip cost on buying, half on selling) loses at most ``max_loss``,
    rounded down, and never more than the account can pay for. ``status``: ok, capped (the account, not the loss
    limit, sets the size), blocked_loss (even 1 share loses more than the limit), blocked_account (1 share costs
    more than the account), unset, or bad_levels."""
    e, st = _pos(entry), _pos(stop)
    if not account or not max_loss:
        return {"status": "unset"}
    if e is None or st is None or st >= e:
        return {"status": "bad_levels"}
    buy = e * (1 + cost / 2)                       # money paid per share
    loss = buy - st * (1 - cost / 2)               # money lost per share at the stop, costs included
    if buy > account:
        return {"status": "blocked_account", "loss_per_share": loss, "cost_per_share": buy}
    if loss > max_loss:
        return {"status": "blocked_loss", "loss_per_share": loss, "cost_per_share": buy}
    by_loss = math.floor(max_loss / loss + 1e-9)
    by_acc = math.floor(account / buy + 1e-9)
    n = min(by_loss, by_acc)
    return {"status": "capped" if by_acc < by_loss else "ok", "shares": int(n), "loss_per_share": loss,
            "cost_per_share": buy, "at_risk": n * loss, "position": n * buy,
            "position_share": n * buy / account}


def plan_for_card(card: dict, r: RiskSettings) -> dict:
    """The card's risk plan: levels fixed before entry and, when both settings are set, the size. The entry used for
    sizing is the top of the entry zone (the worst entry the paper rules allow), so the real loss is not larger."""
    ez = card.get("entry_zone") or []
    entry = _pos(ez[1]) if len(ez) == 2 else _pos(card.get("close"))
    out = {"entry": entry, "stop": _pos(card.get("stop")), "target": _pos(card.get("target"))}
    out["size"] = size_position(entry, out["stop"], r.account_size, r.max_loss, r.cost_round_trip) if r.ready else {
        "status": "unset"}
    return out


# ------------------------------------------------------------------------------------------------ simulated odds
def card_path_odds(g: pd.DataFrame, atr: float, s: Settings, key: str, n: int = 1000) -> dict | None:
    """Target first / stop first / neither from the price-path simulator, using bars up to the decision day only."""
    g = g.sort_values("date")
    if len(g) < 61:
        return None
    rng = np.random.default_rng(zlib.crc32(key.encode()))
    t, d, x = path_outcomes(g["open"].to_numpy(), g["high"].to_numpy(), g["low"].to_numpy(), g["close"].to_numpy(),
                            float(atr), s.horizon, s.target_atr, s.stop_atr, rng, n)
    if not np.isfinite(t):
        return None
    return {"target_first": round(t, 4), "stop_first": round(d, 4), "neither": round(x, 4), "paths": n}


def add_path_odds(cards: list[dict], prices: pd.DataFrame, s: Settings) -> list[dict]:
    """Fill ``path_odds`` on cards that lack it, from prices dated on or before each card's decision day."""
    need = [c for c in cards if not c.get("path_odds") and _pos(c.get("atr"))]
    if not need or prices is None or not len(prices):
        return cards
    px = {k: g for k, g in prices[prices["symbol"].isin({c["symbol"] for c in need})].groupby("symbol")}
    for c in need:
        g = px.get(c["symbol"])
        d = pd.Timestamp(str(c.get("decision_date"))[:10]) if c.get("decision_date") else None
        if g is None or d is None:
            continue
        c["path_odds"] = card_path_odds(g[pd.to_datetime(g["date"]) <= d], c["atr"], s, f"{c['symbol']}|{d.date()}")
    return cards


# ------------------------------------------------------------------------------------------------ the check
def real_outcome(df: pd.DataFrame, stop_atr: float = 1.0) -> pd.Series:
    """target / stop / neither from the saved triple-barrier rows: label 1 = target first; a loss exit at or below
    entry - stop_atr x ATR = stop first; else the 20 days ran out."""
    stop_px = df["entry"] - stop_atr * df["atr"]
    out = np.where(df["label"] == 1, "target", np.where(df["exit"] <= stop_px * (1 + 1e-9), "stop", "neither"))
    return pd.Series(out, index=df.index)


def calibration(p: np.ndarray, y: np.ndarray, bins=BINS) -> dict:
    """Bins of predicted vs actual, and the Brier score against a constant base rate (the rows' own average, which
    flatters the base rate a little, so 'better than the base rate' is a strict test)."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    ok = np.isfinite(p) & np.isfinite(y)
    p, y = p[ok], y[ok]
    base = float(y.mean())
    rows = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (p >= lo) & (p < hi)
        if m.sum():
            rows.append({"lo": lo, "hi": min(hi, 1.0), "n": int(m.sum()), "pred": float(p[m].mean()),
                         "actual": float(y[m].mean())})
    b_model, b_base = float(np.mean((p - y) ** 2)), float(np.mean((base - y) ** 2))
    return {"n": int(len(p)), "base_rate": base, "brier": b_model, "brier_base": b_base,
            "skill": 1 - b_model / b_base if b_base > 0 else 0.0, "bins": rows}


def check_market(oos: pd.DataFrame, prices: pd.DataFrame | None, s: Settings, sample: int = 3000,
                 seed: int = 11) -> dict:
    """The path odds against real outcomes on out-of-sample rows (walk-forward test blocks the models never trained
    on). Target first: the saved path probability of every candidate. All three outcomes: the simulator rerun on a
    random sample of the same rows, with bars up to each decision day only."""
    d = oos[oos["candidate"].astype(bool) & np.isfinite(oos["label"]) & np.isfinite(oos["p_paths"])].copy()
    if "bad_window" in d:
        d = d[~d["bad_window"].fillna(False).astype(bool)]
    d["outcome"] = real_outcome(d, s.stop_atr)
    out = {"period": [str(d["date"].min().date()), str(d["date"].max().date())],
           "target_first": calibration(d["p_paths"], (d["outcome"] == "target").astype(float))}
    if prices is not None and len(prices):
        sm = d.sample(min(sample, len(d)), random_state=seed)
        px = {k: g.sort_values("date") for k, g in prices[prices["symbol"].isin(sm["symbol"].unique())].groupby("symbol")}
        res = []
        for _, r in sm.iterrows():
            g = px.get(r["symbol"])
            po = None if g is None else card_path_odds(g[g["date"] <= r["date"]], r["atr"], s,
                                                       f"{r['symbol']}|{r['date'].date()}", n=400)
            if po:
                res.append((po["target_first"], po["stop_first"], po["neither"], r["outcome"]))
        if res:
            a = pd.DataFrame(res, columns=["t", "s", "x", "o"])
            Y = np.stack([(a["o"] == k).to_numpy(float) for k in ("target", "stop", "neither")], 1)
            P = a[["t", "s", "x"]].to_numpy(float)
            base = Y.mean(0)
            out["three_way"] = {
                "n": len(a), "pred_avg": dict(zip(("target", "stop", "neither"), P.mean(0).round(4).tolist())),
                "actual": dict(zip(("target", "stop", "neither"), base.round(4).tolist())),
                "brier": float(((P - Y) ** 2).sum(1).mean()), "brier_base": float(((base - Y) ** 2).sum(1).mean()),
                "stop_first": calibration(a["s"], Y[:, 1])}
    return out


def load_calibration(s: Settings) -> dict:
    for f in (s.reports_dir / CAL_FILE, ROOT / "reports" / CAL_FILE):
        if f.exists():
            try:
                return json.loads(f.read_text())
            except (OSError, json.JSONDecodeError):
                pass
    return {}


# ------------------------------------------------------------------------------------------------ plain words
def n100(p) -> int:
    return int(round(min(max(float(p), 0.0), 1.0) * 100))


def beats_base(cal: dict | None) -> bool:
    c = (cal or {}).get("target_first") or {}
    return bool(c) and c["brier"] < c["brier_base"]


def reliability_line(cal: dict | None, p: float | None = None) -> str:
    """One plain sentence on how the simulated odds held up in past tests: the bin holding ``p`` (or the busiest bin),
    and a plain warning when they were no better than the usual rate."""
    c = (cal or {}).get("target_first") or {}
    if not c.get("bins"):
        return "These simulated odds have not been checked against real results for this market yet."
    rows = c["bins"]
    pick = max(rows, key=lambda b: b["n"])
    if p is not None and np.isfinite(p):
        pick = next((b for b in rows if b["lo"] <= p < b["hi"] or (p >= 1 and b["hi"] >= 1)), pick)
    line = (f"In past tests, when this said about {n100(pick['pred'])} in 100, the target came first about "
            f"{n100(pick['actual'])} in 100.")
    if not beats_base(cal):
        line += (f" Overall these odds were no better than simply assuming the usual rate (about "
                 f"{n100(c['base_rate'])} in 100), so do not lean on them.")
    return line

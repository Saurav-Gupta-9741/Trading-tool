"""Pretend (paper) trading account per market. Research only. Not investment advice.

There is NO broker here and nothing in this package can place a real order: an "order" is a line in the market's
append-only ledger, and a "fill" is a price read back from the market's own daily price file. The account exists so
that the daily top 10 list can be judged the way a person would actually have used it, with cash, position sizes,
costs, stops and targets, from the ledger alone.

Rules (fixed before any result is known):

* Start: ``start_cash`` (default 100,000 in the market's own currency), logged once as ``paper_start``.
* Each run reads the day's ranked list (``slots`` names: 10 stocks, or the crypto model's 5 coins as WATCH-ONLY) and
  logs a ``paper_order`` for every name not already held, while a slot is free. Equal weight: each order gets
  account value / slots, capped by the free cash. If the user set a maximum loss per trade (config/risk.toml), the
  size is cut so that a stop-out, costs included, loses no more than that.
* Stop and target come from the stock's card when it has one, otherwise from its average daily range: 1 ATR below and
  2 ATR above the signal day's close.
* Fill: at the open of the first session after the signal day whose opening time comes after the order's ledger
  timestamp (so an order logged late never "fills" at an open that had already happened), plus half the round-trip
  cost. No fill if the open is already at or below the stop or at or above the target, or the name has no price that
  day (``paper_fill`` with status ``not_filled``; a name missing only from the newest price day waits for the next
  run, since that day may be half loaded). Opening times are on the exchange's own clock, so New York's summer time
  (13:30 UTC open instead of 14:30) is followed.
* Exit: stop or target, whichever is touched first (if one day touches both, the stop is assumed: the cautious
  choice; a gap through a level exits at that day's open), otherwise at the open ``hold_days`` sessions after the
  fill. Less half the round-trip cost. Logged as ``paper_close`` with the result.
* Running twice on one day changes nothing: orders are keyed by signal day, fills and closes by the order's hash.

A plain index SIP account (``index_sip``) sits in the same ledger from the same start date: it puts start_cash /
sip_months into the market index on the first session of each month (at the close, 0.1% cost), the rest waits as
cash. The page compares it with the tool's account and with simply holding the index from the start.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from ce.config import DISCLAIMER
from ce.ledger.ledger import Ledger

TOOL, SIP = "tool", "index_sip"
MIN_CLOSED = 30          # below this many closed trades the page says "Too early to judge"
TOO_EARLY = "Too early to judge"


@dataclass(frozen=True)
class PaperConfig:
    start_cash: float = 100_000.0
    slots: int = 10
    hold_days: int = 20
    cost_round_trip: float = 0.003
    stop_atr: float = 1.0
    target_atr: float = 2.0
    open_utc: str = "03:45"            # the market's opening time in UTC (India 09:15 IST), used when open_tz is unset
    open_tz: str | None = None         # the exchange's time zone; with open_local it follows summer time (New York)
    open_local: str | None = None      # the opening time on the exchange's own clock, e.g. "09:30"
    whole_shares: bool = True
    watch_only: bool = False
    max_loss_text: str | None = None   # the user's max loss per trade ("1%" or "500"), from config/risk.toml
    sip_months: int = 12
    sip_cost: float = 0.001


MARKET_DEFAULTS = {
    "nse_mirror": dict(open_utc="03:45", open_tz="Asia/Kolkata", open_local="09:15"),
    "real": dict(open_utc="03:45", open_tz="Asia/Kolkata", open_local="09:15"),
    # 09:30 New York: 14:30 UTC in winter, 13:30 UTC in summer
    "world_us": dict(open_utc="14:30", open_tz="America/New_York", open_local="09:30"),
    "world_crypto": dict(open_utc="00:00", open_tz="UTC", open_local="00:00", cost_round_trip=0.004,
                         whole_shares=False, watch_only=True, slots=5),
}


def config_for(market: str, start_cash: float | None = None, max_loss_text: str | None = None) -> PaperConfig:
    c = replace(PaperConfig(), **MARKET_DEFAULTS.get(market, {}))
    if start_cash:
        c = replace(c, start_cash=float(start_cash))
    if max_loss_text:
        c = replace(c, max_loss_text=str(max_loss_text))
    return c


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _ts(x) -> pd.Timestamp:
    t = pd.Timestamp(x)
    return t.tz_convert("UTC").tz_localize(None) if t.tzinfo else t


def open_time(day, cfg: PaperConfig) -> pd.Timestamp:
    """The session's opening time in UTC (no time zone attached). On the exchange's own clock when ``open_tz`` is set,
    so a summer-time shift moves it (New York opens at 13:30 UTC in summer, not 14:30)."""
    if cfg.open_tz and cfg.open_local:
        h, m = (int(v) for v in cfg.open_local.split(":"))
        t = (pd.Timestamp(day).normalize() + pd.Timedelta(hours=h, minutes=m)).tz_localize(cfg.open_tz)
        return t.tz_convert("UTC").tz_localize(None)
    h, m = (int(v) for v in cfg.open_utc.split(":"))
    return pd.Timestamp(day).normalize() + pd.Timedelta(hours=h, minutes=m)


def max_loss_amount(text: str | None, equity: float) -> float | None:
    if not text:
        return None
    t = str(text).strip().replace(",", "")
    try:
        v = float(t[:-1]) / 100 * equity if t.endswith("%") else float(t)
    except ValueError:
        return None
    return v if v > 0 else None


# ----------------------------------------------------------------------------------------------- state from ledger

def _events(ledger: Ledger, kind: str, account: str) -> list[dict]:
    return [e for e in ledger.events(kind) if e["payload"].get("account") == account]


def state(ledger: Ledger, account: str = TOOL) -> dict:
    """The account rebuilt from the ledger: start, orders, fills, closes (keyed by order hash) and cash."""
    st = _events(ledger, "paper_start", account)
    orders = _events(ledger, "paper_order", account)
    fills = {e["payload"]["order"]: e for e in _events(ledger, "paper_fill", account)}
    closes = {e["payload"]["order"]: e for e in _events(ledger, "paper_close", account)}
    start = st[0]["payload"] if st else None
    cash = float(start["start_cash"]) if start else 0.0
    for f in fills.values():
        if f["payload"]["status"] == "filled":
            cash -= float(f["payload"]["cost"])
    for c in closes.values():
        cash += float(c["payload"]["proceeds"])
    return {"start": start, "orders": orders, "fills": fills, "closes": closes, "cash": cash}


def _open_positions(stt: dict) -> list[dict]:
    out = []
    for o in stt["orders"]:
        f = stt["fills"].get(o["hash"])
        if f and f["payload"]["status"] == "filled" and o["hash"] not in stt["closes"]:
            out.append({**o["payload"], **f["payload"], "order": o["hash"]})
    return out


def _pending(stt: dict) -> list[dict]:
    return [o for o in stt["orders"] if o["hash"] not in stt["fills"]]


def _last_close(prices: pd.DataFrame, symbol: str, day) -> float | None:
    g = prices[(prices["symbol"] == symbol) & (prices["date"] <= pd.Timestamp(day))]
    return float(g.sort_values("date")["close"].iloc[-1]) if len(g) else None


def _equity(stt: dict, prices: pd.DataFrame, day) -> tuple[float, float]:
    """(account value, value of open positions) at the close of ``day``."""
    held = 0.0
    for p in _open_positions(stt):
        px = _last_close(prices, p["symbol"], day)
        held += float(p["shares"]) * (px if px is not None else float(p["price"]))
    return stt["cash"] + held, held


# ----------------------------------------------------------------------------------------------- the daily step

def signals_from_ranked(ranked: dict | None, cards: list[dict] | None, atr: dict, cfg: PaperConfig) -> list[dict]:
    """The day's names as signals with stop and target: from the card when there is one, else from ``atr``
    (symbol -> ATR on the signal day) around the ranked list's close."""
    if not ranked:
        return []
    by = {c["symbol"]: c for c in (cards or []) if c.get("decision_date") == ranked.get("decision_date")}
    out = []
    for r in (ranked.get("top") or [])[: cfg.slots]:
        sy, close = r["symbol"], float(r["close"])
        c = by.get(sy)
        if c and c.get("stop") and c.get("target"):
            stop, target, src = float(c["stop"]), float(c["target"]), "card"
        else:
            a = atr.get(sy)
            if a is None or not np.isfinite(a) or a <= 0:
                continue
            stop, target, src = close - cfg.stop_atr * a, close + cfg.target_atr * a, "atr"
        out.append({"symbol": sy, "rank": int(r.get("rank", len(out) + 1)), "signal_close": close,
                    "stop": round(stop, 6), "target": round(target, 6), "levels_from": src})
    return out


def _calendar(prices: pd.DataFrame) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(sorted(pd.unique(prices["date"])))


def _fill_pending(ledger: Ledger, stt: dict, prices: pd.DataFrame, cal: pd.DatetimeIndex, cfg: PaperConfig,
                  account: str) -> int:
    n, c = 0, cfg.cost_round_trip
    cash = stt["cash"]
    for o in sorted(_pending(stt), key=lambda e: e["seq"]):
        p = o["payload"]
        logged = _ts(o["ts"])
        later = [d for d in cal if d > pd.Timestamp(p["signal_date"]) and open_time(d, cfg) > logged]
        if not later:
            continue                     # the first open after the order has not happened yet
        d = later[0]
        bar = prices[(prices["symbol"] == p["symbol"]) & (prices["date"] == d)]
        base = {"account": account, "order": o["hash"], "symbol": p["symbol"], "fill_date": str(d.date()),
                "watch_only": bool(p.get("watch_only"))}
        if not len(bar) and d == cal[-1]:
            continue                     # the newest day may be only partly loaded: decide on the next run
        op = float(bar["open"].iloc[0]) if len(bar) else float("nan")
        why = None
        if not np.isfinite(op) or op <= 0:
            why = "no price at the open that day"
        elif op <= p["stop"]:
            why = "opened at or below the stop"
        elif op >= p["target"]:
            why = "opened at or above the target"
        if why is None:
            price = op * (1 + c / 2)
            budget = min(float(p["budget"]), cash)
            shares = budget / price
            ml = p.get("max_loss")
            if ml:
                per = price - float(p["stop"]) * (1 - c / 2)
                shares = min(shares, float(ml) / per)
            if cfg.whole_shares:
                shares = math.floor(shares + 1e-9)
            if shares <= 0:
                why = "budget too small for one share at that price"
        if why is not None:
            ledger.append("paper_fill", {**base, "status": "not_filled", "reason": why, "open": op})
        else:
            cost = shares * price
            cash -= cost
            ledger.append("paper_fill", {**base, "status": "filled", "open": op, "price": price, "shares": shares,
                                         "cost": cost, "stop": p["stop"], "target": p["target"]})
        n += 1
    return n


def exit_for(bars: pd.DataFrame, fill_date, stop: float, target: float, exit_day) -> tuple | None:
    """(date, price before costs, reason) of the exit, or None while the position is still open. ``bars``: the
    name's daily bars from the fill day on, sorted. ``exit_day``: the session of the time exit (its open)."""
    fd = pd.Timestamp(fill_date)
    for _, b in bars.iterrows():
        d = pd.Timestamp(b["date"])
        if exit_day is not None and d >= exit_day:
            return d, float(b["open"]), "time"
        if d > fd:                        # a gap through a level exits at the open
            if b["open"] <= stop:
                return d, float(b["open"]), "stop"
            if b["open"] >= target:
                return d, float(b["open"]), "target"
        if b["low"] <= stop:              # both touched in one day: assume the stop (cautious)
            return d, float(stop), "stop"
        if b["high"] >= target:
            return d, float(target), "target"
    return None


def _close_positions(ledger: Ledger, stt: dict, prices: pd.DataFrame, cal: pd.DatetimeIndex, cfg: PaperConfig,
                     account: str, day) -> int:
    n, c = 0, cfg.cost_round_trip
    for p in _open_positions(stt):
        fd = pd.Timestamp(p["fill_date"])
        i = int(cal.searchsorted(fd))
        exit_day = cal[i + cfg.hold_days] if i + cfg.hold_days < len(cal) else None
        bars = prices[(prices["symbol"] == p["symbol"]) & (prices["date"] >= fd)
                      & (prices["date"] <= pd.Timestamp(day))].sort_values("date")
        ex = exit_for(bars, fd, float(p["stop"]), float(p["target"]), exit_day)
        if ex is None and exit_day is not None and pd.Timestamp(day) >= exit_day and len(bars):
            last = bars.iloc[-1]          # stopped trading before the time exit: out at its last close
            ex = (pd.Timestamp(last["date"]), float(last["close"]), "last price (stopped trading)")
        if ex is None:
            continue
        d, px, why = ex
        proceeds = float(p["shares"]) * px * (1 - c / 2)
        ledger.append("paper_close", {
            "account": account, "order": p["order"], "symbol": p["symbol"], "fill_date": p["fill_date"],
            "exit_date": str(d.date()), "exit_price": px, "reason": why, "shares": p["shares"],
            "proceeds": proceeds, "pnl": proceeds - float(p["cost"]), "ret_net": proceeds / float(p["cost"]) - 1,
            "sessions_held": int(cal.searchsorted(d) - i), "watch_only": bool(p.get("watch_only"))})
        n += 1
    return n


def _log_orders(ledger: Ledger, stt: dict, prices: pd.DataFrame, signals: list[dict], day, cfg: PaperConfig,
                  account: str, market: str, future_known: bool = False, model_id: str | None = None) -> int:
    ds = str(pd.Timestamp(day).date())
    if any(o["payload"]["signal_date"] == ds for o in stt["orders"]):
        return 0                                         # this day was already run: no second set of orders
    if future_known and signals:
        raise ValueError(f"prices after {ds} are already known: refusing to log orders for {ds} (look-ahead)")
    held = {p["symbol"] for p in _open_positions(stt)} | {o["payload"]["symbol"] for o in _pending(stt)}
    free = cfg.slots - len(held)
    if free <= 0:
        return 0
    equity, _ = _equity(stt, prices, day)
    reserved = sum(float(o["payload"]["budget"]) for o in _pending(stt))
    cash = stt["cash"] - reserved
    ml = max_loss_amount(cfg.max_loss_text, equity)
    n = 0
    for sg in signals:
        if n >= free or sg["symbol"] in held:
            continue
        budget = min(equity / cfg.slots, cash)
        if budget <= 0:
            break
        ledger.append("paper_order", {
            "account": account, "market": market, "signal_date": ds, "symbol": sg["symbol"], "side": "buy",
            "budget": budget, "stop": sg["stop"], "target": sg["target"], "levels_from": sg.get("levels_from"),
            "rank": sg.get("rank"), "signal_close": sg.get("signal_close"), "hold_days": cfg.hold_days,
            "max_loss": ml, "cost_round_trip": cfg.cost_round_trip, "watch_only": cfg.watch_only,
            "fill_rule": "first open after this line was logged, after the signal day",
            "result_known": False, **({"model_id": model_id} if model_id else {}), "disclaimer": DISCLAIMER},
            ts=_now())
        cash -= budget
        held.add(sg["symbol"])
        n += 1
    return n


def ensure_start(ledger: Ledger, day, cfg: PaperConfig, market: str, account: str = TOOL,
                 model_id: str | None = None) -> dict:
    st = _events(ledger, "paper_start", account)
    if st:
        return st[0]["payload"]
    p = {"account": account, "market": market, "start_date": str(pd.Timestamp(day).date()),
         "start_cash": cfg.start_cash, "config": asdict(cfg), "watch_only": cfg.watch_only,
         "note": "Pretend money only. No broker, no real orders.", "disclaimer": DISCLAIMER}
    if model_id:
        p["model_id"] = model_id
    ledger.append("paper_start", p)
    return p


def run_day(ledger: Ledger, prices: pd.DataFrame, signals: list[dict], day, cfg: PaperConfig, market: str,
            index: pd.DataFrame | None = None, account: str = TOOL, model_id: str | None = None) -> dict:
    """One daily step of the pretend account (fills, exits, new orders, the index SIP), then its summary.
    ``account`` names the account in the ledger: ``tool`` for the current model's original account, another name
    (``model:<id>``) for a challenger running beside it; ``model_id`` is written on its start and order lines. The
    index SIP runs with the ``tool`` account only."""
    prices = prices.assign(date=pd.to_datetime(prices["date"]))
    future_known = bool((prices["date"] > pd.Timestamp(day)).any())
    prices = prices[prices["date"] <= pd.Timestamp(day)]
    cal = _calendar(prices)
    if not signals and not _events(ledger, "paper_start", account):
        return {"started": False, "as_of": str(pd.Timestamp(day).date()), "watch_only": cfg.watch_only,
                "today": {"orders": 0, "fills": 0, "closes": 0, "sip_buys": 0}, "disclaimer": DISCLAIMER}
    ensure_start(ledger, day, cfg, market, account, model_id)
    stt = state(ledger, account)
    filled = _fill_pending(ledger, stt, prices, cal, cfg, account)
    stt = state(ledger, account)
    closed = _close_positions(ledger, stt, prices, cal, cfg, account, day)
    stt = state(ledger, account)
    placed = _log_orders(ledger, stt, prices, signals, day, cfg, account, market, future_known, model_id)
    sip_buys = 0
    if account == TOOL and index is not None and len(index) and not cfg.watch_only:
        sip_buys = sip_step(ledger, index, day, cfg, market)
    out = summary(ledger, prices, day, cfg, index if account == TOOL else None, account)
    out.update({"today": {"orders": placed, "fills": filled, "closes": closed, "sip_buys": sip_buys}})
    return out


# ----------------------------------------------------------------------------------------------- index SIP

def _index_series(index: pd.DataFrame, day) -> pd.Series:
    ix = index.assign(date=pd.to_datetime(index["date"])).sort_values("date")
    ix = ix[(ix["date"] <= pd.Timestamp(day)) & (ix["close"] > 0)]
    return pd.Series(ix["close"].to_numpy(float), index=ix["date"]).groupby(level=0).last()


def sip_step(ledger: Ledger, index: pd.DataFrame, day, cfg: PaperConfig, market: str) -> int:
    """Monthly buys of the index SIP account: start_cash / sip_months on the first session of each month after the
    start day (the first buy on the first session after it), at that day's close, 0.1% cost."""
    tool = _events(ledger, "paper_start", TOOL)
    if not tool:
        return 0
    start = pd.Timestamp(tool[0]["payload"]["start_date"])
    sp = ensure_start(ledger, start, replace(cfg, start_cash=float(tool[0]["payload"]["start_cash"]),
                                             watch_only=False), market, SIP)
    # the money and the months the SIP account started with, not today's setting (changing paper_start_cash
    # later must not make it spend money it never had)
    sip_cash = float(sp["start_cash"])
    sip_months = int((sp.get("config") or {}).get("sip_months") or cfg.sip_months)
    px = _index_series(index, day)
    px = px[px.index > start]
    if px.empty:
        return 0
    done = {e["payload"]["month"] for e in _events(ledger, "paper_sip", SIP)}
    monthly = sip_cash / sip_months
    n = 0
    for d, close in px.groupby(px.index.to_period("M")).head(1).items():
        m = str(d.to_period("M"))
        if m in done or len(done) >= sip_months:
            continue
        units = monthly * (1 - cfg.sip_cost) / close
        ledger.append("paper_sip", {"account": SIP, "market": market, "month": m, "date": str(d.date()),
                                    "amount": monthly, "index_close": float(close), "units": units,
                                    "cost": monthly * cfg.sip_cost})
        done.add(m)
        n += 1
    return n


# ----------------------------------------------------------------------------------------------- summary

def summary(ledger: Ledger, prices: pd.DataFrame, day, cfg: PaperConfig, index: pd.DataFrame | None = None,
            account: str = TOOL) -> dict:
    stt = state(ledger, account)
    start = stt["start"]
    if not start:
        return {"started": False}
    equity, held = _equity(stt, prices, day)
    closes = [c["payload"] for c in stt["closes"].values()]
    rets = [c["ret_net"] for c in closes]
    opens = []
    for p in _open_positions(stt):
        px = _last_close(prices, p["symbol"], day)
        opens.append({"symbol": p["symbol"], "fill_date": p["fill_date"], "entry": p["price"], "shares": p["shares"],
                      "stop": p["stop"], "target": p["target"], "last": px,
                      "ret_so_far": None if px is None else px * (1 - cfg.cost_round_trip / 2) / p["price"] - 1})
    pend = [{"symbol": o["payload"]["symbol"], "signal_date": o["payload"]["signal_date"],
             "stop": o["payload"]["stop"], "target": o["payload"]["target"], "budget": o["payload"]["budget"]}
            for o in _pending(stt)]
    n = len(closes)
    tool = {"start_date": start["start_date"], "start_cash": start["start_cash"], "value": equity,
            "cash": stt["cash"], "in_positions": held, "return": equity / start["start_cash"] - 1,
            "closed": n, "open": len(opens), "pending": len(pend),
            "win_rate": float(np.mean([r > 0 for r in rets])) if rets else None,
            "avg_ret_net": float(np.mean(rets)) if rets else None,
            "exits": {k: sum(1 for c in closes if c["reason"].startswith(k)) for k in ("stop", "target", "time", "last")},
            "positions": opens, "pending_orders": pend,
            "recent_closes": sorted(closes, key=lambda c: c["exit_date"])[-10:]}
    out = {"started": True, "as_of": str(pd.Timestamp(day).date()), "watch_only": cfg.watch_only,
           "cost_round_trip": cfg.cost_round_trip, "slots": cfg.slots, "hold_days": cfg.hold_days,
           "max_loss_text": cfg.max_loss_text, "tool": tool, "sip": None, "index": None,
           "verdict": TOO_EARLY if n < MIN_CLOSED else f"{n} trades closed: a first look, not proof.",
           "too_early": n < MIN_CLOSED, "min_closed": MIN_CLOSED, "disclaimer": DISCLAIMER}
    if index is not None and len(index) and not cfg.watch_only:
        px = _index_series(index, day)
        start_d = pd.Timestamp(start["start_date"])
        buys = [e["payload"] for e in _events(ledger, "paper_sip", SIP)]
        last = float(px.iloc[-1]) if len(px) else None
        if last is not None:
            invested = sum(b["amount"] for b in buys)
            units = sum(b["units"] for b in buys)
            val = units * last + (start["start_cash"] - invested)
            out["sip"] = {"start_date": start["start_date"], "start_cash": start["start_cash"], "months_bought": len(buys),
                          "put_in": invested, "waiting_cash": start["start_cash"] - invested, "value": val,
                          "return": val / start["start_cash"] - 1,
                          "monthly": start["start_cash"] / int((start.get("config") or {}).get("sip_months")
                                                               or cfg.sip_months)}
            base = px[px.index >= start_d]
            if len(base):
                v = start["start_cash"] * (1 - cfg.sip_cost) * last / float(base.iloc[0])
                out["index"] = {"start_date": str(base.index[0].date()), "value": v,
                                "return": v / start["start_cash"] - 1}
    return out

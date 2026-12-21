"""One self-contained, phone-friendly HTML page: today's signal cards, the ranked top 10, the live paper-trade record
and an honest backtest scoreboard, with one tab per market (India, US).

`ce page` writes reports/today.html from the latest nightly cards and the latest backtest reports. The nightly job
calls it too, so the page is rebuilt every trading day. No server and no outside data at view time.

Research only. Not investment advice.
"""
from __future__ import annotations

import html
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ce.config import DISCLAIMER


def _num(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if np.isfinite(x) else None


def scoreboard(rep: dict | None) -> dict | None:
    if not rep:
        return None
    lv = rep.get("levels", {})
    pf = (rep.get("portfolio") or {}).get("HIGH") or {}
    curve = pf.get("curve") or []
    step = max(1, len(curve) // 160)
    curve = [c for i, c in enumerate(curve) if i % step == 0 or i == len(curve) - 1]
    cal = (rep.get("calibration") or {}).get("table") or []
    gate = rep.get("gate") or {}
    return {
        "period": rep.get("period"), "source": rep.get("source"),
        "high": {k: _num((lv.get("HIGH") or {}).get(k)) for k in ("n", "hit_rate", "avg_R", "avg_ret_net", "avg_hold_days")},
        "low": {k: _num((lv.get("LOW") or {}).get(k)) for k in ("n", "hit_rate", "avg_R", "avg_ret_net")},
        "none": {k: _num((lv.get("NO TRADE") or {}).get(k)) for k in ("n", "hit_rate", "avg_R")},
        "high_ci": (lv.get("HIGH") or {}).get("hit_ci"),
        "ece": _num((rep.get("calibration") or {}).get("ece_pp")),
        "calib": [{"p": _num(r["mean_pred"]), "h": _num(r["hit_rate"]), "n": int(r["n"])} for r in cal],
        "pf": {k: _num(pf.get(k)) for k in ("total_return", "cagr", "max_dd", "trades", "hit_rate", "bench_total_return",
                                            "bench_cagr", "bench_max_dd")},
        "curve": [[str(c[0]), _num(c[1]), _num(c[2])] for c in curve],
        "gate": {k: v for k, v in (gate.get("v1.0") or {}).items()},
        "gate_pass": bool(gate.get("v1.0_pass")),
        "gate11": {k: v for k, v in (gate.get("v1.1") or {}).items()},
        "gate11_pass": bool(gate.get("v1.1_pass")),
        "cost": _num((rep.get("settings") or {}).get("cost_round_trip")),
        "breakeven": _num(np.nanmedian([f.get("breakeven", np.nan) for f in rep.get("folds", [])])) if rep.get("folds") else None,
    }


def payload(cards: pd.DataFrame | list | None, rep: dict | None, as_of: str | None, source: str = "",
            note: str = "") -> dict:
    if isinstance(cards, pd.DataFrame):
        cards = cards.to_dict("records")
    keep = ("symbol", "level", "odds", "entry_zone", "stop", "target", "holding_days", "why", "checks_agree",
            "checks_active", "results_due_soon", "vix_pause", "close", "range_20d_80pct", "model_trained_until")
    order = {"HIGH": 0, "LOW": 1, "NO TRADE": 2}
    cs = [{k: c.get(k) for k in keep} for c in (cards or [])]
    cs.sort(key=lambda c: (order.get(c.get("level"), 3), -(c.get("odds") or 0)))
    return {"as_of": as_of, "source": source, "note": note, "disclaimer": DISCLAIMER, "cards": cs,
            "score": scoreboard(rep)}


def page(markets: list[dict], built: str | None = None) -> dict:
    """The whole page: one entry per market (each made by ``payload`` plus its name, currency, ranked list and paper
    record). ``built``: the date the page was made, so the page can say how old the prices are."""
    import datetime as _dt

    return {"markets": markets, "disclaimer": DISCLAIMER, "built": built or str(_dt.date.today())}


def render(data: dict) -> str:
    if "markets" not in data:  # a single-market payload (older callers)
        data = page([data])
    blob = json.dumps(data, default=str).replace("</", "<\\/")
    return TEMPLATE.replace("__DATA__", blob).replace("__DISCLAIMER__", html.escape(DISCLAIMER))


def write(data: dict, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render(data), encoding="utf-8")
    return path


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Daily stock signals (paper trading)</title>
<meta name="claude:search" content="A phone-friendly daily page of research signals for large Indian and US stocks, one tab per market. Each shortlisted stock is marked HIGH, LOW or NO TRADE with an entry zone for the next open, a stop, a target, odds and a plain reason. Below are the ranked top 10 for the next 20 trading days, the live paper-trade record so far, and a scoreboard of how the same rules did when tested blind on past prices. It reads like a clean timetable or a stock screener results page.">
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Archivo:wdth,wght@100..125,400..800&display=swap" rel="stylesheet">
<style>
:root{color-scheme:light dark;--bg:light-dark(#fff,#0e0e0e);--ink:light-dark(#0b0b0b,#f2f2f2);--mut:light-dark(#5c5c5c,#a8a8a8);--line:light-dark(#0b0b0b,#f2f2f2);--soft:light-dark(#f1f1f1,#1c1c1c);--red:light-dark(#e4002b,#ff3b5c);--grey:light-dark(#c9c9c9,#3a3a3a)}
:root[data-theme=light]{color-scheme:light}:root[data-theme=dark]{color-scheme:dark}
*{box-sizing:border-box;min-width:0}
html{scroll-padding-top:72px}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 Archivo,"Helvetica Neue",Arial,sans-serif;overflow-x:clip}
.band{padding-block:clamp(24px,4vw,56px);padding-left:max(5vw,16px,env(safe-area-inset-left,0px));padding-right:max(5vw,16px,env(safe-area-inset-right,0px))}
.wrap{max-width:1240px;margin:0 auto}
h1,h2,h3{font-stretch:112%;font-weight:800;line-height:1.05;margin:0}
h1{font-size:clamp(34px,6vw,52px);border-top:8px solid var(--line);padding-top:14px}
h2{font-size:clamp(26px,4vw,38px);border-top:6px solid var(--line);padding-top:12px;margin-bottom:18px}
p{max-width:68ch;margin:.5em 0}
.mut{color:var(--mut)}
.small{font-size:14px}
.warn{border-left:6px solid var(--red);padding:10px 14px;background:var(--soft);margin:16px 0;max-width:72ch}
.tally{display:flex;flex-wrap:wrap;gap:10px 28px;margin:18px 0 6px}
.tally b{font-stretch:112%;font-size:clamp(38px,7vw,64px);line-height:1;display:block}
.tally span{font-size:14px;color:var(--mut)}
.chips{display:flex;flex-wrap:wrap;gap:8px;margin:18px 0}
.chips button{font:600 16px Archivo,Arial,sans-serif;min-height:44px;padding:0 16px;border:2px solid var(--line);background:var(--bg);color:var(--ink);cursor:pointer}
.chips button[aria-pressed=true]{background:var(--ink);color:var(--bg)}
button:focus-visible,a:focus-visible{outline:3px solid var(--red);outline-offset:2px}
.cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,330px),1fr));gap:16px}
.card{border-top:4px solid var(--line);padding:12px 0 6px}
.card.HIGH{border-top-color:var(--red)}
.top{display:flex;justify-content:space-between;align-items:baseline;gap:10px;flex-wrap:wrap}
.sym{font-stretch:112%;font-weight:800;font-size:26px}
.badge{font-weight:800;font-size:14px;padding:4px 10px;border:2px solid var(--line)}
.badge.HIGH{background:var(--red);border-color:var(--red);color:#fff}
.badge.LOW{background:var(--ink);color:var(--bg)}
.badge.NO{color:var(--mut);border-color:var(--grey)}
.odds{margin:8px 0}
.odds .bar{height:10px;background:var(--soft);position:relative;margin-top:4px}
.odds .bar i{position:absolute;inset:0 auto 0 0;background:var(--ink)}
.odds .bar u{position:absolute;top:-4px;bottom:-4px;width:2px;background:var(--red)}
.lv{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px;margin:10px 0}
.lv div{background:var(--soft);padding:8px}
.lv span{display:block;font-size:13px;color:var(--mut)}
.lv b{font-size:17px}
.why{font-size:15px}
.flag{color:var(--red);font-weight:600;font-size:14px}
.big{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,180px),1fr));gap:18px 28px;margin:10px 0 24px}
.big b{font-stretch:112%;font-weight:800;font-size:clamp(36px,6vw,56px);line-height:1;display:block}
.big span{font-size:14px;color:var(--mut);display:block;margin-top:6px}
.big .bad b{color:var(--red)}
.cols{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr));gap:28px}
.gate li{list-style:none;padding:8px 0;border-bottom:1px solid var(--grey);display:flex;gap:10px}
.gate{padding:0;margin:0}
.gate b{min-width:3.4em}
.ok{color:var(--ink)}.no{color:var(--red)}
.cal div{display:grid;grid-template-columns:5.5em minmax(0,1fr);gap:8px;align-items:center;margin:6px 0;font-size:14px}
.cal .b{position:relative;height:18px;background:var(--soft)}
.cal .b i{position:absolute;inset:0 auto 0 0;background:var(--ink)}
.cal .b u{position:absolute;top:-3px;bottom:-3px;width:3px;background:var(--red)}
svg{display:block;width:100%;height:240px}
.key{font-size:14px;color:var(--mut)}.key i{display:inline-block;width:18px;height:3px;vertical-align:middle;margin-right:6px}
dl{display:grid;grid-template-columns:minmax(0,10em) minmax(0,1fr);gap:8px 18px;max-width:900px}
dt{font-weight:700}dd{margin:0}
@media(max-width:600px){dl{grid-template-columns:minmax(0,1fr)}dd{margin-bottom:8px}}
footer{border-top:8px solid var(--line)}
.empty{background:var(--soft);padding:18px;max-width:72ch}
.tabs{display:flex;flex-wrap:wrap;gap:8px;margin:18px 0 4px}
.tabs button{font:800 18px Archivo,Arial,sans-serif;font-stretch:112%;min-height:48px;padding:0 18px;border:3px solid var(--line);background:var(--bg);color:var(--ink);cursor:pointer}
.tabs button[aria-selected=true]{background:var(--ink);color:var(--bg)}
table{border-collapse:collapse;width:100%;max-width:900px;font-size:15px}
th,td{text-align:left;padding:8px 6px;border-bottom:1px solid var(--grey);vertical-align:top}
th{font-size:13px;color:var(--mut);font-weight:600;border-bottom:2px solid var(--line)}
td.n,th.n{text-align:right;font-variant-numeric:tabular-nums}
.tablewrap{overflow-x:auto}
.stale{border-left:6px solid var(--red);padding:10px 14px;background:var(--soft);margin:12px 0;max-width:72ch;font-weight:600}
</style></head><body>

<header class="band"><div class="wrap">
<h1 id="hd">Today's signals</h1>
<div class="tabs" role="tablist" aria-label="Market" id="tabs"></div>
<p id="sub" class="mut"></p>
<div id="stale"></div>
<div class="tally" id="tally"></div>
<p class="warn"><strong>Paper trading only.</strong> These are research odds, not advice and not a promise. Many will lose. __DISCLAIMER__</p>
</div></header>
<main>
<section class="band" id="today"><div class="wrap">
<h2>Shortlist for the next trading day</h2>
<p class="small mut">The 15 stocks the model rates highest today, each checked again by independent tests. Most days most of them are "No trade".</p>
<div class="chips" role="group" aria-label="Show">
<button id="f-all" data-f="all" aria-pressed="true">All</button>
<button id="f-HIGH" data-f="HIGH" aria-pressed="false">HIGH</button>
<button id="f-LOW" data-f="LOW" aria-pressed="false">LOW</button>
<button id="f-NO" data-f="NO TRADE" aria-pressed="false">No trade</button>
</div>
<div class="cards" id="cards"></div>
</div></section>
<section class="band" id="ranked"><div class="wrap">
<h2>Top 10 to hold for the next 20 trading days</h2>
<p class="small mut" id="ranked-sub"></p>
<div class="tablewrap" id="ranked-table"></div>
<p class="small mut" id="ranked-test"></p>
</div></section>
<section class="band" id="paper"><div class="wrap">
<h2>Paper-trade record so far</h2>
<p class="small mut">Every signal above is written to a tamper-evident log before anyone knows how it ends, then scored on real prices once its 20 trading days are over. No real money.</p>
<div class="big" id="paper-big"></div>
<p id="paper-note"></p>
</div></section>
<section class="band" id="score"><div class="wrap">
<h2>How it did when tested on past prices</h2>
<p id="score-sub" class="mut"></p>
<div class="big" id="big"></div>
<div class="cols">
<div><h3 id="eq-h">Strategy against the index</h3><p class="key"><i style="background:var(--red)"></i>Paper portfolio of HIGH signals <i style="background:var(--mut);margin-left:12px"></i><span id="eq-bench">Index</span></p><svg id="eq" role="img" aria-label="Growth of the paper portfolio against the index"></svg></div>
<div><h3>Does "38 in 100" mean 38 in 100?</h3><p class="small mut">Each row groups past signals by the odds the tool gave. Black is how often they really hit the target; the red tick is the odds promised. Close together means the odds can be trusted.</p><div class="cal" id="cal"></div></div>
</div>
<h3 style="margin-top:28px">The pass mark it must beat before anyone relies on it</h3>
<ul class="gate" id="gate"></ul>
</div></section>
<section class="band"><div class="wrap">
<h2>Words on this page</h2>
<dl>
<dt>HIGH</dt><dd>The strongest setups: good odds and most checks agree. Still a bet, not a sure thing.</dd>
<dt>LOW</dt><dd>Odds just above what is needed to break even. Weaker; many traders would skip these.</dd>
<dt>No trade</dt><dd>Nothing worth doing in this stock today.</dd>
<dt>Entry</dt><dd>The paper trade starts at the next session's opening price, only if that price is inside the entry zone. Skip it if the stock opens outside.</dd>
<dt>Stop</dt><dd>Sell if the price falls to here. Each loss is kept to about one stop's distance.</dd>
<dt>Target</dt><dd>Sell if the price rises to here. It is twice as far as the stop, so one win pays for about two losses.</dd>
<dt>Odds</dt><dd>Out of 100 similar past setups, how many reached the target before the stop within 20 trading days.</dd>
<dt>Break-even</dt><dd>Because wins are bigger than losses, odds of about 1 in 3 is roughly break-even after costs. Odds above that are what make a signal worth a look.</dd>
<dt>R</dt><dd>Result measured in stop distances: +2R is a full win, -1R a full loss, after costs.</dd>
<dt>Top 10</dt><dd>A different, slower idea: hold the 10 best-ranked stocks in equal amounts for 20 trading days, then rank again. No stop or target.</dd>
<dt>Checks agree</dt><dd>Independent checks (price-path simulation, similar past charts, delivery and volume buying, market and sector trend) that each vote for or against.</dd>
<dt>Tested blind</dt><dd>Every past result shown was made only with data available before that day, then scored later. The last 12 months are locked away for one final check.</dd>
</dl>
</div></section>
</main>
<footer class="band"><div class="wrap"><p class="small mut" id="src"></p><p class="small">__DISCLAIMER__ Not registered with SEBI or the SEC as research or advice.</p></div></footer>
<script type="application/json" id="data">__DATA__</script>
<script>
{
const ALL=JSON.parse(document.getElementById('data').textContent);
const MK=ALL.markets||[];
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const pct=(x,d=0)=>x==null?'n/a':(x*100).toFixed(d)+'%';
const spct=(x,d=1)=>x==null?'n/a':(x>0?'+':'')+(x*100).toFixed(d)+'%';
const day=s=>{if(!s)return'';const[y,m,d]=String(s).slice(0,10).split('-').map(Number);return new Date(y,m-1,d).toLocaleDateString('en-GB',{weekday:'short',day:'numeric',month:'short',year:'numeric'})};
const ddiff=(a,b)=>{if(!a||!b)return null;const f=s=>{const[y,m,d]=String(s).slice(0,10).split('-').map(Number);return Date.UTC(y,m-1,d)};return Math.round((f(b)-f(a))/864e5)};
let D=MK[0]||{},F='all';
const money=x=>x==null?'n/a':(D.currency||'')+Number(x).toLocaleString(D.locale||'en-US',{minimumFractionDigits:2,maximumFractionDigits:2});
const big=v=>D.currency==='₹'?'₹'+(v/1e5).toFixed(1)+'L':(D.currency||'')+(v/1e6).toFixed(2)+'M';
const tabs=document.getElementById('tabs');
tabs.innerHTML=MK.map((m,i)=>`<button role="tab" data-i="${i}" aria-selected="${i===0}">${esc(m.name||m.key)}</button>`).join('');
if(MK.length<2)tabs.hidden=true;
const card=c=>{
 const S=D.score||{},be=S.breakeven||0.34;
 const lv=c.level||'NO TRADE',cls=lv==='NO TRADE'?'NO':lv,o=c.odds??0,mid=c.entry_zone?(c.entry_zone[0]+c.entry_zone[1])/2:null;
 const dist=v=>mid&&v?` <span class="mut small">(${((v/mid-1)*100).toFixed(1)}%)</span>`:'';
 const flags=[c.results_due_soon?'Results are due within days, so this is held back.':'',c.vix_pause?'The market is unusually jumpy, so new trades are paused.':''].filter(Boolean);
 return `<article class="card ${esc(lv==='HIGH'?'HIGH':'')}"><div class="top"><span class="sym">${esc(c.symbol)}</span><span class="badge ${esc(cls)}">${esc(lv)}</span></div>
 <div class="odds"><b>${Math.round(o*100)} in 100</b> <span class="mut small">chance to reach the target first (break-even is about ${Math.round(be*100)})</span><div class="bar"><i style="width:${Math.min(100,o*100)}%"></i><u style="left:${be*100}%"></u></div></div>
 <div class="lv"><div><span>Entry at next open, if within</span><b>${c.entry_zone?money(c.entry_zone[0])+' to '+money(c.entry_zone[1]):'n/a'}</b></div><div><span>Stop</span><b>${money(c.stop)}</b>${dist(c.stop)}</div><div><span>Target</span><b>${money(c.target)}</b>${dist(c.target)}</div></div>
 <p class="why">${esc(c.why)} <span class="mut small">${c.checks_agree??0} of ${c.checks_active??0} checks agree. Last close ${money(c.close)}. Expected hold: ${esc(String(c.holding_days||'up to 20 trading days').replace(/(\d+)-(\d+)/,'$1 to $2'))}.</span></p>
 ${flags.map(f=>`<p class="flag">${esc(f)}</p>`).join('')}</article>`};
const drawCards=()=>{const cards=D.cards||[],list=cards.filter(c=>F==='all'||c.level===F);
 document.getElementById('cards').innerHTML=list.length?list.map(card).join(''):`<div class="empty">${F==='all'?'No stocks made the shortlist today.':'No '+esc(F==='NO TRADE'?'no-trade':F)+' signals today. That is normal: the tool only speaks up when the odds are clearly good.'}</div>`};
for(const b of document.querySelectorAll('.chips button'))b.addEventListener('click',()=>{F=b.dataset.f;for(const x of document.querySelectorAll('.chips button'))x.setAttribute('aria-pressed',x===b);drawCards()});
const drawRanked=()=>{
 const R=D.ranked,el=document.getElementById('ranked-table');
 if(!R||!(R.top||[]).length){el.innerHTML='<p class="empty">No ranked list yet.</p>';document.getElementById('ranked-sub').textContent='';document.getElementById('ranked-test').textContent='';return}
 document.getElementById('ranked-sub').textContent=`Ranked at the close of ${day(R.decision_date)} by blending the model's expected 20-day move with each stock's 12-month price trend (skipping the last month). Paper plan: buy all 10 in equal amounts at the next open, hold ${R.hold_days} trading days, then rank again. No stop or target.`;
 el.innerHTML=`<table><thead><tr><th class="n">#</th><th>Stock</th><th class="n">Last close</th><th class="n">Model's expected 20-day move</th><th class="n">12-month trend</th></tr></thead><tbody>${R.top.map(r=>`<tr><td class="n">${r.rank}</td><td><b>${esc(r.symbol)}</b></td><td class="n">${money(r.close)}</td><td class="n">${spct(r.exp_move_20d)}</td><td class="n">${spct(r.mom_12_1,0)}</td></tr>`).join('')}</tbody></table>`;
 const T=D.rank_test;
 document.getElementById('ranked-test').textContent=T?`Tested on past prices (${day(T.start)} to ${day(T.end)}, after costs${T.same_rule?'':', ranking by the model alone, before the trend blend was added'}): a top-10 list made ${pct(T.cagr,1)} a year (worst fall ${pct(T.max_dd,0)}), against ${pct(T.basket_cagr,1)} a year for holding every stock in the pool equally. `+(T.t==null?'':Math.abs(T.t)<2?`That gap is within what luck alone can produce (t = ${T.t.toFixed(1)}).`:`That gap is bigger than luck usually gives (t = ${T.t.toFixed(1)}), but read the caveats before trusting it.`):'';
};
const drawPaper=()=>{
 const P=D.paper,el=document.getElementById('paper-big');
 if(!P){el.innerHTML='';document.getElementById('paper-note').textContent='No paper record yet.';return}
 const T=P.trades||{},H=(P.levels||{}).HIGH||{},L=(P.levels||{}).LOW||{},N=(P.levels||{})['NO TRADE']||{},K=P.ranked||{};
 const items=[[String(T.resolved??0),'paper trades (HIGH or LOW) finished so far'],
  [T.resolved?pct(T.hit_rate):'n/a','of finished paper trades hit the target first'],
  [T.resolved?(T.avg_R>0?'+':'')+T.avg_R.toFixed(2)+'R':'n/a','average result per finished paper trade, after costs'],
  [String(T.open??0),`paper trades still open (${H.open??0} HIGH, ${L.open??0} LOW)`],
  [String(K.resolved??0)+' of '+String(K.logged??0),'daily top-10 lists finished their 20 days'+(K.avg_excess!=null?`; on average ${spct(K.avg_excess)} against all stocks`:'')]];
 el.innerHTML=items.map(([v,l])=>`<div><b>${esc(v)}</b><span>${esc(l)}</span></div>`).join('');
 const due=[H.first_due,L.first_due,N.first_due].filter(Boolean).sort()[0];
 document.getElementById('paper-note').textContent=P.note+(due?` The first open signal can be scored around ${day(due)}, once the data reaches that date.`:'')+` ${P.predictions} signals logged in all (${N.logged??0} of them "No trade", which are scored too as a yardstick).`
  +(P.left_out_for_data_holes?` ${P.left_out_for_data_holes} finished signals are left out because their 20 days span a hole in the price data.`:'')
  +(P.opened_outside_zone?` ${P.opened_outside_zone} opened outside their entry zone; they still count, as in the backtest.`:'');
};
const drawScore=()=>{
 const S=D.score,sec=document.getElementById('score');
 for(const id of['big','cal','gate'])document.getElementById(id).innerHTML='';
 document.getElementById('eq').innerHTML='';
 const be=(S||{}).breakeven||0.34;
 document.getElementById('eq-h').textContent='Strategy against the '+(D.bench||'index');
 document.getElementById('eq-bench').textContent=D.bench||'Index';
 if(!S){document.getElementById('score-sub').textContent='No backtest yet for this market.';return}
 const h=S.high||{},p=S.pf||{};
 document.getElementById('score-sub').textContent=`Real daily prices, ${day(S.period?.[0])} to ${day(S.period?.[1])}, after ${pct(S.cost,1)} costs per round trip. Each result was made without seeing the future.`;
 const items=[[pct(h.hit_rate),`of ${h.n??0} HIGH signals hit the target first`,(h.hit_rate??0)<be],
  [(h.avg_R==null?'n/a':(h.avg_R>0?'+':'')+h.avg_R.toFixed(2)+'R'),'average result per HIGH signal (1R = one stop distance)',(h.avg_R??0)<=0],
  [pct(p.cagr,1),`a year for the paper portfolio, against ${pct(p.bench_cagr,1)} for the ${D.bench||'index'}`,(p.cagr??0)<=(p.bench_cagr??0)],
  [pct(p.max_dd,0),`worst fall from a peak, against ${pct(p.bench_max_dd,0)} for the ${D.bench||'index'}`,false],
  [(S.ece==null?'n/a':S.ece.toFixed(1)+' pts'),'average gap between promised and real odds',(S.ece??99)>=5]];
 document.getElementById('big').innerHTML=items.map(([v,l,bad])=>`<div class="${bad?'bad':''}"><b>${esc(v)}</b><span>${esc(l)}</span></div>`).join('');
 document.getElementById('cal').innerHTML=(S.calib||[]).map(r=>`<div><span>${Math.round((r.p??0)*100)} in 100</span><span class="b" title="${r.n} signals"><i style="width:${(r.h??0)*100}%"></i><u style="left:${(r.p??0)*100}%"></u></span></div>`).join('');
 const G={"hit_rate_high>=55%":"HIGH signals hit the target at least 55% of the time","beats_nifty_after_costs":"Beats the index after costs","drawdown_below_nifty":"Falls less than the index at its worst","calibration_error<5pp":"Odds are honest to within 5 points","n_high>=30":"At least 30 HIGH signals to judge from","n_signals>=100":"At least 100 signals to judge from","expectancy_lower_bound>0":"Average result is positive even on the cautious estimate","beats_nifty_risk_adjusted":"Beats the index for the risk taken"};
 document.getElementById('gate').innerHTML=Object.entries(S.gate||{}).map(([k,v])=>`<li><b class="${v?'ok':'no'}">${v?'Pass':'Fail'}</b><span>${esc(G[k]||k)}</span></li>`).join('')+`<li><b class="${S.gate_pass?'ok':'no'}">${S.gate_pass?'Pass':'Fail'}</b><span><strong>Overall: ${S.gate_pass?'passes the research bar (still paper only)':'not ready for real money. Keep paper trading.'}</strong></span></li>`;
 plot();
};
const svg=document.getElementById('eq');
const plot=()=>{const cv=(D.score||{}).curve||[];const W=svg.clientWidth||600,H=240,P=34;if(cv.length<2){svg.innerHTML='';return}
 const vals=cv.flatMap(r=>[r[1],r[2]]).filter(v=>v!=null),lo=Math.min(...vals),hi=Math.max(...vals);
 const x=i=>P+(W-P-8)*i/(cv.length-1),y=v=>8+(H-36)*(1-(v-lo)/((hi-lo)||1));
 const line=(k,col,w)=>`<polyline fill="none" stroke="${col}" stroke-width="${w}" points="${cv.map((r,i)=>r[k]==null?'':x(i).toFixed(1)+','+y(r[k]).toFixed(1)).join(' ')}"/>`;
 const yr=s=>String(s).slice(0,4),ticks=[0,Math.floor(cv.length/2),cv.length-1];
 svg.setAttribute('viewBox',`0 0 ${W} ${H}`);
 svg.innerHTML=line(2,'var(--mut)',2)+line(1,'var(--red)',3)+ticks.map(i=>`<text x="${x(i)}" y="${H-6}" font-size="13" fill="var(--mut)" text-anchor="${i===0?'start':i===cv.length-1?'end':'middle'}">${esc(yr(cv[i][0]))}</text>`).join('')+`<text x="0" y="16" font-size="13" fill="var(--mut)">${esc(big(hi))}</text><text x="0" y="${H-30}" font-size="13" fill="var(--mut)">${esc(big(lo))}</text>`};
if(window.ResizeObserver){new ResizeObserver(plot).observe(svg);}else{addEventListener('resize',plot);}
const show=i=>{D=MK[i]||{};F='all';
 for(const b of tabs.querySelectorAll('button'))b.setAttribute('aria-selected',b.dataset.i==String(i));
 for(const x of document.querySelectorAll('.chips button'))x.setAttribute('aria-pressed',x.dataset.f==='all');
 const cards=D.cards||[],cnt=l=>cards.filter(c=>c.level===l).length;
 document.getElementById('hd').textContent=`Today's signals: ${D.name||D.key||''}`;
 document.getElementById('sub').textContent=D.as_of?`From the close of ${day(D.as_of)}, for the next trading day.${D.note?' '+D.note:''}`:'No signals yet.';
 const age=ddiff(D.as_of,ALL.built);
 document.getElementById('stale').innerHTML=age!=null&&age>4?`<p class="stale">These prices end on ${esc(day(D.as_of))}, ${age} days before this page was made (${esc(day(ALL.built))}). The next open has already passed, so treat these as a record of what the tool said, not as today's levels. Update the data first.</p>`:'';
 const gaps=D.gaps||[];
 if(gaps.length)document.getElementById('stale').insertAdjacentHTML('beforeend',`<p class="stale">The price data has a hole: no prices for ${gaps.map(g=>`${g.missing_weekdays} weekdays between ${esc(day(g.after))} and ${esc(day(g.before))}`).join('; ')}. Short-term readings near it are less reliable.</p>`);
 if(D.as_of&&(!D.results_calendar_to||D.results_calendar_to<D.as_of))document.getElementById('stale').insertAdjacentHTML('beforeend',`<p class="small mut">Upcoming company results dates are not in this market's data${D.results_calendar_to?' after '+esc(day(D.results_calendar_to)):''}, so the "results due soon" hold-back cannot work here. Check a stock's results date yourself: prices often jump on that day.</p>`);
 document.getElementById('tally').innerHTML=[['HIGH',cnt('HIGH')],['LOW',cnt('LOW')],['No trade',cnt('NO TRADE')]].map(([l,n])=>`<div><b>${n}</b><span>${l}</span></div>`).join('');
 drawCards();drawRanked();drawPaper();drawScore();
 document.getElementById('src').textContent='Data: '+(D.source||'n/a');
};
for(const b of tabs.querySelectorAll('button'))b.addEventListener('click',()=>show(Number(b.dataset.i)));
show(0);
}
</script></body></html>
"""

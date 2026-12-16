"""Real-history stress kit: window filtering, intervals, the too-few rule and the holdout cutoff."""
import json
import math

import numpy as np
import pandas as pd
import pytest

from ce.backtest import stress
from ce.backtest.stress import (data_windows, prepare, score_window, stress_report, stress_table_text,
                                wilson)


def _frame(start="2020-01-01", end="2020-06-30", n_sym=5, seed=0, high_every=1):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, end)
    rows = []
    for i, d in enumerate(dates):
        for j in range(n_sym):
            lvl = "HIGH" if (j == 0 and i % high_every == 0) else ("LOW" if j == 1 else "NO TRADE")
            lab = float(rng.random() < 0.5)
            rows.append({"date": d, "symbol": f"S{j}", "level": lvl, "label": lab,
                         "r_mult": 2.0 if lab else -1.0, "ret_net": 0.0, "prob": 0.5,
                         "candidate": lvl != "NO TRADE" or j == 2,
                         "vix_pct": (i % 100) / 100.0, "idx_above_ma200": float(i % 2),
                         "ret_1": -0.01 * (i % 7), "label_end": d + pd.Timedelta(days=10)})
    return pd.DataFrame(rows)


def _win(rep, name):
    return next(w for w in rep["windows"] if w["name"] == name)


def test_wilson_known_case():
    lo, hi = wilson(5, 10)
    assert lo == pytest.approx(0.2366, abs=1e-4) and hi == pytest.approx(0.7634, abs=1e-4)
    lo, hi = wilson(0, 20)
    assert lo == 0.0 and hi == pytest.approx(0.1611, abs=1e-4)
    assert wilson(0, 0) == (None, None)


def test_calendar_window_filters_by_date():
    df = _frame("2020-02-01", "2020-04-30")
    rep = stress_report(df)
    w = _win(rep, "covid_crash_2020")
    mask = (df["date"] >= "2020-02-20") & (df["date"] <= "2020-03-31")
    assert w["stock_days"] == int(mask.sum())
    assert w["HIGH"]["n"] == int((mask & (df["level"] == "HIGH")).sum())
    assert w["days"] == df.loc[mask, "date"].nunique()
    # windows outside the frame are empty, not errors
    w0 = _win(rep, "demonetisation_2016")
    assert w0["stock_days"] == 0 and w0["verdict"] == "too few to judge" and w0["in_data"] is False


def test_too_few_signals_rule():
    df = _frame("2020-03-02", "2020-03-31")  # ~22 days -> ~22 HIGH signals
    sc = score_window(prepare(df)[0])
    assert sc["HIGH"]["n"] < 30
    assert sc["verdict"] == "too few to judge" and sc["high_beats_baseline"] is None
    sc2 = score_window(prepare(_frame("2020-01-01", "2020-06-30"))[0])
    assert sc2["HIGH"]["n"] >= 30 and sc2["verdict"] != "too few to judge"


def test_scores_and_calibration_gap():
    df = _frame()
    sc = score_window(prepare(df)[0])
    hi = df[df["level"] == "HIGH"]
    assert sc["HIGH"]["hit_rate"] == pytest.approx(hi["label"].mean(), abs=1e-4)
    assert sc["HIGH"]["avg_r"] == pytest.approx(hi["r_mult"].mean(), abs=1e-4)
    assert sc["HIGH"]["calib_gap"] == pytest.approx(0.5 - hi["label"].mean(), abs=1e-4)
    lo, hi_ci = sc["HIGH"]["avg_r_ci95"]
    assert lo <= sc["HIGH"]["avg_r"] <= hi_ci
    assert sc["baseline_all"]["avg_r"] == pytest.approx(df["r_mult"].mean(), abs=1e-4)
    assert sc["baseline_candidates"]["n"] == int(df["candidate"].sum())


def test_no_row_after_cutoff_is_used():
    df = _frame("2025-09-01", "2025-12-31")
    clean, info = prepare(df, cutoff="2025-11-04")
    assert clean["date"].max() <= pd.Timestamp("2025-11-04")
    assert (pd.to_datetime(clean["label_end"]) <= pd.Timestamp("2025-11-04")).all()
    assert info["dropped_after_cutoff"] > 0 and info["dropped_outcome_after_cutoff"] > 0
    # poisoning the post-cutoff rows changes nothing
    poisoned = df.copy()
    late = poisoned["date"] > "2025-11-04"
    poisoned.loc[late, ["r_mult", "label", "vix_pct", "ret_1"]] = [999.0, 1.0, 1.0, -0.5]
    a = stress_report(df, cutoff="2025-11-04")
    b = stress_report(poisoned, cutoff="2025-11-04")
    assert a == b


def test_data_windows_are_point_in_time():
    df = _frame("2020-01-01", "2020-12-31")
    clean = prepare(df)[0]
    w, notes = data_windows(clean)
    assert notes == []
    pit = w["vol_pit_top5"][0]
    days = clean.groupby("date")["vix_pct"].median()
    assert pit == set(days.index[days >= 0.95])
    # the point-in-time cut for a day depends only on that day's own value: adding later
    # data leaves membership of earlier days unchanged
    more = prepare(pd.concat([df, _frame("2021-01-01", "2021-06-30", seed=1)]))[0]
    pit2 = data_windows(more)[0]["vol_pit_top5"][0]
    assert {d for d in pit2 if d <= pd.Timestamp("2020-12-31")} == pit
    below = w["market_below_ma200"][0]
    assert below == set(clean.loc[clean["idx_above_ma200"] == 0, "date"])
    worst = w["worst10_market_days"][0]
    ew = clean.groupby("date")["ret_1"].mean()
    assert len(worst) == 10 and max(ew[list(worst)]) <= min(ew.drop(list(worst)))


def test_missing_columns_skip_with_note():
    df = _frame().drop(columns=["ret_1", "vix_pct"])
    rep = stress_report(df)
    names = {w["name"] for w in rep["windows"]}
    assert "worst10_market_days" not in names and "vol_pit_top5" not in names
    assert any("ret_1" in n for n in rep["info"]["notes"])


def test_report_is_json_and_table_renders():
    rep = stress_report(_frame())
    txt = json.dumps(rep)
    assert "NaN" not in txt and "Infinity" not in txt
    t = stress_table_text(rep)
    assert "covid_crash_2020" in t and "too few to judge" in t
    assert set(stress.CALENDAR_WINDOWS) <= {w["name"] for w in rep["windows"]}


def test_cli_stress(tmp_path):
    from ce import cli

    p = tmp_path / "oos.parquet"
    _frame().to_parquet(p, index=False)
    out = tmp_path / "s.json"
    cli.main(["stress", "--oos", str(p), "--out", str(out)])
    rep = json.loads(out.read_text())
    assert _win(rep, "full_period")["HIGH"]["n"] > 0
    assert not math.isnan(_win(rep, "full_period")["baseline_all"]["avg_r"])

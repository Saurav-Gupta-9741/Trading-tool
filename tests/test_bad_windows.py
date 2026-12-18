import numpy as np
import pandas as pd

from ce.backtest.engine import drop_bad_windows


def _flat_split():
    d = pd.bdate_range("2024-01-01", periods=40)
    close = np.full(40, 100.0)
    close[25:] = 50.0                      # a missed 2:1 split on day 25
    p = pd.DataFrame({"symbol": "X", "date": d, "open": close, "close": close})
    labs = pd.DataFrame({"symbol": "X", "date": d, "label": 1.0, "r_mult": 1.0, "ret_net": 0.0, "fwd_ret": 0.0})
    return d, p, labs


def test_trades_across_an_unexplained_jump_are_flagged():
    d, p, labs = _flat_split()
    out = drop_bad_windows(p, labs, horizon=5, max_gap=0.35)
    bad = out["bad_window"].to_numpy()
    # decisions on days 20..24 would hold across day 25; day 25 itself and later are fine
    assert bad[20:25].all() and not bad[:20].any() and not bad[25:].any()


def test_outcomes_are_not_blanked_and_verdict_date_is_after_the_jump():
    """The flag is only for past rows: outcomes stay raw (out-of-sample rows are scored on them), and the date the
    verdict is known is the last close the revert test reads, never before the jump."""
    d, p, labs = _flat_split()
    out = drop_bad_windows(p, labs, horizon=5, max_gap=0.35, revert_days=5)
    assert out["label"].notna().all() and out["fwd_ret"].notna().all()
    known = out.loc[out["bad_window"], "bad_known"]
    assert (known == d[29]).all()           # day 25 + 4 more closes
    assert out.loc[~out["bad_window"], "bad_known"].isna().all()


def test_bonus_with_flat_volume_is_detected_and_a_panic_crash_is_not():
    import numpy as np
    from ce.data.clean import detect_corporate_actions
    d = pd.bdate_range("2024-01-01", periods=80)
    c = np.full(80, 2700.0); c[40:] = 1335.0           # 1:1 bonus: price halves, volume barely moves
    v = np.full(80, 9e6); v[40:] = 11e6
    bonus = pd.DataFrame({"symbol": "B", "date": d, "open": c, "high": c, "low": c, "close": c, "volume": v})
    got = detect_corporate_actions(bonus)
    assert len(got) == 1 and got["ratio"].iat[0] == 2.0 and got["ex_date"].iat[0] == d[40]
    crash = bonus.assign(symbol="C")
    crash.loc[40:, "volume"] = 9e6 * 6                   # panic selling: traded value jumps
    crash.loc[40:44, "volume"] = 9e6 * 12
    assert detect_corporate_actions(crash).empty


def test_static_sector_feature_is_left_out_of_the_model_by_default():
    import pandas as pd
    from ce.config import SETTINGS
    from ce.features.relative import feature_cols
    from ce.features.technical import FEATURES
    df = pd.DataFrame({c: [0.0] for c in FEATURES})
    assert "rs_sector_60" not in feature_cols(FEATURES, df, SETTINGS)
    from dataclasses import replace
    assert "rs_sector_60" in feature_cols(FEATURES, df, replace(SETTINGS, static_sector_feature=True))

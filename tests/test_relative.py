import numpy as np
import pandas as pd
from dataclasses import replace

from ce.config import SETTINGS
from ce.features.relative import XS_FEATURES, add_relative, feature_cols, train_target


def _panel(n_days=300, n_sym=5, seed=0):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n_days)
    rows = []
    for k in range(n_sym):
        c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n_days)))
        rows.append(pd.DataFrame({"date": dates, "symbol": f"S{k}", "close": c}))
    df = pd.concat(rows, ignore_index=True)
    g = np.log(df["close"]).groupby(df["symbol"])
    df["ret_1"], df["ret_5"] = g.diff(1), g.diff(5)
    df["idx_ret_1"] = df.groupby("date")["ret_1"].transform("mean")
    df["idx_ret_5"] = df.groupby("date")["ret_5"].transform("mean")
    return df


def test_ranks_are_within_each_day_and_use_no_future():
    df = add_relative(_panel())
    d = df[df["date"] == df["date"].iloc[-1]]
    assert d["ret_1_xr"].between(0, 1).all() and d["ret_1_xr"].nunique() == len(d)
    # changing a later price must not change earlier features
    df2 = _panel()
    df2.loc[df2["date"] == df2["date"].max(), "close"] *= 3
    a = add_relative(df2)
    early = df["date"] < df["date"].max()
    pd.testing.assert_series_equal(a.loc[early, "mom_12_1"], df.loc[early, "mom_12_1"])


def test_residual_reversal_nets_out_the_index():
    df = add_relative(_panel())
    assert np.allclose(df["res_1"], df["ret_1"] - df["idx_ret_1"], equal_nan=True)


def test_feature_cols_only_add_when_switched_on():
    df = add_relative(_panel())
    base = ["ret_1", "ret_5"]
    assert feature_cols(base, df, replace(SETTINGS, xs_features=False)) == base
    on = feature_cols(base, df, replace(SETTINGS, xs_features=True))
    assert set(on) - set(base) and set(on) - set(base) <= set(XS_FEATURES)


def test_relative_target_beats_the_days_median():
    df = pd.DataFrame({"date": ["d1"] * 4, "fwd_ret": [0.1, -0.1, 0.05, -0.2], "label": [0, 0, 0, 0]})
    y = train_target(df, replace(SETTINGS, train_target="relative"))
    assert list(y) == [1, 0, 1, 0]
    assert list(train_target(df, SETTINGS)) == [0, 0, 0, 0]

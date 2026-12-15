import numpy as np
import pandas as pd
import pytest

from ce.backtest.walkforward import (HoldoutViolation, assert_no_holdout, holdout_start, inner_split,
                                     research_mask, walk_forward)


def _panel():
    d = pd.bdate_range("2012-01-02", "2020-12-31")
    df = pd.DataFrame({"date": np.repeat(d, 3)})
    pos = np.repeat(np.arange(len(d)), 3)
    df["label_end"] = d[np.minimum(pos + 20, len(d) - 1)]
    return df, d


def test_purge_and_embargo():
    df, d = _panel()
    for f in walk_forward(df, 4, 6, 20, d):
        tr, te = df.loc[f.train_idx], df.loc[f.test_idx]
        assert tr["label_end"].max() < te["date"].min()
        gap = d.searchsorted(te["date"].min()) - d.searchsorted(tr["date"].max())
        assert gap >= 20


def test_inner_split_purged():
    df, d = _panel()
    f = walk_forward(df, 4, 6, 20, d)[-1]
    fit, cal = inner_split(df, f.train_idx, 12, 20, d)
    assert df.loc[fit, "label_end"].max() < df.loc[cal, "date"].min()


def test_holdout_locked():
    df, d = _panel()
    h = holdout_start(df["date"], 12)
    assert h == pd.Timestamp("2019-12-31") or abs((h - pd.Timestamp("2019-12-31")).days) < 5
    res = df[research_mask(df, h)]
    assert res["label_end"].max() < h
    assert_no_holdout(res, h)
    with pytest.raises(HoldoutViolation):
        assert_no_holdout(df, h)

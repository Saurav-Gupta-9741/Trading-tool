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
    folds = walk_forward(df, 4, 6, 20, d)
    # 2016-01 .. 2020-12 in 6-month blocks: an empty list (or empty folds) must not pass as "no leak"
    assert len(folds) == 10 and all(len(f.train_idx) and len(f.test_idx) for f in folds)
    prev_end = None
    for f in folds:
        tr, te = df.loc[f.train_idx], df.loc[f.test_idx]
        assert tr["label_end"].max() < te["date"].min()
        gap = d.searchsorted(te["date"].min()) - d.searchsorted(tr["date"].max())
        assert gap >= 20
        # nothing more is cut than purge and embargo ask for: every row that ends before the block and sits 20
        # trading days ahead of it is trained on (expanding window), and test blocks tile the dates without overlap
        cut = d[d.searchsorted(f.test_start) - 20]
        assert set(f.train_idx) == set(df.index[(df["label_end"] < f.test_start) & (df["date"] < cut)])
        assert te["date"].min() >= f.test_start and te["date"].max() <= f.test_end
        assert prev_end is None or te["date"].min() > prev_end
        prev_end = te["date"].max()
    assert prev_end == d[-1]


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

"""Walk-forward mechanics (synthetic data, LR only -> fast)."""

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(
    0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
)

from src.research.ml import walkforward as W  # noqa: E402
from src.research.ml.evaluate import (  # noqa: E402
    cluster_t,
    newey_west_ols,
    rank_metrics,
)
from src.research.ml.features import FEATURE_COLS  # noqa: E402

ET = "America/New_York"


def _synthetic(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    cal = pd.bdate_range("2016-01-04", "2019-12-31")
    di = np.sort(rng.integers(0, len(cal) - 10, n))
    acc = pd.DatetimeIndex(cal[di]).tz_localize(ET) + pd.Timedelta(hours=11)
    X = rng.normal(size=(n, len(FEATURE_COLS)))
    signal = X[:, 0]
    net_ex = 0.01 * signal + 0.02 * rng.normal(size=n)
    df = pd.DataFrame(X, columns=FEATURE_COLS)
    df["is_ceo_cfo"] = (rng.random(n) < 0.3).astype(float)
    df["event_id"] = np.arange(n)
    df["acceptance_dt"] = acc
    df["entry_idx"] = di
    df["exit_idx"] = di + 5
    df["net_ex"] = net_ex
    df["has_label"] = True
    df["in_u1"] = rng.random(n) < 0.9
    df["in_rule"] = df["is_ceo_cfo"] > 0.5
    return df, cal


def test_train_mask_purges_and_excludes_future():
    df, cal = _synthetic()
    start = "2018-01-01"
    sidx = int(cal.searchsorted(pd.Timestamp(start)))
    m = W.train_mask(df, start, sidx)
    tr = df[m]
    assert (tr["entry_idx"] < sidx - W.PURGE_TD).all()
    assert (tr["exit_idx"] < sidx).all()
    assert (tr["acceptance_dt"] < pd.Timestamp(start, tz=ET)).all()
    assert tr["in_u1"].all()
    near = df[(df["entry_idx"] >= sidx - W.PURGE_TD) & (df["entry_idx"] < sidx)]
    assert not m[near.index].any()


def test_inner_blocks_disjoint_with_gap():
    idx = np.sort(np.random.default_rng(1).integers(0, 1000, 500))
    for held, fit in W.inner_blocks(idx, 5):
        assert len(np.intersect1d(held, fit)) == 0
        lo, hi = idx[held].min(), idx[held].max()
        f = idx[fit]
        assert ((f < lo - W.PURGE_TD) | (f > hi + W.PURGE_TD)).all()


def test_shuffle_within_year_preserves_year_marginals():
    y = np.arange(100)
    yrs = np.repeat([2016, 2017, 2018, 2019], 25)
    s = W.shuffle_within_year(y, yrs, 7)
    for yr in np.unique(yrs):
        assert sorted(s[yrs == yr]) == sorted(y[yrs == yr])
    assert not np.array_equal(s, y)


def test_run_model_thresholds_use_training_only():
    df, cal = _synthetic()
    per = [("2019-01-01", "2020-01-01")]
    a = W.run_model(df, "LR", cal, periods=per, log=lambda m: None)
    df2 = df.copy()
    te = df2["acceptance_dt"] >= pd.Timestamp("2019-01-01", tz=ET)
    df2.loc[te, "net_ex"] = -df2.loc[te, "net_ex"]  # scramble test labels
    b = W.run_model(df2, "LR", cal, periods=per, log=lambda m: None)
    assert np.allclose(a["score"], b["score"])
    assert a["thr_p1"].iloc[0] == pytest.approx(b["thr_p1"].iloc[0])
    sel = W.select(df, a, "P1")
    share = len(sel) / df.loc[te & df["in_u1"]].shape[0]
    assert 0.15 < share < 0.45
    assert sel["net_ex"].mean() > df.loc[te & df["in_u1"], "net_ex"].mean()
    p2 = W.select(df, a, "P2")
    assert p2["in_rule"].all()
    assert 0.55 < len(p2) / df.loc[te & df["in_rule"]].shape[0] < 0.85


def test_eval_helpers():
    rng = np.random.default_rng(0)
    x = rng.normal(size=3000) * 0.01
    y = 0.0004 + 0.5 * x + rng.normal(size=3000) * 0.002
    r = newey_west_ols(y, x)
    assert r["beta"] == pytest.approx(0.5, abs=0.02)
    assert r["alpha_ann"] == pytest.approx(0.0004 * 252, rel=0.2)
    assert r["alpha_t_nw"] > 3
    s = np.arange(50.0)
    m = rank_metrics(s, s - 25)
    assert m["auc"] == pytest.approx(1.0) and m["rank_ic"] == pytest.approx(1.0)
    t = cluster_t(np.r_[np.ones(10), -np.ones(10)] + 1, np.arange(20) // 2)
    assert t > 0

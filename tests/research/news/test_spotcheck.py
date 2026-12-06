"""Spot-check metrics on synthetic minute bars."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.research.news import spotcheck as S

ET = "America/New_York"


def bars(prices, start="2026-06-02 09:00"):
    idx = pd.date_range(pd.Timestamp(start, tz=ET), periods=len(prices), freq="min")
    return pd.Series(np.asarray(prices, dtype=float), index=idx)


def test_price_path_ffill_and_boundaries():
    c = bars([10, 11, 12], start="2026-06-02 10:00")
    t0 = pd.Timestamp("2026-06-02 10:02", tz=ET)
    p = S.price_path(c, t0, pre=3, post=2)
    # boundaries 09:59, 10:00, 10:01, 10:02, 10:03, 10:04
    assert np.isnan(p[0]) and np.isnan(p[1])
    assert list(p[2:]) == [10, 11, 12, 12]


def test_jump_before_stamp_is_attributed_before():
    # flat 100, jump to 110 at the 12:50 bar, stamp at 13:00:40, SPY flat
    n = 8 * 60
    px = np.full(n, 100.0)
    start = pd.Timestamp("2026-06-02 09:00", tz=ET)
    jump = int((pd.Timestamp("2026-06-02 12:50", tz=ET) - start) / pd.Timedelta("1min"))
    px[jump:] = 110.0
    sym, spy = bars(px), bars(np.full(n, 500.0))
    m = S.window_metrics(sym, spy, pd.Timestamp("2026-06-02 13:00:40", tz=ET))
    assert np.isclose(m["abn_before"], np.log(1.1))
    assert m["abn_after"] == 0
    a = m["abn_1m"]
    assert np.isclose(a[60 - 10], np.log(1.1))  # bar at t0-10
    assert np.nansum(np.abs(a)) == np.abs(a[50])
    assert m["maxwin_centre"] < 0
    s = S.summarize([m])
    assert s["share_abn_before_gt_after"] == 1.0
    assert np.isclose(s["median_abs_abn_before_bps"], np.log(1.1) * 1e4)


def test_jump_in_stamp_minute_counts_after_and_spy_removed():
    n = 8 * 60
    start = pd.Timestamp("2026-06-02 09:00", tz=ET)
    j = int((pd.Timestamp("2026-06-02 13:00", tz=ET) - start) / pd.Timedelta("1min"))
    px, mk = np.full(n, 100.0), np.full(n, 500.0)
    px[j:] *= 1.05
    mk[j:] *= 1.01
    m = S.window_metrics(bars(px), bars(mk), pd.Timestamp("2026-06-02 13:00:59", tz=ET))
    assert m["abn_before"] == 0
    assert np.isclose(m["abn_after"], np.log(1.05) - np.log(1.01))
    assert np.isclose(m["ret_after"], np.log(1.05))


def test_rth_mask_and_sparse_returns_none():
    n = 8 * 60
    sym, spy = bars(np.full(n, 10.0)), bars(np.full(n, 500.0))
    m = S.window_metrics(sym, spy, pd.Timestamp("2026-06-02 10:01:05", tz=ET))
    a = m["abn_1m"]
    k = np.arange(120) - 60
    starts = pd.Timestamp("2026-06-02 10:01", tz=ET) + pd.to_timedelta(k, "min")
    pre_open = starts < pd.Timestamp("2026-06-02 09:31", tz=ET)
    assert np.isnan(a[pre_open]).all() and np.isfinite(a[~pre_open]).all()
    sparse = sym.iloc[::5]  # 6 bars per 30 minutes < min_bars
    assert (
        S.window_metrics(sparse, spy, pd.Timestamp("2026-06-02 13:00", tz=ET)) is None
    )


def test_event_curve_shape():
    n = 8 * 60
    m = S.window_metrics(
        bars(np.linspace(100, 101, n)),
        bars(np.full(n, 500.0)),
        pd.Timestamp("2026-06-02 12:00", tz=ET),
    )
    cur = S.event_curve([m, m])
    assert list(cur["k"])[:2] == [-60, -59] and len(cur) == 120
    assert (cur["n"] == 2).all()

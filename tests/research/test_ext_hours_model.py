"""Fill / exit / statistics model of the extended-hours study on synthetic bars
(docs/PREREG_EXT_HOURS.md §2, §3, §6, §7)."""

import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts", "research", "ext_hours"))

import ext_model as M  # noqa: E402

ET = "America/New_York"


def ts(hm: str, day: str = "2024-03-05") -> pd.Timestamp:
    return pd.Timestamp(f"{day} {hm}", tz=ET)


def bars(starts, lows, vols, closes=None):
    t = np.array([ts(s).value for s in starts], dtype=np.int64)
    low = np.array(lows, float)
    vol = np.array(vols, float)
    c = np.array(closes if closes is not None else lows, float)
    return t, low, vol, c


# ------------------------------------------------------------------ fills
def test_strict_trade_through_and_window_bounds():
    # decision 16:12:30 -> eligible bars start >= 16:13 and < cancel 16:22:30
    t, low, vol, _ = bars(
        ["16:12", "16:13", "16:14", "16:22", "16:23"],
        [9.0, 10.0, 10.0, 9.99, 9.0],
        [10_000] * 5,
    )
    dec = ts("16:12:30")
    cancel = M.cancel_time(dec, 10, ts("20:00"))
    assert cancel == ts("16:22:30")
    # low == limit never fills (strict); the 16:12 straddling bar and the 16:23 bar
    # after the cancel are ignored; only 16:22 (low 9.99 < 10) fills
    fr = M.simulate_fill(t, low, vol, dec, cancel, limit=10.0, notional=1_000)
    assert fr.target == 100
    assert fr.shares == 100 and fr.reason == "filled"
    assert fr.first_i == 3 and fr.last_i == 3


def test_ran_away_and_no_bars():
    t, low, vol, _ = bars(["16:13", "16:14"], [10.5, 10.2], [500, 500])
    dec, cancel = ts("16:12:30"), ts("16:30")
    assert M.simulate_fill(t, low, vol, dec, cancel, 10.0).reason == "ran_away"
    t2, low2, vol2, _ = bars(["16:40"], [9.0], [500])
    assert M.simulate_fill(t2, low2, vol2, dec, cancel, 10.0).reason == "no_bars"
    t3, low3, vol3, _ = bars(["16:13"], [9.0], [0])
    assert M.simulate_fill(t3, low3, vol3, dec, cancel, 10.0).reason == "no_bars"


def test_volume_cap_partial_fill_accumulates():
    # target = floor(10000/10) = 1000 shares; 10% caps: 300 + 0(no trade-through)
    # + 9 (v=99) + 400 = 709 < 1000 -> partial
    t, low, vol, _ = bars(
        ["16:13", "16:14", "16:15", "16:16"],
        [9.9, 10.1, 9.5, 9.0],
        [3_000, 50_000, 99, 4_000],
    )
    fr = M.simulate_fill(t, low, vol, ts("16:12:30"), ts("17:00"), 10.0, 10_000)
    assert fr.target == 1000
    assert fr.shares == 709 and fr.reason == "partial"
    assert fr.frac == pytest.approx(0.709)
    assert fr.first_i == 0 and fr.last_i == 3


def test_fill_stops_at_target_and_cap_zero():
    t, low, vol, _ = bars(["16:13", "16:14", "16:15"], [9.0] * 3, [6_000] * 3)
    fr = M.simulate_fill(t, low, vol, ts("16:12:30"), ts("17:00"), 10.0, 10_000)
    assert fr.shares == 1000 and fr.last_i == 1  # 600 + 400 of the second bar
    t, low, vol, _ = bars(["16:13"], [9.0], [9])
    fr = M.simulate_fill(t, low, vol, ts("16:12:30"), ts("17:00"), 10.0, 10_000)
    assert fr.reason == "cap_zero" and fr.shares == 0
    assert M.simulate_fill(t, low, vol, ts("16:12"), ts("17:00"), 20_000.0).reason == (
        "target_zero"
    )


def test_cancel_clamped_to_session_end():
    # PRE: session end 09:30 -> cancel 09:29; the 09:29 bar never counts
    dec = ts("09:15:10")
    assert M.cancel_time(dec, 60, ts("09:30")) == ts("09:29")
    assert M.cancel_time(dec, None, ts("09:30")) == ts("09:29")
    assert M.cancel_time(dec, 10, ts("09:30")) == ts("09:25:10")
    t, low, vol, _ = bars(["09:28", "09:29"], [10.5, 9.0], [5_000, 5_000])
    fr = M.simulate_fill(t, low, vol, dec, M.cancel_time(dec, 60, ts("09:30")), 10.0)
    assert fr.reason == "ran_away"


def test_reference_price_point_in_time():
    t, low, vol, c = bars(
        ["15:59", "16:05", "16:11", "16:12"], [1, 1, 1, 1], [1] * 4, [10, 11, 12, 99]
    )
    # decision 16:12:30 -> bars starting < 16:12 only; the 16:12 bar is not complete
    ref, src = M.reference_price(t, c, ts("16:12:30"), ts("15:59"), 5.0)
    assert (ref, src) == (12.0, "bar")
    # nothing in [search_from, floor(decision)) -> fallback
    ref, src = M.reference_price(t, c, ts("15:59:40"), ts("15:59"), 5.0)
    assert (ref, src) == (5.0, "fallback")
    # bars before the last RTH close are not searched
    ref, src = M.reference_price(t, c, ts("16:00:30"), ts("16:00"), 5.0)
    assert src == "fallback"


def test_px_before_uses_completed_bars():
    t, _, _, c = bars(["16:10", "16:11", "16:12"], [1, 1, 1], [1, 1, 1], [1, 2, 3])
    assert M.px_before(t, c, ts("16:12")) == 2.0  # 16:11 bar ends at 16:12
    assert np.isnan(M.px_before(t, c, ts("16:10")))


# ------------------------------------------------------------------ exits
def daily(rows):
    a = np.array(rows, float)
    return a[:, 0], a[:, 1], a[:, 2], a[:, 3]  # o, h, l, c


FLAT = [100, 101, 99, 100]


def test_gap_through_stop_exits_at_open():
    ao, ah, al, ac = daily([FLAT, [90, 92, 88, 91]] + [FLAT] * 6)
    ex = M.oco_exit(ao, ah, al, ac, 1, 100.0, 7, 0, "gap")
    assert (ex.idx, ex.price, ex.reason) == (1, 90.0, "sl_gap")


def test_gap_above_tp_exits_at_tp_no_credit():
    ao, ah, al, ac = daily([FLAT, [110, 112, 109, 111]] + [FLAT] * 6)
    ex = M.oco_exit(ao, ah, al, ac, 1, 100.0, 7, 0, "gap")
    assert (ex.price, ex.reason) == (pytest.approx(105.0), "tp_gap")


def test_sl_wins_same_day_tie_and_later_gap_stop():
    ao, ah, al, ac = daily([FLAT, FLAT, [100, 106, 94, 100]] + [FLAT] * 5)
    ex = M.oco_exit(ao, ah, al, ac, 1, 100.0, 7, 0, "gap")
    assert (ex.idx, ex.price, ex.reason) == (2, 95.0, "sl")
    ao, ah, al, ac = daily([FLAT, FLAT, [93, 96, 92, 95]] + [FLAT] * 5)
    ex = M.oco_exit(ao, ah, al, ac, 1, 100.0, 7, 0, "gap")
    assert (ex.price, ex.reason) == (93.0, "sl_gap")  # min(SL, open)


def test_time_exit_at_close_of_s1_plus_5():
    rows = [FLAT] * 8
    rows[6] = [100, 101, 99, 102.5]
    ao, ah, al, ac = daily(rows)
    ex = M.oco_exit(ao, ah, al, ac, 1, 100.0, 7, 0, "gap")
    assert (ex.idx, ex.price, ex.reason, ex.early) == (6, 102.5, "time", False)
    # S1 + 5 beyond the data end -> not evaluable
    assert M.oco_exit(ao, ah, al, ac, 3, 100.0, 7, 0, "gap") is None


def test_delisted_exits_at_last_close():
    rows = [FLAT] * 3 + [[np.nan] * 4] * 5
    ao, ah, al, ac = daily(rows)
    ex = M.oco_exit(ao, ah, al, ac, 1, 100.0, 7, 0, "gap")
    assert (ex.idx, ex.price, ex.early) == (6, 100.0, True)


def test_next_open_entry_has_no_gap_check_and_remainder_mode():
    # entry at S1's open 100 -> the open itself is never a gap; low 94 hits SL
    ao, ah, al, ac = daily([FLAT, [100, 103, 94, 100]] + [FLAT] * 6)
    ex = M.oco_exit(ao, ah, al, ac, 1, 100.0, 7, 1, "nogap")
    assert (ex.idx, ex.reason) == (1, "sl")
    # RTH fill: day-S1 remainder (hi, lo) replaces the bar; full bar ignored
    ao, ah, al, ac = daily([FLAT, [100, 120, 80, 100]] + [FLAT] * 6)
    ex = M.oco_exit(ao, ah, al, ac, 1, 100.0, 7, 1, (101.0, 99.0))
    assert ex.reason == "time"


# ------------------------------------------------------------------ statistics
def test_wstats_matches_unweighted_cluster_t():
    rng = np.random.default_rng(0)
    r = rng.normal(0.001, 0.02, 200)
    cl = np.arange(200) // 7
    s = M.wstats(r, np.ones(200), cl)
    resid = pd.Series(r - r.mean())
    var = (resid.groupby(cl).sum() ** 2).sum() / 200**2
    assert s["mean"] == pytest.approx(r.mean())
    assert s["t_cl"] == pytest.approx(r.mean() / np.sqrt(var))
    w = np.r_[np.ones(100), np.full(100, 0.5)]
    assert M.wstats(r, w, cl)["mean"] == pytest.approx((w * r).sum() / w.sum())


def test_week_bootstrap_reproducible_and_brackets_mean():
    rng = np.random.default_rng(1)
    r = rng.normal(0.002, 0.02, 300)
    wk = np.arange(300) // 3
    lo, hi = M.week_bootstrap(r, np.ones(300), wk, draws=2000)
    assert lo < r.mean() < hi
    assert (lo, hi) == M.week_bootstrap(r, np.ones(300), wk, draws=2000)


def test_holm():
    assert M.holm_primary(2.0, 1.7) == (True, True)
    assert M.holm_primary(1.9, 1.7) == (False, False)
    assert M.holm_primary(1.0, 2.5) == (False, True)
    adj = M.holm([0.01, 0.04, 0.03])
    assert adj == pytest.approx([0.03, 0.06, 0.06])

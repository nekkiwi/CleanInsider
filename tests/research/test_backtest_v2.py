"""Focused tests for v2 research logic: latency entry selection, fill rules, PIT
cluster, dedupe, role regexes."""

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.research.backtest_v2 import (  # noqa: E402
    EXT_COST,
    RTH_COST,
    Fill,
    compute_entry,
    next_rth_open_idx,
    simulate_portfolio,
    tpsl_exit,
    vwap_entry,
)
from src.research.events import (  # noqa: E402
    add_cluster,
    dedupe_trading_days,
    role_flags,
)

ET = "America/New_York"
CAL = pd.DatetimeIndex(
    pd.to_datetime(
        [
            "2024-03-04",
            "2024-03-05",
            "2024-03-06",
            "2024-03-07",
            "2024-03-08",
            "2024-03-11",
            "2024-03-12",
            "2024-03-13",
        ]
    )
)
POS = {d: i for i, d in enumerate(CAL)}


def ts(s):
    return pd.Timestamp(s, tz=ET)


def bars(start, n, px=10.0, vol=5000, step=0.0):
    t = pd.date_range(ts(start), periods=n, freq="min")
    p = px + step * np.arange(n)
    return pd.DataFrame(
        {"t": t, "o": p, "h": p + 0.01, "l": p - 0.01, "c": p, "v": vol, "vw": p}
    )


# ------------------------------------------------------------------ entries
def test_vwap_window_starts_after_decision_time():
    b = bars("2024-03-05 10:00", 120, step=0.01)
    f = vwap_entry(b, ts("2024-03-05 10:00:30"), 1, POS)
    # ceil(10:01:30) = 10:02 -> bars 10:02..10:06
    expected = np.mean(10.0 + 0.01 * np.arange(2, 7))
    assert f is not None and f.price == pytest.approx(expected)
    assert f.ts == ts("2024-03-05 10:02") and f.kind == "rth" and f.cost == RTH_COST


def test_vwap_requires_dollar_volume():
    b = bars("2024-03-05 18:00", 60, vol=100)  # $1k/min -> $5k window
    assert vwap_entry(b, ts("2024-03-05 18:10"), 1, POS) is None


def test_vwap_extended_hours_cost_and_session_bounds():
    b = bars("2024-03-05 18:00", 120)
    f = vwap_entry(b, ts("2024-03-05 18:10"), 5, POS)
    assert f.kind == "ext" and f.cost == EXT_COST and f.after_close
    # window would cross 20:00 -> ineligible
    assert vwap_entry(b, ts("2024-03-05 19:57"), 1, POS) is None
    # non-trading day
    assert vwap_entry(b, ts("2024-03-09 10:00"), 1, POS) is None


def test_fallthrough_open_is_after_failed_window():
    d = {"ro": np.arange(8) + 100.0, "rc": np.arange(8) + 200.0}
    # pre-market acceptance 09:00, d=60 window 10:00-10:05 fails (no bars):
    # fallthrough must be NEXT day's open, not today's 09:30 (already past).
    f = compute_entry("d60_fall", ts("2024-03-05 09:00"), None, d, CAL, POS)
    assert f.kind == "open" and f.day_idx == 2 and f.price == 102.0
    assert compute_entry("d60_skip", ts("2024-03-05 09:00"), None, d, CAL, POS) is None
    # d=1 at 09:00 fails -> window ends 09:06 -> today's open is valid
    f = compute_entry("d1_fall", ts("2024-03-05 09:00"), None, d, CAL, POS)
    assert f.day_idx == 1


def test_open_close_entries_no_lookahead():
    d = {"ro": np.arange(8) + 100.0, "rc": np.arange(8) + 200.0}
    assert next_rth_open_idx(ts("2024-03-05 09:29"), CAL) == 1
    assert next_rth_open_idx(ts("2024-03-05 09:30"), CAL) == 2
    assert next_rth_open_idx(ts("2024-03-08 18:00"), CAL) == 5  # Fri AH -> Mon
    assert (
        compute_entry("same_close", ts("2024-03-05 15:56"), None, d, CAL, POS) is None
    )
    f = compute_entry("same_close", ts("2024-03-05 15:54"), None, d, CAL, POS)
    assert f.price == 201.0
    f = compute_entry("next_close", ts("2024-03-05 08:00"), None, d, CAL, POS)
    assert f.day_idx == 1 and f.price == 201.0


# ------------------------------------------------------------------ exits
def _daily(o, h, lo, c):
    n = len(o)
    return {
        "ao": np.array(o, float),
        "ah": np.array(h, float),
        "al": np.array(lo, float),
        "ac": np.array(c, float),
        "factor": np.ones(n),
    }


def _fill(idx=0, kind="close", px=100.0):
    return Fill(px, idx, ts("2024-03-04 16:00"), RTH_COST, kind, False, kind == "close")


def test_tpsl_same_bar_both_levels_sl_wins():
    d = _daily(
        [100, 100, 100, 100, 100, 100, 100],
        [100, 106, 100, 100, 100, 100, 100],
        [100, 94, 100, 100, 100, 100, 100],
        [100] * 7,
    )
    k, px, why = tpsl_exit(_fill(), d, 7)
    assert (k, px, why) == (1, 95.0, "sl")


def test_tpsl_gap_through_stop_fills_at_open():
    d = _daily(
        [100, 90, 100, 100, 100, 100, 100],
        [100, 92, 100, 100, 100, 100, 100],
        [100, 88, 100, 100, 100, 100, 100],
        [100] * 7,
    )
    k, px, why = tpsl_exit(_fill(), d, 7)
    assert (k, px, why) == (1, 90.0, "sl_gap")


def test_tpsl_gap_through_tp_fills_at_open_and_time_exit():
    d = _daily([100, 108, 100], [100, 109, 100], [100, 107, 100], [100] * 3)
    assert tpsl_exit(_fill(), d, 7, max_days=2)[:2] == (1, 108.0)
    d2 = _daily([100] * 7, [101] * 7, [99] * 7, [100, 100, 100, 100, 100, 102, 100])
    assert tpsl_exit(_fill(), d2, 7) == (5, 102.0, "time")


def test_tpsl_open_entry_uses_entry_day_range_without_gap():
    d = _daily([100, 100], [103, 100], [94, 100], [100, 100])
    k, px, why = tpsl_exit(_fill(kind="open"), d, 7, max_days=1)
    assert (k, why) == (0, "sl")


def test_tpsl_not_enough_future_data():
    d = _daily([100] * 3, [100] * 3, [100] * 3, [100] * 3)
    assert tpsl_exit(_fill(), d, 2) is None


# ------------------------------------------------------------------ events
def test_cluster_point_in_time():
    f = pd.DataFrame(
        {
            "ticker": ["A", "A", "A", "A", "B"],
            "insider_key": ["x", "y", "x", "z", "x"],
            "acceptance_dt": [
                ts("2024-01-01 10:00"),
                ts("2024-01-10 10:00"),
                ts("2024-01-20 10:00"),
                ts("2024-03-01 10:00"),
                ts("2024-01-10 10:00"),
            ],
        }
    )
    out = add_cluster(f).set_index(["ticker", "acceptance_dt"])["cluster"]
    assert out[("A", ts("2024-01-01 10:00"))] == 1  # future filings not counted
    assert out[("A", ts("2024-01-10 10:00"))] == 2
    assert out[("A", ts("2024-01-20 10:00"))] == 2  # x repeated -> distinct
    assert out[("A", ts("2024-03-01 10:00"))] == 1  # outside 30d window
    assert out[("B", ts("2024-01-10 10:00"))] == 1


def test_dedupe_five_trading_days():
    ev = pd.DataFrame(
        {
            "ticker": ["A"] * 4 + ["B"],
            "acceptance_dt": pd.date_range("2024-01-01", periods=5),
        }
    )
    out = dedupe_trading_days(ev, pd.Series([0, 3, 5, 9, 1]))
    # A@td0 kept, A@td3 dropped, A@td5 kept, A@td9 dropped (4 < 5), B kept
    assert out["ticker"].tolist() == ["A", "A", "B"]
    assert out.index.tolist() == [0, 2, 4]


def test_role_regexes():
    t = pd.Series(
        [
            "CEO",
            "Co-CEO, Dir",
            "Pres, CEO",
            "Chief Financial Officer",
            "SVP",
            "Vice President",
            "Director of Sales",
            "Indirect owner",
            "CFO",
            "10%",
            "Executive VP",
            "Chief Executive",
        ]
    )
    r = role_flags(t)
    assert r["is_ceo"].tolist() == [1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1]
    assert r["is_cfo"].tolist() == [0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0]
    assert r["is_vp"].tolist() == [0, 0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 0]
    assert not r["is_dir"].iloc[7] and r["is_dir"].iloc[6]
    assert not r["is_pres"].iloc[5] and r["is_pres"].iloc[2]


# ------------------------------------------------------------------ portfolio
def test_portfolio_single_trade_pnl_and_costs():
    ac = np.array([100, 100, 110, 110, 110], float)
    tr = pd.DataFrame(
        [
            {
                "entry_idx": 1,
                "entry_ts": ts("2024-03-05 16:00"),
                "exit_idx": 3,
                "e_adj": 100.0,
                "x_adj": 110.0,
                "c_in": 0.001,
                "c_out": 0.001,
                "after_close": True,
                "sym": "A",
                "beta": 1.0,
            }
        ]
    )
    res = simulate_portfolio(tr, 5, ac, ac_lookup=lambda s: ac)
    eq = (1 + res["ret"].dropna()).prod()
    expected = 0.9 + 0.1 / 1.001 * 1.10 * 0.999
    assert eq == pytest.approx(expected)
    assert res["n_pos"].iloc[1] == 1 and res["n_pos"].iloc[3] == 0


# ------------------------------------------------------------------ review follow-ups
def test_early_close_day_handling():
    from src.research.backtest_v2 import close_min

    cal = pd.DatetimeIndex(pd.to_datetime(["2024-11-27", "2024-11-29", "2024-12-02"]))
    pos = {d: i for i, d in enumerate(cal)}
    d = {"ro": np.array([1.0, 2.0, 3.0]), "rc": np.array([10.0, 20.0, 30.0])}
    assert close_min("2024-11-29") == 780
    # 14:00 on a 13:00-close day: the close already happened -> no same-day close
    assert (
        compute_entry("same_close", ts("2024-11-29 14:00"), None, d, cal, pos) is None
    )
    assert (
        compute_entry("same_close", ts("2024-11-29 12:00"), None, d, cal, pos).price
        == 20.0
    )
    b = bars("2024-11-29 13:00", 60)
    f = vwap_entry(b, ts("2024-11-29 13:10"), 1, pos)
    assert f.kind == "ext" and f.after_close


def test_rth_remainder_and_intraday_tpsl():
    from src.research.backtest_v2 import rth_remainder

    b = bars("2024-03-05 10:00", 400)
    b.loc[b["t"] == ts("2024-03-05 15:00"), "l"] = 9.0  # -10% later that day
    b.loc[b["t"] == ts("2024-03-05 16:30"), "h"] = 99.0  # after close: ignored
    f = vwap_entry(b, ts("2024-03-05 10:00"), 1, POS)
    hi, lo = rth_remainder(b, f)
    assert lo == 9.0 and hi < 99.0
    d = _daily([10] * 8, [10] * 8, [10] * 8, [10] * 8)
    k, px, why = tpsl_exit(f, d, 7, rem_hi=hi, rem_lo=lo)
    assert (k, why) == (1, "sl") and px == pytest.approx(f.price * 0.95)


def test_prior_gate_uses_only_pre_decision_volume():
    b = bars("2024-03-05 10:00", 60, vol=100)  # $1k/min everywhere
    b.loc[b["t"] >= ts("2024-03-05 10:20"), "v"] = 50000  # volume surge from 10:20
    # decision 10:20 (t=10:19:xx +1): window gate passes on the surge itself ...
    assert vwap_entry(b, ts("2024-03-05 10:18:30"), 1, POS) is not None
    # ... but the prior-5-min gate (10:15-10:20, $5k) must reject it
    assert vwap_entry(b, ts("2024-03-05 10:18:30"), 1, POS, gate="prior") is None
    assert vwap_entry(b, ts("2024-03-05 10:28:30"), 1, POS, gate="prior") is not None

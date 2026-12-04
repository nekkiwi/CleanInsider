"""8-K study helpers (synthetic data, no network)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.research import study8k as S
from src.research.backtest_v2 import Fill, simulate_portfolio

ET = "America/New_York"
CAL = pd.bdate_range("2020-01-06", periods=30)


def _d(o, h, lo, c, n=12):
    """Daily dict with factor 1 (raw = adjusted)."""

    def arr(x):
        a = np.full(n, np.nan)
        a[: len(x)] = x
        return a

    out = {
        "ao": arr(o),
        "ah": arr(h),
        "al": arr(lo),
        "ac": arr(c),
        "ro": arr(o),
        "rc": arr(c),
    }
    out["factor"] = np.where(np.isfinite(out["ac"]), 1.0, np.nan)
    return out


def _fill(kind="rth", day=0, price=100.0, pre=False):
    ts = pd.Timestamp("2020-01-06 11:00", tz=ET)
    return Fill(price, day, ts, 0.0007, kind, pre, False)


# ------------------------------------------------------------------ short bracket
def test_short_bracket_target_hit():
    d = _d([100] * 7, [101] * 7, [99, 94, 99, 99, 99, 99, 99], [100] * 7)
    x = S.tpsl_exit_side(_fill(), d, 10, 0.05, -1)
    assert x == (1, pytest.approx(95.0), "tp")


def test_short_bracket_stop_wins_ties():
    d = _d(
        [100] * 7, [100, 106, 100, 100, 100, 100, 100], [100, 94] + [100] * 5, [100] * 7
    )
    x = S.tpsl_exit_side(_fill(), d, 10, 0.05, -1)
    assert x[2] == "sl" and x[1] == pytest.approx(105.0)


def test_short_bracket_gap_up_fills_at_open():
    d = _d(
        [100, 110] + [100] * 5,
        [100, 112] + [100] * 5,
        [100, 108] + [100] * 5,
        [100] * 7,
    )
    x = S.tpsl_exit_side(_fill(), d, 10, 0.05, -1)
    assert x == (1, 110.0, "sl_gap")


def test_short_bracket_gap_down_target_at_open():
    d = _d(
        [100, 90] + [100] * 5, [100, 91] + [100] * 5, [100, 89] + [100] * 5, [100] * 7
    )
    x = S.tpsl_exit_side(_fill(), d, 10, 0.05, -1)
    assert x == (1, 90.0, "tp_gap")


def test_short_bracket_entry_day_remainder_stop_first():
    d = _d([100] * 7, [100] * 7, [100] * 7, [100] * 7)
    x = S.tpsl_exit_side(_fill(), d, 10, 0.05, -1, rem_hi=106, rem_lo=94)
    assert x == (0, pytest.approx(105.0), "sl")


def test_short_bracket_time_exit_and_mirror_of_long():
    d = _d([100] * 7, [102] * 7, [98] * 7, [100, 101, 99, 100, 97, 98, 99])
    s = S.tpsl_exit_side(_fill(), d, 10, 0.05, -1)
    lng = S.tpsl_exit_side(_fill(), d, 10, 0.05, 1)
    assert s == (5, 98.0, "time") and lng[:2] == (5, 98.0)


def test_short_bracket_beyond_data_end():
    d = _d([100] * 7, [100] * 7, [100] * 7, [100] * 7)
    assert S.tpsl_exit_side(_fill(), d, 3, 0.05, -1) is None


# ------------------------------------------------------------------ costs
def test_short_costs_borrow_and_ssr():
    c = S.trade_costs(-1, 89.0, 100.0, "2020-01-06", "2020-01-13")
    assert c["borrow"] == pytest.approx(7e-4)
    assert c["ssr"] and c["c_in"] == pytest.approx(0.0017)
    c2 = S.trade_costs(-1, 91.0, 100.0, "2020-01-06", "2020-01-06")
    assert not c2["ssr"] and c2["borrow"] == pytest.approx(1e-4)  # >= one day
    c3 = S.trade_costs(1, 80.0, 100.0, "2020-01-06", "2020-01-13")
    assert c3["borrow"] == 0 and not c3["ssr"] and c3["c_in"] == pytest.approx(7e-4)


def test_net_return_sign_and_multiplier():
    assert S.net_return(-1, -0.05, 7e-4, 7e-4, 5e-4) == pytest.approx(0.05 - 0.0019)
    assert S.net_return(1, 0.02, 7e-4, 7e-4, 0, 2.0) == pytest.approx(0.02 - 0.0028)


# ------------------------------------------------------------------ Holm
def test_holm_matches_manual():
    p = np.array([0.01, 0.04, 0.03, 0.005])
    adj = S.holm(p)
    # sorted: .005*4=.02, .01*3=.03, .03*2=.06, .04*1=.04 -> monotone .06
    assert adj.tolist() == pytest.approx([0.03, 0.06, 0.06, 0.02])


def test_holm_nan_counts_in_k():
    adj = S.holm(np.array([0.01, np.nan]))
    assert adj[0] == pytest.approx(0.02) and np.isnan(adj[1])


# ------------------------------------------------------------------ cooldown
def test_cooldown_drops_within_five_trading_days():
    t = [
        "2020-01-06 10:00",  # kept (td 0)
        "2020-01-10 10:00",  # td 4 -> dropped
        "2020-01-13 10:00",  # td 5 -> dropped (within 5)
        "2020-01-14 10:00",  # td 6 -> kept
        "2020-01-07 10:00",  # other issuer -> kept
    ]
    ev = pd.DataFrame(
        {
            "cik": [1, 1, 1, 1, 2],
            "acceptance_dt": pd.to_datetime(t).tz_localize(ET),
        }
    )
    keep = S.apply_cooldown(ev, CAL)
    assert keep.tolist() == [True, False, False, True, True]


def test_cooldown_counts_from_kept_event_only():
    t = ["2020-01-06 10:00", "2020-01-10 10:00", "2020-01-15 10:00"]
    ev = pd.DataFrame(
        {"cik": [1, 1, 1], "acceptance_dt": pd.to_datetime(t).tz_localize(ET)}
    )
    # td 0 kept, td 4 dropped, td 7 kept (7 - 0 > 5 even though 7 - 4 <= 5)
    assert S.apply_cooldown(ev, CAL).tolist() == [True, False, True]


# ------------------------------------------------------------------ earnings window
def _filings(rows):
    return pd.DataFrame(
        rows, columns=["cik", "accession", "acceptance_dt", "items", "form"]
    ).assign(
        acceptance_dt=lambda x: pd.to_datetime(x["acceptance_dt"]).dt.tz_localize(ET)
    )


def test_earnings_window_bounds():
    ev = pd.DataFrame(
        {
            "cik": [1, 2, 3, 4, 5],
            "accession": ["e1", "e2", "e3", "e4", "e5"],
            "acceptance_dt": pd.to_datetime(["2020-01-15 11:00"] * 5).tz_localize(ET),
        }
    )
    # event td = 2020-01-15 (idx 7); window = 2020-01-13 00:00 .. 2020-01-22 16:00
    f = _filings(
        [
            (1, "a", "2020-01-13 07:00", "2.02,9.01", "8-K"),  # first day -> hit
            (2, "b", "2020-01-10 16:05", "2.02", "8-K"),  # before -> no
            (3, "c", "2020-01-22 15:59", "2.02", "8-K"),  # exit day -> hit
            (4, "d", "2020-01-22 16:05", "2.02", "8-K"),  # after exit close -> no
            (5, "e", "2020-01-16 08:00", "8.01", "8-K"),  # not 2.02 -> no
        ]
    )
    flag = S.earnings_window_flag(ev, f, CAL)
    assert flag.tolist() == [True, False, True, False, False]


def test_earnings_window_ignores_own_filing_and_amendments():
    ev = pd.DataFrame(
        {
            "cik": [1, 1],
            "accession": ["own", "x"],
            "acceptance_dt": pd.to_datetime(["2020-01-15 11:00"] * 2).tz_localize(ET),
        }
    )
    f = _filings(
        [
            (1, "own", "2020-01-15 11:00", "2.02", "8-K"),
            (1, "amd", "2020-01-16 11:00", "2.02", "8-K/A"),
        ]
    )
    assert S.earnings_window_flag(ev, f, CAL).tolist() == [False, True]


# ------------------------------------------------------------------ bootstrap, DSR
def test_block_bootstrap_deterministic_and_covers_mean():
    rng = np.random.default_rng(0)
    x = pd.Series(rng.normal(0.01, 0.02, 200))
    cl = pd.Series(np.repeat(np.arange(50), 4))
    lo, hi = S.block_bootstrap_ci(x, cl)
    assert lo < x.mean() < hi
    assert (lo, hi) == S.block_bootstrap_ci(x, cl)


def test_clustered_t_equals_plain_with_singletons():
    x = pd.Series([0.01, 0.02, -0.005, 0.03, 0.0])
    t = S.clustered_t(x, pd.Series(range(5)))
    n = len(x)
    plain = x.mean() / np.sqrt(((x - x.mean()) ** 2).sum() / n**2)
    assert t == pytest.approx(plain)


def test_dsr_sigma_monotone():
    p_lo, sr0 = S.dsr_sigma(0.5 / np.sqrt(252), 1687, 0.28, 1500)
    p_hi, _ = S.dsr_sigma(3.0 / np.sqrt(252), 1687, 0.28, 1500)
    assert 0 <= p_lo < p_hi <= 1 and 0.8 < sr0 < 1.2


# ------------------------------------------------------------------ portfolio
def _trades(side):
    return pd.DataFrame(
        {
            "entry_idx": [1, 3],
            "entry_ts": pd.to_datetime(["2020-01-07", "2020-01-09"]),
            "exit_idx": [4, 6],
            "e_adj": [100.0, 50.0],
            "x_adj": [110.0, 45.0],
            "c_in": [7e-4, 7e-4],
            "c_out": [7e-4, 7e-4],
            "after_close": [False, False],
            "sym": ["A", "B"],
            "beta": [1.0, 1.0],
            "side": side,
        }
    )


def _ac():
    a = np.array([100, 100, 104, 106, 110, 110, 110, 110, 110, 110], float)
    b = np.array([50, 50, 50, 50, 48, 47, 45, 45, 45, 45], float)
    return {"A": a, "B": b}


def test_sided_portfolio_long_matches_original():
    ac = _ac()
    spy = np.linspace(100, 101, 10)
    t = _trades([1, 1])
    a = simulate_portfolio(t.drop(columns="side"), 10, spy, ac_lookup=ac.get)
    b = S.simulate_portfolio_sided(t, 10, spy, ac_lookup=ac.get)
    pd.testing.assert_frame_equal(a, b)


def test_sided_portfolio_short_profits_on_decline():
    ac = _ac()
    spy = np.full(10, 100.0)
    t = _trades([-1, -1]).assign(borrow=[0.0, 0.0])
    res = S.simulate_portfolio_sided(t, 10, spy, ac_lookup=ac.get)
    eq = (1 + res["ret"].fillna(0)).prod()
    # A short loses ~10 % of a 10 % slot, B short gains ~10 % of ~10 % slot
    assert eq == pytest.approx(1 - 0.01 + 0.0099, abs=1e-3)
    assert res["n_pos"].iloc[-1] == 0


# ------------------------------------------------------------------ reaction path
def test_reaction_path_from_last_trade():
    cal = pd.DatetimeIndex(pd.bdate_range("2020-01-06", periods=10))
    pos = {d: i for i, d in enumerate(cal)}
    n = len(cal)
    c = np.full(n, 100.0)
    d = {k: c.copy() for k in ("ac", "ao", "rc")}
    d["factor"] = np.ones(n)
    spy = {k: c.copy() for k in ("ac", "ao", "rc")}
    spy["factor"] = np.ones(n)
    d["ac"][0] = 110.0
    t = pd.date_range("2020-01-06 10:00", periods=60, freq="min", tz=ET)
    b = pd.DataFrame({"t": t, "c": np.r_[[100.0] * 30, [105.0] * 30]})
    sb = pd.DataFrame({"t": t, "c": np.full(60, 100.0)})
    t0 = pd.Timestamp("2020-01-06 10:29:30", tz=ET)
    r = S.reaction_path(t0, b, sb, d, spy, cal, pos, n - 1)
    assert r["base"] == "last_trade"
    assert r["m1"] == pytest.approx(0.0)  # bar 10:30 not closed by 10:30:30
    assert r["m5"] == pytest.approx(0.05)
    assert r["close"] == pytest.approx(0.10)

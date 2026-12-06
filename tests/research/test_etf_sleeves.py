"""ETF sleeve library (synthetic data, no network)."""

from __future__ import annotations

import io
import zipfile

import numpy as np
import pandas as pd
import pytest

from src.research import etf_sleeves as E


def _bdays(start="2018-01-01", periods=800):
    return pd.bdate_range(start, periods=periods)


def _prices(dates, seed=0, cols=("A", "B")):
    rng = np.random.default_rng(seed)
    r = rng.normal(0.0003, 0.01, size=(len(dates), len(cols)))
    return pd.DataFrame(100 * np.cumprod(1 + r, axis=0), index=dates, columns=cols)


# ----------------------------------------------------------------------------- rf
def test_dtb3_daily_rf_formula_weekend_and_ffill():
    dates = pd.DatetimeIndex(["2024-01-04", "2024-01-05", "2024-01-08", "2024-01-09"])
    dtb3 = pd.Series([5.0, 4.0], index=pd.DatetimeIndex(["2024-01-04", "2024-01-08"]))
    rf = E.dtb3_to_daily_rf(dtb3, dates)
    p5 = 1 - 0.05 * 91 / 360
    p4 = 1 - 0.04 * 91 / 360
    assert rf.iloc[0] == 0.0
    assert rf.iloc[1] == pytest.approx((1 / p5) ** (1 / 91) - 1)
    # Monday: 3 calendar days at the yield forward-filled from Thursday (5 %)
    assert rf.iloc[2] == pytest.approx((1 / p5) ** (3 / 91) - 1)
    # Tuesday uses Monday's yield
    assert rf.iloc[3] == pytest.approx((1 / p4) ** (1 / 91) - 1)
    # 5 % discount -> ~5.2 % effective annual
    assert ((1 / p5) ** (365 / 91) - 1) == pytest.approx(0.0523, abs=5e-4)


def test_parse_dtb3_drops_missing():
    s = E.parse_dtb3(
        "observation_date,DTB3\n2024-01-01,\n2024-01-02,5.2\n2024-01-03,.\n"
    )
    assert list(s.index) == [pd.Timestamp("2024-01-02")]
    assert s.iloc[0] == 5.2


# ----------------------------------------------------------------------------- calendar
def test_month_end_dates_skip_incomplete_last_month():
    d = pd.DatetimeIndex(
        ["2024-01-30", "2024-01-31", "2024-02-28", "2024-02-29", "2024-03-01"]
    )
    me = E.month_end_dates(d)
    assert list(me) == [pd.Timestamp("2024-01-31"), pd.Timestamp("2024-02-29")]
    nxt = E.next_dates(d, me)
    assert list(nxt) == [pd.Timestamp("2024-02-28"), pd.Timestamp("2024-03-01")]


# ----------------------------------------------------------------------------- signals
def test_faber_sma_value_and_warmup():
    d = _bdays("2018-01-01", 300)
    px = _prices(d)
    me = E.month_end_dates(d)
    sig = E.faber_sma_signal(px, me, window=10)
    assert sig.iloc[:9].isna().all().all()
    k = 11
    closes = px["A"].reindex(me[k - 9 : k + 1])
    assert sig["A"].iloc[k] == float(closes.iloc[-1] > closes.mean())


@pytest.mark.parametrize("which", ["sma", "mom"])
def test_signals_have_no_look_ahead(which):
    d = _bdays("2016-01-01", 900)
    px = _prices(d, seed=3)
    tb = pd.Series(100 * 1.0001 ** np.arange(len(d)), index=d)
    me = E.month_end_dates(d)

    def run(p, t):
        if which == "sma":
            return E.faber_sma_signal(p, me)
        return E.abs_momentum_signal(p, t, me)

    base = run(px, tb)
    s = me[20]
    later = d[d > s]
    px2, tb2 = px.copy(), tb.copy()
    px2.loc[later, :] *= 3.0  # every later price, incl. later month-ends
    tb2.loc[later] *= 0.2
    pert = run(px2, tb2)
    pd.testing.assert_frame_equal(base.loc[:s], pert.loc[:s])
    assert not base.loc[me[21] :].equals(pert.loc[me[21] :])
    # an intra-month price before s is never used
    px3 = px.copy()
    mid = d[(d < s) & ~d.isin(me)][-3]
    px3.loc[mid, :] *= 5.0
    pd.testing.assert_frame_equal(base, run(px3, tb))


def test_abs_momentum_vs_tbill():
    me = pd.date_range("2020-01-31", periods=14, freq="ME")
    a = pd.Series(np.r_[100.0, np.full(11, 101.0), 104.0, 101.0], index=me)
    tb = pd.Series(np.r_[100.0, np.full(11, 101.0), 103.0, 103.0], index=me)
    sig = E.abs_momentum_signal(a.to_frame("A"), tb, me, lookback=12)
    assert sig["A"].iloc[:12].isna().all()
    assert sig["A"].iloc[12] == 1.0  # +4 % vs +3 %
    assert sig["A"].iloc[13] == 0.0  # 0 % vs +2 %


def test_trend_weights_tbill_and_optional():
    idx = pd.DatetimeIndex(["2020-01-31", "2020-02-28", "2020-03-31"])
    sig = pd.DataFrame(
        {"A": [np.nan, 1.0, 1.0], "B": [1.0, 0.0, 1.0], "C": [1.0, np.nan, 1.0]},
        index=idx,
    )
    w = E.trend_weights(sig, optional=("C",))
    assert list(w.index) == list(idx[1:])  # required A missing on Jan
    feb = w.loc["2020-02-28"]  # C missing -> 1/2 each over A, B; B off
    assert feb["A"] == 0.5 and feb["B"] == 0.0 and feb[E.TBILL] == 0.5
    mar = w.loc["2020-03-31"]
    assert mar[E.TBILL] == 0.0 and mar["A"] == pytest.approx(1 / 3)
    assert np.allclose(w.sum(axis=1), 1.0)


# ----------------------------------------------------------------------------- builder
def _setup():
    d = pd.DatetimeIndex(
        [
            "2020-01-29",
            "2020-01-30",
            "2020-01-31",
            "2020-02-03",
            "2020-02-04",
            "2020-02-05",
            "2020-02-28",
            "2020-03-02",
            "2020-03-03",
        ]
    )
    ret = pd.DataFrame({"A": 0.0, "B": 0.0}, index=d)
    return d, ret


def test_trade_executes_day_after_signal_and_costs():
    d, ret = _setup()
    ret.loc["2020-02-04", "A"] = 0.10  # day after the trade day
    ret.loc["2020-02-03", "A"] = 0.02  # the trade day itself
    targets = pd.DataFrame(
        {"A": [0.0, 1.0], "B": [1.0, 0.0]},
        index=pd.DatetimeIndex(["2019-12-31", "2020-01-31"]),
    )
    # opening trade for the 2019-12-31 target is the first date of ret
    s = E.build_sleeve(ret, targets, {"A": 2.0, "B": 5.0})
    assert s.index[0] == pd.Timestamp("2020-01-30")
    # 2020-02-03: still all-B (no gain from A), trade at the close: sell B, buy A
    row = s.loc["2020-02-03"]
    assert row["rebal"]
    assert row["turnover"] == pytest.approx(1.0)
    assert row["cost"] == pytest.approx((2 + 5) / 1e4)
    assert row["ret"] == pytest.approx(-(2 + 5) / 1e4)
    # 2020-02-04: now all-A
    assert s.loc["2020-02-04", "ret"] == pytest.approx(0.10)
    assert s.loc["2020-02-04", "flow_cost"] == pytest.approx(2 / 1e4)
    assert not s.loc["2020-02-04", "rebal"]


def test_cost_scales_with_gross_and_costs_x2():
    d, ret = _setup()
    ret.loc["2020-02-03", "A"] = 0.10
    targets = pd.DataFrame(
        {"A": [0.5, 0.5], "B": [0.5, 0.5]},
        index=pd.DatetimeIndex(["2019-12-31", "2020-01-31"]),
    )
    s = E.build_sleeve(ret, targets, {"A": 2.0, "B": 2.0})
    g = 0.05
    wa = 0.55 / 1.05
    dw = 2 * abs(wa - 0.5)
    k = dw * 2 / 1e4
    row = s.loc["2020-02-03"]
    assert row["turnover"] == pytest.approx(dw / 2)
    assert row["cost"] == pytest.approx(k * (1 + g))
    assert row["ret"] == pytest.approx(g - k * (1 + g))
    # value identity: V_t = V_{t-1} (1 + g) (1 - k)
    assert 1 + row["ret"] == pytest.approx((1 + g) * (1 - k))


def test_weights_drift_between_rebalances():
    d, ret = _setup()
    ret.loc["2020-02-04", "A"] = 0.10
    ret.loc["2020-02-05", "A"] = -0.05
    ret.loc["2020-02-05", "B"] = 0.02
    targets = pd.DataFrame(
        {"A": [0.5, 0.5], "B": [0.5, 0.5]},
        index=pd.DatetimeIndex(["2019-12-31", "2020-01-31"]),
    )
    s = E.build_sleeve(ret, targets, {"A": 0.0, "B": 0.0}, rf_assets=("B",))
    wa = 0.55 / 1.05
    assert s.loc["2020-02-05", "ret"] == pytest.approx(wa * -0.05 + (1 - wa) * 0.02)
    assert s.loc["2020-02-05", "w_rf"] == pytest.approx(1 - wa)


def test_ret_mid_uses_held_weights():
    d, ret = _setup()
    mid = ret.copy()
    mid.loc["2020-02-04", "A"] = 0.03
    mid.loc["2020-02-04", "B"] = -0.01
    targets = pd.DataFrame(
        {"A": [0.25], "B": [0.75]}, index=pd.DatetimeIndex(["2019-12-31"])
    )
    s = E.build_sleeve(ret, targets, {"A": 0.0, "B": 0.0}, mid=mid)
    assert s.loc["2020-02-04", "ret_mid"] == pytest.approx(0.25 * 0.03 - 0.75 * 0.01)


def test_switch_cost_charged_once():
    d, ret = _setup()
    targets = pd.DataFrame({"T": [1.0]}, index=pd.DatetimeIndex(["2019-12-31"]))
    ret = pd.DataFrame({"T": 0.0}, index=d)
    sw = {pd.Timestamp("2020-02-05"): ("T", 4 / 1e4)}
    s = E.build_sleeve(ret, targets, {"T": 2.0}, switches=sw)
    assert s["cost"].sum() == pytest.approx(4 / 1e4)
    assert s.loc["2020-02-05", "turnover"] == pytest.approx(1.0)


def test_missing_return_of_held_asset_raises():
    d, ret = _setup()
    ret.loc["2020-02-04", "A"] = np.nan
    targets = pd.DataFrame(
        {"A": [1.0], "B": [0.0]}, index=pd.DatetimeIndex(["2019-12-31"])
    )
    with pytest.raises(ValueError):
        E.build_sleeve(ret, targets, {"A": 0.0, "B": 0.0})
    # a NaN on an asset with zero weight is fine
    ret.loc["2020-02-04", "A"] = 0.0
    ret.loc["2020-02-04", "B"] = np.nan
    E.build_sleeve(ret, targets, {"A": 0.0, "B": 0.0})


# ----------------------------------------------------------------------------- splice
def test_splice_continuity_and_preference():
    d = _bdays("2020-01-01", 12)
    prim = pd.Series(np.nan, index=d)
    prim.iloc[6:] = 0.01
    p1 = pd.Series(np.nan, index=d)
    p1.iloc[3:] = 0.02
    p2 = pd.Series(0.03, index=d)
    s, seg = E.splice_returns(prim, [("p1", p1), ("p2", p2)], "prim")
    assert (s.iloc[6:] == 0.01).all()
    assert (s.iloc[3:6] == 0.02).all()  # preferred proxy where it exists
    assert (s.iloc[:3] == 0.03).all()
    assert [x["source"] for x in seg] == ["p2", "p1", "prim"]
    assert seg[1]["start"] == d[3] and seg[1]["end"] == d[5]
    # chained level: the spliced index moves exactly like each source in its range
    lv = E.level_from_returns(s)
    ratio = lv.iloc[6:] / E.level_from_returns(prim).reindex(lv.index[6:])
    assert np.allclose(ratio, ratio.iloc[0])


def test_returns_on_calendar_asof_fill():
    lvl = pd.Series(
        [100.0, 110.0], index=pd.DatetimeIndex(["2020-01-01", "2020-01-03"])
    )
    cal = pd.DatetimeIndex(["2019-12-31", "2020-01-02", "2020-01-03", "2020-01-06"])
    r = E.returns_on_calendar(lvl, cal)
    assert np.isnan(r.iloc[0]) and np.isnan(r.iloc[1])  # no level before Jan-1
    assert r.iloc[2] == pytest.approx(0.10)
    assert np.isnan(r.iloc[3])  # beyond the series' last date


# ----------------------------------------------------------------------------- parsers
def test_parse_french_daily_value_weighted_block():
    csv = (
        "This file was created using the 202609 CRSP database.\n"
        "\n"
        "  Average Value Weighted Returns -- Daily\n"
        ",Lo PRIOR,PRIOR 2,Hi PRIOR\n"
        "20200102,  1.00,  0.50,  2.00\n"
        "20200103, -99.99,  0.10, -1.50\n"
        "\n"
        "  Average Equal Weighted Returns -- Daily\n"
        ",Lo PRIOR,PRIOR 2,Hi PRIOR\n"
        "20200102,  9.00,  9.00,  9.00\n"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("x.CSV", csv)
    s = E.parse_french_daily(buf.getvalue(), "Hi PRIOR")
    assert list(s.round(6)) == [0.02, -0.015]
    lo = E.parse_french_daily(buf.getvalue(), "Lo PRIOR")
    assert list(lo.index) == [pd.Timestamp("2020-01-02")]  # -99.99 = missing


def test_tr_from_raw_and_missing_cash():
    d = _bdays("2020-01-01", 16)
    close = pd.Series([100.0, 101, 100] + [100.0] * 8 + [101.0] * 5, index=d)
    raw = pd.DataFrame({"open": close, "close": close, "dividends": 0.0})
    raw.loc[d[2], "dividends"] = 1.0  # ex-date: price drops 1 but holder keeps 1
    tr = E.tr_from_raw(raw)
    assert tr["ret"].iloc[2] == pytest.approx(0.0)
    assert tr["mid"].iloc[2] == pytest.approx(0.0)
    # reference has an extra distribution on d[12] that Yahoo misses
    ref = tr["ret"].copy()
    ref.iloc[12] += 0.005
    fix = E.infer_missing_cash(raw, ref)
    assert list(fix.index) == [d[12]]
    assert fix.iloc[0] == pytest.approx(0.005 * 101)
    # ... but not when Yahoo already lists a distribution nearby
    ref1 = tr["ret"].copy()
    ref1.iloc[5] += 0.005
    assert E.infer_missing_cash(raw, ref1).empty
    # a bad reference close that reverses next day is not a distribution
    ref2 = tr["ret"].copy()
    ref2.iloc[11] += 0.01
    ref2.iloc[12] -= 0.01
    assert E.infer_missing_cash(raw, ref2).empty


def test_window_stats_and_maxdd():
    d = _bdays("2020-01-01", 5)
    r = pd.Series([0.0, 0.10, -0.20, 0.05, 0.0], index=d)
    ret, dd = E.window_stats(r, str(d[0].date()), str(d[3].date()))
    assert ret == pytest.approx(1.1 * 0.8 * 1.05 - 1)
    assert dd == pytest.approx(0.20)
    assert np.isnan(E.window_stats(r, "2019-01-01", "2020-01-03")[0])

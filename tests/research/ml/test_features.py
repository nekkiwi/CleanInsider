"""Point-in-time feature tests (synthetic data), incl. the leakage test: features
for an event must not change when all data after its acceptance time is deleted."""

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(
    0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
)

from src.research.ml.features import (  # noqa: E402
    DPOS_CAP,
    FEATURE_COLS,
    count_in_window,
    distinct_in_window,
    event_features,
    filing_features,
    intraday_features,
    other_officer_flag,
)

ET = "America/New_York"


def _daily(n, seed):
    rng = np.random.default_rng(seed)
    ac = 50 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    return {
        "ac": ac,
        "ah": ac * 1.01,
        "al": ac * 0.99,
        "rc": ac * 0.9,
        "dollar_vol": rng.uniform(5e6, 2e7, n),
        "factor": np.full(n, 1 / 0.9),
    }


def _minute(day: pd.Timestamp, seed=0):
    rng = np.random.default_rng(seed)
    t = pd.date_range(
        day + pd.Timedelta(hours=4),
        day + pd.Timedelta(hours=20),
        freq="1min",
        inclusive="left",
        tz=ET,
    )
    nxt = pd.date_range(
        day + pd.Timedelta(days=1, hours=4),
        day + pd.Timedelta(days=1, hours=10, minutes=30),
        freq="1min",
        tz=ET,
    )
    t = t.append(nxt)
    c = 45 * np.exp(np.cumsum(rng.normal(0, 0.001, len(t))))
    return pd.DataFrame({"t": t, "o": c * 0.999, "c": c, "v": 100.0, "vw": c})


@pytest.fixture
def world():
    cal = pd.bdate_range("2020-01-01", periods=400)
    k = 300
    day = cal[k]
    t_acc = pd.Timestamp(day).tz_localize(ET) + pd.Timedelta(
        hours=11, minutes=17, seconds=30
    )
    d, spy = _daily(len(cal), 1), _daily(len(cal), 2)
    bars = _minute(pd.Timestamp(day))
    tn = np.datetime64(t_acc.tz_localize(None), "ns")
    ins = np.sort(
        np.array(
            [
                tn - np.timedelta64(400, "D"),
                tn - np.timedelta64(100, "D"),
                tn - np.timedelta64(1, "h"),
                tn,
                tn + np.timedelta64(2, "D"),
            ]
        )
    )
    iss_t = np.sort(
        np.array(
            [
                tn - np.timedelta64(40, "D"),
                tn - np.timedelta64(10, "D"),
                tn - np.timedelta64(5, "D"),
                tn,
                tn + np.timedelta64(1, "s"),
                tn + np.timedelta64(3, "D"),
            ]
        )
    )
    iss_k = np.array(["a", "b", "c", "me", "z", "y"])
    ev = {
        "acceptance_dt": t_acc,
        "trade_date": pd.Timestamp(day) - pd.Timedelta(days=2),
        "price": 46.0,
        "qty": 1000.0,
        "value": 46000.0,
        "owned_after": 11000.0,
        "is_ceo": True,
        "is_cfo": False,
        "is_pres": False,
        "is_other_officer": False,
        "is_dir": True,
        "is_10pct": False,
    }
    return dict(
        cal=cal,
        k=k,
        t_acc=t_acc,
        d=d,
        spy=spy,
        bars=bars,
        ins=ins,
        iss_t=iss_t,
        iss_k=iss_k,
        ev=ev,
    )


def _feats(w, d=None, spy=None, bars=None, ins=None, iss_t=None, iss_k=None):
    return event_features(
        w["ev"],
        d if d is not None else w["d"],
        spy if spy is not None else w["spy"],
        w["k"] - 1,
        bars if bars is not None else w["bars"],
        ins if ins is not None else w["ins"],
        iss_t if iss_t is not None else w["iss_t"],
        iss_k if iss_k is not None else w["iss_k"],
    )


def _truncate_daily(d, cut):
    return {k: np.r_[v[:cut], np.full(len(v) - cut, np.nan)] for k, v in d.items()}


def test_leakage_delete_everything_after_acceptance(world):
    w = world
    full = _feats(w)
    tn = np.datetime64(w["t_acc"].tz_localize(None), "ns")
    b = w["bars"]
    keep = w["iss_t"] <= tn
    trunc = _feats(
        w,
        d=_truncate_daily(w["d"], w["k"]),  # bars dated >= acceptance date removed
        spy=_truncate_daily(w["spy"], w["k"]),
        bars=b[b["t"] + pd.Timedelta(minutes=1) <= w["t_acc"]].reset_index(drop=True),
        ins=w["ins"][w["ins"] <= tn],
        iss_t=w["iss_t"][keep],
        iss_k=w["iss_k"][keep],
    )
    a = np.array([full[c] for c in FEATURE_COLS], float)
    b_ = np.array([trunc[c] for c in FEATURE_COLS], float)
    assert np.allclose(a, b_, equal_nan=True)
    assert np.isfinite(a).sum() >= len(FEATURE_COLS) - 1


def test_perturbing_future_changes_nothing_but_past_does(world):
    w = world
    base = _feats(w)
    d2 = {k: v.copy() for k, v in w["d"].items()}
    for k in ("ac", "ah", "al", "rc", "dollar_vol"):
        d2[k][w["k"] :] *= 3.0  # acceptance day and later
    b2 = w["bars"].copy()
    late = b2["t"] + pd.Timedelta(minutes=1) > w["t_acc"]
    b2.loc[late, ["o", "c"]] *= 5.0
    assert _feats(w, d=d2, bars=b2) == pytest.approx(base, nan_ok=True)
    d3 = {k: v.copy() for k, v in w["d"].items()}
    d3["ac"][w["k"] - 1] *= 1.5  # last completed day before acceptance
    assert _feats(w, d=d3)["ret_1d"] != pytest.approx(base["ret_1d"])


def test_intraday_bar_completion_boundary():
    day = pd.Timestamp("2021-03-03")
    t = pd.date_range(
        day + pd.Timedelta(hours=9, minutes=30), periods=40, freq="1min", tz=ET
    )
    bars = pd.DataFrame({"t": t, "o": 100.0, "c": np.arange(40) + 100.0})
    t_acc = t[0] + pd.Timedelta(minutes=35, seconds=30)
    f = intraday_features(bars, t_acc)
    # last complete bar starts at 09:30+34 -> close 134; bar 35 is incomplete
    assert f["ret_open_to_acc"] == pytest.approx(134 / 100 - 1)
    # 5 min earlier: last bar complete by 10:00:30 is the 09:59 bar (close 129)
    assert f["ret_last5m"] == pytest.approx(134 / 129 - 1)
    assert f["ret_last30m"] == pytest.approx(134 / 104 - 1)
    assert f["minutes_since_open"] == pytest.approx(35.5)
    # acceptance within the first minute: no complete RTH bar
    f0 = intraday_features(bars, t[0] + pd.Timedelta(seconds=40))
    assert np.isnan(f0["ret_open_to_acc"])


def test_history_windows():
    t = np.datetime64("2022-06-01T12:00:00", "ns")
    times = np.sort(
        np.array(
            [
                t - np.timedelta64(366, "D"),
                t - np.timedelta64(365, "D"),
                t - np.timedelta64(1, "D"),
                t,
                t + np.timedelta64(1, "s"),
            ]
        )
    )
    assert count_in_window(times, t, 365, inclusive_end=False) == 2
    assert count_in_window(times, t, 365, inclusive_end=True) == 3
    keys = np.array(["a", "b", "b", "c", "d"])
    assert distinct_in_window(times, keys, t, 365) == 2  # b, c (d is in the future)


def test_filing_features_ownership():
    ev = {
        "acceptance_dt": pd.Timestamp("2022-01-05 10:00", tz=ET),
        "trade_date": pd.Timestamp("2022-01-03"),
        "price": 11.0,
        "qty": 10.0,
        "value": 110.0,
        "owned_after": 110.0,
    }
    f = filing_features(ev, prev_close=10.0)
    assert f["dpos_own"] == pytest.approx(0.1)
    assert f["insider_px_vs_prev"] == pytest.approx(0.1)
    assert f["filing_lag_days"] == 2
    ev["owned_after"] = 10.0  # no prior holdings
    assert filing_features(ev, 10.0)["dpos_own"] == DPOS_CAP


def test_other_officer_flag():
    t = pd.Series(["EVP, COO", "CEO", "Dir", "General Counsel", "Pres, COO", None])
    z = np.zeros(6, bool)
    ceo = np.array([0, 1, 0, 0, 0, 0], bool)
    pres = np.array([0, 0, 0, 0, 1, 0], bool)
    got = other_officer_flag(t, ceo, z, pres).tolist()
    assert got == [True, False, False, True, False, False]

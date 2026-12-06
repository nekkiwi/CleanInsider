"""S3a universe / signal / sleeve mechanics on synthetic panels (no data/)."""

import numpy as np
import pandas as pd
import pytest

from src.research import s3a
from src.research.ticker_pit import TickerPIT


def make_panel(n_days=300, series=None):
    cal = pd.bdate_range("2020-01-01", periods=n_days)
    series = series or {}
    syms = list(series)
    rc = np.vstack([series[s]["rc"] for s in syms])
    ac = np.vstack([series[s].get("ac", series[s]["rc"]) for s in syms])
    ao = ac.copy()
    dv = np.vstack([series[s].get("dv", np.full(n_days, 1e7)) for s in syms])
    return s3a.Panel(cal, syms, rc, ac, ao, dv)


# ------------------------------------------------------------------ split / shares
def test_split_ratio_adjusts_shares_after_a_split():
    n = 300
    rc = np.full(n, 100.0)
    rc[200:] = 50.0  # 2:1 split on day 200, adjusted series flat at 50
    p = make_panel(n, {"A": {"rc": rc, "ac": np.full(n, 50.0)}})
    i = p.idx["A"]
    f_end, f_t = p.factor_at(i, 150), p.factor_at(i, 250)
    assert s3a.split_ratio(f_end, f_t) == pytest.approx(2.0)
    # 1,000 pre-split shares at $50 post-split = 2,000 x 50 = 100,000
    assert 1000 * s3a.split_ratio(f_end, f_t) * rc[250] == pytest.approx(100_000)


def test_split_ratio_ignores_dividend_drift():
    assert s3a.split_ratio(0.97, 1.0) == 1.0
    assert s3a.split_ratio(np.nan, 1.0) == 1.0
    assert s3a.split_ratio(1.0, 0.25) == pytest.approx(0.25)  # reverse split 1:4


# ------------------------------------------------------------------ eligibility
def test_eligibility_price_volume_and_valid_sessions():
    n = 40
    ok = {"rc": np.full(n, 20.0), "dv": np.full(n, 6e6)}
    cheap = {"rc": np.full(n, 4.0), "dv": np.full(n, 6e6)}
    thin = {"rc": np.full(n, 20.0), "dv": np.full(n, 4e6)}
    gappy_rc = np.full(n, 20.0)
    gappy_rc[n - 20 : n - 14] = np.nan  # 6 missing of the last 20 -> 14 valid
    gappy = {"rc": gappy_rc, "dv": np.full(n, 6e6)}
    p = make_panel(n, {"ok": ok, "cheap": cheap, "thin": thin, "gappy": gappy})
    e = p.eligible(n - 1)
    assert list(e) == [True, False, False, False]


# ------------------------------------------------------------------ momentum
def test_momentum_12_1_and_validity():
    n = 300
    px = np.linspace(10, 40, n)
    holes = px.copy()
    holes[50:110] = np.nan  # 60 missing -> < 200 valid in window
    splice = px.copy()
    splice[120:135] = np.nan  # 15-session hole -> spliced-symbol guard
    p = make_panel(n, {"a": {"rc": px}, "h": {"rc": holes}, "s": {"rc": splice}})
    j = n - 1
    m = p.momentum(np.array([0, 1, 2]), j)
    assert m[0] == pytest.approx(px[j - 21] / px[j - 252] - 1)
    assert np.isnan(m[1]) and np.isnan(m[2])
    assert np.isnan(p.momentum(np.array([0]), 251)[0])  # not enough history


def test_artifact_guard():
    n = 400
    rc = np.full(n, 20.0)
    ac = np.full(n, 20.0)
    ac[:100] = 10.0  # adjusted jump x2 at day 100 with a flat raw price
    p = make_panel(n, {"x": {"rc": rc, "ac": ac}})
    assert p.artifact(np.array([0]), 299)[0]
    assert not p.artifact(np.array([0]), 99)[0]
    assert not p.artifact(np.array([0]), 100 + s3a.ART_WINDOW + 1)[0]


# ------------------------------------------------------------------ ticker map
def test_map_tickers_reuse_guard_and_collisions():
    obs = pd.DataFrame(
        {
            "cik": ["1", "2", "3", "4"],
            "ticker": ["OLD", "OLD", "DUP", "DUP"],
            "date": pd.to_datetime(
                ["2019-01-02", "2019-06-03", "2019-05-01", "2019-05-01"]
            ),
            "source": "form345",
            "n": 1,
        }
    )
    tp = TickerPIT(obs)
    # cik 1's ticker moved on to cik 2 -> guard drops cik 1; DUP tie -> dropped
    got = s3a.map_tickers(tp, [1, 2, 3, 4], "2019-07-01")
    assert got == {2: "OLD"}
    # before cik 2 shows up, cik 1 still owns OLD
    assert s3a.map_tickers(tp, [1, 2], "2019-03-01") == {1: "OLD"}
    # the observation dated t itself is not visible at t
    assert s3a.map_tickers(tp, [2], "2019-06-03") == {}
    assert s3a.map_tickers(tp, [1, 2], "2019-07-01", known={"X"}) == {}


# ------------------------------------------------------------------ selection
def test_composite_top_decile():
    rng = np.random.default_rng(0)
    mom, gpa = rng.normal(size=95), rng.normal(size=95)
    comp, held = s3a.composite_select(mom, gpa)
    assert held.sum() == 10  # round(9.5) half up
    assert comp[held].min() >= comp[~held].max()
    assert s3a.composite_select([1.0], [1.0])[1].tolist() == [True]


def test_month_ends():
    cal = pd.bdate_range("2020-01-01", "2020-03-31")
    me = s3a.month_ends(cal, "2020-01", "2020-02")
    assert [cal[j].date().isoformat() for j in me] == ["2020-01-31", "2020-02-28"]


def test_cost_per_side():
    c = s3a.cost_per_side(np.array([1e6, 1e12, np.nan]))
    assert c == pytest.approx([10e-4 + 30e-4, 10e-4 + 2e-4, 10e-4 + 50e-4])


# ------------------------------------------------------------------ simulate
def _sim(ac, rc, targets, haircut=0.0, bil=None):
    m = ac.shape[1]
    cal = pd.bdate_range("2021-01-01", periods=m)
    last_valid = np.array([np.flatnonzero(np.isfinite(r)).max() for r in ac], dtype=int)
    adv = np.full(ac.shape, 1e12)  # 2 bps half spread
    return s3a.simulate(
        cal, targets, ac, ac.copy(), rc, adv, last_valid, sorted(targets), bil, haircut
    )


def test_simulate_returns_and_costs():
    ac = np.array([[10, 10, 11, 11.0], [10, 10, 10, 9.0]])
    s = _sim(ac, ac, {1: {0: 0.5, 1: 0.5}})
    c = 12e-4  # 10 bps + 2 bps
    assert s["cost"].iloc[1] == pytest.approx(c)  # cash -> fully invested
    assert s["turnover"].iloc[1] == pytest.approx(1.0)
    assert s["ret"].iloc[1] == pytest.approx(-c)
    assert s["ret"].iloc[2] == pytest.approx(0.05)
    w0 = 0.5 * 1.1 / 1.05
    assert s["ret"].iloc[3] == pytest.approx((1 - w0) * -0.1)
    assert s["flow_cost"].iloc[2] == pytest.approx(c)
    assert s["rebal"].tolist() == [False, True, False, False]


def test_simulate_delisting_to_cash_and_haircut():
    ac = np.array([[10, 10, 4, np.nan, np.nan], [10, 10, 10, 10, 10.0]])
    s = _sim(ac, ac, {1: {0: 0.5, 1: 0.5}})
    assert s["ret"].iloc[2] == pytest.approx(0.5 * -0.6)
    assert s["ret"].iloc[3] == pytest.approx(0.0)  # held at last close -> cash
    s30 = _sim(ac, ac, {1: {0: 0.5, 1: 0.5}}, haircut=0.3)
    w = 0.5 * 0.4 / 0.7  # weight of the delisted name after day 2
    assert s30["ret"].iloc[3] == pytest.approx(-0.3 * w)
    # last raw close >= $5 -> no haircut
    ac2 = np.array([[10, 10, 6, np.nan, np.nan], [10, 10, 10, 10, 10.0]])
    assert _sim(ac2, ac2, {1: {0: 0.5, 1: 0.5}}, haircut=0.3)["ret"].iloc[3] == 0


def test_simulate_empty_target_holds_bil():
    ac = np.array([[10, 10, 11.0]])
    b = np.array([100, 100.01, 100.02])
    s = _sim(ac, ac, {1: {}}, bil=(b, b))
    assert s["w_rf"].tolist() == [1.0, 1.0, 1.0]
    assert s["ret"].iloc[2] == pytest.approx(100.02 / 100.01 - 1)
    assert s["cost"].sum() == 0.0

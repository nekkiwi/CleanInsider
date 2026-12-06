"""Synthetic tests for the idle-cash combined-account simulator
(src/research/idle_cash.py; docs/PREREG_IDLE_CASH.md). No data/ or network."""

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.research import idle_cash as ic  # noqa: E402
from src.research.backtest_v2 import simulate_portfolio  # noqa: E402

NAV0 = 100_000.0


def make_dates(start="2023-01-02", n=30):
    return pd.bdate_range(start, periods=n)


def make_trades(dates, specs, sym="XYZ"):
    """specs: list of (entry_pos, exit_pos, x_adj) with e_adj = 100."""
    rows = []
    for i, (e, x, xp) in enumerate(specs):
        rows.append(
            {
                "event_id": i + 1,
                "ticker": sym,
                "entry_pos": e,
                "exit_pos": x,
                "entry_ts": pd.Timestamp(dates[e]) + pd.Timedelta(hours=10, minutes=i),
                "e_adj": 100.0,
                "x_adj": float(xp),
                "c_in": 0.0,
                "c_out": 0.0,
            }
        )
    return pd.DataFrame(rows)


def flat_marks(n, px=100.0, sym="XYZ"):
    return {sym: np.full(n, px)}


def check_conservation(sim):
    d = sim.daily
    lhs = d["cash"] + d["tbill"] + d["risky"] + d["a_val"] - d["debit"]
    assert np.allclose(lhs, d["nav"], rtol=0, atol=1e-6)
    assert (d["cash"] >= -1e-6).all()


# ------------------------------------------------------------------ mechanics
def test_conservation_and_s1_flat_equals_s0():
    dates = make_dates(n=25)
    n = len(dates)
    tr = make_trades(dates, [(2, 5, 105.0), (2, 6, 95.0), (3, 3, 101.0)])
    s0 = ic.simulate(dates, tr, flat_marks(n), ic.SimConfig(w_r=0.0, buffer=1.0))
    tb = ic.constant_sleeve("S1", n, 0.0)
    s1 = ic.simulate(dates, tr, flat_marks(n), ic.SimConfig(w_r=0.0), tbill=tb)
    for s in (s0, s1):
        check_conservation(s)
    assert np.allclose(s0.daily["nav"], s1.daily["nav"])
    assert ic.trade_list_match(s0.signals, s1.signals)["match"]
    rk = ic.constant_sleeve("R", n, 0.001, flow_cost=0.0005)
    sx = ic.simulate(dates, tr, flat_marks(n), ic.SimConfig(), tbill=tb, risky=rk)
    check_conservation(sx)


def test_s0_matches_simulate_portfolio():
    dates = make_dates(n=40)
    n = len(dates)
    rng = np.random.default_rng(0)
    px = 100 * np.cumprod(1 + rng.normal(0, 0.02, n))
    specs = [(3, 8, px[8]), (3, 9, px[9]), (10, 15, px[15]), (12, 12, px[12])]
    tr = make_trades(dates, specs)
    tr["e_adj"] = [px[e] for e, _, _ in specs]
    tr["c_in"] = tr["c_out"] = 0.0007
    sim = ic.simulate(dates, tr, {"XYZ": px}, ic.SimConfig(w_r=0.0, buffer=1.0))
    ref = simulate_portfolio(
        tr.rename(columns={"entry_pos": "entry_idx", "exit_pos": "exit_idx"}).assign(
            after_close=False, beta=1.0, sym="XYZ"
        ),
        n,
        np.ones(n),
        ac_lookup=lambda s: px,
    )
    got = sim.daily["ret"].to_numpy()[3:]
    assert np.allclose(got, ref["ret"].to_numpy()[3:], atol=1e-12)


def test_entry_sized_on_prior_close_total_equity():
    dates = make_dates(n=10)
    n = len(dates)
    ret = np.zeros(n)
    ret[1] = 0.10  # risky sleeve +10 % on day 1
    rk = ic.constant_sleeve("R", n, ret)
    tb = ic.constant_sleeve("S1", n, 0.0)
    tr = make_trades(dates, [(2, 5, 100.0)])
    sim = ic.simulate(dates, tr, flat_marks(n), ic.SimConfig(), tbill=tb, risky=rk)
    nav1 = sim.daily["nav"].iloc[1]
    assert nav1 == pytest.approx(NAV0 * (1 + 0.6 * 0.10))
    assert sim.signals["alloc"].iloc[0] == pytest.approx(0.10 * nav1)


def test_funding_order_cash_then_tbill_then_risky():
    dates = make_dates(n=10)
    n = len(dates)
    tb = ic.constant_sleeve("S1", n, 0.0, flow_cost=0.0002)
    rk = ic.constant_sleeve("R", n, 0.0, flow_cost=0.0002)
    # B 10 %, w_R 85 % -> T-bill tier 5 %
    cfg = ic.SimConfig(w_r=0.85)
    tr = make_trades(dates, [(2, 6, 100.0), (2, 6, 100.0), (2, 6, 100.0)])
    sim = ic.simulate(dates, tr, flat_marks(n), cfg, tbill=tb, risky=rk)
    s = sim.signals
    assert list(s["tb_sale"]) == [False, True, False]
    assert list(s["rk_sale"]) == [False, True, True]
    assert not s["unfunded"].any() and s["taken"].all()
    assert sim.daily["tbill"].iloc[2] == pytest.approx(0.0, abs=1e-6)
    # the risky sale paid flow cost + 5 bps delay penalty
    assert sim.daily["cost_usd"].iloc[2] > 0
    check_conservation(sim)


def test_risky_sale_fills_at_ret_mid():
    dates = make_dates(n=8)
    n = len(dates)
    rk = ic.constant_sleeve("R", n, 0.0)
    rk.ret[2], rk.ret_mid[2] = 0.02, 0.01
    cfg = ic.SimConfig(w_r=0.9, buffer=0.1, delay_penalty=0.0)
    tr = make_trades(dates, [(2, 6, 100.0), (2, 6, 100.0)])
    sim = ic.simulate(dates, tr, flat_marks(n), cfg, risky=rk)
    # 10k sold at mid 1.01 -> 9,900.99 units of value at prev close, then +2 %
    sold_prev = 10_000 / 1.01
    assert sim.daily["risky"].iloc[2] == pytest.approx((90_000 - sold_prev) * 1.02)


def test_unfunded_counting_fa():
    dates = make_dates(n=10)
    n = len(dates)
    rk = ic.constant_sleeve("R", n, 0.0)
    cfg = ic.SimConfig(funding="a", buffer=0.4, w_r=0.6)
    tr = make_trades(dates, [(2, 6, 100.0)] * 5 + [(3, 6, 100.0)])
    sim = ic.simulate(dates, tr, flat_marks(n), cfg, risky=rk)
    s = sim.signals
    assert list(s["taken"]) == [True] * 4 + [False, False]
    assert list(s["unfunded"]) == [False] * 4 + [True, True]
    assert not s["rk_sale"].any() and not s["tb_sale"].any()
    st = ic.funding_stats(s, (dates[0], dates[-1]))
    assert st["n_unfunded"] == 2 and st["pct_unfunded"] == pytest.approx(2 / 6)


def test_partial_funding_fa():
    dates = make_dates(n=10)
    n = len(dates)
    rk = ic.constant_sleeve("R", n, 0.0)
    cfg = ic.SimConfig(funding="a", buffer=0.15, w_r=0.85)
    tr = make_trades(dates, [(2, 6, 100.0), (2, 6, 100.0)])
    sim = ic.simulate(dates, tr, flat_marks(n), cfg, risky=rk)
    s = sim.signals
    assert s["taken"].all() and list(s["partial"]) == [False, True]
    assert s["alloc"].iloc[1] == pytest.approx(0.05 * NAV0)


def test_capbound_shortfall_is_not_unfunded():
    dates = make_dates(n=10)
    n = len(dates)
    tb = ic.constant_sleeve("S1", n, 0.0, flow_cost=0.0002)
    marks = {"XYZ": np.r_[np.full(2, 100.0), np.full(n - 2, 101.0)]}
    tr = make_trades(dates, [(2, 8, 100.0)] * 8 + [(3, 8, 100.0)] * 2)
    sim = ic.simulate(dates, tr, marks, ic.SimConfig(w_r=0.0), tbill=tb)
    s = sim.signals.iloc[-1]
    assert s["taken"] and s["cap_limited"] and s["short_capbound"]
    assert not s["unfunded"]
    assert sim.signals["taken"].all() and not sim.signals["unfunded"].any()
    check_conservation(sim)


def test_fc_margin_interest_and_repayment():
    dates = make_dates(n=10)
    n = len(dates)
    tb = ic.constant_sleeve("S1", n, 0.0)
    rk = ic.constant_sleeve("R", n, 0.0)
    rf = np.full(n, 0.0001)
    cfg = ic.SimConfig(funding="c", buffer=0.0, w_r=0.6)
    tr = make_trades(dates, [(2, 6, 100.0)])
    sim = ic.simulate(dates, tr, flat_marks(n), cfg, tbill=tb, risky=rk, rf=rf)
    d = sim.daily
    assert sim.signals["debit_used"].iloc[0] == pytest.approx(0.1 * NAV0)
    want = 0.1 * NAV0 * (0.0001 + 0.025 / 252)
    assert d["interest_usd"].iloc[2] == pytest.approx(want)
    assert d["debit"].iloc[2] == pytest.approx(0.0, abs=1e-6)
    assert d["tbill"].iloc[2] == pytest.approx(0.4 * NAV0 - 0.1 * NAV0 - want)
    assert d["nav"].iloc[2] == pytest.approx(NAV0 - want)
    check_conservation(sim)


def test_fc_repays_from_risky_when_tbill_exhausted():
    dates = make_dates(n=10)
    n = len(dates)
    tb = ic.constant_sleeve("S1", n, 0.0)
    rk = ic.constant_sleeve("R", n, 0.0)
    cfg = ic.SimConfig(funding="c", buffer=0.0, w_r=0.95, margin_spread=0.0)
    tr = make_trades(dates, [(2, 6, 100.0)])
    sim = ic.simulate(dates, tr, flat_marks(n), cfg, tbill=tb, risky=rk)
    d = sim.daily
    assert d["tbill"].iloc[2] == pytest.approx(0.0, abs=1e-6)
    assert d["risky"].iloc[2] == pytest.approx(0.90 * NAV0)
    assert d["debit"].iloc[2] == pytest.approx(0.0, abs=1e-6)


def test_eod_buffer_restore_and_hysteresis():
    dates = make_dates(n=12)
    n = len(dates)
    tb = ic.constant_sleeve("S1", n, 0.0)
    cfg = ic.SimConfig(w_r=0.0, slot=0.04)
    tr = make_trades(dates, [(2, 4, 100.0), (6, 8, 150.0)])
    sim = ic.simulate(dates, tr, flat_marks(n), cfg, tbill=tb)
    c = sim.daily["cash"] / sim.daily["nav"]
    assert c.iloc[2] == pytest.approx(0.10)  # 4 % used, restored from T-bills
    # exit returns 4 % -> cash 14 % < B + 5 %: stays (hysteresis)
    assert c.iloc[4] == pytest.approx(0.14, abs=1e-9)
    # second exit returns 6 % (+50 %) -> above 15 %: invested down to B
    assert c.iloc[8] == pytest.approx(0.10)
    check_conservation(sim)


def test_rebal_day_resets_risky_weight():
    dates = make_dates(n=10)
    n = len(dates)
    ret = np.zeros(n)
    ret[1] = 0.20
    rb = np.zeros(n, bool)
    rb[3] = True
    rk = ic.constant_sleeve("R", n, ret, flow_cost=0.0002, rebal=rb)
    tb = ic.constant_sleeve("S1", n, 0.0, flow_cost=0.0002)
    sim = ic.simulate(dates, make_trades(dates, []), {}, ic.SimConfig(), tb, rk)
    w = sim.daily["risky"] / sim.daily["nav"]
    assert w.iloc[2] > 0.63
    assert w.iloc[3] == pytest.approx(0.60, abs=1e-4)  # target set before costs
    assert sim.daily["rk_flow_traded"].iloc[3] > 0
    check_conservation(sim)


def test_rebal_purchase_keeps_buffer():
    dates = make_dates(n=10)
    n = len(dates)
    ret = np.zeros(n)
    ret[1] = -0.30
    rb = np.zeros(n, bool)
    rb[3] = True
    rk = ic.constant_sleeve("R", n, ret, rebal=rb)
    cfg = ic.SimConfig(w_r=0.9, buffer=0.1)
    sim = ic.simulate(dates, make_trades(dates, []), {}, cfg, risky=rk)
    c = sim.daily["cash"] / sim.daily["nav"]
    assert c.iloc[3] == pytest.approx(0.10)


# ------------------------------------------------------------------ settlement
def test_gfv_t2_and_t1():
    pre = make_dates("2023-03-01", 15)
    post = make_dates("2024-06-03", 15)
    for dates, exit_off, gfv in (
        (pre, 0, True),
        (pre, 1, True),
        (pre, 2, False),
        (post, 0, True),
        (post, 1, False),
    ):
        n = len(dates)
        tb = ic.constant_sleeve("S1", n, 0.0)
        tr = make_trades(dates, [(3, 8, 100.0), (3, 3 + exit_off, 100.0)])
        sim = ic.simulate(dates, tr, flat_marks(n), ic.SimConfig(w_r=0.0), tbill=tb)
        s = sim.signals
        assert list(s["tb_sale"]) == [False, True]
        assert s["gfv_risk"].iloc[1] == gfv, (dates[0], exit_off)
        assert not s["gfv_risk"].iloc[0]


def test_unsettled_eod_restore_proceeds_flagged():
    dates = make_dates("2023-03-01", 15)
    n = len(dates)
    tb = ic.constant_sleeve("S1", n, 0.0)
    # day 3: entry drains cash, EOD restore sells T-bills (settle day 5);
    # day 4: entry funded by those unsettled proceeds, stopped out the same day
    tr = make_trades(dates, [(3, 9, 100.0), (4, 4, 95.0)])
    sim = ic.simulate(dates, tr, flat_marks(n), ic.SimConfig(w_r=0.0), tbill=tb)
    s = sim.signals
    assert s["unsettled"].iloc[1] and s["gfv_risk"].iloc[1]
    assert not s["tb_sale"].iloc[1]


def test_cash_withdraw_uses_settled_first():
    c = ic.Cash(100.0)
    c.deposit(50.0, settle=5)
    assert c.withdraw(100.0) == -1
    assert c.withdraw(20.0) == 5
    c.expire(5)
    assert c.lots == [] and c.bal == pytest.approx(30.0)


def test_settle_pos_switch_date():
    d = pd.DatetimeIndex(["2024-05-23", "2024-05-24", "2024-05-28", "2024-05-29"])
    assert ic.settle_pos(1, d) == 3
    assert ic.settle_pos(2, d) == 3


def test_max_open_positions_cap():
    dates = make_dates(n=10)
    n = len(dates)
    cfg = ic.SimConfig(w_r=0.0, buffer=1.0, slot=0.05)
    tr = make_trades(dates, [(2, 8, 100.0)] * 12)
    sim = ic.simulate(dates, tr, flat_marks(n), cfg)
    s = sim.signals
    assert s["taken"].sum() == 10 and s["cap_limited"].sum() == 2
    assert not s["unfunded"].any()


# ------------------------------------------------------------------ costs
def test_cost_multiplier_scaling():
    n = 5
    s = ic.constant_sleeve("R", n, 0.01, flow_cost=0.0002)
    s.cost[:] = 0.001
    s2 = s.scaled(2.0)
    assert np.allclose(s2.ret, 0.01 - 0.001)
    assert np.allclose(s2.flow_cost, 0.0004) and np.allclose(s2.cost, 0.002)
    assert s.scaled(1.0) is s


def test_from_frame_alignment():
    dates = make_dates(n=5)
    df = pd.DataFrame(
        {
            "ret": [0.01, 0.02, 0.03, 0.04],
            "ret_mid": [0.005, 0.01, 0.015, 0.02],
            "cost": 0.0,
            "turnover": 0.0,
            "flow_cost": 0.0002,
            "w_rf": 0.0,
            "rebal": [False, True, False, False],
        },
        index=dates[:4],
    )
    s = ic.Sleeve.from_frame(df, dates, "X")
    assert s.n_missing == 1 and s.ret[-1] == 0.0
    assert list(s.rebal) == [False, True, False, False, False]
    assert s.px()[0] == 1.0 and s.px()[2] == pytest.approx(1.02 * 1.03)


# ------------------------------------------------------------------ inference
def test_bootstrap_delta_sharpe():
    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2020-01-01", periods=500)
    base = pd.Series(rng.normal(0.0002, 0.01, 500), idx)
    same = base.copy()
    better = base + 0.002
    out = ic.paired_delta_sharpe(base, {"same": same, "better": better}, draws=400)
    assert out["same"][0] == pytest.approx(0.0) and out["same"][1] == 1.0
    assert out["better"][0] > 0 and out["better"][1] < 0.01
    a = ic.paired_delta_sharpe(base, {"b": better}, draws=300, seed=7)
    b = ic.paired_delta_sharpe(base, {"b": better}, draws=300, seed=7, chunk=70)
    assert a["b"][1] == b["b"][1] or abs(a["b"][1] - b["b"][1]) < 0.05


def test_holm():
    out = ic.holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.5}, alpha=0.10)
    assert out["a"][0] and out["c"][0] and out["b"][0] and not out["d"][0]
    out = ic.holm({"a": 0.03, "b": 0.03, "c": None, "d": 0.2}, alpha=0.10)
    # thresholds 0.025, 0.033, 0.05, 0.1 -> first comparison fails
    assert not any(v[0] for v in out.values())
    assert out["a"][1] == pytest.approx(0.12)


def test_dsr_table_runs():
    rng = np.random.default_rng(2)
    idx = pd.bdate_range("2020-01-01", periods=300)
    ex = {f"s{i}": pd.Series(rng.normal(0.0003 * i, 0.01, 300), idx) for i in range(5)}
    out = ic.dsr_table(ex)
    assert set(out) == set(ex)
    assert all(0 <= v[0] <= 1 for v in out.values())


def test_metrics_excess_and_drawdown():
    idx = pd.bdate_range("2020-01-01", periods=4)
    r = pd.Series([0.0, 0.10, -0.50, 0.0], idx)
    m = ic.metrics(pd.concat([r] * 10))
    assert m["maxdd"] < -0.5
    rf = pd.Series(0.001, index=pd.bdate_range("2020-01-01", periods=300))
    x = pd.Series(np.r_[0.002, 0.0].repeat(150), rf.index)
    m1, m2 = ic.metrics(x), ic.metrics(x, rf)
    assert m2["sharpe"] < m1["sharpe"]


# ------------------------------------------------------------------ verdicts
BASE = {
    "unfunded_is": 0,
    "unfunded_ho": 0,
    "trade_list_match": True,
    "d_sharpe_is": 0.2,
    "holm_reject": True,
    "d_sharpe_ho": 0.1,
    "maxdd_is": -0.15,
    "maxdd_spy_is": -0.20,
    "lh_dd_2000": -0.20,
    "lh_dd_2007": -0.25,
}


def test_verdict_risky():
    assert ic.verdict_risky(BASE)[0] == "GO"
    assert ic.verdict_risky({**BASE, "holm_reject": False})[0] == "INCONCLUSIVE"
    assert ic.verdict_risky({**BASE, "d_sharpe_ho": -0.1})[0] == "NO-GO"
    assert ic.verdict_risky({**BASE, "unfunded_ho": 1})[0] == "NO-GO"
    assert ic.verdict_risky({**BASE, "trade_list_match": False})[0] == "NO-GO"
    assert ic.verdict_risky({**BASE, "maxdd_is": -0.26})[0] == "NO-GO"
    assert ic.verdict_risky({**BASE, "maxdd_is": -0.21})[0] == "NO-GO"  # > SPY dd
    assert ic.verdict_risky({**BASE, "lh_dd_2007": -0.31})[0] == "NO-GO"
    assert ic.verdict_risky({**BASE, "lh_dd_2000": None})[0] == "PENDING"
    # G4 pending but delta-Sharpe negative in HO -> decided NO-GO anyway
    assert (
        ic.verdict_risky({**BASE, "lh_dd_2000": None, "d_sharpe_ho": -0.1})[0]
        == "NO-GO"
    )
    s3 = {**BASE, "is_s3a": True}
    assert ic.verdict_risky({**s3, "feasible": False})[0] == "INCONCLUSIVE"
    assert ic.verdict_risky({**s3, "feasible": None})[0] == "PENDING"
    assert ic.verdict_risky({**s3, "feasible": True})[0] == "GO"


def test_verdict_s1_and_recommend():
    m = {
        "unfunded_is": 0,
        "unfunded_ho": 0,
        "cagr_s1_is": 0.08,
        "cagr_s0_is": 0.06,
        "cagr_s1_ho": 0.09,
        "cagr_s0_ho": 0.05,
        "maxdd_s1": -0.115,
        "maxdd_s0": -0.108,
    }
    assert ic.verdict_s1(m)[0] == "GO"
    assert ic.verdict_s1({**m, "maxdd_s1": -0.12})[0] == "NO-GO"
    assert ic.verdict_s1({**m, "unfunded_is": 1})[0] == "NO-GO"
    assert ic.verdict_s1({**m, "cagr_s1_ho": 0.04})[0] == "NO-GO"
    r = {"x": ("GO", 0.1, 0.3), "y": ("GO", 0.2, 0.0), "z": ("NO-GO", 0.9, 0.9)}
    assert ic.recommend(r) == "y"
    assert ic.recommend({"z": ("NO-GO", 1, 1)}) is None

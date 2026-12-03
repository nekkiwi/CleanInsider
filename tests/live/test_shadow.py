"""Shadow variants on variant A's fills: fill model, calibration, report,
daemon hook isolation (src/live/shadow.py)."""

from __future__ import annotations

import threading
import time
from datetime import date, datetime, timedelta, timezone

import pytest

from src.live import shadow as sh
from src.live.ab_compare import AB_LOOKS, paired_decision
from src.live.market_calendar import MarketCalendar
from src.live.market_data import IntradayBar
from src.live.prereg import PREREG_SPECS, SEQUENTIAL_LOOKS_C
from src.live.shadow import (
    EXIT_COST,
    KV_SHADOW,
    ATrade,
    ShadowVariant,
    TradeEval,
    calibration,
    daily_shadow_line,
    evaluate_trade,
    levels,
    load_a_trades,
    shadow_exit,
    shadow_report,
)
from src.live.store import Store
from tests.live.fakes import et

CAL = MarketCalendar()
B = (0.04, -0.04)
C = (0.04, -0.03)
A5 = (0.05, -0.05)


def bar(t: datetime, o: float, h: float, lo: float, c: float, v: float = 1e3):
    return IntradayBar(t, o, h, lo, c, v, None)


def flat(t: datetime, px: float = 50.0):
    return bar(t, px, px + 0.1, px - 0.1, px)


def trade(
    *,
    entry: float = 50.0,
    entry_time: datetime = et(2026, 12, 1, 10, 1, 30),
    planned: date = date(2026, 12, 8),
    exit_price: float = 50.5,
    exit_time: datetime | None = None,
    reason: str = "tp",
    coid: str = "ci2-000000000126000001-e0",
) -> ATrade:
    return ATrade(
        coid,
        "0000000001-26-000001",
        "ACME",
        10,
        entry,
        entry_time,
        planned,
        exit_price,
        exit_time or et(2026, 12, 8, 15, 50, 4),
        reason,
    )


FAR = et(2027, 1, 30)


def run(t: ATrade, bars, tp_sl=B, until=FAR):
    return shadow_exit(
        t, bars, tp_sl[0], tp_sl[1], CAL, exit_minutes_before_close=10, data_until=until
    )


# ------------------------------------------------------------------ fill model
def test_levels_round_like_position_manager():
    assert levels(50.05, 0.05, -0.05) == (52.55, 47.55)
    assert levels(50.0, *C) == (52.0, 48.5)


def test_tp_hit_fills_at_limit():
    bars = [
        flat(et(2026, 12, 1, 10, 2)),
        bar(et(2026, 12, 1, 11, 0), 51.5, 52.3, 51.4, 52.1),
    ]
    x = run(trade(), bars)
    assert (x.reason, x.price, x.time) == ("tp", 52.0, et(2026, 12, 1, 11, 0))


def test_sl_hit_intraday_fills_at_stop_minus_cost():
    bars = [
        flat(et(2026, 12, 1, 10, 2)),
        bar(et(2026, 12, 2, 11, 0), 48.5, 48.6, 47.9, 48.0),
    ]
    x = run(trade(), bars)
    assert x.reason == "sl" and not x.gap
    assert x.price == pytest.approx(48.0 * (1 - EXIT_COST))


def test_gap_through_stop_fills_at_open():
    bars = [
        flat(et(2026, 12, 1, 15, 59)),
        bar(et(2026, 12, 2, 9, 30), 47.0, 47.4, 46.5, 47.2),
    ]
    x = run(trade(), bars)
    assert x.reason == "sl" and x.gap
    assert x.price == pytest.approx(47.0 * (1 - EXIT_COST))
    assert x.time == et(2026, 12, 2, 9, 30)


def test_gap_over_tp_fills_at_limit_not_open():
    bars = [bar(et(2026, 12, 2, 9, 30), 53.0, 53.5, 52.8, 53.2)]
    x = run(trade(), bars)
    assert (x.reason, x.price) == ("tp", 52.0)


def test_same_bar_touching_both_is_stop():
    bars = [bar(et(2026, 12, 1, 12, 0), 50.0, 52.5, 47.5, 50.0)]
    x = run(trade(), bars)
    assert x.reason == "sl"
    assert x.price == pytest.approx(48.0 * (1 - EXIT_COST))


def test_extended_hours_bars_never_trigger():
    bars = [
        bar(et(2026, 12, 1, 17, 0), 50.0, 50.0, 40.0, 41.0),  # post-market crash
        bar(et(2026, 12, 2, 8, 0), 41.0, 60.0, 41.0, 49.0),  # pre-market spike
        bar(et(2026, 12, 2, 9, 30), 49.0, 49.5, 48.9, 49.2),
        bar(et(2026, 12, 3, 10, 0), 49.2, 52.1, 49.1, 52.0),
    ]
    x = run(trade(), bars)
    assert (x.reason, x.time) == ("tp", et(2026, 12, 3, 10, 0))


def test_bars_before_the_entry_fill_minute_are_ignored():
    # the 10:01 bar contains pre-fill prints (fill at 10:01:30)
    bars = [
        bar(et(2026, 12, 1, 10, 1), 50.0, 50.1, 47.0, 50.0),
        flat(et(2026, 12, 1, 10, 2)),
    ]
    x = run(trade(reason="time"), bars)
    assert x.reason == "time"


def test_time_exit_reuses_a_actual_fill_on_parity():
    t = trade(reason="time", exit_price=50.37, exit_time=et(2026, 12, 8, 15, 50, 4))
    bars = [
        flat(et(2026, 12, 1, 10, 2)),
        bar(et(2026, 12, 8, 15, 50), 50.6, 50.7, 50.5, 50.6),
    ]
    x = run(t, bars)
    assert (x.reason, x.price, x.time, x.parity) == ("time", 50.37, t.exit_time, True)


def test_time_exit_model_when_a_did_not_time_exit_that_session():
    # A exited late (downtime): the shadow still exits at the scheduled moment
    t = trade(reason="time", exit_time=et(2026, 12, 9, 9, 31))
    bars = [
        flat(et(2026, 12, 1, 10, 2)),
        bar(et(2026, 12, 8, 15, 49), 50.0, 50.1, 49.9, 50.0),
        bar(et(2026, 12, 8, 15, 50), 50.6, 50.7, 50.5, 50.6),
        bar(et(2026, 12, 8, 15, 55), 50.6, 60.0, 40.0, 50.6),  # after the exit
    ]
    x = run(t, bars)
    assert x.reason == "time" and not x.parity
    assert x.time == et(2026, 12, 8, 15, 50)
    assert x.price == pytest.approx(50.6 * (1 - EXIT_COST))


def test_half_day_time_exit_is_close_minus_10():
    # entry Thu 2026-11-19 -> 5th session = Fri 2026-11-27 (13:00 close)
    entry_t = et(2026, 11, 19, 11, 0, 10)
    t = trade(
        entry_time=entry_t, planned=date(2026, 11, 27), reason="sl", exit_time=FAR
    )
    assert sh.time_exit_moment(CAL, date(2026, 11, 27), 10) == et(2026, 11, 27, 12, 50)
    bars = [
        flat(et(2026, 11, 19, 11, 1)),
        bar(et(2026, 11, 27, 12, 50), 50.2, 50.3, 50.1, 50.2),
        bar(et(2026, 11, 27, 12, 55), 50.2, 60.0, 40.0, 50.2),  # after the exit
        bar(et(2026, 11, 27, 13, 30), 50.2, 60.0, 40.0, 50.2),  # post-market
    ]
    x = run(t, bars)
    assert (x.reason, x.time) == ("time", et(2026, 11, 27, 12, 50))
    assert x.price == pytest.approx(50.2 * (1 - EXIT_COST))
    par = trade(
        entry_time=entry_t,
        planned=date(2026, 11, 27),
        reason="time",
        exit_price=50.19,
        exit_time=et(2026, 11, 27, 12, 50, 3),
    )
    y = run(par, bars)
    assert y.parity and y.price == 50.19


def test_forced_a_exit_closes_open_shadow_at_a_fill():
    t = trade(reason="flatten", exit_price=49.1, exit_time=et(2026, 12, 2, 11, 0, 5))
    bars = [
        flat(et(2026, 12, 1, 10, 2)),
        bar(et(2026, 12, 3, 10, 0), 49.0, 49.0, 40.0, 41.0),
    ]
    x = run(t, bars)
    assert (x.reason, x.price, x.time) == ("forced", 49.1, t.exit_time)
    # a shadow trigger BEFORE the forced exit wins
    early = [bar(et(2026, 12, 1, 14, 0), 50.0, 52.2, 49.9, 52.0)] + bars
    assert run(t, early).reason == "tp"


def test_incomplete_until_bars_are_final():
    bars = [
        flat(et(2026, 12, 1, 10, 2)),
        bar(et(2026, 12, 3, 10, 0), 49.0, 49.0, 47.0, 47.5),
    ]
    t = trade(reason="time")
    assert run(t, bars, until=et(2026, 12, 2, 16, 0)) is None  # no trigger yet
    assert run(t, bars, until=et(2026, 12, 3, 10, 0, 30)) is None  # bar still open
    assert run(t, bars, until=et(2026, 12, 3, 10, 1)).reason == "sl"


def test_exit_cost_is_the_backtest_rth_cost():
    from src.research.backtest_v2 import RTH_COST

    assert EXIT_COST == RTH_COST


# ------------------------------------------------------------------ store + eval
def _spy_and(symbol_bars: list[IntradayBar], spy_px=None):
    """minute_bars: SPY generated per minute (``spy_px(t)``), symbol from list."""
    spy_px = spy_px or (lambda t: 600.0)
    calls = {"n": 0}

    def mb(symbol, start, end):
        calls["n"] += 1
        if symbol == "SPY":
            out, t = [], start
            while t < end:
                p = spy_px(t)
                out.append(IntradayBar(t, p, p, p, p, 1e5, p))
                t += timedelta(minutes=1)
            return out
        return [b for b in symbol_bars if start <= b.ts < end]

    mb.calls = calls
    return mb


def _store_with(tmp_path, trades: list[ATrade], open_coid: str | None = None):
    store = Store(tmp_path / "a.db")
    for t in trades:
        store.upsert_position(
            t.coid,
            accession=t.accession,
            symbol=t.symbol,
            qty=t.qty,
            entry_price=t.entry_price,
            entry_time=t.entry_time,
            planned_exit_date=t.planned_exit_date,
            tp_price=round(t.entry_price * 1.05, 2),
            sl_price=round(t.entry_price * 0.95, 2),
            now=t.entry_time,
        )
        store.update_position(
            t.coid,
            t.exit_time,
            status="closed",
            exit_reason=t.exit_reason,
            exit_price=t.exit_price,
            exit_time=t.exit_time,
        )
    if open_coid:
        store.upsert_position(
            open_coid,
            accession="x",
            symbol="OPEN",
            qty=1,
            entry_price=10.0,
            entry_time=et(2026, 12, 2, 10),
            planned_exit_date=date(2026, 12, 9),
            tp_price=10.5,
            sl_price=9.5,
            now=et(2026, 12, 2, 10),
        )
    return store


def test_unfilled_a_entries_have_no_shadow(tmp_path):
    store = Store(tmp_path / "a.db")
    store.insert_order_intent(
        "ci2-000000000126000009-e0",
        accession="0000000001-26-000009",
        symbol="ACME",
        side="buy",
        purpose="entry",
        qty=10,
        limit_price=50.1,
        extended_hours=False,
        now=et(2026, 12, 1, 10),
    )
    store.update_order(
        "ci2-000000000126000009-e0",
        et(2026, 12, 1, 10, 10),
        status="canceled",
        filled_qty=0,
    )
    trades, a_open, unpriced = load_a_trades(store)
    assert (trades, a_open, unpriced) == ([], 0, 0)
    rep = shadow_report(store, _spy_and([]), CAL, FAR, exit_minutes_before_close=10)
    assert rep.n_scored == 0 and rep.variants[0].n == 0


A_TP = trade(
    entry=50.0,
    exit_price=52.5,
    exit_time=et(2026, 12, 2, 11, 0, 20),
    reason="tp",
)
A_BARS = [
    flat(et(2026, 12, 1, 10, 2)),
    bar(et(2026, 12, 1, 14, 0), 51.5, 52.1, 51.4, 52.0),  # B/C TP 52.00
    bar(et(2026, 12, 2, 11, 0), 52.0, 52.6, 51.9, 52.5),  # A TP 52.50
]


def test_calibration_is_exact_on_a_synthetic_a_trade():
    mb = _spy_and(A_BARS)
    allv = sh._all_variants(["B", "C"])
    e = evaluate_trade(A_TP, allv, mb, CAL, FAR, exit_minutes_before_close=10)
    assert e is not None
    a5 = e.legs["A"]
    assert (a5.reason, a5.exit_price) == ("tp", 52.5)
    assert a5.excess == pytest.approx(e.a_excess, abs=1e-15)
    assert e.a_excess == pytest.approx(0.05)
    assert e.legs["B"].reason == "tp" and e.legs["B"].excess == pytest.approx(0.04)
    cal = calibration([e])
    assert (cal.n, cal.reason_match, cal.bias_bps, cal.mean_abs_bps) == (
        1,
        1.0,
        pytest.approx(0.0, abs=1e-9),
        pytest.approx(0.0, abs=1e-9),
    )
    # one bar request for the path + one for SPY
    assert mb.calls["n"] == 2
    # JSON round trip (daemon cache)
    assert TradeEval.from_json(e.to_json()) == e


def test_net_excess_uses_spy_exactly_like_prereg():
    from src.live.prereg import excess_return

    spy = lambda t: 600.0 if t < et(2026, 12, 1, 12) else 606.0  # noqa: E731
    mb = _spy_and(A_BARS, spy)
    e = evaluate_trade(
        A_TP, sh._all_variants(["B"]), mb, CAL, FAR, exit_minutes_before_close=10
    )
    assert e.legs["B"].excess == pytest.approx(excess_return(50.0, 52.0, 600.0, 606.0))
    assert e.a_excess == pytest.approx(excess_return(50.0, 52.5, 600.0, 606.0))


def test_calibration_flags_bias_after_30_trades():
    def ev(i, model, actual):
        leg = sh.ShadowLeg(et(2026, 12, 1), 1.0, "tp", False, False, model)
        return TradeEval(
            str(i),
            None,
            "X",
            et(2026, 12, 1),
            1.0,
            et(2026, 12, 1),
            1.0,
            "tp",
            actual,
            {"A": leg},
        )

    few = [ev(i, 0.003, 0.0) for i in range(29)]  # +30 bps bias but N < 30
    assert not calibration(few).unreliable
    many = few + [ev(29, 0.003, 0.0)]
    c = calibration(many)
    assert c.unreliable and c.bias_bps == pytest.approx(30.0)
    assert "UNRELIABLE" in c.line()
    ok = [ev(i, 0.001, 0.0) for i in range(40)]  # 10 bps: fine
    assert not calibration(ok).unreliable


def test_shadow_report_end_to_end(tmp_path):
    store = _store_with(tmp_path, [A_TP], open_coid="ci2-000000000126000077-e0")
    rep = shadow_report(store, _spy_and(A_BARS), CAL, FAR, exit_minutes_before_close=10)
    assert (rep.n_a_closed, rep.n_scored, rep.a_open, rep.pending) == (1, 1, 1, 0)
    b, c = rep.variants
    assert (b.variant, c.variant) == ("B", "C")
    assert b.n == 1 and b.exit_mix == {"tp": 1}
    assert b.paired_mean_bps == pytest.approx(-100.0)  # 4% vs A's 5%
    assert b.sequential["next_look"] == 40 and b.paired_next_look == 100
    assert rep.calibration.n == 1
    text = "\n".join(rep.lines())
    assert "shadow B" in text and "shadow C" in text and "calibration" in text
    line = rep.one_line()
    assert line.startswith("shadow B: n=1, mean +400.0bps (d vs A -100.0)")
    assert "bias +0.0bps n=1" in line
    assert "$" not in line
    d = rep.to_dict()
    assert d["summary"] and d["variants"][0]["variant"] == "B"


def test_pending_until_a_closed_and_data_old_enough(tmp_path):
    store = _store_with(tmp_path, [A_TP])
    rep = shadow_report(
        store,
        _spy_and(A_BARS),
        CAL,
        A_TP.exit_time + timedelta(minutes=5),
        exit_minutes_before_close=10,
    )
    assert (rep.n_scored, rep.pending) == (0, 1)


# ------------------------------------------------------------------ pre-registration
def test_family_wise_paired_boundaries():
    assert AB_LOOKS == ((100, 3.183), (200, 2.251))
    looks, nxt, dec = paired_decision([0.001] * 50, "C")
    assert (looks, nxt, dec) == ([], 100, "continue")


def test_variant_c_spec():
    c = PREREG_SPECS["C"]
    assert (c.take_profit, c.stop_loss, c.doc) == (
        0.04,
        -0.03,
        "docs/PREREGISTRATION_C.md",
    )
    assert c.looks is SEQUENTIAL_LOOKS_C
    assert [n for n, _ in SEQUENTIAL_LOOKS_C] == [40, 80, 120, 160, 200]
    # 35 - 1.2816 * 295 / sqrt(N), rounded (docs/PREREGISTRATION_C.md)
    exact = [35 - 1.2816 * 294.6 / n**0.5 for n in (40, 80, 120, 160, 200)]
    assert [b for _, b in SEQUENTIAL_LOOKS_C] == [round(x) for x in exact]
    assert [b for _, b in SEQUENTIAL_LOOKS_C] == [-25, -7, 1, 5, 8]
    v = sh.shadow_variant("C")
    assert v == ShadowVariant("C", 0.04, -0.03, SEQUENTIAL_LOOKS_C, c.doc)


# ------------------------------------------------------------------ daemon hook
def test_daily_line_caches_and_reuses(tmp_path):
    store = _store_with(tmp_path, [A_TP])
    line = daily_shadow_line(
        store, _spy_and(A_BARS), CAL, FAR, exit_minutes_before_close=10
    )
    assert line and line.startswith("shadow B: n=1")
    assert store.kv_get(KV_SHADOW + A_TP.coid)

    def boom(*a, **k):
        raise AssertionError("must use the cache")

    again = daily_shadow_line(
        store, boom, CAL, FAR, exit_minutes_before_close=10, worker=boom
    )
    assert again == line


def test_daily_line_swallows_exceptions(tmp_path):
    store = _store_with(tmp_path, [A_TP])

    def broken_bars(*a, **k):
        raise RuntimeError("market data down")

    line = daily_shadow_line(store, broken_bars, CAL, FAR, exit_minutes_before_close=10)
    assert line is not None and "1 awaiting" in line  # trade skipped, not fatal

    class BadStore:
        def positions_closed_between(self, *a):
            raise RuntimeError("db gone")

    assert (
        daily_shadow_line(
            BadStore(), broken_bars, CAL, FAR, exit_minutes_before_close=10
        )
        is None
    )


def test_daily_line_hard_timeout(tmp_path):
    store = _store_with(tmp_path, [A_TP])
    release = threading.Event()

    def slow(*a, **k):
        release.wait(10)
        return None

    t0 = time.monotonic()
    line = daily_shadow_line(
        store,
        _spy_and(A_BARS),
        CAL,
        FAR,
        exit_minutes_before_close=10,
        timeout_s=0.2,
        worker=slow,
    )
    took = time.monotonic() - t0
    release.set()
    assert took < 2.0
    assert line is not None and "partial" in line


def test_daemon_report_survives_shadow_failure(tmp_path, monkeypatch):
    from tests.live.test_trading_flow import make_env

    env = make_env(tmp_path, et(2026, 12, 1, 20, 6))
    env.daemon.startup()
    assert env.daemon.daily_report(date(2026, 12, 1))
    body = env.notifier.alerts[-1].body
    assert "shadow B: n=0" in body and "prereg: N=0" in body

    def boom(*a, **k):
        raise RuntimeError("anything")

    monkeypatch.setattr(sh, "daily_shadow_line", boom)
    assert env.daemon.daily_report(date(2026, 12, 2))
    body2 = env.notifier.alerts[-1].body
    assert "prereg: N=0" in body2 and "shadow" not in body2
    assert not env.store.kill_switch().active


def test_daemon_shadow_timeout_does_not_block_report(tmp_path, monkeypatch):
    from tests.live.test_trading_flow import make_env

    env = make_env(tmp_path, et(2026, 12, 1, 20, 6))
    env.daemon.startup()
    env.daemon.shadow_timeout_s = 0.2
    release = threading.Event()
    real = sh.daily_shadow_line

    def slow_worker(*a, **k):
        release.wait(10)

    monkeypatch.setattr(
        sh,
        "daily_shadow_line",
        lambda *a, **k: real(*a, **{**k, "worker": slow_worker}),
    )
    # one closed A trade so the worker has something to do
    for t in [A_TP]:
        env.store.upsert_position(
            t.coid,
            accession=t.accession,
            symbol=t.symbol,
            qty=t.qty,
            entry_price=t.entry_price,
            entry_time=t.entry_time,
            planned_exit_date=t.planned_exit_date,
            tp_price=52.5,
            sl_price=47.5,
            now=t.entry_time,
        )
        env.store.update_position(
            t.coid,
            t.exit_time,
            status="closed",
            exit_reason="tp",
            exit_price=t.exit_price,
            exit_time=t.exit_time,
        )
    t0 = time.monotonic()
    assert env.daemon.daily_report(date(2026, 12, 1))
    release.set()
    assert time.monotonic() - t0 < 5.0
    assert "partial" in env.notifier.alerts[-1].body


def test_variant_b_daemon_has_no_shadow_line(tmp_path):
    from tests.live.test_trading_flow import make_env

    env = make_env(tmp_path, et(2026, 12, 1, 20, 6))
    env.daemon.cfg = env.daemon.cfg.model_copy(update={"variant": "B"})
    assert env.daemon._shadow_lines() == []


# ------------------------------------------------------------------ CLI
def test_cli_shadow_report(tmp_path, monkeypatch, capsys):
    import run_live
    from src.live import market_data

    store = _store_with(tmp_path, [A_TP])
    store.close()
    mb = _spy_and(A_BARS)

    class MD:
        def __init__(self, *a):
            pass

        def minute_bars(self, *a):
            return mb(*a)

    monkeypatch.setattr(market_data, "AlpacaMarketData", MD)
    monkeypatch.setattr(run_live, "_keys", lambda cfg: ("k", "s"))
    args = run_live.build_parser().parse_args(
        ["shadow-report", "--db", str(tmp_path / "a.db"), "--variants", "B,C"]
    )
    assert args.cmd == "shadow-report"
    from src.live.config import LiveConfig

    assert run_live.cmd_shadow_report(LiveConfig(), args) == 0
    out = capsys.readouterr().out
    assert "shadow B" in out and "calibration" in out
    args.variants = "Z"
    assert run_live.cmd_shadow_report(LiveConfig(), args) == 2
    args.variants, args.db = "B", str(tmp_path / "missing.db")
    assert run_live.cmd_shadow_report(LiveConfig(), args) == 2
    assert not (tmp_path / "missing.db").exists()


def test_report_is_read_only(tmp_path):
    store = _store_with(tmp_path, [A_TP])
    before = store._q("SELECT COUNT(*) FROM kv")[0][0]
    shadow_report(store, _spy_and(A_BARS), CAL, FAR, exit_minutes_before_close=10)
    assert store._q("SELECT COUNT(*) FROM kv")[0][0] == before


def test_now_is_tz_aware_utc_ok():
    # the evaluator takes any tz-aware 'now'
    t = trade(reason="time")
    bars = [flat(et(2026, 12, 1, 10, 2))]
    x = run(t, bars, until=datetime(2027, 1, 1, tzinfo=timezone.utc))
    assert x.reason == "time" and x.parity

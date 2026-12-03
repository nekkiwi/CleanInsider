"""Pre-registered monitoring: boundary logic, excess returns, enforcement."""

from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

import pytest

from src.live.control import FileControlPlane
from src.live.market_data import IntradayBar
from src.live.prereg import (
    KV_ENFORCED,
    PreregTracker,
    enforce_stop,
    excess_return,
    implementation_status,
    price_at,
    sequential_status,
    shortfall_bps,
    window_vwap,
)
from src.live.store import EventRow, SignalRow, Store
from tests.live.fakes import RecordingNotifier, et

BP = 1e-4


# ------------------------------------------------------------- sequential
def test_no_look_before_40():
    s = sequential_status([-0.05] * 39)
    assert s.stopped_at is None and s.next_look == 40 and s.passed is None


@pytest.mark.parametrize(
    "look,bound", [(40, -41), (80, -18), (120, -9), (160, -3), (200, 1)]
)
def test_each_boundary_stops_just_below_not_at(look, bound):
    # earlier looks comfortably above their boundary, then the mean of the
    # first `look` trades lands just below / exactly on `bound`
    below = [(bound - 0.5) * BP] * look
    s = sequential_status(below)
    # constant series: the first look whose boundary it is below stops it
    first = next(
        n
        for n, b in [(40, -41), (80, -18), (120, -9), (160, -3), (200, 1)]
        if bound - 0.5 < b
    )
    assert s.stopped_at == first
    at = [bound * BP] * look
    s2 = sequential_status(at)
    if look < 200:
        assert s2.stopped_at is None and s2.next_look is not None
    else:
        assert s2.stopped_at is None and s2.passed is False  # SD 0 -> no t


def test_stop_at_80_after_passing_40():
    xs = [0.0] * 40 + [-0.01] * 40  # mean@40 = 0, mean@80 = -50 bps
    s = sequential_status(xs)
    assert s.stopped_at == 80 and s.mean_at_stop_bps == pytest.approx(-50)
    assert s.boundary_bps == -18


def test_pass_and_no_pass_at_200():
    strong = [0.02, -0.01] * 100  # mean 50 bps, sd ~150 bps -> t ~ 4.7
    s = sequential_status(strong + [-0.5] * 10)  # later trades ignored
    assert s.passed is True and s.t_at_200 > 1.645
    weak = [0.0400, -0.0390] * 100  # mean 5 bps, sd ~395 bps -> t ~ 0.18
    w = sequential_status(weak)
    assert w.stopped_at is None and w.passed is False


# ------------------------------------------------------------- implementation
def test_implementation_inactive_below_30():
    s = implementation_status(29, 10, 29, [50.0] * 10)
    assert not s.active and not s.halt


def test_implementation_halts_on_shortfall_or_fill_rate():
    ok = implementation_status(30, 21, 30, [15.0] * 30)  # 70 %, median 15: ok
    assert ok.active and not ok.halt
    sf = implementation_status(30, 30, 30, [15.1] * 30)
    assert sf.halt and sf.reasons == ("impl_shortfall",)
    fr = implementation_status(30, 20, 30, [0.0] * 20)
    assert fr.halt and fr.reasons == ("impl_fill_rate",)


# ------------------------------------------------------------- returns
def _b(t, px, v=100.0, vw=None):
    return IntradayBar(t, px, px, px, px, v, vw)


def test_excess_and_shortfall_math():
    assert excess_return(100, 105, 400, 404) == pytest.approx(0.04)
    assert excess_return(100, 95, 400, 396) == pytest.approx(-0.04)
    assert shortfall_bps(100.10, 100.0) == pytest.approx(10.0)


def test_price_at_uses_bar_containing_time_and_vwap():
    t0 = et(2026, 12, 1, 11, 0)
    bars = [_b(t0, 10.0), _b(t0 + timedelta(minutes=1), 11.0, vw=11.5)]
    assert price_at(bars, t0 + timedelta(minutes=1, seconds=30)) == 11.5
    assert price_at(bars, t0 + timedelta(seconds=59)) == 10.0
    assert price_at(bars, t0 + timedelta(minutes=7)) == 11.5  # last before
    assert price_at(bars, t0 - timedelta(minutes=1)) is None


def test_window_vwap_is_volume_weighted_over_bar_starts():
    t0 = et(2026, 12, 1, 11, 5)
    bars = [_b(t0 - timedelta(minutes=1), 1.0, 1e6)] + [
        _b(t0 + timedelta(minutes=i), 10.0 + i, 100.0 * (i + 1)) for i in range(6)
    ]
    # bars starting 11:05..11:09 -> weights 100..500 on prices 10..14
    exp = sum((10 + i) * 100 * (i + 1) for i in range(5)) / sum(
        100 * (i + 1) for i in range(5)
    )
    assert window_vwap(bars, t0, 5) == pytest.approx(exp)


# ------------------------------------------------------------- tracker
def _setup(tmp_path):
    store = Store(tmp_path / "s.db")
    acc_t = et(2026, 12, 1, 10, 0, 30)
    acc = "0000000001-26-000001"
    store.upsert_event(
        EventRow(
            acc, "1", "ACME", "9", "X", ("CEO",), "CEO", acc_t, None, 1, 1, 2e4, False
        )
    )
    store.upsert_signal(
        SignalRow(
            acc, "ACME", "1", acc_t, True, (), "rth", acc_t, acc_t, "submitted", {}
        )
    )
    coid = "ci2-000000000126000001-e0"
    fill_t = et(2026, 12, 1, 10, 1, 40)
    store.insert_order_intent(
        coid,
        accession=acc,
        symbol="ACME",
        side="buy",
        purpose="entry",
        qty=10,
        limit_price=50.1,
        extended_hours=False,
        now=acc_t,
    )
    store.update_order(
        coid,
        fill_t,
        status="filled",
        filled_qty=10,
        filled_avg_price=50.05,
        filled_at=fill_t,
    )
    store.upsert_position(
        coid,
        accession=acc,
        symbol="ACME",
        qty=10,
        entry_price=50.05,
        entry_time=fill_t,
        planned_exit_date=date(2026, 12, 8),
        tp_price=52.55,
        sl_price=47.55,
        now=fill_t,
    )
    exit_t = et(2026, 12, 3, 14, 30, 10)
    store.update_position(
        coid,
        exit_t,
        status="closed",
        exit_reason="tp",
        exit_price=52.55,
        exit_time=exit_t,
        realized_pnl=25.0,
    )
    spy = [_b(fill_t.replace(second=0), 600.0), _b(exit_t.replace(second=0), 603.0)]
    # ACME benchmark window: acceptance 10:00:30 + 5 min -> bars 10:06..10:10
    acme = [_b(et(2026, 12, 1, 10, 6 + i), 50.0, 1000.0) for i in range(5)]
    bars = {"SPY": spy, "ACME": acme}
    calls = []

    def mb(sym, start, end):
        calls.append(sym)
        return [b for b in bars[sym] if start <= b.ts < end]

    return store, mb, calls, exit_t


def test_tracker_excess_fill_rate_shortfall_and_cache(tmp_path):
    store, mb, calls, exit_t = _setup(tmp_path)
    early = PreregTracker(store, mb).report(exit_t + timedelta(minutes=5))
    assert early.n_scored == 0 and early.pending_data == 1  # SIP not yet allowed
    rep = PreregTracker(store, mb).report(exit_t + timedelta(minutes=20))
    assert rep.n_closed == rep.n_scored == 1
    exp = (52.55 / 50.05 - 1) - (603.0 / 600.0 - 1)
    assert rep.mean_bps == pytest.approx(exp * 1e4)
    assert (rep.signals_filled, rep.signals_eligible) == (1, 1)
    assert rep.implementation.median_shortfall_bps == pytest.approx(10.0)
    n = len(calls)
    PreregTracker(store, mb).report(exit_t + timedelta(minutes=30))
    assert len(calls) == n  # cached in kv
    assert "prereg: N=1" in rep.lines()[0]


def test_capacity_skips_excluded_from_fill_rate(tmp_path):
    store, mb, _, exit_t = _setup(tmp_path)
    t = et(2026, 12, 2, 11)
    for i, reason in enumerate(["risk:max_positions", "already_held", "deadline"]):
        store.upsert_signal(
            SignalRow(
                f"0000000001-26-00001{i}",
                "B",
                "2",
                t,
                True,
                (reason,),
                "rth",
                t,
                t,
                "skipped" if i < 2 else "expired",
                {},
            )
        )
    rep = PreregTracker(store, mb).report(exit_t + timedelta(minutes=20))
    assert (rep.signals_filled, rep.signals_eligible) == (1, 2)


def test_enforce_stop_trips_control_plane_once_with_critical_alert(tmp_path):
    store, mb, _, exit_t = _setup(tmp_path)
    rep = PreregTracker(store, mb).report(exit_t + timedelta(minutes=20))
    rep.sequential = sequential_status([-0.01] * 40)
    assert rep.stop_reason == "prereg_stop_edge_N40"
    cp = FileControlPlane(tmp_path / "control.json")
    n = RecordingNotifier()
    local = []
    now = datetime(2026, 12, 3, 21, tzinfo=timezone.utc)
    assert enforce_stop(
        rep, store=store, control=cp, notifier=n, now=now, trip_local=local.append
    )
    st = cp.read()
    assert st.kill_switch and st.kill_reason == "prereg_stop_edge_N40"
    assert local == ["prereg_stop_edge_N40"]
    assert n.alerts[-1].severity.value == "critical"
    assert store.kv_get(KV_ENFORCED) == "prereg_stop_edge_N40"
    assert not enforce_stop(rep, store=store, control=cp, notifier=n, now=now)
    assert len(n.alerts) == 1


def test_no_stop_no_action(tmp_path):
    store, mb, _, exit_t = _setup(tmp_path)
    rep = PreregTracker(store, mb).report(exit_t + timedelta(minutes=20))
    cp = FileControlPlane(tmp_path / "control.json")
    assert rep.stop_reason is None
    assert not enforce_stop(
        rep,
        store=store,
        control=cp,
        notifier=RecordingNotifier(),
        now=datetime(2026, 12, 3, 21, tzinfo=timezone.utc),
    )
    assert not cp.read().kill_switch


# ------------------------------------------------------------- daemon wiring
def test_daily_summary_includes_prereg_and_stop_trips_kill(tmp_path, monkeypatch):
    from src.live import daemon as dmod
    from tests.live.test_trading_flow import make_env

    env = make_env(tmp_path, et(2026, 12, 1, 20, 6))
    env.daemon.startup()
    env.daemon.daily_report(date(2026, 12, 1))
    summary = [a for a in env.notifier.alerts if "prereg" in a.body]
    assert summary and "prereg: N=0" in summary[-1].body
    assert not env.store.kill_switch().active

    real = dmod.PreregTracker

    class Stopping(real):
        def report(self, now=None):
            rep = super().report(now)
            rep.sequential = sequential_status([-0.01] * 40)
            return rep

    monkeypatch.setattr(dmod, "PreregTracker", Stopping)
    env.daemon.daily_report(date(2026, 12, 2))
    assert env.store.kill_switch().active
    assert env.daemon.control.read().kill_switch
    assert env.daemon.control.read().kill_reason == "prereg_stop_edge_N40"
    assert any(a.title.startswith("PRE-REGISTERED STOP") for a in env.notifier.alerts)

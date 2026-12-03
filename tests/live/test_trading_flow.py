"""Execution, position manager, daemon and restart/reconcile vs a fake broker."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta

import pytest

from src.live.broker import BrokerUnavailable
from src.live.config import LiveConfig
from src.live.daemon import LiveDaemon, parse_duration
from src.live.execution import (
    accession_from_coid,
    client_order_id,
    resolve_entry_price,
    size_order,
)
from src.live.market_calendar import MarketCalendar
from src.live.market_data import LiveSnapshot, MinuteBar, Quote, Trade
from src.live.store import Store
from tests.live.fakes import (
    FakeBroker,
    FakeClock,
    FakeMarketData,
    FakePoller,
    RecordingNotifier,
    et,
    make_filing,
    snapshot_result,
)

CAL = MarketCalendar(start=date(2025, 1, 1), end=date(2027, 12, 31))
ACC1 = "0001234567-26-000001"
ACC2 = "0001234567-26-000002"


@dataclass
class Env:
    clock: FakeClock
    store: Store
    broker: FakeBroker
    md: FakeMarketData
    notifier: RecordingNotifier
    poller: FakePoller
    daemon: LiveDaemon
    cfg: LiveConfig

    @property
    def pm(self):
        return self.daemon.pm

    @property
    def ex(self):
        return self.daemon.execution

    def restart(self, keep_store: bool = True, tmp_path=None) -> "Env":
        store = self.store if keep_store else Store(tmp_path / "fresh.db")
        return make_env(
            None, self.clock.t, self.cfg, broker=self.broker, store=store, md=self.md
        )


def make_env(
    tmp_path,
    start: datetime,
    cfg: LiveConfig | None = None,
    *,
    broker=None,
    store=None,
    md=None,
) -> Env:
    cfg = cfg or LiveConfig()
    clock = FakeClock(start)
    if broker is not None:
        broker.clock = clock
    broker = broker or FakeBroker(clock)
    md = md or FakeMarketData(clock)
    md.clock = clock
    store = store or Store(tmp_path / "live.db")
    n, poller = RecordingNotifier(), FakePoller()
    d = LiveDaemon(
        cfg,
        store,
        broker,
        md,
        poller,
        n,
        clock,
        CAL,
        holder_id="test",
        sleep=lambda s: None,
    )
    return Env(clock, store, broker, md, n, poller, d, cfg)


def _cluster(env: Env, t: datetime, ticker: str = "ACME") -> None:
    """Prior insider (director) purchase so the CEO filing makes cluster=2."""
    env.poller.queue.append(
        snapshot_result(
            make_filing(
                "0001234567-26-000009",
                t - timedelta(days=3),
                owner_cik="77",
                title="",
                is_director=True,
                ticker=ticker,
            ),
            "0001234567-26-000009",
        )
    )


# --------------------------------------------------------------- pure bits
def test_client_order_id_roundtrip():
    coid = client_order_id(ACC1, "entry")
    assert coid == "ci2-000123456726000001-e0" and len(coid) <= 48
    assert accession_from_coid(coid) == ACC1
    assert client_order_id(ACC1, "protect") != coid
    ids = {client_order_id(ACC1, p) for p in ("entry", "protect", "exit", "flatten")}
    assert len(ids) == 4  # no collisions between purposes
    assert client_order_id(ACC1, "exit").endswith("-x0")


def test_resolve_entry_price_paths():
    now = et(2026, 12, 1, 10)
    kw = dict(
        limit_buffer_bps=20,
        max_buffer_bps=50,
        max_spread_pct=0.02,
        max_quote_age_s=30,
        max_trade_age_s=120,
        max_bar_age_s=180,
    )
    fresh = Quote(49.98, 50.02, 100, 100, now - timedelta(seconds=2))
    d = resolve_entry_price(LiveSnapshot(fresh, None, None), now, **kw)
    assert d.reference == "ask" and d.limit_price == round(50.02 * 1.002, 2)
    wide = Quote(45.0, 50.0, 1, 1, now)
    assert resolve_entry_price(
        LiveSnapshot(wide, None, None), now, **kw
    ).reason.startswith("spread")
    stale = Quote(49.98, 50.02, 1, 1, now - timedelta(minutes=5))
    t = Trade(50.0, now - timedelta(seconds=30))
    d = resolve_entry_price(LiveSnapshot(stale, t, None), now, **kw)
    assert d.reference == "trade" and d.limit_price == round(50.0 * 1.002, 2)
    one_sided = Quote(0.0, 50.02, 0, 100, now)
    b = MinuteBar(50.0, now - timedelta(seconds=90))
    assert (
        resolve_entry_price(LiveSnapshot(one_sided, None, b), now, **kw).reference
        == "bar"
    )
    old_bar = MinuteBar(50.0, now - timedelta(minutes=10))
    assert (
        resolve_entry_price(LiveSnapshot(None, None, old_bar), now, **kw).limit_price
        is None
    )
    # buffer never exceeds cap even if configured higher
    kw2 = dict(kw, limit_buffer_bps=500)
    assert resolve_entry_price(
        LiveSnapshot(fresh, None, None), now, **kw2
    ).limit_price == round(50.02 * 1.005, 2)


def test_size_order():
    assert size_order(100_000, 50.0, 0.05, 1e9) == 100
    assert size_order(100_000, 50.0, 0.05, 2_000) == 40
    assert size_order(100_000, 50.0, 0.05, -5) == 0


# --------------------------------------------------------- end-to-end flow
def test_filing_to_entry_fill_protection_and_time_exit(tmp_path):
    t = et(2026, 11, 20, 11, 0)  # Fri; hold 5 sessions spans Thanksgiving
    env = make_env(tmp_path, t)
    env.md.liquid("ACME")
    assert env.daemon.startup()
    _cluster(env, t)
    env.poller.queue.append(snapshot_result(make_filing(ACC1, t), ACC1))
    env.clock.advance(seconds=40)
    env.daemon.tick()
    entry_coid = client_order_id(ACC1, "entry")
    assert [r.client_order_id for r in env.broker.submitted] == [entry_coid]
    req = env.broker.submitted[0]
    assert req.time_in_force == "day" and not req.extended_hours and req.qty == 99
    # fill -> position with calendar exit date (Fri + 5 sessions, skipping Thu 11-26)
    env.broker.fill(entry_coid, 50.0)
    env.clock.advance(seconds=20)
    env.daemon.tick()
    pos = env.store.get_position(entry_coid)
    assert pos and pos.status == "open" and pos.entry_price == 50.0
    assert pos.planned_exit_date == date(2026, 11, 30)
    # OCO attached during RTH with prices from the real fill
    oco = env.broker.submitted[-1]
    assert (
        oco.order_class == "oco"
        and oco.take_profit_price == 52.5
        and oco.stop_loss_price == 47.5
    )
    assert any(a.title.startswith("FILL BUY") for a in env.notifier.alerts)
    # exit day before 15:50: nothing; at 15:50: cancel OCO first, then market sell
    env.clock.set(et(2026, 11, 30, 15, 40))
    env.daemon.tick()
    assert env.broker.submitted[-1].order_class == "oco"
    env.clock.set(et(2026, 11, 30, 15, 50, 30))
    env.daemon.tick()
    sell = env.broker.submitted[-1]
    assert sell.side == "sell" and sell.type == "market"
    oco_id = next(o.id for o in env.broker.orders.values() if o.order_class == "oco")
    assert oco_id in env.broker.cancelled
    env.broker.fill(sell.client_order_id, 51.0)
    env.clock.advance(seconds=20)
    env.daemon.tick()
    closed = env.store.get_position(entry_coid)
    assert closed.status == "closed" and closed.exit_reason == "time"
    assert closed.exit_price == 51.0 and closed.realized_pnl == pytest.approx(99.0)


def test_half_day_time_exit_uses_early_close(tmp_path):
    t = et(2026, 11, 19, 11, 0)  # Thu; +5 sessions = Fri 11-27 half day
    env = make_env(tmp_path, t)
    env.md.liquid("ACME")
    env.daemon.startup()
    _cluster(env, t)
    env.poller.queue.append(snapshot_result(make_filing(ACC1, t), ACC1))
    env.clock.advance(seconds=40)
    env.daemon.tick()
    env.broker.fill(client_order_id(ACC1, "entry"), 50.0)
    env.clock.advance(seconds=20)
    env.daemon.tick()
    assert env.store.get_position(
        client_order_id(ACC1, "entry")
    ).planned_exit_date == date(2026, 11, 27)
    env.clock.set(et(2026, 11, 27, 12, 49))
    env.daemon.tick()
    assert env.broker.submitted[-1].type != "market"
    env.clock.set(et(2026, 11, 27, 12, 50, 30))
    env.daemon.tick()
    assert env.broker.submitted[-1].type == "market"


def test_tp_leg_fill_closes_with_real_price(tmp_path):
    t = et(2026, 12, 1, 11, 0)
    env = make_env(tmp_path, t)
    env.md.liquid("ACME")
    env.daemon.startup()
    _cluster(env, t)
    env.poller.queue.append(snapshot_result(make_filing(ACC1, t), ACC1))
    env.clock.advance(seconds=40)
    env.daemon.tick()
    coid = client_order_id(ACC1, "entry")
    env.broker.fill(coid, 50.0)
    env.clock.advance(seconds=20)
    env.daemon.tick()
    env.broker.fill(client_order_id(ACC1, "protect"), 52.61)  # TP parent fills
    env.clock.advance(seconds=20)
    env.daemon.tick()
    p = env.store.get_position(coid)
    assert p.status == "closed" and p.exit_reason == "tp" and p.exit_price == 52.61


def test_sl_leg_fill(tmp_path):
    t = et(2026, 12, 1, 11, 0)
    env = make_env(tmp_path, t)
    env.md.liquid("ACME")
    env.daemon.startup()
    _cluster(env, t)
    env.poller.queue.append(snapshot_result(make_filing(ACC1, t), ACC1))
    env.clock.advance(seconds=40)
    env.daemon.tick()
    coid = client_order_id(ACC1, "entry")
    env.broker.fill(coid, 50.0)
    env.clock.advance(seconds=20)
    env.daemon.tick()
    env.broker.fill_leg(client_order_id(ACC1, "protect"), "stop", 47.3)
    env.clock.advance(seconds=20)
    env.daemon.tick()
    p = env.store.get_position(coid)
    assert p.exit_reason == "sl" and p.exit_price == 47.3


def test_unfilled_entry_cancelled_after_n_minutes_no_position(tmp_path):
    t = et(2026, 12, 1, 11, 0)
    env = make_env(tmp_path, t)
    env.md.liquid("ACME")
    env.daemon.startup()
    _cluster(env, t)
    env.poller.queue.append(snapshot_result(make_filing(ACC1, t), ACC1))
    env.clock.advance(seconds=40)
    env.daemon.tick()
    env.clock.advance(minutes=11)
    env.daemon.tick()
    coid = client_order_id(ACC1, "entry")
    assert env.broker.get_order_by_client_id(coid).status == "canceled"
    env.clock.advance(seconds=20)
    env.daemon.tick()
    assert env.store.get_order(coid).status == "canceled"
    assert env.store.get_position(coid) is None


def test_partial_fill_then_cancel_opens_partial_position(tmp_path):
    t = et(2026, 12, 1, 11, 0)
    env = make_env(tmp_path, t)
    env.md.liquid("ACME")
    env.daemon.startup()
    _cluster(env, t)
    env.poller.queue.append(snapshot_result(make_filing(ACC1, t), ACC1))
    env.clock.advance(seconds=40)
    env.daemon.tick()
    coid = client_order_id(ACC1, "entry")
    env.broker.fill(coid, 50.0, qty=30, status="partially_filled")
    env.clock.advance(seconds=20)
    env.daemon.tick()
    assert env.store.get_position(coid) is None  # still working
    env.clock.advance(minutes=11)
    env.daemon.tick()  # cancel stale -> terminal with partial fill
    env.clock.advance(seconds=20)
    env.daemon.tick()
    p = env.store.get_position(coid)
    assert p is not None and p.qty == 30


# ------------------------------------------------------------ idempotency
def test_never_double_submits_same_accession(tmp_path):
    t = et(2026, 12, 1, 11, 0)
    env = make_env(tmp_path, t)
    env.md.liquid("ACME")
    env.daemon.startup()
    _cluster(env, t)
    f = make_filing(ACC1, t)
    env.poller.queue.append(snapshot_result(f, ACC1))
    env.clock.advance(seconds=40)
    env.daemon.tick()
    # same filing delivered again (feed duplicate) + another CEO buy same ticker
    env.poller.queue.append(snapshot_result(f, ACC1))
    env.poller.queue.append(
        snapshot_result(
            make_filing(ACC2, t + timedelta(seconds=50), owner_cik="55"), ACC2
        )
    )
    env.clock.advance(seconds=20)
    env.daemon.tick()
    buys = [r for r in env.broker.submitted if r.side == "buy"]
    assert len(buys) == 1
    sig2 = env.store.get_signal(ACC2)
    assert not sig2.accepted and any(
        r.startswith(("already_held", "cooldown")) for r in sig2.reasons
    )


def test_unknown_submit_outcome_resolved_by_client_id(tmp_path):
    t = et(2026, 12, 1, 11, 0)
    env = make_env(tmp_path, t)
    env.md.liquid("ACME")
    env.daemon.startup()
    _cluster(env, t)
    env.poller.queue.append(snapshot_result(make_filing(ACC1, t), ACC1))
    env.broker.fail_next_submit = BrokerUnavailable("timeout")
    env.clock.advance(seconds=40)
    env.daemon.tick()
    coid = client_order_id(ACC1, "entry")
    assert env.store.get_order(coid).status == "unknown"
    env.clock.advance(seconds=20)
    env.daemon.tick()
    assert env.store.get_order(coid).status == "unknown"  # within grace period
    env.clock.advance(seconds=60)
    env.daemon.tick()
    # the request never reached the broker -> marked canceled, never resubmitted
    assert env.store.get_order(coid).status == "canceled"
    assert not [r for r in env.broker.submitted if r.side == "buy"]


def test_restart_with_lost_state_adopts_and_does_not_rebuy(tmp_path):
    t = et(2026, 12, 1, 11, 0)
    env = make_env(tmp_path, t)
    env.md.liquid("ACME")
    env.daemon.startup()
    _cluster(env, t)
    f = make_filing(ACC1, t)
    env.poller.queue.append(snapshot_result(f, ACC1))
    env.clock.advance(seconds=40)
    env.daemon.tick()
    coid = client_order_id(ACC1, "entry")
    env.broker.fill(coid, 50.0)
    env.clock.advance(seconds=20)
    env.daemon.tick()  # OCO attached
    # --- state lost (fresh DB on a new runner) ---
    env2 = env.restart(keep_store=False, tmp_path=tmp_path)
    env2.md.liquid("ACME")
    assert env2.daemon.startup()  # reconcile adopts from ci2- order history
    p = env2.store.get_position(coid)
    assert p is not None and p.qty == 99 and p.entry_price == 50.0
    assert p.protect_client_order_id == client_order_id(ACC1, "protect")
    # the same filing replayed by the feed must not buy again
    env2.poller.queue.append(snapshot_result(f, ACC1))
    _cluster(env2, t)
    env2.clock.advance(seconds=20)
    env2.daemon.tick()
    assert len([r for r in env2.broker.submitted if r.side == "buy"]) == 1


def test_reconcile_cancels_orphan_legs_and_closes_vanished(tmp_path):
    t = et(2026, 12, 1, 11, 0)
    env = make_env(tmp_path, t)
    env.md.liquid("ACME")
    env.daemon.startup()
    _cluster(env, t)
    env.poller.queue.append(snapshot_result(make_filing(ACC1, t), ACC1))
    env.clock.advance(seconds=40)
    env.daemon.tick()
    coid = client_order_id(ACC1, "entry")
    env.broker.fill(coid, 50.0)
    env.clock.advance(seconds=20)
    env.daemon.tick()
    # operator sells manually at the broker; OCO left dangling
    env.broker.positions.clear()
    stats = env.pm.reconcile()
    # one empty positions read is not enough to declare it gone
    assert stats["orphan_legs_cancelled"] == 1 and stats["closed_external"] == 0
    assert env.store.get_position(coid).status == "open"
    stats = env.pm.reconcile()
    assert stats["closed_external"] == 1
    assert env.store.get_position(coid).status == "closed"


def _entered(tmp_path, t=None) -> tuple[Env, str]:
    t = t or et(2026, 12, 1, 11, 0)
    env = make_env(tmp_path, t)
    env.md.liquid("ACME")
    env.daemon.startup()
    _cluster(env, t)
    env.poller.queue.append(snapshot_result(make_filing(ACC1, t), ACC1))
    env.clock.advance(seconds=40)
    env.daemon.tick()
    coid = client_order_id(ACC1, "entry")
    return env, coid


def test_exit_that_never_reached_broker_is_reopened_and_retried(tmp_path):
    env, coid = _entered(tmp_path)
    env.broker.fill(coid, 50.0)
    env.clock.advance(seconds=20)
    env.daemon.tick()
    pos = env.store.get_position(coid)
    env.clock.set(et(2026, 12, 8, 15, 51))  # planned exit day
    assert pos.planned_exit_date == date(2026, 12, 8)
    env.broker.fail_next_submit = BrokerUnavailable("timeout")
    env.daemon.tick()
    assert env.store.get_position(coid).status == "closing"
    env.clock.advance(seconds=80)  # past the not-found grace period
    env.daemon.tick()
    env.clock.advance(seconds=20)
    env.daemon.tick()
    sells = [r for r in env.broker.submitted if r.side == "sell" and r.type == "market"]
    assert len(sells) == 1 and sells[0].client_order_id.endswith("-x1")


def test_rejected_oco_is_reattached_with_new_id(tmp_path):
    from src.live.broker import BrokerRejected

    env, coid = _entered(tmp_path)
    env.broker.fill(coid, 50.0)
    env.broker.fail_next_submit = BrokerRejected("422 price through stop")
    env.clock.advance(seconds=20)
    env.daemon.tick()
    assert env.store.get_order(client_order_id(ACC1, "protect")).status == "rejected"
    env.clock.advance(seconds=20)
    env.daemon.tick()
    # H3: time-based backoff (not a 5 s hot loop) between protection attempts
    assert not [r for r in env.broker.submitted if r.order_class == "oco"]
    env.clock.advance(seconds=80)
    env.daemon.tick()
    oco = [r for r in env.broker.submitted if r.order_class == "oco"]
    assert [r.client_order_id[-2:] for r in oco] == ["p1"]
    assert env.store.get_position(coid).protect_client_order_id.endswith("-p1")


def test_no_adoption_while_entry_still_working(tmp_path):
    env, coid = _entered(tmp_path)
    env.broker.fill(coid, 50.0, qty=30, status="partially_filled")
    env2 = env.restart(keep_store=False, tmp_path=tmp_path)
    stats = env2.pm.reconcile()
    assert stats["adopted"] == 0
    assert env2.store.get_order(coid) is not None  # tracked via step (d)


def test_unmanaged_position_left_alone(tmp_path):
    from src.live.broker import BrokerPosition

    env = make_env(tmp_path, et(2026, 12, 1, 11, 0))
    env.broker.positions["MANUAL"] = BrokerPosition("MANUAL", 10, 5, 5, 50)
    env.daemon.startup()
    assert env.store.active_positions() == []
    assert "Unmanaged position MANUAL" in env.notifier.titles()
    assert not env.broker.submitted


# ------------------------------------------------------------ risk + ops
def test_kill_switch_blocks_new_entries_until_reset(tmp_path):
    t = et(2026, 12, 1, 11, 0)
    env = make_env(tmp_path, t)
    env.md.liquid("ACME")
    env.daemon.startup()
    env.store.trip_kill_switch("test", env.clock.now())
    _cluster(env, t)
    env.poller.queue.append(snapshot_result(make_filing(ACC1, t), ACC1))
    env.clock.advance(seconds=40)
    env.daemon.tick()
    assert not env.broker.submitted
    assert "gate:kill_switch" in env.store.get_signal(ACC1).reasons


def test_repeated_api_errors_open_breaker_and_block(tmp_path):
    t = et(2026, 12, 1, 11, 0)
    base = LiveConfig()
    cfg = base.model_copy(
        update={
            "execution": base.execution.model_copy(
                update={"reconcile_interval_min": 0.25}
            )
        }
    )
    env = make_env(tmp_path, t, cfg)
    env.md.liquid("ACME")
    env.daemon.startup()
    env.broker.fail_reads = BrokerUnavailable("503")
    for _ in range(6):
        env.clock.advance(seconds=16)
        env.daemon.tick()
    assert env.daemon.risk.breaker.is_open()
    assert "Circuit breaker OPEN" in env.notifier.titles()
    env.broker.fail_reads = None
    _cluster(env, env.clock.t)
    env.poller.queue.append(snapshot_result(make_filing(ACC1, env.clock.t), ACC1))
    env.clock.advance(seconds=16)
    env.daemon.tick()
    assert not env.broker.submitted


def test_feed_outage_backs_off_and_alerts(tmp_path):
    env = make_env(tmp_path, et(2026, 12, 1, 11, 0))
    env.daemon.startup()
    env.poller.fail = True
    for _ in range(200):
        env.clock.advance(seconds=15)
        env.daemon.tick()
    assert env.poller.calls < 60  # exponential backoff, capped at 300 s
    assert any("EDGAR feed down" in a for a in env.notifier.titles())


def test_daily_report_once_per_day_and_low_priority(tmp_path):
    env = make_env(tmp_path, et(2026, 12, 1, 20, 4))
    env.daemon.startup()
    env.daemon.tick()
    env.clock.set(et(2026, 12, 1, 20, 6))
    env.daemon.tick()
    env.daemon.tick()
    reports = [a for a in env.notifier.alerts if a.title.startswith("Daily summary")]
    assert len(reports) == 1 and reports[0].severity.value == "low"


def test_no_polling_outside_window_or_on_holiday(tmp_path):
    env = make_env(tmp_path, et(2026, 11, 26, 11, 0))  # Thanksgiving
    env.daemon.startup()
    env.daemon.tick()
    env.clock.set(et(2026, 12, 1, 5, 30))
    env.daemon.tick()
    assert env.poller.calls == 0
    env.clock.set(et(2026, 12, 1, 6, 0))
    env.daemon.tick()
    assert env.poller.calls == 1


def test_max_runtime_and_lease(tmp_path):
    from src.live.control import FileControlPlane, acquire_lease

    env = make_env(tmp_path, et(2026, 12, 1, 11, 0))
    env.daemon.max_runtime = parse_duration("1m")
    env.daemon._sleep = lambda s: env.clock.advance(seconds=s)
    assert env.daemon.run() == 0
    plane = FileControlPlane(tmp_path / "control.json")
    st = plane.read()
    assert st.lease is None and st.lease_released_at is not None  # released
    # a second instance cannot start while another holds a live lease
    now = env.clock.now()
    plane.update(lambda s: acquire_lease(s, "other", 3600, now), "test")
    other = env.restart()
    other.daemon.cfg = env.cfg.model_copy(
        update={"state_sync": env.cfg.state_sync.model_copy(update={"lease_wait_s": 0})}
    )
    assert other.daemon.run() == 3
    assert "Lease held by another instance" in other.notifier.titles()
    assert not other.broker.submitted


def test_parse_duration():
    assert parse_duration("5h45m") == timedelta(hours=5, minutes=45)
    with pytest.raises(ValueError):
        parse_duration("soon")

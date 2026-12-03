"""Regression tests for the independent review of feat/live-v2 (H1-H5, M1-M8).

Each test names the finding it pins down. Broker/market data are fakes; no
network, no orders.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from src.live.broker import AlpacaBroker, BrokerRateLimited, BrokerRejected
from src.live.config import LiveConfig, StrategyConfig
from src.live.control import (
    FileControlPlane,
    acquire_lease,
    request_flatten,
    reset_kill,
    set_kill,
)
from src.live.execution import client_order_id
from src.live.state_sync import StateSyncConflict, StateSyncError
from tests.live.fakes import RecordingNotifier, et, make_filing, snapshot_result
from tests.live.test_trading_flow import ACC1, ACC2, Env, _entered, make_env

PROTECT0 = client_order_id(ACC1, "protect")


def _plane(env: Env) -> FileControlPlane:
    return FileControlPlane(env.store.path.parent / "control.json")


def _ocos(env: Env) -> list:
    return [r for r in env.broker.submitted if r.order_class == "oco"]


def _protected(tmp_path) -> tuple[Env, str]:
    env, coid = _entered(tmp_path)
    env.broker.fill(coid, 50.0)
    env.clock.advance(seconds=20)
    env.daemon.tick()
    assert len(_ocos(env)) == 1
    return env, coid


def _forget_protection(env: Env, coid: str) -> None:
    """What a state rollback (older live-state snapshot) looks like."""
    env.store._x("DELETE FROM orders WHERE purpose='protect'")
    env.store.update_position(coid, env.clock.now(), protect_client_order_id=None)


def _cfg(**sections) -> LiveConfig:
    base = LiveConfig()
    return base.model_copy(
        update={k: getattr(base, k).model_copy(update=v) for k, v in sections.items()}
    )


# ------------------------------------------------------------------ H1
class _FailingPull:
    def pull(self) -> bool:
        raise StateSyncError("git fetch: could not read from remote")

    def push(self, store, reason) -> None:  # noqa: ANN001
        raise AssertionError("must never push after a failed pull")


def test_h1_run_aborts_when_state_pull_fails(tmp_path, monkeypatch):
    import run_live

    monkeypatch.delenv("STATE_SYNC_BACKEND", raising=False)
    sent = RecordingNotifier()
    monkeypatch.setattr(run_live, "notifier_from_env", lambda: sent)
    monkeypatch.setattr(run_live, "make_state_sync", lambda *a, **k: _FailingPull())
    db = tmp_path / "state" / "live.db"
    cfg = _cfg(storage={"db_path": db})
    args = argparse.Namespace(max_runtime=None, exit_when_done=False)
    assert run_live.cmd_run(cfg, args) == 4
    assert not db.exists()  # never opened (let alone traded on) a stale DB
    assert FileControlPlane(db.parent / "control.json").read().lease is None
    assert any("state pull failed" in t for t in sent.titles())


class _RecordingSync:
    def __init__(self, exc: Exception | None = None) -> None:
        self.exc, self.pushes = exc, 0

    def pull(self) -> bool:
        return True

    def push(self, store, reason) -> None:  # noqa: ANN001
        self.pushes += 1
        if self.exc:
            raise self.exc


def test_h1_push_conflict_stops_daemon_without_overwriting(tmp_path):
    env = make_env(tmp_path, et(2026, 12, 1, 11, 0))
    sync = _RecordingSync(StateSyncConflict("remote moved"))
    env.daemon.sync = sync
    env.daemon.startup()
    env.daemon._push_state("periodic")
    assert env.daemon._stop and sync.pushes == 1
    assert any(a.severity.value == "critical" for a in env.notifier.alerts)
    env.daemon.shutdown()
    assert sync.pushes == 1  # no blind final push over the other writer


# ------------------------------------------------------------------ H2
def test_h2_rollback_relinks_live_oco_instead_of_duplicating(tmp_path):
    env, coid = _protected(tmp_path)
    _forget_protection(env, coid)
    env.clock.advance(seconds=20)
    env.daemon.tick()
    assert len(_ocos(env)) == 1  # no second OCO -> no double sell / short
    pos = env.store.get_position(coid)
    assert pos.protect_client_order_id == PROTECT0
    assert env.store.get_order(PROTECT0).broker_order_id is not None


def test_h2_time_exit_cancels_broker_discovered_oco_first(tmp_path):
    env, coid = _protected(tmp_path)
    oco_id = next(o.id for o in env.broker.orders.values() if o.order_class == "oco")
    _forget_protection(env, coid)
    env.clock.set(et(2026, 12, 8, 15, 51))
    assert env.pm.run_time_exits() == 1
    assert oco_id in env.broker.cancelled
    assert env.broker.orders[oco_id].status == "canceled"
    sells = [r for r in env.broker.submitted if r.type == "market"]
    assert len(sells) == 1 and sells[0].qty == 99


# ------------------------------------------------------------------ H3
def test_h3_protection_retries_back_off_cap_daily_and_resume(tmp_path):
    env, coid = _entered(tmp_path)
    env.broker.fill(coid, 50.0)
    for _ in range(3):
        env.broker.fail_next_submit = BrokerRejected("422 price through stop")
        env.clock.advance(seconds=100)
        env.daemon.tick()
    rejected = env.store.orders_for(ACC1, "protect")
    assert [o.status for o in rejected] == ["rejected"] * 3
    for _ in range(5):  # capped for today, one CRITICAL alert, no hot loop
        env.clock.advance(seconds=100)
        env.daemon.tick()
    assert not _ocos(env)
    assert env.notifier.titles().count("UNPROTECTED ACME") == 1
    # next session day: retried again (never a permanent give-up)
    env.clock.set(et(2026, 12, 2, 9, 45))
    env.daemon.tick()
    assert [r.client_order_id[-2:] for r in _ocos(env)] == ["p3"]


# ------------------------------------------------------------------ H4
def test_h4_cli_kill_and_flatten_reach_running_daemon(tmp_path):
    env, coid = _protected(tmp_path)
    plane = _plane(env)
    now = env.clock.now()
    plane.update(lambda s: set_kill(s, "manual", "ops", now), "cli kill")
    env.daemon._control_sync()
    assert env.store.kill_switch().active
    req = plane.update(lambda s: request_flatten(s, "cli", now), "cli flatten")
    env.clock.advance(seconds=1)
    env.daemon._control_sync()
    sells = [r for r in env.broker.submitted if r.type == "market"]
    assert len(sells) == 1 and sells[0].client_order_id.endswith("-f0")
    st = plane.read()
    assert st.flatten_done_id == req.flatten_request_id and not st.flatten_pending


def test_h4_lost_lease_fences_daemon(tmp_path):
    env = make_env(tmp_path, et(2026, 12, 1, 11, 0))
    sync = _RecordingSync()
    env.daemon.sync = sync
    assert env.daemon.startup()
    plane = _plane(env)
    later = env.clock.now() + timedelta(seconds=400)  # our lease expired
    plane.update(lambda s: acquire_lease(s, "other", 3600, later), "steal")
    env.daemon._control_sync()
    assert env.daemon._stop
    env.daemon.shutdown()
    assert sync.pushes == 0  # never overwrites the new holder's state
    assert plane.read().lease.holder == "other"


def test_h4_local_trip_is_mirrored_to_control_plane(tmp_path):
    env = make_env(tmp_path, et(2026, 12, 1, 11, 0))
    env.daemon.startup()
    env.daemon.risk.trip_kill_switch("drawdown 20%")
    env.daemon._control_sync()
    st = _plane(env).read()
    assert st.kill_switch and st.kill_reason == "drawdown"  # public: code only


# ------------------------------------------------------------------ H5
def test_h5_no_oco_when_broker_no_longer_holds_position(tmp_path):
    env, coid = _entered(tmp_path)
    env.broker.fill(coid, 50.0)
    env.daemon.pm.sync_orders()  # position opened in the store
    assert env.store.get_position(coid) is not None
    env.broker.positions.clear()  # sold elsewhere before protection attached
    env.pm.ensure_protection()
    assert not _ocos(env)  # a blind OCO would have opened a short


# ------------------------------------------------------------------ M1
def test_m1_tp_sl_must_be_both_or_neither(tmp_path):
    with pytest.raises(ValidationError):
        StrategyConfig(take_profit=None)
    with pytest.raises(ValidationError):
        StrategyConfig(stop_loss=None)
    off = StrategyConfig(take_profit=None, stop_loss=None)
    assert not off.protection_enabled
    env = make_env(
        tmp_path,
        et(2026, 12, 1, 11, 0),
        _cfg(strategy={"take_profit": None, "stop_loss": None}),
    )
    env.daemon.startup()
    assert "Protection OFF" in env.notifier.titles()


# ------------------------------------------------------------------ M2
def test_m2_flatten_on_kill_marked_done_only_when_exits_work(tmp_path):
    env, coid = _protected(tmp_path)
    env.daemon.cfg = env.cfg.model_copy(
        update={"risk": env.cfg.risk.model_copy(update={"flatten_on_kill": True})}
    )
    env.daemon.risk.trip_kill_switch("test")
    env.broker.fail_next_submit = BrokerRejected("403 halted")
    env.daemon._update_equity()
    assert "Flattened on kill switch" not in env.notifier.titles()
    assert env.store.get_position(coid).status == "open"
    env.clock.advance(seconds=100)
    env.daemon._update_equity()  # retried, not silently skipped
    assert env.store.get_position(coid).status == "closing"
    assert "Flattened on kill switch" in env.notifier.titles()


# ------------------------------------------------------------------ M3
def test_m3_reset_rebases_high_water_so_kill_does_not_retrip(tmp_path):
    env = make_env(tmp_path, et(2026, 12, 1, 11, 0))
    env.daemon.startup()
    env.daemon._update_equity()
    env.broker.account = replace(env.broker.account, equity=80_000.0)
    env.daemon._update_equity()
    assert env.store.kill_switch().active
    env.clock.advance(seconds=1)
    now = env.clock.now()
    _plane(env).update(lambda s: reset_kill(s, "ops", now), "cli reset")
    env.daemon._control_sync()
    assert not env.store.kill_switch().active
    assert env.store.high_water() == pytest.approx(80_000.0)
    env.clock.advance(seconds=10)
    env.daemon._update_equity()
    assert not env.store.kill_switch().active


# ------------------------------------------------------------------ M4
def test_m4_pre_trade_check_blocks_and_trips_on_drawdown(tmp_path):
    env = make_env(tmp_path, et(2026, 12, 1, 11, 0))
    env.daemon._update_equity()  # high-water 100k
    acct = replace(env.broker.account, equity=84_000.0, last_equity=84_000.0)
    v = env.daemon.risk.pre_trade_check(
        account=acct,
        notional=1_000.0,
        gross_exposure=0.0,
        n_positions=0,
        now=env.clock.now(),
    )
    assert not v.ok and "drawdown" in v.reasons
    assert env.store.kill_switch().active  # no 5-minute blind spot


# ------------------------------------------------------------------ M5
def _two_deferred_signals(tmp_path) -> Env:
    t = et(2026, 12, 1, 11, 0)
    env = make_env(tmp_path, t, _cfg(strategy={"min_cluster_insiders": 1}))
    env.md.liquid("ACME")
    env.md.liquid("BETA")
    env.md.snaps.clear()  # no usable price -> entries defer
    env.daemon.startup()
    env.poller.queue += [
        snapshot_result(make_filing(ACC1, t), ACC1),
        snapshot_result(
            make_filing(ACC2, t, ticker="BETA", issuer_cik="2000", owner_cik="55"),
            ACC2,
        ),
    ]
    env.daemon.poll_feed()
    assert len(env.store.pending_signals()) == 2
    return env


def test_m5_deferred_entries_back_off_and_share_one_read(tmp_path):
    env = _two_deferred_signals(tmp_path)
    calls = {"acct": 0, "snap": 0}
    real_acct, real_snap = env.broker.get_account, env.md.live_snapshot

    def acct():
        calls["acct"] += 1
        return real_acct()

    def snap(sym):
        calls["snap"] += 1
        return real_snap(sym)

    env.broker.get_account, env.md.live_snapshot = acct, snap
    passes = 0
    for _ in range(60):  # one minute of 1 s daemon ticks
        if env.ex.process_pending():
            passes += 1
        env.clock.advance(seconds=1)
    assert passes <= 4  # 0, 5, 15, 35 s (exponential), not every 5 s
    assert calls["acct"] == passes  # account read once per pass, not per signal
    assert calls["snap"] == 2 * passes


def test_m5_rate_limit_pauses_without_opening_breaker(tmp_path):
    env = _two_deferred_signals(tmp_path)
    risk = env.daemon.risk
    for _ in range(10):
        risk.record_api_error("orders", BrokerRateLimited("429", retry_after_s=30))
    assert not risk.breaker.is_open() and risk.rate_limited()
    assert env.ex.process_pending() == {}
    env.clock.advance(seconds=31)
    assert not risk.rate_limited()
    assert env.ex.process_pending()  # resumes after Retry-After


# ------------------------------------------------------------------ M6
def test_m6_decide_error_is_retried_then_succeeds(tmp_path):
    env = make_env(tmp_path, et(2026, 12, 1, 11, 0))
    env.md.liquid("ACME")
    env.daemon.startup()
    real, fails = env.daemon.decide, {"n": 2}

    def flaky(ev, now):  # noqa: ANN001
        if fails["n"]:
            fails["n"] -= 1
            raise ConnectionError("bars API down")
        return real(ev, now)

    env.daemon.decide = flaky
    env.poller.queue.append(snapshot_result(make_filing(ACC1, env.clock.t), ACC1))
    env.daemon.poll_feed()
    assert env.store.get_signal(ACC1) is None
    assert env.store.filings_with_status("decide_error") == [ACC1]
    env.daemon.poll_feed()
    env.daemon.poll_feed()
    assert env.store.get_signal(ACC1) is not None
    assert env.store.filings_with_status("decide_error") == []


def test_m6_decide_error_gives_up_with_alert(tmp_path):
    env = make_env(tmp_path, et(2026, 12, 1, 11, 0))
    env.daemon.startup()

    def broken(ev, now):  # noqa: ANN001
        raise ValueError("bad data")

    env.daemon.decide = broken
    env.poller.queue.append(snapshot_result(make_filing(ACC1, env.clock.t), ACC1))
    for _ in range(5):
        env.daemon.poll_feed()
    assert env.store.filings_with_status("error") == [ACC1]
    assert sum("signal lost" in t for t in env.notifier.titles()) == 1


# ------------------------------------------------------------------ M7
class _PagedClient:
    """alpaca TradingClient.get_orders stand-in: DESC, exclusive ``until``."""

    def __init__(self, n: int) -> None:
        base = datetime(2026, 11, 1, tzinfo=timezone.utc)
        # pairs share a timestamp, so page boundaries split equal timestamps
        self.orders = [
            SimpleNamespace(
                id=f"id{i}",
                client_order_id=f"c{i}",
                symbol="X",
                side="buy",
                qty="1",
                filled_qty="0",
                filled_avg_price=None,
                status="filled",
                type="limit",
                order_class="simple",
                limit_price="1",
                stop_price=None,
                extended_hours=False,
                created_at=base + timedelta(minutes=i // 2),
                filled_at=None,
                legs=None,
            )
            for i in range(n)
        ]
        self.calls = 0

    def get_orders(self, req):  # noqa: ANN001
        self.calls += 1
        rows = [
            o
            for o in self.orders
            if o.created_at > req.after
            and (req.until is None or o.created_at < req.until)
        ]
        rows.sort(key=lambda o: o.created_at, reverse=True)
        return rows[: req.limit]


def test_m7_order_history_is_paginated():
    broker = AlpacaBroker.__new__(AlpacaBroker)
    broker._client = _PagedClient(1203)
    after = datetime(2026, 10, 1, tzinfo=timezone.utc)
    got = broker.list_orders_since(after, page_size=500)
    assert {o.id for o in got} == {f"id{i}" for i in range(1203)}
    assert broker._client.calls >= 3


# ------------------------------------------------------------------ M8
def test_m8_all_sessions_share_one_non_cancelling_group():
    # superseded M8: with self-chaining, scheduled, chained and manual runs share
    # ONE group so a cron run and a chained run never both wait for the lease
    wf = Path(__file__).resolve().parents[2] / ".github/workflows/live_daemon.yaml"
    text = wf.read_text(encoding="utf-8")
    assert "group: live-daemon\n" in text
    assert "live-daemon-manual" not in text
    assert "cancel-in-progress: false" in text
    watchdog = wf.with_name("live_watchdog.yaml").read_text(encoding="utf-8")
    assert "control_watchdog.py" in watchdog

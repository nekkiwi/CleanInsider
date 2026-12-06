"""T-bill ETF cash sweep vs the fake broker: buffer, reservation, invariants,
exclusions, flatten, restart idempotency, half days, halted ETF."""

from __future__ import annotations

from datetime import date, time, timedelta

from src.live.broker import Account, BrokerPosition
from src.live.config import LiveConfig
from src.live.control import request_flatten
from src.live.execution import client_order_id
from src.live.market_data import LiveSnapshot, Quote
from src.live.prereg import PreregTracker
from src.live.store import SignalRow
from src.live.sweep import (
    KV_SUSPENDED,
    CashSweeper,
    cash_after_ok,
    free_cash,
    parse_sweep_coid,
    plan_in,
    plan_out,
    sweep_coid,
    sweep_in_at,
)
from tests.live.fakes import et, make_filing, snapshot_result
from tests.live.test_trading_flow import CAL, make_env

ACC1 = "0001234567-26-000001"


def _cfg(**sweep) -> LiveConfig:
    return LiveConfig.model_validate(
        {
            "cash_sweep": {"enabled": True, **sweep},
            "risk": {"per_name_pct": 0.10},
            "strategy": {"min_cluster_insiders": 1},
        }
    )


def _env(tmp_path, t, cfg=None, cash=100_000.0):
    env = make_env(tmp_path, t, cfg or _cfg())
    env.broker.track_cash = True
    env.broker.account = Account(100_000.0, 100_000.0, cash, 200_000.0, "active", False)
    env.md.quote("SGOV", 100.00, 100.01)
    env.md.quote("BIL", 91.50, 91.51)
    return env


def _hold_sgov(env, qty: float, px: float = 100.0) -> None:
    env.broker.positions["SGOV"] = BrokerPosition("SGOV", qty, px, px, qty * px)


def _sweep_orders(env):
    return [r for r in env.broker.submitted if r.client_order_id.startswith("sw-")]


# ------------------------------------------------------------------ pure
def test_coids_and_sweep_time_half_day():
    c = sweep_coid(date(2026, 12, 1), "in", 3)
    assert c == "sw-20261201-i3"
    assert parse_sweep_coid(c) == (date(2026, 12, 1), "in", 3)
    assert parse_sweep_coid(client_order_id(ACC1, "entry")) is None
    assert sweep_in_at(CAL, date(2026, 12, 1), time(15, 45)) == et(2026, 12, 1, 15, 45)
    assert sweep_in_at(CAL, date(2026, 11, 27), time(15, 45)) == et(
        2026, 11, 27, 12, 45
    )


def test_plans_respect_buffer_hysteresis_min_and_invariant():
    assert plan_in(20_000, 15_000, 5_000, 100.0, "SGOV", 5, 500) is None  # hysteresis
    p = plan_in(100_000, 15_000, 5_000, 100.0, "SGOV", 5, 500)
    assert p.qty == int(85_000 // p.limit_price)
    assert cash_after_ok(100_000, p.qty * p.limit_price, 15_000)
    held = {"SGOV": BrokerPosition("SGOV", 50, 100, 100, 5_000)}
    assert plan_out(14_800, 15_000, held, 100.0, "SGOV", 5, 500) is None  # < min
    o = plan_out(-200, 15_000, held, 100.0, "SGOV", 5, 500)  # can't cover all
    assert o.qty == 50 and o.direction == "out"
    assert not cash_after_ok(1_000, 1_000.01)


# ------------------------------------------------------------------ sweep in
def test_sweep_in_only_at_time_then_stable(tmp_path):
    env = _env(tmp_path, et(2026, 12, 1, 15, 40))
    sw = env.daemon.sweeper
    assert sw.run() is None  # before 15:45: nothing to do
    env.clock.set(et(2026, 12, 1, 15, 45, 5))
    assert sw.run() == "in"
    req = _sweep_orders(env)[-1]
    assert req.symbol == "SGOV" and req.side == "buy" and req.type == "limit"
    assert req.qty == int(85_000 // req.limit_price)
    assert req.client_order_id == "sw-20261201-i0"
    env.broker.fill(req.client_order_id, req.limit_price)
    env.clock.advance(seconds=20)
    assert sw.run() is None  # free cash ~= buffer: no churn
    assert env.broker.account.cash >= 15_000 - 1e-6  # never below the buffer


def test_sweep_in_on_half_day_at_1245(tmp_path):
    env = _env(tmp_path, et(2026, 11, 27, 12, 44))
    assert env.daemon.sweeper.run() is None
    env.clock.set(et(2026, 11, 27, 12, 45, 1))
    assert env.daemon.sweeper.run() == "in"


def test_sweep_in_reserves_working_entries_and_pending_signals(tmp_path):
    env = _env(tmp_path, et(2026, 12, 1, 15, 46))
    env.md.liquid("ACME")
    env.md.quote("SGOV", 100.00, 100.01)
    # a working strategy entry (10k notional) and one pending signal
    env.broker.submit_order(
        __import__("src.live.broker", fromlist=["OrderRequest"]).OrderRequest(
            "ACME", "buy", 200, client_order_id(ACC1, "entry"), limit_price=50.0
        )
    )
    t = et(2026, 12, 1, 15, 45)
    env.store.upsert_signal(
        SignalRow(
            "0001234567-26-000002",
            "BETA",
            "2",
            t,
            True,
            (),
            "rth",
            t,
            t + timedelta(minutes=10),
            "pending",
            {},
        )
    )
    assert env.daemon.sweeper.run() == "in"
    req = _sweep_orders(env)[-1]
    # free = 100k - 10k (open entry) - 10k (pending slot); excess over 15k buffer
    assert req.qty == int(65_000 // req.limit_price)


def test_sweep_in_after_exit_fill_mid_day(tmp_path):
    env = _env(tmp_path, et(2026, 12, 1, 11, 0), cash=15_000.0)
    _hold_sgov(env, 850)
    sw = env.daemon.sweeper
    assert sw.run() is None  # nothing to do, records closed count
    # a strategy exit closes: cash +12k
    env.store.upsert_position(
        "ci2-x",
        accession=None,
        symbol="ACME",
        qty=10,
        entry_price=1.0,
        entry_time=et(2026, 11, 25, 10),
        planned_exit_date=date(2026, 12, 2),
        tp_price=None,
        sl_price=None,
        now=et(2026, 11, 25, 10),
    )
    env.store.update_position(
        "ci2-x",
        et(2026, 12, 1, 11, 1),
        status="closed",
        exit_price=1.2,
        exit_time=et(2026, 12, 1, 11, 1),
    )
    env.broker.account = Account(100_000.0, 100_000.0, 27_000.0, 0, "active", False)
    env.clock.set(et(2026, 12, 1, 11, 2))
    assert sw.run() == "in"
    assert _sweep_orders(env)[-1].qty == int(
        12_000 // _sweep_orders(env)[-1].limit_price
    )


# ------------------------------------------------------------------ sweep out
def test_entry_never_waits_and_buffer_is_replenished_after_fill(tmp_path):
    t = et(2026, 12, 1, 11, 0)
    env = _env(tmp_path, t, cash=15_000.0)
    _hold_sgov(env, 850)
    env.md.liquid("ACME")
    env.daemon.startup()
    env.poller.queue.append(snapshot_result(make_filing(ACC1, t), ACC1))
    env.clock.advance(seconds=40)
    env.daemon.tick()
    subs = env.broker.submitted
    entry = next(r for r in subs if r.client_order_id.startswith("ci2"))
    # sized on TOTAL equity (incl. ETF), paid from the buffer, submitted FIRST
    assert entry.qty == int(100_000 * 0.10 // entry.limit_price)
    assert subs.index(entry) == 0
    # same tick: the working entry's notional is reserved -> replenish now
    sell = _sweep_orders(env)[-1]
    need = 15_000 - (15_000 - entry.qty * entry.limit_price)
    assert sell.side == "sell" and sell.symbol == "SGOV"
    assert sell.qty == -(-need // 100.0)
    env.broker.fill(entry.client_order_id, entry.limit_price)
    env.broker.fill(sell.client_order_id, sell.limit_price)
    env.clock.advance(seconds=20)
    env.daemon.tick()
    assert env.broker.account.cash >= 15_000 - 100  # buffer restored
    assert len(_sweep_orders(env)) == 1  # no churn
    assert "SGOV" not in {r.symbol for r in subs if r.order_class == "oco"}


def test_entry_capped_at_free_cash_never_borrows(tmp_path):
    t = et(2026, 12, 1, 11, 0)
    env = _env(tmp_path, t, cash=3_000.0)
    _hold_sgov(env, 970)
    env.md.liquid("ACME")
    env.md.snaps.pop("SGOV")  # halted ETF: no replenish possible
    env.daemon.startup()
    env.poller.queue.append(snapshot_result(make_filing(ACC1, t), ACC1))
    env.clock.advance(seconds=40)
    env.daemon.tick()
    entry = next(r for r in env.broker.submitted if r.client_order_id.startswith("ci2"))
    assert entry.qty * entry.limit_price <= 3_000.0
    assert free_cash(env.broker.account, env.broker.list_open_orders(), 0, 0.1) >= 0


# ------------------------------------------------------------------ exclusions
def test_sweep_etf_excluded_from_reconcile_protection_risk_and_prereg(tmp_path):
    cfg = LiveConfig.model_validate(
        {
            "cash_sweep": {"enabled": True},
            "risk": {"max_positions": 1},
            "strategy": {"min_cluster_insiders": 1},
        }
    )
    t = et(2026, 12, 1, 11, 0)
    env = _env(tmp_path, t, cfg)
    _hold_sgov(env, 800)
    env.md.liquid("ACME")
    env.daemon.startup()
    env.daemon.pm.reconcile()
    assert not any("SGOV" in a.title for a in env.notifier.alerts)  # not "unmanaged"
    assert env.store.active_positions() == []
    env.daemon.pm.ensure_protection()
    # max_positions=1 and the ETF held: a strategy entry is still allowed
    env.poller.queue.append(snapshot_result(make_filing(ACC1, t), ACC1))
    env.clock.advance(seconds=40)
    env.daemon.tick()
    assert any(
        r.client_order_id.startswith("ci2-") and r.side == "buy"
        for r in env.broker.submitted
    )
    rep = PreregTracker(env.store, env.md.minute_bars).report(env.clock.now())
    assert rep.n_closed == 0


def test_sweep_symbol_filing_is_never_a_strategy_trade(tmp_path):
    t = et(2026, 12, 1, 11, 0)
    env = _env(tmp_path, t)
    env.md.liquid("SGOV")
    env.daemon.startup()
    env.poller.queue.append(snapshot_result(make_filing(ACC1, t, ticker="SGOV"), ACC1))
    env.clock.advance(seconds=40)
    env.daemon.tick()
    assert not any(r.client_order_id.startswith("ci2-") for r in env.broker.submitted)


# ------------------------------------------------------------------ flatten
def test_flatten_leaves_etf_unless_included(tmp_path):
    t = et(2026, 12, 1, 11, 0)
    env = _env(tmp_path, t, cash=15_000.0)
    _hold_sgov(env, 850)
    env.daemon.startup()
    env.daemon.control.update(lambda s: request_flatten(s, "t", t), "f")
    env.daemon._control_sync()
    assert not _sweep_orders(env)
    env.clock.advance(minutes=1)
    env.daemon.control.update(
        lambda s: request_flatten(s, "t", t, include_sweep=True), "f"
    )
    env.daemon._control_sync()
    sells = _sweep_orders(env)
    assert sells and sells[-1].side == "sell" and sells[-1].qty == 850
    assert env.store.kv_get(KV_SUSPENDED)
    assert env.daemon.control.read().flatten_pending is False
    env.clock.set(et(2026, 12, 1, 15, 50))
    assert env.daemon.sweeper.run() is None  # suspended: no sweep-in


# ------------------------------------------------------------------ restart
def test_restart_mid_sweep_adopts_and_never_double_submits(tmp_path):
    env = _env(tmp_path, et(2026, 12, 1, 15, 46))
    assert env.daemon.sweeper.run() == "in"
    first = _sweep_orders(env)[-1]
    fresh = env.restart(keep_store=False, tmp_path=tmp_path)
    sw2 = fresh.daemon.sweeper
    assert sw2.run() is None  # adopts the working sw- order instead
    assert len(_sweep_orders(fresh)) == 1
    adopted = fresh.store.get_sweep_order(first.client_order_id)
    assert adopted is not None and adopted.direction == "in"
    # after it fills and later cash arrives, the next order gets a new seq
    fresh.broker.fill(
        first.client_order_id,
        first.limit_price,
        qty=first.qty / 2,
        status="partially_filled",
    )
    fresh.clock.advance(seconds=200)  # > order_ttl_s: cancel and re-plan
    assert sw2.run() is None
    assert (
        fresh.broker.get_order_by_client_id(first.client_order_id).status == "canceled"
    )
    fresh.clock.advance(seconds=20)
    assert sw2.run() == "in"
    assert _sweep_orders(fresh)[-1].client_order_id == "sw-20261201-i1"


# ------------------------------------------------------------------ halted
def test_halted_etf_skips_alerts_once_and_uses_fallback(tmp_path):
    env = _env(tmp_path, et(2026, 12, 1, 15, 46))
    stale = Quote(100.0, 100.01, 1, 1, env.clock.now() - timedelta(minutes=30))
    env.md.snaps["SGOV"] = LiveSnapshot(stale, None, None)
    env.md.live_snapshot = lambda s: env.md.snaps.get(s, LiveSnapshot(None, None, None))
    sw = env.daemon.sweeper
    assert sw.run() == "in"
    assert _sweep_orders(env)[-1].symbol == "BIL"
    halted = [a for a in env.notifier.alerts if "SGOV quote unusable" in a.title]
    assert len(halted) == 1
    env2 = _env(tmp_path / "b", et(2026, 12, 1, 15, 46))
    env2.md.snaps.clear()
    assert env2.daemon.sweeper.run() is None
    env2.clock.advance(seconds=30)
    assert env2.daemon.sweeper.run() is None
    assert len([a for a in env2.notifier.alerts if "quote unusable" in a.title]) == 2


# ------------------------------------------------------------------ kill / off
def test_kill_switch_and_disabled(tmp_path):
    env = _env(tmp_path, et(2026, 12, 1, 15, 46))
    env.daemon.risk.trip_kill_switch("test")
    assert env.daemon.sweeper.run() == "in"  # sweep_when_killed default true
    env2 = _env(tmp_path / "b", et(2026, 12, 1, 15, 46), _cfg(sweep_when_killed=False))
    env2.daemon.risk.trip_kill_switch("test")
    assert env2.daemon.sweeper.run() is None
    off = make_env(tmp_path / "c", et(2026, 12, 1, 15, 46))
    assert off.cfg.cash_sweep.enabled is False and off.cfg.sweep_symbols == frozenset()
    assert (
        CashSweeper(
            off.broker,
            off.store,
            off.md,
            CAL,
            off.cfg,
            off.notifier,
            off.clock,
            off.daemon.risk,
        ).run()
        is None
    )


def test_live_yaml_sweep_enabled_with_one_slot_buffer():
    # enabled 2026-12-07 (results/idle_cash/report.md): T-bill sleeve only, and
    # the free-cash buffer must cover at least one full entry slot
    from pathlib import Path

    from src.live.config import load_config

    cfg = load_config(Path("config/live.yaml"), env={})
    assert cfg.cash_sweep.enabled is True
    assert cfg.cash_sweep.symbols[0] == "SGOV"
    assert cfg.cash_sweep.cash_buffer_pct == 0.15
    assert cfg.cash_sweep.cash_buffer_pct >= cfg.risk.per_name_pct


def test_daily_summary_shows_strategy_vs_sweep_and_yield(tmp_path):
    env = _env(tmp_path, et(2026, 12, 1, 20, 6), cash=15_000.0)
    _hold_sgov(env, 850)
    env.daemon.daily_report(date(2026, 12, 1))
    body = env.notifier.alerts[-1].body
    assert "sweep: ETF 85.0% of equity" in body and "est. yield" in body

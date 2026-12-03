"""Config, calendar, store and risk unit tests (no network)."""

from __future__ import annotations

from datetime import date, time, timedelta

import pytest

from src.live.broker import Account
from src.live.config import (
    LiveConfig,
    LiveTradingNotConfirmed,
    assert_trading_mode_allowed,
    load_config,
)
from src.live.market_calendar import MarketCalendar
from src.live.risk import CircuitBreaker, RiskManager
from src.live.store import MIGRATIONS, Store
from tests.live.fakes import FakeClock, RecordingNotifier, et

CAL = MarketCalendar(start=date(2025, 1, 1), end=date(2027, 12, 31))


# ----------------------------------------------------------------- config
def test_defaults_are_paper_and_safe(tmp_path):
    cfg = load_config(tmp_path / "missing.yaml", env={})
    assert cfg.paper is True
    assert cfg.risk.max_gross_exposure <= 1.0
    assert cfg.strategy.roles == ["CEO", "CFO"]


def test_repo_yaml_loads():
    cfg = load_config("config/live.yaml", env={})
    assert cfg.schedule.poll_start == time(6, 0)
    assert cfg.strategy.cooldown_days == 5


def test_live_requires_env_confirmation(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("paper: false\n")
    cfg = load_config(p, env={})
    with pytest.raises(LiveTradingNotConfirmed):
        assert_trading_mode_allowed(cfg, env={})
    assert_trading_mode_allowed(cfg, env={"LIVE_TRADING_CONFIRMED": "yes"})


def test_paper_mode_env_forces_paper(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("paper: false\n")
    assert load_config(p, env={"PAPER_MODE": "true"}).paper is True


def test_env_user_agent_override_and_validation(tmp_path):
    cfg = load_config(tmp_path / "x.yaml", env={"SEC_USER_AGENT": "Bot ops@corp.com"})
    assert cfg.sec.user_agent == "Bot ops@corp.com"
    with pytest.raises(ValueError):
        load_config(tmp_path / "x.yaml", env={"SEC_USER_AGENT": "noemail"})


def test_unknown_keys_and_bad_limits_rejected(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("risk:\n  max_gross_exposure: 1.5\n")
    with pytest.raises(ValueError):
        load_config(p, env={})
    p.write_text("strategy:\n  typo_key: 1\n")
    with pytest.raises(ValueError):
        load_config(p, env={})
    p.write_text("execution:\n  limit_buffer_bps: 80\n  max_buffer_bps: 50\n")
    with pytest.raises(ValueError):
        load_config(p, env={})


# --------------------------------------------------------------- calendar
def test_holiday_and_half_day():
    assert not CAL.is_trading_day(date(2026, 11, 26))  # Thanksgiving
    assert CAL.is_early_close(date(2026, 11, 27))
    assert CAL.session_close(date(2026, 11, 27)).time() == time(13, 0)
    assert CAL.time_exit_at(date(2026, 11, 27), 10) == et(2026, 11, 27, 12, 50)
    assert CAL.time_exit_at(date(2026, 12, 1), 10) == et(2026, 12, 1, 15, 50)


def test_add_trading_days_skips_holidays_and_weekends():
    # Wed 2026-11-25 + 1 session = Fri 11-27 (Thu holiday)
    assert CAL.add_trading_days(date(2026, 11, 25), 1) == date(2026, 11, 27)
    assert CAL.add_trading_days(date(2026, 11, 25), 5) == date(2026, 12, 3)
    assert CAL.trading_days_between(date(2026, 11, 25), date(2026, 12, 3)) == 5
    assert CAL.add_trading_days(date(2026, 11, 28), 0) == date(
        2026, 11, 30
    )  # Sat -> Mon


def test_session_windows():
    assert CAL.is_regular_hours(et(2026, 12, 1, 9, 30))
    assert not CAL.is_regular_hours(et(2026, 12, 1, 16, 0))
    assert CAL.is_extended_hours(et(2026, 12, 1, 7, 0))
    assert CAL.is_extended_hours(et(2026, 12, 1, 19, 59))
    assert not CAL.is_extended_hours(et(2026, 12, 1, 20, 0))
    # half day: post-market ends 17:00
    assert CAL.is_extended_hours(et(2026, 11, 27, 16, 30))
    assert not CAL.is_extended_hours(et(2026, 11, 27, 17, 30))
    assert not CAL.is_regular_hours(et(2026, 11, 26, 11, 0))
    assert CAL.next_open_after(et(2026, 11, 25, 17, 0)) == et(2026, 11, 27, 9, 30)
    assert CAL.next_open_after(et(2026, 12, 1, 8, 0)) == et(2026, 12, 1, 9, 30)


# ------------------------------------------------------------------ store
def test_store_migrations_idempotent_and_wal(tmp_path):
    db = tmp_path / "s.db"
    s = Store(db)
    assert s.schema_version == len(MIGRATIONS)
    assert s._q("PRAGMA journal_mode")[0][0] == "wal"
    s.kv_set("k", "v")
    s.close()
    s2 = Store(db)
    assert s2.schema_version == len(MIGRATIONS) and s2.kv_get("k") == "v"


def test_store_migrates_v1_db_in_place(tmp_path, monkeypatch):
    """A state DB written by the v1 schema (live-state branch) upgrades."""
    import src.live.store as store_mod

    db = tmp_path / "s.db"
    full = list(store_mod.MIGRATIONS)
    monkeypatch.setattr(store_mod, "MIGRATIONS", full[:1])
    s = Store(db)
    assert s.schema_version == 1
    s.kv_set("k", "v")
    s.close()
    monkeypatch.setattr(store_mod, "MIGRATIONS", full)
    s2 = Store(db)
    assert s2.schema_version == len(MIGRATIONS) and s2.kv_get("k") == "v"
    assert s2.high_water() is None


def test_order_intent_idempotent(tmp_path):
    s = Store(tmp_path / "s.db")
    now = et(2026, 12, 1, 10)
    kw = dict(
        accession="a",
        symbol="X",
        side="buy",
        purpose="entry",
        qty=1,
        limit_price=10.0,
        extended_hours=False,
        now=now,
    )
    assert s.insert_order_intent("c1", **kw) is True
    assert s.insert_order_intent("c1", **kw) is False
    s.update_order("c1", now, status="filled", filled_qty=1, filled_avg_price=10.0)
    assert s.get_order("c1").is_terminal
    assert s.open_orders() == []


def test_kill_switch_persists_across_restart(tmp_path):
    db = tmp_path / "s.db"
    s = Store(db)
    assert s.trip_kill_switch("dd", et(2026, 12, 1, 10)) is True
    assert s.trip_kill_switch("again", et(2026, 12, 1, 11)) is False
    s.close()
    s2 = Store(db)
    assert s2.kill_switch().active and s2.kill_switch().reason == "dd"
    s2.reset_kill_switch("me", et(2026, 12, 1, 12))
    assert not s2.kill_switch().active


def test_lease(tmp_path):
    s = Store(tmp_path / "s.db")
    t = et(2026, 12, 1, 10)
    assert s.acquire_lease("trader", "A", 60, t) is None
    assert s.acquire_lease("trader", "B", 60, t + timedelta(seconds=30)) == "A"
    assert s.acquire_lease("trader", "B", 60, t + timedelta(seconds=61)) is None
    s.release_lease("trader", "B")
    assert s.lease_holder("trader", t) is None


# ------------------------------------------------------------------- risk
def _acct(eq: float, last: float | None = None) -> Account:
    return Account(eq, last if last is not None else eq, eq, eq, "active", False)


def test_drawdown_trips_persistent_kill_switch(tmp_path):
    clock = FakeClock(et(2026, 12, 1, 10))
    store, n = Store(tmp_path / "s.db"), RecordingNotifier()
    cfg = LiveConfig().risk
    risk = RiskManager(store, cfg, n, clock)
    risk.update_equity(_acct(100_000))
    clock.advance(days=1)
    risk.update_equity(_acct(84_000, 84_000))
    assert store.kill_switch().active
    assert "KILL SWITCH TRIPPED" in n.titles()
    v = risk.pre_trade_check(
        account=_acct(84_000),
        notional=100,
        gross_exposure=0,
        n_positions=0,
        now=clock.now(),
    )
    assert not v.ok and any(r.startswith("kill_switch") for r in v.reasons)


def test_daily_loss_blocks_entries(tmp_path):
    clock = FakeClock(et(2026, 12, 1, 10))
    store = Store(tmp_path / "s.db")
    risk = RiskManager(store, LiveConfig().risk, RecordingNotifier(), clock)
    risk.update_equity(_acct(96_000, last=100_000))  # -4% vs prior close
    v = risk.pre_trade_check(
        account=_acct(96_000, 100_000),
        notional=100,
        gross_exposure=0,
        n_positions=0,
        now=clock.now(),
    )
    assert "daily_loss_limit" in v.reasons
    assert not store.kill_switch().active  # daily loss is not the persistent switch


def test_pre_trade_limits(tmp_path):
    clock = FakeClock(et(2026, 12, 1, 10))
    store = Store(tmp_path / "s.db")
    risk = RiskManager(store, LiveConfig().risk, RecordingNotifier(), clock)
    a = _acct(100_000)
    ok = risk.pre_trade_check(
        account=a, notional=5_000, gross_exposure=0, n_positions=0, now=clock.now()
    )
    assert ok.ok
    v = risk.pre_trade_check(
        account=a,
        notional=6_000,
        gross_exposure=96_000,
        n_positions=10,
        now=clock.now(),
    )
    assert {"per_name_cap", "max_gross", "max_positions"} <= set(v.reasons)


def test_circuit_breaker_opens_and_cools_down():
    clock = FakeClock(et(2026, 12, 1, 10))
    cb = CircuitBreaker(3, 60, 120, clock)
    assert not cb.record_error() and not cb.record_error()
    assert cb.record_error() is True and cb.is_open()
    clock.advance(seconds=121)
    assert not cb.is_open()

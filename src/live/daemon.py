"""Always-on live daemon: EDGAR poll -> signals -> orders -> exits -> report.

``tick()`` performs every task that is due at ``clock.now()`` and returns how
long to sleep; ``run()`` loops it until a stop request (SIGINT/SIGTERM) or the
optional max runtime (GitHub Actions mode). Every task runs inside ``_guard``:
an unexpected exception is logged with traceback, alerted, and counted toward
the circuit breaker (which blocks NEW ENTRIES); it never kills the loop.
"""

from __future__ import annotations

import logging
import os
import re
import socket
import sqlite3
import time
from dataclasses import replace
from datetime import date, datetime, timedelta
from typing import Callable, Optional, Protocol

from src.live.broker import Broker, BrokerError
from src.live.config import LiveConfig
from src.live.edgar_feed import FetchResult
from src.live.execution import ExecutionEngine
from src.live.market_calendar import ET, Clock, MarketCalendar, to_et
from src.live.market_data import MarketData
from src.live.notify import Alert, Notifier, Severity, alert_daily_summary, alert_error
from src.live.position_manager import PositionManager
from src.live.risk import RiskManager
from src.live.signal import (
    SignalContext,
    build_context,
    evaluate,
    event_from_filing,
    plan_entry,
)
from src.live.state_sync import NoopStateSync, StateSync, StateSyncError
from src.live.store import EventRow, SignalRow, Store

log = logging.getLogger(__name__)

LEASE_NAME = "trader"


class Poller(Protocol):
    def poll_once(self) -> list[FetchResult]: ...


def parse_duration(s: str) -> timedelta:
    """'5h45m', '90m', '30s', '1h' -> timedelta."""
    m = re.fullmatch(r"\s*(?:(\d+)h)?\s*(?:(\d+)m)?\s*(?:(\d+)s)?\s*", s or "")
    if not m or not any(m.groups()):
        raise ValueError(f"bad duration {s!r} (use e.g. 5h45m)")
    h, mi, se = (int(x) if x else 0 for x in m.groups())
    return timedelta(hours=h, minutes=mi, seconds=se)


def default_holder_id() -> str:
    run = os.environ.get("GITHUB_RUN_ID")
    return f"{socket.gethostname()}-{os.getpid()}" + (f"-gha{run}" if run else "")


class LiveDaemon:
    def __init__(
        self,
        cfg: LiveConfig,
        store: Store,
        broker: Broker,
        market_data: MarketData,
        poller: Poller,
        notifier: Notifier,
        clock: Clock,
        cal: MarketCalendar,
        state_sync: StateSync | None = None,
        holder_id: str | None = None,
        max_runtime: timedelta | None = None,
        exit_when_done: bool = False,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.cfg = cfg
        self.store = store
        self.broker = broker
        self.md = market_data
        self.poller = poller
        self.notifier = notifier
        self.clock = clock
        self.cal = cal
        self.sync = state_sync or NoopStateSync()
        self.holder = holder_id or default_holder_id()
        self.max_runtime = max_runtime
        # GitHub Actions: stop once today's daily report is out (saves minutes)
        self.exit_when_done = exit_when_done
        self._sleep = sleep
        self.risk = RiskManager(store, cfg.risk, notifier, clock)
        self.execution = ExecutionEngine(
            broker, store, market_data, self.risk, cal, cfg, notifier, clock
        )
        self.pm = PositionManager(broker, store, cal, cfg, notifier, self.risk, clock)
        self._stop = False
        self._started_at: datetime | None = None
        self._last: dict[str, datetime] = {}
        self._feed_failures = 0

    # ------------------------------------------------------------------ #
    def request_stop(self, *_: object) -> None:
        log.info("stop requested")
        self._stop = True

    def _due(self, key: str, every_s: float, now: datetime) -> bool:
        last = self._last.get(key)
        if last is None or (now - last).total_seconds() >= every_s:
            self._last[key] = now
            return True
        return False

    def _guard(self, name: str, fn: Callable[[], object]) -> None:
        try:
            fn()
        except BrokerError as e:
            self.risk.record_api_error(f"{name}: {e}")
        except Exception as e:  # noqa: BLE001 - loop must survive; fail safe below
            log.exception("task failed", extra={"task": name})
            self.risk.record_api_error(f"{name}: {type(e).__name__}: {e}")
            self.notifier.send(alert_error(f"task {name}", e))

    # ------------------------------------------------------------------ #
    # lifecycle
    # ------------------------------------------------------------------ #
    def acquire_lease(self) -> bool:
        waited = 0.0
        ttl = self.cfg.state_sync.lease_ttl_s
        while True:
            holder = self.store.acquire_lease(
                LEASE_NAME, self.holder, ttl, self.clock.now()
            )
            if holder is None:
                return True
            if waited >= self.cfg.state_sync.lease_wait_s or self._stop:
                self.notifier.send(
                    Alert(
                        "Lease held by another instance",
                        f"{holder} holds the trading lease; {self.holder} exiting.",
                        Severity.CRITICAL,
                        ("lease",),
                    )
                )
                return False
            log.warning("lease busy; waiting", extra={"holder": holder})
            self._sleep(10.0)
            waited += 10.0

    def startup(self) -> bool:
        self._started_at = self.clock.now()
        if not self.acquire_lease():
            return False
        self.store.heartbeat("daemon", self._started_at, "starting")
        # Lost/stale local state is non-fatal: rebuild from the broker first.
        self._guard("reconcile", self.pm.reconcile)
        self._guard("sync_orders", self.pm.sync_orders)
        self._guard("equity", self._update_equity)
        # GTC bracket entries may have outlived a crash: cancel stale ones now
        self._guard("cancel_stale", self.execution.cancel_stale_entries)
        mode = "PAPER" if self.cfg.paper else "LIVE"
        self.notifier.send(
            Alert(
                f"Daemon started ({mode})",
                f"holder={self.holder}",
                Severity.LOW,
                ("start",),
            )
        )
        return True

    def shutdown(self) -> None:
        now = self.clock.now()
        try:
            self.store.heartbeat("daemon", now, "stopped")
            self.store.release_lease(LEASE_NAME, self.holder)
        finally:
            self._push_state("shutdown")
        log.info("daemon stopped")

    def run(self) -> int:
        if not self.startup():
            return 3
        try:
            while not self._stop:
                if (
                    self.max_runtime
                    and self._started_at
                    and (self.clock.now() - self._started_at >= self.max_runtime)
                ):
                    log.info("max runtime reached; exiting for handoff")
                    break
                if self.exit_when_done and self._day_done():
                    log.info("daily report sent and market closed; exiting")
                    break
                delay = self.tick()
                self._sleep(delay)
        finally:
            self.shutdown()
        return 0

    # ------------------------------------------------------------------ #
    # the loop body
    # ------------------------------------------------------------------ #
    def tick(self) -> float:
        now = self.clock.now()
        et = to_et(now)
        today = et.date()
        trading_day = self.cal.is_trading_day(today)
        sched = self.cfg.schedule
        in_poll_window = trading_day and sched.poll_start <= et.time() < sched.poll_end
        market_active = trading_day and (
            self.cal.is_regular_hours(now) or self.cal.is_extended_hours(now)
        )

        if self._due("heartbeat", 5, now):
            self._guard(
                "heartbeat",
                lambda: self.store.heartbeat(
                    "daemon", now, "active" if in_poll_window else "idle"
                ),
            )
        if self._due("lease", 30, now):
            holder: str | None = None
            try:
                holder = self.store.acquire_lease(
                    LEASE_NAME, self.holder, self.cfg.state_sync.lease_ttl_s, now
                )
            except sqlite3.Error as e:
                log.error("lease renew failed", extra={"error": str(e)})
                self.risk.record_api_error(f"lease: {e}")
            if holder is not None:
                self.notifier.send(
                    Alert(
                        "Lease lost",
                        f"now held by {holder}; stopping",
                        Severity.CRITICAL,
                        ("lease",),
                    )
                )
                self._stop = True
                return 0.0

        if in_poll_window and self._poll_due(now):
            self._guard("poll", self.poll_feed)
        if market_active:
            self._guard("entries", self.execution.process_pending)
            if self._due("orders", self.cfg.execution.order_sync_interval_s, now):
                self._guard("sync_orders", self.pm.sync_orders)
                self._guard("cancel_stale", self.execution.cancel_stale_entries)
                self._guard("protect", self.pm.ensure_protection)
                self._guard("time_exits", self.pm.run_time_exits)
        if (market_active or in_poll_window) and self._due(
            "reconcile", self.cfg.execution.reconcile_interval_min * 60, now
        ):
            self._guard("reconcile", self.pm.reconcile)
            self._guard("equity", self._update_equity)
        if trading_day and et.time() >= sched.daily_report:
            self._guard("daily_report", lambda: self.daily_report(today))
        if self._due("state_push", self.cfg.state_sync.push_interval_min * 60, now):
            self._push_state("periodic")
        return 1.0 if (in_poll_window or market_active) else sched.idle_sleep_s

    def _day_done(self) -> bool:
        now = self.clock.now()
        et = to_et(now)
        if not self.cal.is_trading_day(et.date()):
            return True
        reported = self.store.kv_get("last_daily_report") == et.date().isoformat()
        return (
            reported
            and not self.cal.is_extended_hours(now)
            and not (self.cal.is_regular_hours(now))
        )

    def _poll_due(self, now: datetime) -> bool:
        base = self.cfg.sec.poll_interval_s
        backoff = (
            min(base * (2**self._feed_failures), 300.0) if self._feed_failures else base
        )
        return self._due("poll", backoff, now)

    def _push_state(self, reason: str) -> None:
        try:
            self.sync.push(self.store, reason)
        except StateSyncError as e:
            log.error("state push failed", extra={"error": str(e)})
            self.notifier.send(alert_error("state push", e))

    def _update_equity(self) -> None:
        acct = self.broker.get_account()
        self.risk.record_api_success()
        self.risk.update_equity(acct)
        if (
            self.cfg.risk.flatten_on_kill
            and self.risk.kill_switch_active()
            and self.cal.is_regular_hours(self.clock.now())
            and self.store.active_positions()
        ):
            ks = self.store.kill_switch()
            key = f"flattened_for_kill:{ks.tripped_at.isoformat() if ks.tripped_at else ''}"
            if self.store.kv_get(key) is None:
                self.store.kv_set(key, self.clock.now().isoformat())
                n = self.pm.flatten_all()
                self.notifier.send(
                    Alert(
                        "Flattened on kill switch",
                        f"{n} exits submitted",
                        Severity.CRITICAL,
                        ("kill_switch",),
                    )
                )

    # ------------------------------------------------------------------ #
    # feed -> events -> signals
    # ------------------------------------------------------------------ #
    def poll_feed(self) -> None:
        try:
            results = self.poller.poll_once()
        except (
            Exception
        ) as e:  # noqa: BLE001 - feed outage: back off + alert, never crash
            self._feed_failures += 1
            log.warning(
                "feed poll failed",
                extra={"failures": self._feed_failures, "error": str(e)},
            )
            if self._feed_failures in (5, 20, 100):
                self.notifier.send(
                    alert_error(f"EDGAR feed down x{self._feed_failures}", e)
                )
            return
        self._feed_failures = 0
        for r in results:
            self.handle_filing(r)

    def handle_filing(self, r: FetchResult) -> Optional[SignalRow]:
        acc = r.entry.accession
        now = self.clock.now()
        if r.error or r.filing is None:
            self.store.record_filing(
                acc, "parse_error", error=(r.error or "no filing")[:500]
            )
            return None
        f = r.filing
        ev = event_from_filing(f)
        self.store.record_filing(
            acc,
            "parsed" if ev else "ignored",
            ticker=f.ticker or None,
            issuer_cik=f.issuer_cik,
            issuer_name=f.issuer_name,
            accepted_at=f.accepted_at,
            document_type=f.document_type,
        )
        if ev is None:
            return None
        self.store.upsert_event(ev)
        return self.decide(ev, now)

    def decide(self, ev: EventRow, now: datetime) -> SignalRow:
        s = self.cfg.strategy
        history = self.store.events_for_issuer(
            ev.issuer_cik,
            ev.accepted_at - timedelta(days=s.cluster_window_days),
            ev.accepted_at,
        )
        held = {p.symbol for p in self.store.active_positions()} | {
            o.symbol for o in self.store.open_orders(purpose="entry")
        }
        last_entry = self.store.last_entry_signal_time(ev.ticker)
        # Cheap filters first; fetch bars only if everything else passes.
        ctx = build_context(
            ev,
            history=history,
            bars=[],
            cfg=s,
            cal=self.cal,
            last_entry_at=last_entry,
            held_symbols=held,
        )
        ok, reasons = evaluate(ev, ctx, s)
        if reasons == ("no_daily_bars",):
            bars = self.md.daily_bars(
                ev.ticker, to_et(now).date(), s.universe.adv_lookback_days
            )
            ctx = replace(
                ctx,
                stats=build_context(
                    ev,
                    history=[],
                    bars=bars,
                    cfg=s,
                    cal=self.cal,
                    last_entry_at=None,
                    held_symbols=set(),
                ).stats,
            )
            ok, reasons = evaluate(ev, ctx, s)
        elif not ok:
            # bars were never fetched; don't report that as a failure reason
            reasons = tuple(r for r in reasons if r != "no_daily_bars")
        plan = None
        if ok:
            gate = self.risk.entries_allowed()
            if not gate.ok:
                ok, reasons = False, tuple(f"gate:{r}" for r in gate.reasons)
        if ok:
            plan, skip = plan_entry(
                ev.accepted_at, now, s, self.cal, self.cfg.execution.quote_wait_s
            )
            if skip:
                ok, reasons = False, (skip,)
        sig = SignalRow(
            accession=ev.accession,
            ticker=ev.ticker,
            issuer_cik=ev.issuer_cik,
            decided_at=now,
            accepted=ok,
            reasons=reasons,
            session=plan.session if plan else None,
            not_before=plan.not_before if plan else None,
            deadline=plan.deadline if plan else None,
            status="pending" if ok else "skipped",
            detail=_ctx_detail(ctx, ev),
        )
        self.store.upsert_signal(sig)
        log.info(
            "signal",
            extra={
                "accession": ev.accession,
                "ticker": ev.ticker,
                "accepted": ok,
                "reasons": list(reasons),
            },
        )
        if ok:
            self.notifier.send(
                Alert(
                    f"SIGNAL {ev.ticker}",
                    f"{ev.owner_name} ({','.join(ev.roles)}) bought ${ev.value or 0:,.0f}; "
                    f"cluster={ctx.cluster_count}; entry={sig.session} at "
                    f"{to_et(sig.not_before).strftime('%Y-%m-%d %H:%M ET') if sig.not_before else '?'}",
                    Severity.INFO,
                    ("signal",),
                )
            )
            if plan and plan.session in ("rth", "ext"):
                self._guard("entries", self.execution.process_pending)
        return sig

    # ------------------------------------------------------------------ #
    def daily_report(self, day: date) -> bool:
        key = "last_daily_report"
        if self.store.kv_get(key) == day.isoformat():
            return False
        start = datetime.combine(day, datetime.min.time(), ET)
        end = start + timedelta(days=1)
        sigs = self.store.signals_between(start, end)
        closed = self.store.positions_closed_between(start, end)
        active = self.store.active_positions()
        pnl = sum(p.realized_pnl or 0.0 for p in closed)
        ks = self.store.kill_switch()
        start_eq = self.store.day_start_equity(day)
        lines = [
            f"mode: {'paper' if self.cfg.paper else 'LIVE'}",
            f"signals: {sum(s.accepted for s in sigs)} accepted / {len(sigs)} purchase events",
            f"closed today: {len(closed)}  realized P&L: {pnl:,.2f}",
            f"open positions: {len(active)} " + ", ".join(p.symbol for p in active),
            f"kill switch: {'ACTIVE - ' + str(ks.reason) if ks.active else 'off'}",
            f"circuit breaker: {'OPEN' if self.risk.breaker.is_open() else 'closed'}",
        ]
        try:
            acct = self.broker.get_account()
            ret = (acct.equity / start_eq - 1) if start_eq else None
            lines.append(
                f"equity: {acct.equity:,.2f}"
                + (f" ({ret:+.2%} today)" if ret is not None else "")
            )
        except BrokerError as e:
            lines.append(f"equity: unavailable ({e})")
        self.notifier.send(alert_daily_summary(lines, day.isoformat()))
        log.info("daily report", extra={"lines": lines})
        self.store.kv_set(key, day.isoformat())
        return True


def _ctx_detail(ctx: SignalContext, ev: EventRow) -> dict:
    return {
        "cluster": ctx.cluster_count,
        "last_close": ctx.stats.last_close if ctx.stats else None,
        "median_dollar_volume": ctx.stats.median_dollar_volume if ctx.stats else None,
        "roles": list(ev.roles),
        "value": ev.value,
        "owner": ev.owner_name,
        "accepted_at": ev.accepted_at.isoformat(),
    }

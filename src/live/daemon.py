"""Always-on live daemon: EDGAR poll -> signals -> orders -> exits -> report.

``tick()`` performs every task that is due at ``clock.now()`` and returns how
long to sleep; ``run()`` loops it until a stop request (SIGINT/SIGTERM) or the
optional max runtime (GitHub Actions mode). Every task runs inside ``_guard``:
an unexpected exception is logged with traceback, alerted, and counted toward
the circuit breaker (which blocks NEW ENTRIES); it never kills the loop.
"""

from __future__ import annotations

import logging
import math
import os
import re
import socket
import time
from dataclasses import replace
from datetime import date, datetime, timedelta
from typing import Callable, Optional, Protocol

from src.live.broker import Broker, BrokerError
from src.live.config import LiveConfig
from src.live.control import (
    ControlError,
    ControlPlane,
    ControlState,
    FileControlPlane,
    LeaseHeld,
    acquire_lease,
    mark_flatten_done,
    release_lease,
    safe_id,
    set_kill,
)
from src.live.coverage import CoverageAuditor, coverage_lines
from src.live.dashboard import (
    AlertLog,
    AlertRecordingNotifier,
    DashboardPublisher,
    build_snapshot,
)
from src.live.edgar_feed import FetchResult
from src.live.execution import ExecutionEngine
from src.live.fill_audit import FillAuditor, fill_audit_report
from src.live.latency import latency_report
from src.live.logging_setup import STATUS_LOGGER
from src.live.market_calendar import ET, Clock, MarketCalendar, to_et
from src.live.market_data import MarketData
from src.live.notify import (
    Alert,
    Notifier,
    RedactingNotifier,
    Severity,
    alert_daily_summary,
    alert_error,
)
from src.live.position_manager import PositionManager
from src.live.prereg import PreregTracker, enforce_stop, prereg_spec
from src.live.risk import RiskManager
from src.live.signal import (
    SignalContext,
    build_context,
    evaluate,
    event_from_filing,
    is_cooldown_anchor,
    plan_entry,
    universe_for,
)
from src.live.state_sync import (
    NoopStateSync,
    StateSync,
    StateSyncConflict,
    StateSyncError,
)
from src.live.store import EventRow, SignalRow, Store
from src.live.sweep import CashSweeper

log = logging.getLogger(__name__)
# Coarse status for the (public) console: counts and flags ONLY, never
# amounts, symbols or prices (see src/live/logging_setup.py).
status_log = logging.getLogger(STATUS_LOGGER)
STATUS_INTERVAL_S = 900.0

LEASE_RETRY_S = 10.0
MAX_DECIDE_RETRIES = 3


def acquire_control_lease(
    control: ControlPlane,
    holder: str,
    ttl_s: float,
    wait_s: float,
    clock: Clock,
    sleep: Callable[[float], None],
    notifier: Notifier,
) -> Optional[ControlState]:
    """Take the cross-host trading lease (control plane), waiting up to wait_s.

    Must happen BEFORE pulling state, so a new session never starts from a
    snapshot the previous holder is still about to overwrite.
    """
    waited = 0.0
    while True:
        now = clock.now()
        try:
            return control.update(
                lambda s: acquire_lease(s, holder, ttl_s, now), "lease acquire"
            )
        except LeaseHeld as e:
            other = e.holder
        except ControlError as e:
            notifier.send(
                alert_error(
                    "control plane unreachable at startup", e, Severity.CRITICAL
                )
            )
            return None
        if waited >= wait_s:
            notifier.send(
                Alert(
                    "Lease held by another instance",
                    f"{other} holds the trading lease; {holder} exiting.",
                    Severity.CRITICAL,
                    ("lease",),
                )
            )
            return None
        log.warning("lease busy; waiting", extra={"holder": other})
        sleep(LEASE_RETRY_S)
        waited += LEASE_RETRY_S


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
    # published on the public live-control branch: keep it a plain token
    return safe_id(
        f"{socket.gethostname()}-{os.getpid()}" + (f"-gha{run}" if run else "")
    )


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
        control: ControlPlane | None = None,
        lease_held: bool = False,
        edgar_client: object | None = None,
    ) -> None:
        self.cfg = cfg
        self.store = store
        self.broker = broker
        self.md = market_data
        self.poller = poller
        if cfg.alerts.redact_amounts:
            # ntfy topics are public-by-name: no $ / balances / quantities
            notifier = RedactingNotifier(notifier)
        # recent alert titles for the private dashboard (forwarded unchanged)
        self.alert_log = AlertLog()
        notifier = AlertRecordingNotifier(notifier, self.alert_log, clock.now)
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
        self.sweeper = CashSweeper(
            broker, store, market_data, cal, cfg, notifier, clock, self.risk
        )
        self._stop = False
        self._started_at: datetime | None = None
        self._last: dict[str, datetime] = {}
        self._feed_failures = 0
        self._poll_slot: int | None = None
        self.control: ControlPlane = control or FileControlPlane(
            store.path.parent / "control.json"
        )
        self._lease_held = lease_held
        self._lease_until: datetime | None = None
        # lease lost / state branch moved by another writer: never write again
        self._fenced = False
        self._last_state_push: datetime | None = None
        self._shutting_down = False
        # private dashboard feed (Cloudflare KV); no-op without its env vars,
        # background thread + short timeout: never blocks or breaks trading
        self.dashboard = DashboardPublisher(
            cfg, self._dashboard_snapshot, self.notifier, store, clock
        )
        # data-quality monitoring (never changes a trading decision; errors are
        # logged, never counted against the broker circuit breaker)
        self.coverage = (
            CoverageAuditor(cfg, store, edgar_client, market_data, cal, self.notifier, clock)  # type: ignore[arg-type]
            if edgar_client is not None
            else None
        )
        self.fill_auditor = FillAuditor(cfg, store, market_data, clock)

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
            self.risk.record_api_error(f"{name}: {e}", e)
        except Exception as e:  # noqa: BLE001 - loop must survive; fail safe below
            log.exception("task failed", extra={"task": name})
            self.risk.record_api_error(f"{name}: {type(e).__name__}: {e}", e)
            self.notifier.send(alert_error(f"task {name}", e))

    # ------------------------------------------------------------------ #
    # lifecycle
    def _guard_monitor(self, name: str, fn: Callable[[], object]) -> None:
        """Monitoring tasks: a failure is logged and nothing else (no risk /
        breaker accounting, no alert spam)."""
        try:
            fn()
        except Exception:  # noqa: BLE001 - monitoring must never affect trading
            log.warning("monitoring task failed", extra={"task": name}, exc_info=True)

    # ------------------------------------------------------------------ #
    def acquire_lease(self) -> bool:
        st = acquire_control_lease(
            self.control,
            self.holder,
            self.cfg.state_sync.lease_ttl_s,
            0.0 if self._stop else self.cfg.state_sync.lease_wait_s,
            self.clock,
            self._sleep,
            self.notifier,
        )
        if st is None:
            return False
        self._lease_held = True
        self._lease_until = st.lease.expires_at if st.lease else None
        return True

    def startup(self) -> bool:
        self._started_at = self.clock.now()
        if not self._lease_held and not self.acquire_lease():
            return False
        self.store.heartbeat("daemon", self._started_at, "starting")
        # Apply operator commands (kill / flatten / reset) before anything else.
        self._guard("control", self._control_sync)
        if self._stop:
            return False
        # Lost/stale local state is non-fatal: rebuild from the broker first.
        self._guard("reconcile", self.pm.reconcile)
        self._guard("sync_orders", self.pm.sync_orders)
        self._guard("equity", self._update_equity)
        # GTC bracket entries may have outlived a crash: cancel stale ones now
        self._guard("cancel_stale", self.execution.cancel_stale_entries)
        if (
            self.cfg.execution.exit_protection == "none"
            or not self.cfg.strategy.protection_enabled
        ):
            log.warning("TP/SL protection is OFF; positions exit by time only")
            self.notifier.send(
                Alert(
                    "Protection OFF",
                    "take_profit/stop_loss or exit_protection disabled: positions are "
                    "protected by the time exit only.",
                    Severity.WARNING,
                    ("config",),
                )
            )
        mode = "PAPER" if self.cfg.paper else "LIVE"
        status_log.info("daemon started (%s)", mode)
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
        finally:
            if self._fenced:
                log.critical("fenced: skipping final push and lease release")
                return
            # push the final snapshot BEFORE releasing the lease: the next
            # holder pulls state only after it acquires the lease
            self._push_state("shutdown")
            try:
                self.control.update(
                    lambda s: release_lease(s, self.holder, now), "lease release"
                )
            except ControlError as e:
                log.error("lease release failed", extra={"error": str(e)})
            # final dashboard snapshot (bounded wait; after the lease is gone so
            # it can never delay the next session's start)
            self._shutting_down = True
            self._lease_until = None
            try:
                self.dashboard.flush("shutdown")
            except Exception:  # noqa: BLE001 - informational only
                log.warning("dashboard final push failed", exc_info=True)
        log.info("daemon stopped")
        status_log.info("daemon stopped")

    # ------------------------------------------------------------------ #
    # control plane
    # ------------------------------------------------------------------ #
    def _control_sync(self) -> None:
        """Renew the lease, push a locally tripped kill switch, and apply
        operator commands (kill / reset / flatten) from the control plane."""
        now = self.clock.now()
        local = self.store.kill_switch()
        ttl = self.cfg.state_sync.lease_ttl_s

        def fn(s: ControlState) -> ControlState:
            s = acquire_lease(s, self.holder, ttl, now)
            reset_after_trip = (
                s.kill_reset_at is not None
                and local.tripped_at is not None
                and s.kill_reset_at >= local.tripped_at
            )
            if local.active and not s.kill_switch and not reset_after_trip:
                s = set_kill(s, local.reason or "daemon", self.holder, now)
            return s

        try:
            st = self.control.update(fn, "lease renew")
        except LeaseHeld as e:
            self.notifier.send(
                Alert(
                    "Lease lost",
                    f"now held by {e.holder}; stopping",
                    Severity.CRITICAL,
                    ("lease",),
                )
            )
            self._stop = True
            self._fenced = True
            return
        except ControlError as e:
            log.error("control sync failed", extra={"error": str(e)})
            self.risk.record_api_error(f"control: {e}", e)
            if self._lease_until is not None and now >= self._lease_until - timedelta(
                seconds=30
            ):
                self.notifier.send(
                    alert_error(
                        "control plane unreachable; lease expiring, stopping",
                        e,
                        Severity.CRITICAL,
                    )
                )
                self._stop = True
            return
        self._lease_until = st.lease.expires_at if st.lease else None
        self._apply_control(st, now)

    def _apply_control(self, st: ControlState, now: datetime) -> None:
        local = self.store.kill_switch()
        if st.kill_switch and not local.active:
            self.risk.trip_kill_switch(
                f"control: {st.kill_reason or 'operator'} (by {st.kill_set_by or '?'})"
            )
        elif (
            not st.kill_switch
            and local.active
            and st.kill_reset_at is not None
            and local.tripped_at is not None
            and st.kill_reset_at >= local.tripped_at
        ):
            rebase: float | None = None
            try:
                rebase = self.broker.get_account().equity
            except BrokerError as e:
                log.warning("reset without HWM rebase", extra={"error": str(e)})
            self.store.reset_kill_switch(st.kill_reset_by or "control", now, rebase)
            self.sweeper.resume()  # a flatten --include-sweep suspended it
            self.notifier.send(
                Alert(
                    "Kill switch reset",
                    f"by {st.kill_reset_by}; high-water "
                    + ("rebased to current equity" if rebase else "NOT rebased"),
                    Severity.WARNING,
                    ("kill_switch",),
                )
            )
        if st.flatten_pending:
            self.risk.trip_kill_switch(
                f"operator_flatten (by {st.flatten_requested_by})"
            )
            if not self.cal.is_regular_hours(now):
                log.warning("flatten requested; waiting for regular hours")
                return
            n = self.pm.flatten_all()
            sweep_done = True
            if st.flatten_include_sweep and self.cfg.cash_sweep.enabled:
                n += self.sweeper.liquidate()
                sweep_done = self.sweeper.liquidation_working()
            if self.pm.all_exiting() and sweep_done:
                rid = st.flatten_request_id or ""
                self.control.update(lambda s: mark_flatten_done(s, rid), "flatten done")
                self.notifier.send(
                    Alert(
                        "Flatten executed",
                        f"{n} exits submitted",
                        Severity.CRITICAL,
                        ("flatten",),
                    )
                )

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
        if self._due("status", STATUS_INTERVAL_S, now):
            self._guard("status", lambda: self._status_line(now, in_poll_window))
        if self._due("control", self.cfg.state_sync.control_poll_s, now):
            self._guard("control", self._control_sync)
            if self._stop:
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
            if self.cfg.cash_sweep.enabled and self._due(
                "sweep", self.cfg.cash_sweep.check_interval_s, now
            ):
                self._guard("sweep", self.sweeper.run)
        if (market_active or in_poll_window) and self._due(
            "reconcile", self.cfg.execution.reconcile_interval_min * 60, now
        ):
            self._guard("reconcile", self.pm.reconcile)
            self._guard("equity", self._update_equity)
        if trading_day and et.time() >= sched.daily_report:
            self._guard("daily_report", lambda: self.daily_report(today))
        if self._due("state_push", self.cfg.state_sync.push_interval_min * 60, now):
            self._push_state("periodic")
        mcfg = self.cfg.monitoring
        if (
            self.coverage is not None
            and not self.cal.is_regular_hours(now)
            and self._due("coverage", mcfg.coverage_step_interval_s, now)
        ):
            self._guard_monitor("coverage", self.coverage.step)
        if self._due("fill_audit", mcfg.fill_audit_interval_s, now):
            self._guard_monitor("fill_audit", self.fill_auditor.run)
        if self.dashboard.enabled:
            if self._due("dashboard", self.cfg.dashboard.push_interval_s, now):
                self._guard("dashboard", lambda: self.dashboard.push("periodic"))
            else:
                self._guard("dashboard", self.dashboard.poll)
        return 1.0 if (in_poll_window or market_active) else sched.idle_sleep_s

    def _status_line(self, now: datetime, in_poll_window: bool) -> None:
        """Public heartbeat: counts and flags only."""
        start = datetime.combine(to_et(now).date(), datetime.min.time(), ET)
        sigs = self.store.signals_between(start, start + timedelta(days=1))
        status_log.info(
            "heartbeat %s: positions=%d open_orders=%d signals_today=%d "
            "accepted_today=%d kill_switch=%s breaker=%s",
            "active" if in_poll_window else "idle",
            len(self.store.active_positions()),
            len(self.store.open_orders()),
            len(sigs),
            sum(1 for x in sigs if x.accepted),
            "on" if self.store.kill_switch().active else "off",
            "open" if self.risk.breaker.is_open() else "closed",
        )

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
        offset = self.cfg.sec.poll_offset_s
        if offset is not None and not self._feed_failures:
            # wall-clock slots: instances with different offsets never poll
            # EDGAR in the same second (A at :00/:15/.., B at :07/:22/..)
            slot = math.floor((now.timestamp() - offset) / base)
            if slot == self._poll_slot:
                return False
            self._poll_slot = slot
            self._last["poll"] = now
            return True
        backoff = (
            min(base * (2**self._feed_failures), 300.0) if self._feed_failures else base
        )
        return self._due("poll", backoff, now)

    def _push_state(self, reason: str) -> None:
        if self._fenced:
            return
        try:
            self.sync.push(self.store, reason)
            self._last_state_push = self.clock.now()
        except StateSyncConflict as e:
            # another writer moved the state branch: never overwrite it; stop
            log.critical("state conflict; stopping", extra={"error": str(e)})
            self.notifier.send(
                alert_error("state conflict: another writer", e, Severity.CRITICAL)
            )
            self._stop = True
            self._fenced = True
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
                n = self.pm.flatten_all()
                if not self.pm.all_exiting():
                    return  # some exits not working yet: retry next pass
                self.store.kv_set(key, self.clock.now().isoformat())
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
        self._retry_failed_decisions()

    def _retry_failed_decisions(self) -> None:
        for acc in self.store.filings_with_status("decide_error"):
            ev = self.store.get_event(acc)
            if ev is None or self.store.get_signal(acc) is not None:
                self.store.record_filing(acc, "parsed" if ev else "error")
                continue
            self._decide_guarded(ev)

    def handle_filing(self, r: FetchResult) -> Optional[SignalRow]:
        acc = r.entry.accession
        timing = {"feed_updated": r.entry.updated, "feed_seen_at": r.seen_at}
        if r.retryable:
            # transient fetch failure the poller retries on its next polls:
            # recording it now would mark it known and stop the retry for good
            log.warning("filing fetch failed; will retry", extra={"accession": acc})
            return None
        if r.error or r.filing is None:
            self.store.record_filing(
                acc, "parse_error", error=(r.error or "no filing")[:500], **timing
            )
            return None
        f = r.filing
        ev = event_from_filing(f)
        if ev is not None:
            self.store.upsert_event(ev)
        self.store.record_filing(
            acc,
            "parsed" if ev else "ignored",
            ticker=f.ticker or None,
            issuer_cik=f.issuer_cik,
            issuer_name=f.issuer_name,
            accepted_at=f.accepted_at,
            document_type=f.document_type,
            fetched_at=r.fetched_at,
            **timing,
        )
        if ev is None:
            return None
        return self._decide_guarded(ev)

    def _decide_guarded(self, ev: EventRow) -> Optional[SignalRow]:
        """A data/API error must not lose the signal: keep it retryable
        (bounded), then mark it 'error' and alert."""
        try:
            sig = self.decide(ev, self.clock.now())
        except Exception as e:  # noqa: BLE001 - retried below, never silent
            key = f"decide_retries:{ev.accession}"
            n = int(self.store.kv_get(key) or 0) + 1
            self.store.kv_set(key, str(n))
            final = n >= MAX_DECIDE_RETRIES
            self.store.record_filing(
                ev.accession,
                "error" if final else "decide_error",
                error=f"{type(e).__name__}: {e}"[:500],
            )
            log.exception("decide failed", extra={"accession": ev.accession, "try": n})
            self.risk.record_api_error(f"decide {ev.ticker}: {e}", e)
            if final:
                self.notifier.send(
                    alert_error(f"signal lost {ev.ticker} {ev.accession}", e)
                )
            return None
        self.store.record_filing(ev.accession, "parsed")
        return sig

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
        last_anchor = self.store.last_cooldown_anchor(ev.ticker)
        # Cheap filters first; fetch bars only if every rule filter except the
        # universe passes (or only execution-level reasons remain), because a
        # qualifying filing must anchor the cooldown even if it is not traded.
        ctx = build_context(
            ev,
            history=history,
            bars=[],
            cfg=s,
            cal=self.cal,
            last_entry_at=last_anchor,
            held_symbols=held,
        )
        ok, reasons = evaluate(ev, ctx, s)
        bars_fetched = False
        if "no_daily_bars" in reasons and is_cooldown_anchor(
            [r for r in reasons if r != "no_daily_bars"]
        ):
            # universe from RAW bars strictly before the ACCEPTANCE date
            bars = self.md.daily_bars(
                ev.ticker, to_et(ev.accepted_at).date(), s.universe.adv_lookback_days
            )
            bars_fetched = True
            ctx = replace(ctx, stats=universe_for(bars, ev.accepted_at, s, self.cal))
            ok, reasons = evaluate(ev, ctx, s)
        if not bars_fetched:
            # bars were never fetched; don't report that as a failure reason
            reasons = tuple(r for r in reasons if r != "no_daily_bars")
        anchor = bars_fetched and is_cooldown_anchor(reasons)
        plan = None
        if ok:
            # session / staleness first: an after-hours filing is "skipped:
            # session" whatever the risk state
            plan, skip = plan_entry(
                ev.accepted_at,
                now,
                s,
                self.cal,
                self.cfg.execution.quote_wait_s,
                entry_window=timedelta(
                    minutes=self.cfg.execution.cancel_unfilled_after_min
                ),
            )
            if skip:
                ok, reasons, plan = False, (skip,), None
        if ok:
            gate = self.risk.entries_allowed()
            if not gate.ok:
                ok, reasons, plan = (
                    False,
                    tuple(f"gate:{r}" for r in gate.reasons),
                    None,
                )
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
            cooldown_anchor_at=ev.accepted_at if anchor else None,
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
                    f"{ev.owner_name} ({','.join(ev.roles)}) insider purchase "
                    f"{(ev.value or 0) / 1e3:,.0f}k USD (SEC Form 4); "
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
            self._variant_line(),
            f"mode: {'paper' if self.cfg.paper else 'LIVE'}",
            f"signals: {sum(s.accepted for s in sigs)} accepted / {len(sigs)} purchase events",
            f"closed today: {len(closed)}  realized P&L: {pnl:,.2f}"
            + (f" ({pnl / start_eq:+.2%} of equity)" if start_eq else ""),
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
            if self.cfg.cash_sweep.enabled:
                lines += self.sweeper.summary_lines(acct, self.broker.list_positions())
        except BrokerError as e:
            lines.append(f"equity: unavailable ({e})")
        lines += self._prereg_lines()
        lines += self._shadow_lines()
        lines += self._monitoring_lines(day)
        self.notifier.send(alert_daily_summary(lines, day.isoformat()))
        log.info("daily report", extra={"lines": lines})
        self.store.kv_set(key, day.isoformat())
        # fresh prereg / shadow numbers on the dashboard (deferred if busy)
        self._guard("dashboard", lambda: self.dashboard.push("daily_report"))
        return True

    def _monitoring_lines(self, day: date) -> list[str]:
        """Latency (today), missed-filing audit and SIP fill check lines for
        the daily report; never breaks the report."""
        out: list[str] = []
        start = datetime.combine(day, datetime.min.time(), ET)
        try:
            out += latency_report(
                self.store,
                self.cal,
                start,
                start + timedelta(days=1),
                entry_window_min=self.cfg.execution.cancel_unfilled_after_min,
                last_before_close_min=self.cfg.strategy.last_acceptance_before_close_min,
            ).lines()
        except Exception:  # noqa: BLE001 - informational only
            log.warning("latency summary failed", exc_info=True)
        since = day - timedelta(days=self.cfg.monitoring.report_days)
        try:
            out += coverage_lines(self.store, since)
        except Exception:  # noqa: BLE001
            log.warning("coverage summary failed", exc_info=True)
        try:
            out += fill_audit_report(
                self.store, datetime.combine(since, datetime.min.time(), ET)
            ).lines()
        except Exception:  # noqa: BLE001
            log.warning("fill audit summary failed", exc_info=True)
        return out

    def _dashboard_snapshot(self, reason: str, push_state: dict) -> dict:
        """Read-only snapshot for the private dashboard (src/live/dashboard.py):
        store + read-only broker account/positions; never fetches bars."""
        return build_snapshot(
            self.cfg,
            self.store,
            self.cal,
            self.clock.now(),
            broker=self.broker,
            status={
                "running": not self._shutting_down,
                "holder": self.holder,
                "started_at": self._started_at,
                "lease_until": self._lease_until,
                "last_state_push": self._last_state_push,
                "breaker_open": self.risk.breaker.is_open(),
            },
            alert_log=self.alert_log,
            push_reason=reason,
            push_state=push_state,
        )

    def _variant_line(self) -> str:
        """This instance only (no other variant's state or credentials)."""
        s = self.cfg.strategy
        exits = (
            f"TP {s.take_profit:+.0%} / SL {s.stop_loss:+.0%}"
            if s.protection_enabled
            else "time exit only"
        )
        try:
            doc = prereg_spec(self.cfg.variant).doc
        except ValueError:
            doc = "no pre-registration"
        return f"variant: {self.cfg.variant} ({exits}, {s.hold_days}d; {doc})"

    def _prereg_lines(self) -> list[str]:
        """Pre-registered monitoring for the daily summary; a crossed stop
        boundary trips the kill switch via the control plane (once per cause).
        Never lets a data problem suppress the daily summary."""
        minute_bars = getattr(self.md, "minute_bars", None)
        if minute_bars is None:
            return ["prereg: unavailable (no historical minute bars)"]
        try:
            rep = PreregTracker(
                self.store, minute_bars, prereg_spec(self.cfg.variant)
            ).report(self.clock.now())
            enforce_stop(
                rep,
                store=self.store,
                control=self.control,
                notifier=self.notifier,
                now=self.clock.now(),
                by=self.holder,
                trip_local=self.risk.trip_kill_switch,
            )
            return rep.lines()
        except Exception as e:  # noqa: BLE001 - report must still go out
            log.exception("prereg report failed")
            return [f"prereg: error {type(e).__name__}"]

    #: hard wall-clock budget of the shadow line (src/live/shadow.py)
    shadow_timeout_s: float = 60.0

    def _shadow_lines(self) -> list[str]:
        """Variant A only: ONE line with the shadow variants B / C evaluated
        on A's own fills (docs/PREREGISTRATION_B.md, _C.md). Read-only market
        data, a hard time budget, any failure swallowed with a warning: it can
        never affect trading, the state push or the report itself."""
        if self.cfg.variant != "A":
            return []
        try:
            from src.live.shadow import daily_shadow_line

            minute_bars = getattr(self.md, "minute_bars", None)
            if minute_bars is None:
                return []
            line = daily_shadow_line(
                self.store,
                minute_bars,
                self.cal,
                self.clock.now(),
                exit_minutes_before_close=self.cfg.execution.exit_minutes_before_close,
                timeout_s=self.shadow_timeout_s,
            )
        except Exception:  # noqa: BLE001 - informational only
            log.warning("shadow line failed", exc_info=True)
            return []
        return [line] if line else []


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

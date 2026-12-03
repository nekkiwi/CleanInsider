"""Pre-trade risk checks, persisted kill switch, and API circuit breaker.

Fail-safe direction everywhere: when in doubt, BLOCK NEW ENTRIES. Exits are
never blocked by risk (the kill switch / breaker only stop buying).
"""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass
from datetime import date, datetime, timedelta

from src.live.broker import Account, BrokerRateLimited
from src.live.config import RiskConfig
from src.live.market_calendar import ET, Clock
from src.live.notify import Alert, Notifier, Severity, alert_kill_switch
from src.live.store import Store

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class RiskVerdict:
    ok: bool
    reasons: tuple[str, ...]


class CircuitBreaker:
    """Opens after ``max_errors`` API errors inside ``window_s``; closes after cooldown."""

    def __init__(
        self, max_errors: int, window_s: float, cooldown_s: float, clock: Clock
    ) -> None:
        self.max_errors = max_errors
        self.window_s = window_s
        self.cooldown_s = cooldown_s
        self.clock = clock
        self._errors: deque[datetime] = deque()
        self._opened_at: datetime | None = None

    def record_error(self) -> bool:
        """Returns True if this error OPENED the breaker."""
        now = self.clock.now()
        self._errors.append(now)
        while self._errors and (now - self._errors[0]).total_seconds() > self.window_s:
            self._errors.popleft()
        if self._opened_at is None and len(self._errors) >= self.max_errors:
            self._opened_at = now
            return True
        return False

    def record_success(self) -> None:
        """Successes don't reset the count: errors age out of the window, so
        interleaved success/failure (reads OK, submits failing) still trips."""

    def is_open(self) -> bool:
        if self._opened_at is None:
            return False
        if (self.clock.now() - self._opened_at).total_seconds() >= self.cooldown_s:
            self._opened_at = None
            self._errors.clear()
            log.warning("circuit breaker closed after cooldown")
            return False
        return True


class RiskManager:
    def __init__(
        self, store: Store, cfg: RiskConfig, notifier: Notifier, clock: Clock
    ) -> None:
        self.store = store
        self.cfg = cfg
        self.notifier = notifier
        self.clock = clock
        self.breaker = CircuitBreaker(
            cfg.circuit_breaker_errors,
            cfg.circuit_breaker_window_s,
            cfg.circuit_breaker_cooldown_s,
            clock,
        )
        self._daily_loss_day: date | None = None
        self._rate_limited_until: datetime | None = None

    def rate_limited(self) -> bool:
        return (
            self._rate_limited_until is not None
            and self.clock.now() < self._rate_limited_until
        )

    # -- API health ------------------------------------------------------- #
    def record_api_error(self, context: str, exc: BaseException | None = None) -> None:
        """Count a failure toward the breaker. HTTP 429 is NOT a health failure:
        it only pauses broker calls for Retry-After (see ``rate_limited``)."""
        if isinstance(exc, BrokerRateLimited):
            until = self.clock.now() + timedelta(seconds=exc.retry_after_s)
            if self._rate_limited_until is None or until > self._rate_limited_until:
                self._rate_limited_until = until
            log.warning(
                "rate limited",
                extra={"context": context, "retry_after_s": exc.retry_after_s},
            )
            return
        log.error("api error", extra={"context": context})
        if self.breaker.record_error():
            self.notifier.send(
                Alert(
                    "Circuit breaker OPEN",
                    f"{self.cfg.circuit_breaker_errors} API errors within "
                    f"{self.cfg.circuit_breaker_window_s:.0f}s; entries paused "
                    f"{self.cfg.circuit_breaker_cooldown_s:.0f}s. Last: {context}",
                    Severity.CRITICAL,
                    ("circuit_breaker",),
                )
            )

    def record_api_success(self) -> None:
        self.breaker.record_success()

    # -- kill switch ------------------------------------------------------ #
    def trip_kill_switch(self, reason: str) -> None:
        if self.store.trip_kill_switch(reason, self.clock.now()):
            log.critical("KILL SWITCH TRIPPED", extra={"reason": reason})
            self.notifier.send(alert_kill_switch(reason))

    def kill_switch_active(self) -> bool:
        return self.store.kill_switch().active

    # -- equity tracking -------------------------------------------------- #
    def update_equity(self, account: Account) -> dict:
        """Record equity; trip the kill switch on max drawdown.

        Day start equity = Alpaca ``last_equity`` (previous close) when first
        seen today, so a restart mid-day doesn't reset the daily-loss baseline.
        """
        now = self.clock.now()
        today = now.astimezone(ET).date()
        row = self.store.record_equity(today, account.equity, now)
        if account.last_equity > 0 and row["start_equity"] != account.last_equity:
            # anchor the daily-loss baseline to the prior session close
            self.store.set_day_start_equity(today, account.last_equity)
            row["start_equity"] = account.last_equity
        hw = float(row["high_water"])
        if hw > 0:
            dd = (hw - account.equity) / hw
            if dd >= self.cfg.max_drawdown_pct:
                # amounts go to the (encrypted) log only, never to alerts/control
                log.warning(
                    "max drawdown breached",
                    extra={"high_water": hw, "equity": account.equity, "dd": dd},
                )
                self.trip_kill_switch(
                    f"max_drawdown {dd:.2%} >= {self.cfg.max_drawdown_pct:.2%}"
                )
        start = float(row["start_equity"])
        if start > 0:
            day_ret = account.equity / start - 1.0
            if (
                day_ret <= -self.cfg.daily_loss_limit_pct
                and self._daily_loss_day != today
            ):
                self._daily_loss_day = today
                self.notifier.send(
                    Alert(
                        "Daily loss limit hit",
                        f"Day P&L {day_ret:.2%} <= -{self.cfg.daily_loss_limit_pct:.2%}; "
                        "no new entries today.",
                        Severity.WARNING,
                        ("daily_loss",),
                    )
                )
        return row

    def _daily_loss_breached(self, account: Account) -> bool:
        today = self.clock.now().astimezone(ET).date()
        start = self.store.day_start_equity(today) or account.last_equity
        return (
            start > 0 and account.equity / start - 1.0 <= -self.cfg.daily_loss_limit_pct
        )

    # -- pre-trade -------------------------------------------------------- #
    def pre_trade_check(
        self,
        *,
        account: Account,
        notional: float,
        gross_exposure: float,
        n_positions: int,
        now: datetime,
    ) -> RiskVerdict:
        reasons: list[str] = []
        ks = self.store.kill_switch()
        if ks.active:
            reasons.append(f"kill_switch:{ks.reason}")
        if self.breaker.is_open():
            reasons.append("circuit_breaker")
        if account.trading_blocked or account.status != "active":
            reasons.append(f"account:{account.status}")
        if account.equity <= 0:
            reasons.append("equity<=0")
        else:
            if self._daily_loss_breached(account):
                reasons.append("daily_loss_limit")
            # drawdown from the live account, not only the 5-min equity sample
            hw = max(self.store.high_water() or 0.0, account.equity)
            dd = (hw - account.equity) / hw if hw > 0 else 0.0
            if dd >= self.cfg.max_drawdown_pct:
                reasons.append("drawdown")
                log.warning(
                    "max drawdown breached (pre-trade)",
                    extra={"high_water": hw, "equity": account.equity, "dd": dd},
                )
                self.trip_kill_switch(
                    f"max_drawdown {dd:.2%} >= {self.cfg.max_drawdown_pct:.2%} "
                    "(pre-trade)"
                )
            if notional > account.equity * self.cfg.per_name_pct * 1.0001:
                reasons.append("per_name_cap")
            if (
                gross_exposure + notional
            ) > account.equity * self.cfg.max_gross_exposure:
                reasons.append("max_gross")
        if n_positions >= self.cfg.max_positions:
            reasons.append("max_positions")
        et = now.astimezone(ET)
        day_start = datetime.combine(et.date(), datetime.min.time(), ET)
        n_orders = self.store.orders_submitted_on(
            day_start, day_start.replace(hour=23, minute=59, second=59)
        )
        if n_orders >= self.cfg.max_orders_per_day:
            reasons.append("max_orders_per_day")
        return RiskVerdict(not reasons, tuple(reasons))

    def entries_allowed(self, account: Account | None = None) -> RiskVerdict:
        """Coarse gate used before even evaluating signals."""
        reasons: list[str] = []
        if self.kill_switch_active():
            reasons.append("kill_switch")
        if self.breaker.is_open():
            reasons.append("circuit_breaker")
        if account is not None and self._daily_loss_breached(account):
            reasons.append("daily_loss_limit")
        return RiskVerdict(not reasons, tuple(reasons))

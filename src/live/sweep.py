"""T-bill ETF cash sweep (cash management only).

Keeps ``cash_buffer_pct`` of total equity as free cash for strategy entries
and parks the rest in a T-bill ETF (SGOV, fallback BIL). It never changes the
pre-registered signal or sizing: entries are sized on TOTAL equity (incl. the
ETF) and paid from the free-cash buffer, so they never wait for a sweep sale.

* sweep OUT (replenish): whenever free cash < buffer (e.g. right after an
  entry fills) sell enough ETF to restore it, immediately in RTH.
* sweep IN: at ``sweep_in_time`` (same offset before the close on half days)
  and after strategy exits fill, buy ETF with free cash above
  buffer + hysteresis.
* free cash = account cash - open buy orders' unfilled notional - a slot
  (``per_name_pct`` x equity) per pending strategy signal. The bot never
  borrows: a sweep buy must leave free cash >= buffer >= 0, and strategy
  entries are capped at free cash (see ``execution``).
* Orders: RTH only, whole shares, marketable limits (ask + / bid - a few bps),
  ``sw-YYYYMMDD-{i|o}{seq}`` client ids in their own store table, so
  reconcile, protection, time exits, risk counts and the pre-registered stats
  never see them. Working orders are re-read by client id after a restart and
  cancelled / re-planned after ``order_ttl_s``.
* A halted / stale / wide ETF quote: skip, alert once per day, retry later.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from datetime import date, datetime, time
from typing import Optional, Sequence

from src.live.broker import (
    Account,
    Broker,
    BrokerError,
    BrokerOrder,
    BrokerPosition,
    BrokerRejected,
    BrokerUnavailable,
    OrderRequest,
)
from src.live.config import LiveConfig
from src.live.market_calendar import Clock, MarketCalendar, to_et
from src.live.market_data import MarketData, Quote
from src.live.notify import Alert, Notifier, Severity
from src.live.risk import RiskManager
from src.live.store import Store, SweepOrderRow

log = logging.getLogger(__name__)

SWEEP_PREFIX = "sw-"
KV_SUSPENDED = "sweep:suspended"  # set by flatten --include-sweep, cleared on reset
KV_CLOSED_SEEN = "sweep:closed_seen"
KV_YIELD = "sweep:yield_est"
KV_YIELD_AT = "sweep:yield_at"
NOT_AT_BROKER_GRACE_S = 60.0


def sweep_coid(day: date, direction: str, seq: int) -> str:
    return f"{SWEEP_PREFIX}{day:%Y%m%d}-{direction[0]}{seq}"


def parse_sweep_coid(coid: str) -> Optional[tuple[date, str, int]]:
    if not coid.startswith(SWEEP_PREFIX):
        return None
    try:
        d, rest = coid[len(SWEEP_PREFIX) :].split("-", 1)
        direction = {"i": "in", "o": "out"}[rest[0]]
        return date(int(d[:4]), int(d[4:6]), int(d[6:8])), direction, int(rest[1:])
    except (ValueError, KeyError, IndexError):
        return None


def is_sweep_coid(coid: str) -> bool:
    return parse_sweep_coid(coid) is not None


def sweep_in_at(cal: MarketCalendar, d: date, t: time) -> datetime:
    """``t`` on a normal 16:00 day; the same offset before an early close."""
    offset = datetime.combine(d, time(16, 0)) - datetime.combine(d, t)
    return cal.session_close(d) - offset


def open_buy_notional(orders: Sequence[BrokerOrder]) -> float:
    """Unfilled notional of every open BUY (strategy entries AND sweep buys)."""
    total = 0.0
    for o in orders:
        if o.side == "buy" and o.is_open:
            px = o.limit_price or 0.0
            total += max(o.qty - o.filled_qty, 0.0) * px
    return total


def free_cash(
    account: Account,
    open_orders: Sequence[BrokerOrder],
    n_pending_signals: int,
    per_name_pct: float,
) -> float:
    """Cash not yet promised to anything (may be negative)."""
    return (
        account.cash
        - open_buy_notional(open_orders)
        - n_pending_signals * per_name_pct * account.equity
    )


def cash_after_ok(free: float, order_notional: float, floor: float = 0.0) -> bool:
    """No-leverage invariant: free cash after this buy stays >= floor >= 0."""
    return free - order_notional >= max(floor, 0.0) - 1e-6


@dataclass(frozen=True)
class SweepPlan:
    direction: str  # in | out
    symbol: str
    qty: int
    limit_price: float
    reason: str


def plan_out(
    free: float,
    buffer: float,
    holdings: dict[str, BrokerPosition],
    bid: float,
    symbol: str,
    limit_buffer_bps: float,
    min_usd: float,
) -> Optional[SweepPlan]:
    held = holdings.get(symbol)
    if held is None or held.qty <= 0 or free >= buffer:
        return None
    need = buffer - free
    if need < min_usd and free >= 0:
        return None
    qty = min(int(held.qty), max(1, math.ceil(need / bid)))
    if qty <= 0:
        return None
    limit = round(bid * (1 - limit_buffer_bps / 1e4), 2)
    return SweepPlan(
        "out", symbol, qty, limit, f"free {free:.0f} < buffer {buffer:.0f}"
    )


def plan_in(
    free: float,
    buffer: float,
    hysteresis: float,
    ask: float,
    symbol: str,
    limit_buffer_bps: float,
    min_usd: float,
) -> Optional[SweepPlan]:
    if free <= buffer + hysteresis:
        return None
    excess = free - buffer
    if excess < min_usd:
        return None
    limit = round(ask * (1 + limit_buffer_bps / 1e4), 2)
    qty = int(math.floor(excess / limit))
    if qty <= 0 or not cash_after_ok(free, qty * limit, buffer):
        return None
    return SweepPlan("in", symbol, qty, limit, f"free {free:.0f} > buffer {buffer:.0f}")


class CashSweeper:
    def __init__(
        self,
        broker: Broker,
        store: Store,
        market_data: MarketData,
        cal: MarketCalendar,
        cfg: LiveConfig,
        notifier: Notifier,
        clock: Clock,
        risk: RiskManager,
    ) -> None:
        self.broker = broker
        self.store = store
        self.md = market_data
        self.cal = cal
        self.cfg = cfg
        self.sc = cfg.cash_sweep
        self.notifier = notifier
        self.clock = clock
        self.risk = risk

    # ------------------------------------------------------------------ #
    @property
    def symbols(self) -> list[str]:
        return list(self.sc.symbols)

    def _alert_once(self, key: str, title: str, body: str) -> None:
        today = to_et(self.clock.now()).date().isoformat()
        k = f"sweep:alerted:{key}"
        if self.store.kv_get(k) == today:
            return
        self.store.kv_set(k, today)
        self.notifier.send(Alert(title, body, Severity.WARNING, ("sweep",)))

    def _usable_quote(self, symbol: str, now: datetime) -> Optional[Quote]:
        try:
            q = self.md.live_snapshot(symbol).quote
        except BrokerError as e:
            self.risk.record_api_error(f"sweep quote {symbol}: {e}", e)
            return None
        if (
            q is None
            or not q.two_sided
            or (now - q.ts).total_seconds() > self.sc.max_quote_age_s
            or q.spread_pct > self.sc.max_spread_pct
        ):
            self._alert_once(
                f"quote:{symbol}",
                f"Sweep skipped: {symbol} quote unusable",
                "Stale, one-sided or wide quote (halt?). Retrying later; "
                "strategy entries are unaffected.",
            )
            return None
        return q

    # ------------------------------------------------------------------ #
    def _sync(self, now: datetime) -> bool:
        """Refresh working sweep orders; True while any is still working."""
        working = False
        for o in self.store.sweep_orders(open_only=True):
            bo = self.broker.get_order_by_client_id(o.client_order_id)
            if bo is None:
                if (now - o.created_at).total_seconds() > NOT_AT_BROKER_GRACE_S:
                    self.store.update_sweep_order(
                        o.client_order_id, now, status="canceled", error="not_at_broker"
                    )
                else:
                    working = True
                continue
            self.store.update_sweep_order(
                o.client_order_id,
                now,
                status=bo.status,
                filled_qty=bo.filled_qty,
                filled_avg_price=bo.filled_avg_price,
                broker_order_id=bo.id,
            )
            if bo.is_open:
                working = True
                if (now - o.created_at).total_seconds() > self.sc.order_ttl_s and (
                    bo.status != "pending_cancel"
                ):
                    self.broker.cancel_order(bo.id)
                    log.info(
                        "sweep order expired; cancelled",
                        extra={"coid": bo.client_order_id},
                    )
        # adopt sweep orders the store lost (restart from an old snapshot)
        for bo in self.broker.list_open_orders():
            p = parse_sweep_coid(bo.client_order_id)
            if p is None or self.store.get_sweep_order(bo.client_order_id):
                continue
            d, direction, seq = p
            self.store.insert_sweep_order(
                bo.client_order_id,
                day=d,
                direction=direction,
                seq=seq,
                symbol=bo.symbol,
                side=bo.side,
                qty=bo.qty,
                limit_price=bo.limit_price,
                now=bo.created_at or now,
                status=bo.status,
            )
            self.store.update_sweep_order(
                bo.client_order_id, now, broker_order_id=bo.id, filled_qty=bo.filled_qty
            )
            working = True
        return working

    def _next_seq(self, day: date, direction: str) -> int:
        seqs = [
            o.seq for o in self.store.sweep_orders(day=day) if o.direction == direction
        ]
        start = datetime.combine(day, time(0), tzinfo=to_et(self.clock.now()).tzinfo)
        for bo in self.broker.list_orders_since(start):
            p = parse_sweep_coid(bo.client_order_id)
            if p and p[0] == day and p[1] == direction:
                seqs.append(p[2])
        return max(seqs, default=-1) + 1

    def _submit(self, plan: SweepPlan, now: datetime) -> bool:
        day = to_et(now).date()
        seq = self._next_seq(day, plan.direction)
        coid = sweep_coid(day, plan.direction, seq)
        if not self.store.insert_sweep_order(
            coid,
            day=day,
            direction=plan.direction,
            seq=seq,
            symbol=plan.symbol,
            side="buy" if plan.direction == "in" else "sell",
            qty=plan.qty,
            limit_price=plan.limit_price,
            now=now,
        ):
            return False
        req = OrderRequest(
            symbol=plan.symbol,
            side="buy" if plan.direction == "in" else "sell",
            qty=plan.qty,
            client_order_id=coid,
            type="limit",
            limit_price=plan.limit_price,
            time_in_force="day",
        )
        try:
            bo = self.broker.submit_order(req)
        except BrokerRejected as e:
            self.store.update_sweep_order(
                coid, now, status="rejected", error=str(e)[:300]
            )
            self._alert_once(
                f"rejected:{plan.direction}", "Sweep order rejected", str(e)[:200]
            )
            return False
        except BrokerUnavailable as e:
            # outcome unknown: _sync resolves it by client id
            self.store.update_sweep_order(
                coid, now, status="unknown", error=str(e)[:300]
            )
            self.risk.record_api_error(f"sweep submit: {e}", e)
            return False
        self.store.update_sweep_order(
            coid, now, status=bo.status or "new", broker_order_id=bo.id
        )
        log.info(
            "sweep order",
            extra={
                "coid": coid,
                "dir": plan.direction,
                "symbol": plan.symbol,
                "qty": plan.qty,
            },
        )
        return True

    # ------------------------------------------------------------------ #
    def run(self) -> Optional[str]:
        """One sweep pass. Returns 'in' / 'out' when an order was submitted."""
        if not self.sc.enabled:
            return None
        now = self.clock.now()
        if not self.cal.is_regular_hours(now):
            return None
        if self.risk.kill_switch_active() and not self.sc.sweep_when_killed:
            return None
        if self.store.kv_get(KV_SUSPENDED):
            return None
        try:
            if self._sync(now):
                return None
            # orders BEFORE account: a fill in between then understates cash
            open_orders = self.broker.list_open_orders()
            positions = self.broker.list_positions()
            account = self.broker.get_account()
            self.risk.record_api_success()
        except BrokerError as e:
            self.risk.record_api_error(f"sweep: {e}", e)
            return None
        holdings = {p.symbol: p for p in positions if p.symbol in self.sc.symbols}
        pending = len(self.store.pending_signals())
        free = free_cash(account, open_orders, pending, self.cfg.risk.per_name_pct)
        buffer = self.sc.cash_buffer_pct * account.equity

        if free < buffer and holdings:
            sym = max(holdings.values(), key=lambda p: p.market_value).symbol
            q = self._usable_quote(sym, now)
            if q is None:
                return None
            plan = plan_out(
                free,
                buffer,
                holdings,
                q.bid,
                sym,
                self.sc.limit_buffer_bps,
                self.sc.min_sweep_usd,
            )
            if plan and self._submit(plan, now):
                return "out"
            return None

        closed = len(
            self.store.positions_closed_between(
                datetime(2000, 1, 1, tzinfo=now.tzinfo), now
            )
        )
        seen = int(self.store.kv_get(KV_CLOSED_SEEN) or closed)
        exit_trigger = closed > seen
        at_time = now >= sweep_in_at(self.cal, to_et(now).date(), self.sc.sweep_in_time)
        if not (at_time or exit_trigger):
            self.store.kv_set(KV_CLOSED_SEEN, str(seen))
            return None
        self.store.kv_set(KV_CLOSED_SEEN, str(closed))
        hyst = self.sc.sweep_in_hysteresis_pct * account.equity
        if free <= buffer + hyst:
            return None
        for sym in self.symbols:
            q = self._usable_quote(sym, now)
            if q is None:
                continue
            plan = plan_in(
                free,
                buffer,
                hyst,
                q.ask,
                sym,
                self.sc.limit_buffer_bps,
                self.sc.min_sweep_usd,
            )
            if plan and self._submit(plan, now):
                return "in"
            return None
        return None

    # ------------------------------------------------------------------ #
    def liquidate(self) -> int:
        """flatten --include-sweep: suspend the sweep and sell every ETF share
        (RTH). Returns the number of sell orders submitted."""
        now = self.clock.now()
        self.store.kv_set(KV_SUSPENDED, now.isoformat())
        if not self.cal.is_regular_hours(now):
            return 0
        n = 0
        for o in self.store.sweep_orders(open_only=True):
            if o.broker_order_id:
                self.broker.cancel_order(o.broker_order_id)
        for p in self.broker.list_positions():
            if p.symbol not in self.sc.symbols or p.qty <= 0:
                continue
            if any(
                o.symbol == p.symbol
                and o.side == "sell"
                and is_sweep_coid(o.client_order_id)
                for o in self.broker.list_open_orders()
            ):
                continue
            q = self._usable_quote(p.symbol, now)
            limit = (
                round(q.bid * (1 - self.sc.limit_buffer_bps / 1e4), 2) if q else None
            )
            plan = SweepPlan("out", p.symbol, int(p.qty), limit or 0.0, "flatten")
            if limit is None:
                continue
            if self._submit(plan, now):
                n += 1
        return n

    def liquidation_working(self) -> bool:
        """True once no sweep ETF is held or every holding has a working sell."""
        held = [p for p in self.broker.list_positions() if p.symbol in self.sc.symbols]
        if not held:
            return True
        sells = {
            o.symbol
            for o in self.broker.list_open_orders()
            if o.side == "sell" and is_sweep_coid(o.client_order_id)
        }
        return all(p.symbol in sells for p in held)

    def resume(self) -> None:
        self.store.kv_set(KV_SUSPENDED, "")

    # ------------------------------------------------------------------ #
    def summary_lines(
        self, account: Account, positions: Sequence[BrokerPosition]
    ) -> list[str]:
        """Daily-summary lines: strategy vs sweep holdings, cash, est. yield."""
        if not self.sc.enabled:
            return []
        now = self.clock.now()
        sweep_mv = sum(p.market_value for p in positions if p.symbol in self.sc.symbols)
        strat_mv = sum(
            p.market_value for p in positions if p.symbol not in self.sc.symbols
        )
        last = self.store.kv_get(KV_YIELD_AT)
        acc = float(self.store.kv_get(KV_YIELD) or 0.0)
        if last:
            days = max(
                (now - datetime.fromisoformat(last)).total_seconds() / 86400, 0.0
            )
            acc += sweep_mv * self.sc.assumed_annual_yield * days / 365.0
        self.store.kv_set(KV_YIELD, repr(acc))
        self.store.kv_set(KV_YIELD_AT, now.isoformat())
        eq = account.equity or 1.0
        return [
            f"sweep: ETF {sweep_mv / eq:.1%} of equity, strategy {strat_mv / eq:.1%}, "
            f"cash {account.cash / eq:.1%}"
            + (" (SUSPENDED)" if self.store.kv_get(KV_SUSPENDED) else ""),
            f"sweep est. yield accrued: ${acc:,.2f} ({acc / eq:.3%} of equity; "
            f"at {self.sc.assumed_annual_yield:.1%}/yr, estimate)",
        ]


def strategy_positions(
    positions: Sequence[BrokerPosition], sweep_symbols: frozenset[str]
) -> list[BrokerPosition]:
    return [p for p in positions if p.symbol not in sweep_symbols]


def strategy_orders(
    orders: Sequence[BrokerOrder], sweep_symbols: frozenset[str]
) -> list[BrokerOrder]:
    return [
        o
        for o in orders
        if o.symbol not in sweep_symbols and not is_sweep_coid(o.client_order_id)
    ]


__all__ = [
    "CashSweeper",
    "SweepOrderRow",
    "cash_after_ok",
    "free_cash",
    "is_sweep_coid",
    "open_buy_notional",
    "parse_sweep_coid",
    "plan_in",
    "plan_out",
    "strategy_orders",
    "strategy_positions",
    "sweep_coid",
    "sweep_in_at",
]

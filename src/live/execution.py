"""Order execution: idempotent entries with quote sanity and IEX fallbacks.

Idempotency layers (never double-submit):
  1. deterministic ``client_order_id`` derived from the accession
  2. write-ahead order row in the store BEFORE the HTTP submit
  3. broker lookup by client_order_id (survives lost local state)
  4. symbol already held / has an open order at the broker -> skip

If a submit fails with an unknown outcome (timeout/5xx) the order row is marked
``unknown`` and resolved by ``PositionManager.sync_orders`` via the client id;
it is never resubmitted blindly.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Literal, Optional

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
from src.live.config import COID_PREFIX_DEFAULT, LiveConfig
from src.live.market_calendar import Clock, MarketCalendar
from src.live.market_data import LiveSnapshot, MarketData
from src.live.notify import Notifier, alert_error
from src.live.risk import RiskManager
from src.live.store import SignalRow, Store
from src.live.sweep import open_buy_notional, strategy_orders, strategy_positions

log = logging.getLogger(__name__)

COID_PREFIX = (
    COID_PREFIX_DEFAULT  # variant A; per instance: execution.client_order_id_prefix
)
ENTRY_RETRY_BASE_S = 5.0
ENTRY_RETRY_MAX_S = 60.0
# explicit letters: "exit" and "entry" share a first letter
PURPOSE_LETTER = {"entry": "e", "protect": "p", "exit": "x", "flatten": "f"}


def client_order_id(
    accession: str, purpose: str, attempt: int = 0, prefix: str = COID_PREFIX
) -> str:
    """Deterministic id: ``<prefix>-<accession digits>-<purpose letter><attempt>``
    (``ci2-...`` for variant A, ``ci2b-...`` for B).

    purpose: entry (e), protect (p), exit (x), flatten (f). <= 48 chars.
    """
    if not prefix or "-" in prefix:
        raise ValueError(f"bad client order id prefix {prefix!r}")
    digits = "".join(ch for ch in accession if ch.isdigit())
    if not digits:
        raise ValueError(f"bad accession {accession!r}")
    try:
        letter = PURPOSE_LETTER[purpose]
    except KeyError:
        raise ValueError(f"unknown purpose {purpose!r}") from None
    return f"{prefix}-{digits}-{letter}{attempt}"


def accession_from_coid(coid: str, prefix: str = COID_PREFIX) -> Optional[str]:
    """Inverse of client_order_id for 18-digit EDGAR accessions; None for ids
    of another prefix (another variant's or a foreign order)."""
    parts = coid.split("-")
    if len(parts) != 3 or parts[0] != prefix or len(parts[1]) != 18:
        return None
    d = parts[1]
    return f"{d[:10]}-{d[10:12]}-{d[12:]}"


@dataclass(frozen=True)
class PriceDecision:
    limit_price: Optional[float]
    reference: str  # ask | trade | bar | none
    reason: Optional[str] = None


def _age_s(now: datetime, ts: datetime) -> float:
    return (now - ts).total_seconds()


def resolve_entry_price(
    snap: LiveSnapshot,
    now: datetime,
    *,
    limit_buffer_bps: float,
    max_buffer_bps: float,
    max_spread_pct: float,
    max_quote_age_s: float,
    max_trade_age_s: float,
    max_bar_age_s: float,
) -> PriceDecision:
    """Marketable BUY limit from a possibly-thin IEX snapshot.

    Preference: fresh two-sided quote within the spread cap -> ask + buffer.
    Otherwise fall back to the freshest last trade, then the latest minute bar
    close, + buffer. The buffer is never widened beyond ``max_buffer_bps``.
    A fresh quote with a too-wide spread is a hard skip (the market is telling
    us liquidity is poor right now), not a fallback trigger.
    """
    buf = min(limit_buffer_bps, max_buffer_bps) / 1e4
    q = snap.quote
    if q is not None and _age_s(now, q.ts) <= max_quote_age_s and q.two_sided:
        if q.spread_pct > max_spread_pct:
            return PriceDecision(None, "none", f"spread:{q.spread_pct:.4f}")
        ref = q.ask
        # A crossed/odd IEX ask far above the last trade: cap at trade + buffer.
        t = snap.trade
        if t is not None and _age_s(now, t.ts) <= max_trade_age_s:
            ref = min(ref, t.price * (1 + max_spread_pct))
        return PriceDecision(round(ref * (1 + buf), 2), "ask")
    t = snap.trade
    if t is not None and t.price > 0 and _age_s(now, t.ts) <= max_trade_age_s:
        return PriceDecision(round(t.price * (1 + buf), 2), "trade")
    b = snap.bar
    # bar ts is the bar START; it closes 60 s later
    if b is not None and b.close > 0 and _age_s(now, b.ts) - 60 <= max_bar_age_s:
        return PriceDecision(round(b.close * (1 + buf), 2), "bar")
    return PriceDecision(None, "none", "no_fresh_price")


def size_order(
    equity: float,
    limit_price: float,
    per_name_pct: float,
    remaining_gross: float,
) -> int:
    """Whole shares: min(per-name budget, remaining gross room) / price."""
    if equity <= 0 or limit_price <= 0:
        return 0
    budget = min(equity * per_name_pct, max(remaining_gross, 0.0))
    return int(math.floor(budget / limit_price))


@dataclass
class BrokerView:
    """One pass's snapshot of broker state, shared across signals."""

    account: Account
    positions: list[BrokerPosition]
    open_orders: list[BrokerOrder]


EntryOutcome = Literal[
    "submitted", "duplicate", "deferred", "skipped", "blocked", "error"
]


class ExecutionEngine:
    def __init__(
        self,
        broker: Broker,
        store: Store,
        market_data: MarketData,
        risk: RiskManager,
        cal: MarketCalendar,
        cfg: LiveConfig,
        notifier: Notifier,
        clock: Clock,
    ) -> None:
        self.broker = broker
        self.store = store
        self.md = market_data
        self.risk = risk
        self.cal = cal
        self.cfg = cfg
        self.notifier = notifier
        self.clock = clock
        # accession -> (failed attempts, last attempt time)
        self._retry: dict[str, tuple[int, datetime]] = {}

    # ------------------------------------------------------------------ #
    def process_pending(self) -> dict[str, EntryOutcome]:
        """Try every pending signal whose window is open.

        Broker account/positions/open-orders are read ONCE per pass (lazily,
        only if some signal is due) and shared; each signal retries with its
        own exponential backoff; the whole pass pauses while rate limited.
        """
        now = self.clock.now()
        out: dict[str, EntryOutcome] = {}
        if self.risk.rate_limited():
            return out
        view: Optional[BrokerView] = None
        for sig in self.store.pending_signals():
            if sig.deadline is not None and now > sig.deadline:
                self.store.set_signal_status(sig.accession, "expired", "deadline")
                log.info("signal expired", extra={"accession": sig.accession})
                self._retry.pop(sig.accession, None)
                out[sig.accession] = "skipped"
                continue
            if sig.not_before is not None and now < sig.not_before:
                continue
            if not self._session_ok(sig, now):
                continue
            n, last = self._retry.get(sig.accession, (0, None))
            if last is not None and (now - last).total_seconds() < min(
                ENTRY_RETRY_BASE_S * 2 ** max(n - 1, 0), ENTRY_RETRY_MAX_S
            ):
                continue  # per-signal exponential backoff
            if view is None:
                try:
                    # orders BEFORE account: a fill in between then
                    # understates cash instead of overstating it
                    orders = self.broker.list_open_orders()
                    positions = self.broker.list_positions()
                    view = BrokerView(self.broker.get_account(), positions, orders)
                    self.risk.record_api_success()
                except BrokerError as e:
                    self.risk.record_api_error(f"pre-entry reads: {e}", e)
                    return out
            res = self.submit_entry(sig, view)
            out[sig.accession] = res
            if res in ("deferred", "error"):
                self._retry[sig.accession] = (n + 1, now)
            else:
                self._retry.pop(sig.accession, None)
            if self.risk.rate_limited():
                break
        return out

    def _session_ok(self, sig: SignalRow, now: datetime) -> bool:
        if self.cal.is_regular_hours(now):
            return True
        return (
            sig.session == "ext"
            and self.cfg.strategy.allow_extended_hours
            and self.cal.is_extended_hours(now)
        )

    # ------------------------------------------------------------------ #
    def submit_entry(
        self, sig: SignalRow, view: Optional["BrokerView"] = None
    ) -> EntryOutcome:
        now = self.clock.now()
        coid = client_order_id(
            sig.accession, "entry", prefix=self.cfg.execution.client_order_id_prefix
        )
        symbol = sig.ticker

        # (1)+(2) local idempotency
        if self.store.get_order(coid) is not None:
            self.store.set_signal_status(sig.accession, "submitted")
            return "duplicate"
        try:
            existing = self.broker.get_order_by_client_id(coid)
            if existing is not None:
                log.warning("entry already at broker; adopting", extra={"coid": coid})
                self.store.insert_order_intent(
                    coid,
                    accession=sig.accession,
                    symbol=symbol,
                    side="buy",
                    purpose="entry",
                    qty=existing.qty,
                    limit_price=existing.limit_price,
                    extended_hours=existing.extended_hours,
                    now=now,
                )
                self.store.update_order(
                    coid,
                    now,
                    broker_order_id=existing.id,
                    status=existing.status,
                    submitted_at=existing.created_at or now,
                )
                self.store.set_signal_status(sig.accession, "submitted")
                return "duplicate"
            if view is None:
                view = BrokerView(
                    self.broker.get_account(),
                    self.broker.list_positions(),
                    self.broker.list_open_orders(),
                )
            self.risk.record_api_success()
        except BrokerError as e:
            self.risk.record_api_error(f"pre-entry reads: {e}", e)
            return "error"
        account = view.account
        # the cash-sweep ETF is cash, not exposure: excluded from gross,
        # position counts and duplicate checks (sizing still uses TOTAL equity)
        sweep = self.cfg.sweep_symbols
        positions = strategy_positions(view.positions, sweep)
        open_orders = strategy_orders(view.open_orders, sweep)
        if symbol in sweep:
            self.store.set_signal_status(sig.accession, "skipped", "sweep_symbol")
            return "skipped"

        # (4) broker-side duplicates by symbol
        if any(p.symbol == symbol for p in positions) or any(
            o.symbol == symbol and o.side == "buy" for o in open_orders
        ):
            self.store.set_signal_status(sig.accession, "skipped", "already_held")
            return "skipped"

        try:
            snap = self.md.live_snapshot(symbol)
        except BrokerError as e:
            self.risk.record_api_error(f"snapshot {symbol}: {e}", e)
            return "error"
        ex = self.cfg.execution
        price = resolve_entry_price(
            snap,
            now,
            limit_buffer_bps=ex.limit_buffer_bps,
            max_buffer_bps=ex.max_buffer_bps,
            max_spread_pct=ex.max_spread_pct,
            max_quote_age_s=ex.max_quote_age_s,
            max_trade_age_s=ex.max_trade_age_s,
            max_bar_age_s=ex.max_bar_age_s,
        )
        if price.limit_price is None:
            log.info(
                "no usable price; deferring",
                extra={"accession": sig.accession, "reason": price.reason},
            )
            return "deferred"  # retried until the signal deadline

        gross_now = sum(abs(p.market_value) for p in positions) + sum(
            (o.qty - o.filled_qty) * (o.limit_price or 0.0)
            for o in open_orders
            if o.side == "buy"
        )
        remaining = self.cfg.risk.max_gross_exposure * account.equity - gross_now
        # never borrow: also cap at cash not yet promised to open buys
        # (research sim: alloc = min(slot, cash, gross room))
        cash_free = account.cash - open_buy_notional(view.open_orders)
        qty = size_order(
            account.equity,
            price.limit_price,
            self.cfg.risk.per_name_pct,
            min(remaining, cash_free),
        )
        if qty < 1:
            self.store.set_signal_status(sig.accession, "skipped", "size_zero")
            return "skipped"

        n_positions = len(positions) + sum(
            1
            for o in open_orders
            if o.side == "buy" and o.symbol not in {p.symbol for p in positions}
        )
        verdict = self.risk.pre_trade_check(
            account=account,
            notional=qty * price.limit_price,
            gross_exposure=gross_now,
            n_positions=n_positions,
            now=now,
        )
        if not verdict.ok and set(verdict.reasons) <= {"circuit_breaker"}:
            return "deferred"  # transient: retry until the signal deadline
        if not verdict.ok:
            log.warning(
                "entry blocked by risk",
                extra={"accession": sig.accession, "reasons": verdict.reasons},
            )
            # Kill switch / limits: drop the signal (do not chase later).
            self.store.set_signal_status(
                sig.accession, "skipped", "risk:" + ";".join(verdict.reasons)
            )
            return "blocked"

        ext = not self.cal.is_regular_hours(now)
        use_bracket = (
            not ext
            and ex.exit_protection == "bracket"
            and self.cfg.strategy.take_profit is not None
            and self.cfg.strategy.stop_loss is not None
        )
        tp = sl = None
        if use_bracket:
            tp = price.limit_price * (1 + self.cfg.strategy.take_profit)  # type: ignore[operator]
            sl = price.limit_price * (1 + self.cfg.strategy.stop_loss)  # type: ignore[operator]
        req = OrderRequest(
            symbol=symbol,
            side="buy",
            qty=qty,
            client_order_id=coid,
            type="limit",
            limit_price=price.limit_price,
            # Bracket legs must outlive the day; the unfilled ENTRY is still
            # cancelled after cancel_unfilled_after_min by PositionManager.
            time_in_force="gtc" if use_bracket else "day",
            extended_hours=ext,
            order_class="bracket" if use_bracket else "simple",
            take_profit_price=tp,
            stop_loss_price=sl,
        )
        if not self.store.insert_order_intent(
            coid,
            accession=sig.accession,
            symbol=symbol,
            side="buy",
            purpose="entry",
            qty=qty,
            limit_price=price.limit_price,
            extended_hours=ext,
            now=now,
        ):
            return "duplicate"
        try:
            order = self.broker.submit_order(req)
        except BrokerRejected as e:
            self.store.update_order(coid, now, status="rejected", error=str(e)[:500])
            self.store.set_signal_status(sig.accession, "skipped", "rejected")
            self.risk.record_api_success()  # broker reachable; request was bad
            self.notifier.send(alert_error(f"entry rejected {symbol}", e))
            return "error"
        except BrokerUnavailable as e:
            # Outcome unknown: leave for sync_orders to resolve by client id.
            self.store.update_order(coid, now, status="unknown", error=str(e)[:500])
            self.store.set_signal_status(sig.accession, "submitted")
            self.risk.record_api_error(f"submit {symbol}: {e}", e)
            return "error"
        self.risk.record_api_success()
        view.open_orders.append(order)  # later signals in this pass see it
        tp_leg = sl_leg = None
        for leg in order.legs:
            if leg.type in ("stop", "stop_limit"):
                sl_leg = leg.id
            elif leg.type == "limit":
                tp_leg = leg.id
        self.store.update_order(
            coid,
            now,
            broker_order_id=order.id,
            status=order.status or "new",
            submitted_at=now,
            tp_leg_id=tp_leg,
            sl_leg_id=sl_leg,
        )
        self.store.set_signal_status(sig.accession, "submitted")
        log.info(
            "entry submitted",
            extra={
                "accession": sig.accession,
                "symbol": symbol,
                "qty": qty,
                "limit": price.limit_price,
                "ref": price.reference,
                "ext": ext,
                "coid": coid,
            },
        )
        return "submitted"

    # ------------------------------------------------------------------ #
    def cancel_stale_entries(self) -> int:
        """Cancel entry orders still unfilled ``cancel_unfilled_after_min`` after
        the filing's EDGAR acceptance (``cancel_anchor: acceptance``, the
        pre-registered rule) or after submission."""
        now = self.clock.now()
        window = timedelta(minutes=self.cfg.execution.cancel_unfilled_after_min)
        by_acceptance = self.cfg.execution.cancel_anchor == "acceptance"
        n = 0
        for o in self.store.open_orders(purpose="entry"):
            if (
                not o.broker_order_id
                or o.submitted_at is None
                or o.status == "pending_cancel"
            ):
                continue
            start = o.submitted_at
            if by_acceptance and o.accession:
                ev = self.store.get_event(o.accession)
                if ev is not None:
                    start = ev.accepted_at
            if now < start + window:
                continue
            try:
                self.broker.cancel_order(o.broker_order_id)
                self.risk.record_api_success()
            except BrokerError as e:
                self.risk.record_api_error(f"cancel {o.symbol}: {e}", e)
                continue
            self.store.update_order(o.client_order_id, now, status="pending_cancel")
            n += 1
            log.info("cancel stale entry", extra={"coid": o.client_order_id})
        return n

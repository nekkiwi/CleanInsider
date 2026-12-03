"""Position manager v2: fill read-back, protection, calendar time exits, reconcile.

Lifecycle of one trade (all keyed by the entry client_order_id):

  entry order (store.orders, purpose=entry)
     -> fill read-back (sync_orders) -> position row 'open'
     -> protection: OCO TP/SL attached after the fill during RTH
        (or bracket legs from the entry itself)
     -> exit by TP/SL leg fill, or TIME EXIT at (session close - N min) on the
        planned exit session (exchange calendar: holidays + half-days), or
        immediately at the next RTH if the planned exit was missed (downtime)
     -> position 'closed' with the REAL fill price from the broker.

Time exit order of operations: cancel protection FIRST and confirm it is no
longer open, THEN sell. Otherwise a leg could fill after the market sell and
leave the account short.

``reconcile`` makes lost/stale local state non-fatal: broker positions with no
store row are re-adopted from our own ``ci2-`` client order ids; orphaned
``ci2-`` sell orders on flat symbols are cancelled; positions that vanished at
the broker are closed from the broker's fill history.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Optional

from src.live.broker import (
    Broker,
    BrokerError,
    BrokerOrder,
    BrokerRejected,
    OrderRequest,
)
from src.live.config import LiveConfig
from src.live.execution import COID_PREFIX, accession_from_coid, client_order_id
from src.live.market_calendar import Clock, MarketCalendar, to_et
from src.live.notify import Alert, Notifier, Severity, alert_error, alert_fill
from src.live.risk import RiskManager
from src.live.store import OrderRow, PositionRow, Store

log = logging.getLogger(__name__)

NOT_FOUND_GRACE_S = 60.0
MAX_PROTECT_PER_DAY = 3
MAX_EXIT_PER_DAY = 5
RETRY_BACKOFF_S = 90.0
MISSING_RECONCILES_BEFORE_CLOSE = 2


def _purpose_of(coid: str, prefix: str = COID_PREFIX) -> Optional[str]:
    parts = coid.split("-")
    if len(parts) != 3 or parts[0] != prefix or not parts[2]:
        return None
    return {"e": "entry", "p": "protect", "x": "exit", "f": "flatten"}.get(parts[2][0])


class PositionManager:
    def __init__(
        self,
        broker: Broker,
        store: Store,
        cal: MarketCalendar,
        cfg: LiveConfig,
        notifier: Notifier,
        risk: RiskManager,
        clock: Clock,
    ) -> None:
        self.broker = broker
        self.store = store
        self.cal = cal
        self.cfg = cfg
        self.notifier = notifier
        self.risk = risk
        self.clock = clock
        # this instance's order ids only: another variant's are never adopted
        self.coid_prefix = cfg.execution.client_order_id_prefix

    def _purpose(self, coid: str) -> Optional[str]:
        return _purpose_of(coid, self.coid_prefix)

    def _accession(self, coid: str) -> Optional[str]:
        return accession_from_coid(coid, self.coid_prefix)

    # ------------------------------------------------------------------ #
    # helpers
    # ------------------------------------------------------------------ #
    def _tp_sl(self, entry_price: float) -> tuple[Optional[float], Optional[float]]:
        s = self.cfg.strategy
        tp = round(entry_price * (1 + s.take_profit), 2) if s.take_profit else None
        sl = round(entry_price * (1 + s.stop_loss), 2) if s.stop_loss else None
        return tp, sl

    def _planned_exit(self, fill_time: datetime) -> datetime:
        d = to_et(fill_time).date()
        entry_session = (
            d
            if self.cal.is_trading_day(d)
            and to_et(fill_time) < self.cal.session_close(d)
            else self.cal.next_trading_day(d)
        )
        return self.cal.add_trading_days(entry_session, self.cfg.strategy.hold_days)

    def _close(
        self, pos: PositionRow, reason: str, price: Optional[float], when: datetime
    ) -> None:
        pnl = (price - pos.entry_price) * pos.qty if price is not None else None
        self.store.update_position(
            pos.entry_client_order_id,
            when,
            status="closed",
            exit_reason=reason,
            exit_price=price,
            exit_time=when,
            realized_pnl=pnl,
        )
        log.info(
            "position closed",
            extra={"symbol": pos.symbol, "reason": reason, "price": price, "pnl": pnl},
        )
        if price is not None:
            self.notifier.send(
                alert_fill(
                    pos.symbol,
                    f"SELL ({reason})",
                    pos.qty,
                    price,
                    pos.entry_client_order_id,
                )
            )

    def _lookup(self, o: OrderRow) -> Optional[BrokerOrder]:
        bo = self.broker.get_order_by_client_id(o.client_order_id)
        if bo is None and o.broker_order_id:
            bo = self.broker.get_order(o.broker_order_id)
        return bo

    # ------------------------------------------------------------------ #
    # 1) order sync / fill read-back
    # ------------------------------------------------------------------ #
    def sync_orders(self) -> None:
        now = self.clock.now()
        for o in self.store.open_orders():
            try:
                bo = self._lookup(o)
                self.risk.record_api_success()
            except BrokerError as e:
                self.risk.record_api_error(f"sync {o.client_order_id}: {e}", e)
                continue
            if bo is None:
                # Never reached the broker (crash before submit / lost request).
                # Grace period: a timed-out submit may still surface at the broker.
                ref = o.submitted_at or o.updated_at or now
                if (now - ref).total_seconds() > NOT_FOUND_GRACE_S:
                    self.store.update_order(
                        o.client_order_id, now, status="canceled", error="not_at_broker"
                    )
                    log.warning(
                        "order not found at broker", extra={"coid": o.client_order_id}
                    )
                    if o.purpose in ("exit", "flatten"):
                        # exit never reached the broker: reopen so it is retried
                        # (and re-protected) instead of sticking in 'closing'
                        pos = self._position_for_exit(o.client_order_id)
                        if pos is not None:
                            self.store.update_position(
                                pos.entry_client_order_id,
                                now,
                                status="open",
                                exit_client_order_id=None,
                            )
                continue
            self._apply(o, bo, now)
        # Bracket legs / OCO legs are tracked through positions.
        self._sync_protection(now)

    def _apply(self, o: OrderRow, bo: BrokerOrder, now: datetime) -> None:
        fields: dict = dict(
            broker_order_id=bo.id,
            status=bo.status,
            filled_qty=bo.filled_qty,
            filled_avg_price=bo.filled_avg_price,
        )
        if bo.filled_at:
            fields["filled_at"] = bo.filled_at
        for leg in bo.legs:
            if leg.type in ("stop", "stop_limit"):
                fields["sl_leg_id"] = leg.id
            elif leg.type == "limit":
                fields["tp_leg_id"] = leg.id
        self.store.update_order(o.client_order_id, now, **fields)

        if o.purpose == "entry":
            if bo.filled_qty > 0 and bo.is_terminal and bo.filled_avg_price:
                self._open_position(o, bo, now)
        elif o.purpose in ("exit", "flatten") and bo.is_terminal:
            pos = self._position_for_exit(o.client_order_id)
            if pos is None:
                return
            if bo.is_filled:
                self._close(
                    pos,
                    "time" if o.purpose == "exit" else "flatten",
                    bo.filled_avg_price,
                    bo.filled_at or now,
                )
            else:
                # exit didn't fill (rejected/expired): back to open, retry later
                self.store.update_position(
                    pos.entry_client_order_id,
                    now,
                    status="open",
                    exit_client_order_id=None,
                )
                self.notifier.send(
                    alert_error(f"exit not filled {pos.symbol}", bo.status)
                )

    def _position_for_exit(self, exit_coid: str) -> Optional[PositionRow]:
        for p in self.store.active_positions():
            if p.exit_client_order_id == exit_coid:
                return p
        return None

    def _open_position(self, o: OrderRow, bo: BrokerOrder, now: datetime) -> None:
        if self.store.get_position(o.client_order_id) is not None:
            return
        fill_time = bo.filled_at or now
        price = float(bo.filled_avg_price)  # type: ignore[arg-type]
        tp, sl = self._tp_sl(price)
        self.store.upsert_position(
            o.client_order_id,
            accession=o.accession,
            symbol=o.symbol,
            qty=bo.filled_qty,
            entry_price=price,
            entry_time=fill_time,
            planned_exit_date=self._planned_exit(fill_time),
            tp_price=tp,
            sl_price=sl,
            now=now,
        )
        if bo.legs:
            if all(abs(leg.qty - bo.filled_qty) < 1e-9 for leg in bo.legs):
                # bracket legs cover the filled qty: they are the protection
                self.store.update_position(
                    o.client_order_id, now, protect_client_order_id=o.client_order_id
                )
            else:
                # partial fill: legs sized to the original qty would block the
                # exit; cancel them and let ensure_protection attach a right-sized OCO
                for leg in bo.legs:
                    if not leg.is_terminal:
                        self.broker.cancel_order(leg.id)
        log.info(
            "position opened",
            extra={"symbol": o.symbol, "qty": bo.filled_qty, "price": price},
        )
        self.notifier.send(
            alert_fill(o.symbol, "BUY", bo.filled_qty, price, o.client_order_id)
        )

    def _each(self, what: str, items, fn) -> None:  # noqa: ANN001
        """Run fn per item; one bad position must not starve the others."""
        for item in items:
            try:
                fn(item)
            except BrokerError as e:
                self.risk.record_api_error(
                    f"{what} {getattr(item, 'symbol', '')}: {e}", e
                )
            except Exception as e:  # noqa: BLE001 - isolate, log, alert, fail safe
                log.exception("position task failed", extra={"task": what})
                self.risk.record_api_error(f"{what}: {type(e).__name__}: {e}", e)
                self.notifier.send(
                    alert_error(f"{what} {getattr(item, 'symbol', '')}", e)
                )

    def _next_coid(self, pos: PositionRow, purpose: str) -> str:
        """First unused client id for (accession, purpose)."""
        acc = pos.accession or self._accession(pos.entry_client_order_id) or ""
        attempt = 0
        while (
            self.store.get_order(
                client_order_id(acc, purpose, attempt, prefix=self.coid_prefix)
            )
            is not None
        ):
            attempt += 1
        return client_order_id(acc, purpose, attempt, prefix=self.coid_prefix)

    def _attempt_gate(
        self, pos: PositionRow, purpose: str, now: datetime, max_per_day: int
    ) -> bool:
        """Time backoff between attempts + a per-session-day cap.

        Past the cap: one CRITICAL alert per day and no more attempts that
        day; the counter resets on the next session day (never a permanent
        give-up).
        """
        prior = self.store.orders_for(pos.accession, purpose)
        if prior:
            last = max((o.created_at or o.updated_at or now) for o in prior)
            if (now - last).total_seconds() < RETRY_BACKOFF_S:
                return False
        today = to_et(now).date()
        todays = [
            o
            for o in prior
            if to_et(o.created_at or o.updated_at or now).date() == today
            and o.status != "filled"
        ]
        if len(todays) < max_per_day:
            return True
        key = f"{purpose}_gave_up:{pos.entry_client_order_id}:{today.isoformat()}"
        if self.store.kv_get(key) is None:
            self.store.kv_set(key, now.isoformat())
            self.notifier.send(
                Alert(
                    f"{'UNPROTECTED' if purpose == 'protect' else 'EXIT FAILING'} "
                    f"{pos.symbol}",
                    f"{len(todays)} {purpose} attempts failed today; retrying next "
                    "session. Check the position manually.",
                    Severity.CRITICAL,
                    (purpose,),
                )
            )
        return False

    def _our_open_sells(
        self, symbol: str, open_orders: list[BrokerOrder]
    ) -> dict[str, tuple[BrokerOrder, BrokerOrder]]:
        """Every open SELL on ``symbol`` that belongs to this bot, found at the
        BROKER (not just the store, which may be a stale snapshot): our ci2-
        client ids, children of our orders, or ids the store knows as legs.
        Returns {order_id: (order, top_level_parent)}."""
        prefix = self.coid_prefix + "-"
        known = {
            x
            for o in self.store.orders_for_symbol(symbol)
            for x in (o.broker_order_id, o.tp_leg_id, o.sl_leg_id)
            if x
        }
        out: dict[str, tuple[BrokerOrder, BrokerOrder]] = {}
        for parent in open_orders:
            parent_ours = (
                parent.client_order_id.startswith(prefix) or parent.id in known
            )
            for o in (parent, *parent.legs):
                if o.symbol != symbol or o.side != "sell" or not o.is_open:
                    continue
                if parent_ours or o.client_order_id.startswith(prefix) or o.id in known:
                    out[o.id] = (o, parent)
        return out

    def _sync_protection(self, now: datetime) -> None:
        """Detect TP/SL fills on OCO or bracket legs and close positions."""

        def one(pos: PositionRow) -> None:
            pcoid = pos.protect_client_order_id
            if not pcoid:
                return
            prot = self.store.get_order(pcoid)
            bo = self.broker.get_order_by_client_id(pcoid)
            self.risk.record_api_success()
            if bo is None:
                return
            candidates: list[BrokerOrder] = list(bo.legs)
            if prot is not None and prot.purpose == "protect":
                candidates.insert(0, bo)  # OCO parent is the take-profit limit
            for leg in candidates:
                if leg.is_filled and leg.side == "sell" and leg.filled_avg_price:
                    reason = "sl" if leg.type in ("stop", "stop_limit") else "tp"
                    if prot is not None:
                        self.store.update_order(pcoid, now, status="filled")
                    self._close(pos, reason, leg.filled_avg_price, leg.filled_at or now)
                    return

        self._each("protect_sync", self.store.active_positions(), one)

    # ------------------------------------------------------------------ #
    # 2) protection (OCO after fill)
    # ------------------------------------------------------------------ #
    def _needs_protection(self, pos: PositionRow) -> bool:
        if pos.status != "open" or pos.tp_price is None or pos.sl_price is None:
            return False
        if not pos.protect_client_order_id:
            return True
        o = self.store.get_order(pos.protect_client_order_id)
        if o is None:
            return True
        if o.purpose == "entry":  # bracket legs
            return False
        # a protect order that ended without filling (rejected / canceled /
        # expired / never reached the broker) leaves the position naked
        return o.is_terminal and o.status != "filled"

    def ensure_protection(self) -> None:
        if self.cfg.execution.exit_protection == "none":
            return
        now = self.clock.now()
        if not self.cal.is_regular_hours(now):
            return  # stops don't work in extended hours; attach at the open
        todo = [p for p in self.store.active_positions() if self._needs_protection(p)]
        if not todo:
            return
        broker_pos = {p.symbol: p for p in self.broker.list_positions()}
        open_orders = self.broker.list_open_orders()
        self.risk.record_api_success()
        mismatch: list[str] = []

        def one(pos: PositionRow) -> None:
            bp = broker_pos.get(pos.symbol)
            if bp is None or bp.qty + 1e-9 < pos.qty:
                # The broker no longer holds what the store thinks (e.g. a stop
                # filled, then a transient error): a fresh OCO could open a
                # SHORT. Never protect blind; reconcile instead.
                mismatch.append(pos.symbol)
                return
            ours = self._our_open_sells(pos.symbol, open_orders)
            protects = [
                parent
                for _, parent in ours.values()
                if self._purpose(parent.client_order_id) == "protect"
                or parent.order_class == "oco"
            ]
            if protects:
                self._relink_protection(pos, protects[0], now)
                return
            if ours:
                return  # some other sell (an exit) is working
            if not self._attempt_gate(pos, "protect", now, MAX_PROTECT_PER_DAY):
                return
            coid = self._next_coid(pos, "protect")
            self.store.insert_order_intent(
                coid,
                accession=pos.accession,
                symbol=pos.symbol,
                side="sell",
                purpose="protect",
                qty=pos.qty,
                limit_price=pos.tp_price,
                extended_hours=False,
                now=now,
            )
            self.store.update_position(
                pos.entry_client_order_id, now, protect_client_order_id=coid
            )
            req = OrderRequest(
                symbol=pos.symbol,
                side="sell",
                qty=pos.qty,
                client_order_id=coid,
                type="limit",
                time_in_force="gtc",
                order_class="oco",
                take_profit_price=pos.tp_price,
                stop_loss_price=pos.sl_price,
            )
            try:
                bo = self.broker.submit_order(req)
                self.risk.record_api_success()
            except BrokerRejected as e:
                # e.g. price already through TP/SL; retried after backoff
                self.store.update_order(
                    coid, now, status="rejected", error=str(e)[:500]
                )
                self.notifier.send(alert_error(f"OCO rejected {pos.symbol}", e))
                return
            except BrokerError as e:
                self.store.update_order(coid, now, status="unknown", error=str(e)[:500])
                self.risk.record_api_error(f"OCO submit {pos.symbol}: {e}", e)
                return
            self.store.update_order(
                coid, now, broker_order_id=bo.id, status=bo.status, submitted_at=now
            )
            log.info(
                "protection attached",
                extra={"symbol": pos.symbol, "tp": pos.tp_price, "sl": pos.sl_price},
            )

        self._each("protect", todo, one)
        if mismatch:
            log.warning(
                "broker qty below store qty; reconciling", extra={"symbols": mismatch}
            )
            self.reconcile()

    def _relink_protection(
        self, pos: PositionRow, parent: BrokerOrder, now: datetime
    ) -> None:
        """Adopt a protection order that already works at the broker."""
        coid = parent.client_order_id
        if self.store.get_order(coid) is None:
            self.store.insert_order_intent(
                coid,
                accession=pos.accession,
                symbol=pos.symbol,
                side="sell",
                purpose="protect",
                qty=parent.qty,
                limit_price=parent.limit_price,
                extended_hours=False,
                now=now,
            )
        self.store.update_order(
            coid,
            now,
            broker_order_id=parent.id,
            status=parent.status,
            submitted_at=parent.created_at or now,
        )
        self.store.update_position(
            pos.entry_client_order_id, now, protect_client_order_id=coid
        )
        log.warning(
            "relinked live protection order", extra={"symbol": pos.symbol, "coid": coid}
        )

    # ------------------------------------------------------------------ #
    # 3) time exits
    # ------------------------------------------------------------------ #
    def _protection_order_ids(self, pos: PositionRow) -> list[str]:
        ids: list[str] = []
        if not pos.protect_client_order_id:
            return ids
        o = self.store.get_order(pos.protect_client_order_id)
        if o is None:
            return ids
        if o.purpose == "protect" and o.broker_order_id and not o.is_terminal:
            ids.append(o.broker_order_id)
        if o.purpose == "entry":  # bracket legs
            ids += [x for x in (o.tp_leg_id, o.sl_leg_id) if x]
        return ids

    def due_for_time_exit(self, pos: PositionRow, now: datetime) -> bool:
        if pos.status != "open" or not self.cal.is_regular_hours(now):
            return False
        today = to_et(now).date()
        if pos.planned_exit_date < today:
            return True  # missed (downtime) -> exit at the first RTH chance
        if pos.planned_exit_date == today:
            return now >= self.cal.time_exit_at(
                today, self.cfg.execution.exit_minutes_before_close
            )
        return False

    def run_time_exits(self) -> int:
        now = self.clock.now()
        n = 0
        submitted: list[str] = []

        def one(pos: PositionRow) -> None:
            if self.due_for_time_exit(pos, now) and self._exit_position(
                pos, "exit", now
            ):
                submitted.append(pos.symbol)

        self._each("time_exit", self.store.active_positions(), one)
        n += len(submitted)
        return n

    def _exit_position(self, pos: PositionRow, purpose: str, now: datetime) -> bool:
        """Cancel ALL our open sells on the symbol (as seen at the broker),
        confirm they are terminal, then market-sell. True if exit submitted."""
        try:
            broker_pos = {p.symbol: p for p in self.broker.list_positions()}
            open_orders = self.broker.list_open_orders()
            self.risk.record_api_success()
        except BrokerError as e:
            self.risk.record_api_error(f"time exit {pos.symbol}: {e}", e)
            return False
        bp = broker_pos.get(pos.symbol)
        if bp is None or bp.qty <= 0:
            self.reconcile()  # it's gone: let reconcile read the fill history
            return False
        ours = self._our_open_sells(pos.symbol, open_orders)
        if any(
            self._purpose(parent.client_order_id) in ("exit", "flatten")
            for _, parent in ours.values()
        ) or any(
            o.symbol == pos.symbol and o.purpose in ("exit", "flatten")
            for o in self.store.open_orders()
        ):
            return False  # an exit is already working
        targets = set(self._protection_order_ids(pos))
        for o, parent in ours.values():
            # OCO: cancelling the sell parent cancels both legs; bracket legs
            # (buy parent) are cancelled one by one
            targets.add(parent.id if parent.side == "sell" else o.id)
        try:
            for oid in sorted(targets):
                self.broker.cancel_order(oid)
            pending = False
            for oid in sorted(targets):
                bo = self.broker.get_order(oid)
                if bo is None:
                    continue
                if bo.is_filled or any(leg.is_filled for leg in bo.legs):
                    return False  # protection filled first; sync closes it
                if not bo.is_terminal or any(not leg.is_terminal for leg in bo.legs):
                    pending = True
            self.risk.record_api_success()
        except BrokerError as e:
            self.risk.record_api_error(f"cancel protection {pos.symbol}: {e}", e)
            return False
        if pending:
            log.info("waiting for protection cancel", extra={"symbol": pos.symbol})
            return False
        qty = min(pos.qty, bp.qty)
        if not self._attempt_gate(pos, purpose, now, MAX_EXIT_PER_DAY):
            return False
        coid = self._next_coid(pos, purpose)
        if not self.store.insert_order_intent(
            coid,
            accession=pos.accession,
            symbol=pos.symbol,
            side="sell",
            purpose=purpose,
            qty=qty,
            limit_price=None,
            extended_hours=False,
            now=now,
        ):
            return False
        self.store.update_position(
            pos.entry_client_order_id, now, status="closing", exit_client_order_id=coid
        )
        try:
            bo = self.broker.submit_order(
                OrderRequest(
                    symbol=pos.symbol,
                    side="sell",
                    qty=qty,
                    client_order_id=coid,
                    type="market",
                    time_in_force="day",
                )
            )
            self.risk.record_api_success()
        except BrokerRejected as e:
            self.store.update_order(coid, now, status="rejected", error=str(e)[:500])
            self.store.update_position(
                pos.entry_client_order_id, now, status="open", exit_client_order_id=None
            )
            self.notifier.send(
                alert_error(f"time exit rejected {pos.symbol}", e, Severity.CRITICAL)
            )
            return False
        except BrokerError as e:
            self.store.update_order(coid, now, status="unknown", error=str(e)[:500])
            self.risk.record_api_error(f"exit submit {pos.symbol}: {e}", e)
            return False
        self.store.update_order(
            coid, now, broker_order_id=bo.id, status=bo.status, submitted_at=now
        )
        log.info(
            "exit submitted",
            extra={"symbol": pos.symbol, "qty": qty, "purpose": purpose},
        )
        return True

    def all_exiting(self) -> bool:
        """True when every active position has a working exit (or none left)."""
        return all(p.status == "closing" for p in self.store.active_positions())

    def flatten_all(self) -> int:
        """Operator flatten: exit every active position now (RTH only)."""
        now = self.clock.now()
        if not self.cal.is_regular_hours(now):
            raise RuntimeError("flatten only during regular trading hours")
        return sum(
            1
            for p in self.store.active_positions()
            if p.status == "open" and self._exit_position(p, "flatten", now)
        )

    # ------------------------------------------------------------------ #
    # 4) reconcile store vs broker
    # ------------------------------------------------------------------ #
    def reconcile(self) -> dict[str, int]:
        now = self.clock.now()
        stats = {
            "adopted": 0,
            "closed_external": 0,
            "qty_fixed": 0,
            "orphan_legs_cancelled": 0,
            "unmanaged": 0,
        }
        try:
            positions = {p.symbol: p for p in self.broker.list_positions()}
            open_orders = self.broker.list_open_orders()
            history = self.broker.list_orders_since(
                now - timedelta(days=self.cfg.execution.orphan_lookback_days)
            )
            self.risk.record_api_success()
        except BrokerError as e:
            self.risk.record_api_error(f"reconcile: {e}", e)
            return stats

        flat_children = [leg for o in history for leg in o.legs]
        all_hist = history + flat_children

        # (a) store says active, broker says flat
        for pos in self.store.active_positions():
            bp = positions.get(pos.symbol)
            miss_key = f"missing_count:{pos.entry_client_order_id}"
            if bp is not None and bp.qty > 0:
                if self.store.kv_get(miss_key):
                    self.store.kv_set(miss_key, "")
                if abs(bp.qty - pos.qty) > 1e-9:
                    self.store.update_position(
                        pos.entry_client_order_id, now, qty=bp.qty
                    )
                    stats["qty_fixed"] += 1
                    self.notifier.send(
                        Alert(
                            f"Qty mismatch {pos.symbol}",
                            f"store qty {pos.qty} vs broker qty {bp.qty}; store updated",
                            Severity.WARNING,
                            ("reconcile",),
                        )
                    )
                continue
            sells = [
                o
                for o in all_hist
                if o.symbol == pos.symbol
                and o.side == "sell"
                and o.is_filled
                and o.filled_at
                and o.filled_at >= pos.entry_time
            ]
            if sells:
                last = max(sells, key=lambda o: o.filled_at)  # type: ignore[arg-type,return-value]
                reason = {"protect": "tp_sl", "exit": "time", "flatten": "flatten"}.get(
                    self._purpose(last.client_order_id) or "", "external"
                )
                self._close(pos, reason, last.filled_avg_price, last.filled_at or now)
            else:
                # a single empty/lagging positions read must not close a live
                # position: require consecutive misses before giving up on it
                misses = int(self.store.kv_get(miss_key) or 0) + 1
                self.store.kv_set(miss_key, str(misses))
                if misses < MISSING_RECONCILES_BEFORE_CLOSE:
                    continue
                self._close(pos, "missing_at_broker", None, now)
                self.notifier.send(
                    Alert(
                        f"Position vanished {pos.symbol}",
                        "Store had it open; broker is flat and no sell fill found.",
                        Severity.WARNING,
                        ("reconcile",),
                    )
                )
            stats["closed_external"] += 1

        # (b) broker position with no active store row -> adopt if it is ours
        active_syms = {p.symbol for p in self.store.active_positions()}
        working_entry_syms = {
            o.symbol
            for o in open_orders
            if o.side == "buy" and self._purpose(o.client_order_id) == "entry"
        } | {o.symbol for o in self.store.open_orders(purpose="entry")}
        for sym, bp in positions.items():
            if sym in self.cfg.sweep_symbols:
                continue  # cash-sweep ETF: managed by src.live.sweep, never adopted
            if sym in active_syms or sym in working_entry_syms:
                continue  # entry still working: sync_orders opens it on completion
            ours = [
                o
                for o in history
                if o.symbol == sym
                and o.side == "buy"
                and self._purpose(o.client_order_id) == "entry"
                and o.filled_qty > 0
            ]
            if not ours:
                stats["unmanaged"] += 1
                key = f"unmanaged_alerted:{sym}"
                if self.store.kv_get(key) is None:
                    self.store.kv_set(key, now.isoformat())
                    self.notifier.send(
                        Alert(
                            f"Unmanaged position {sym}",
                            "Broker position not opened by this bot; leaving it alone.",
                            Severity.WARNING,
                            ("reconcile",),
                        )
                    )
                continue
            entry = max(ours, key=lambda o: o.filled_at or o.created_at or now)
            existing = self.store.get_position(entry.client_order_id)
            if existing is not None and existing.status == "closed":
                if existing.exit_reason != "missing_at_broker":
                    # our trade was closed; this holding is someone else's
                    stats["unmanaged"] += 1
                    continue
                self.store.update_position(
                    entry.client_order_id,
                    now,
                    status="open",
                    exit_reason=None,
                    exit_price=None,
                    exit_time=None,
                    realized_pnl=None,
                )
            fill_time = entry.filled_at or entry.created_at or now
            price = entry.filled_avg_price or bp.avg_entry_price
            tp, sl = self._tp_sl(price)
            if self.store.get_order(entry.client_order_id) is None:
                self.store.insert_order_intent(
                    entry.client_order_id,
                    accession=self._accession(entry.client_order_id),
                    symbol=sym,
                    side="buy",
                    purpose="entry",
                    qty=entry.qty,
                    limit_price=entry.limit_price,
                    extended_hours=entry.extended_hours,
                    now=now,
                )
            self.store.update_order(
                entry.client_order_id,
                now,
                broker_order_id=entry.id,
                status=entry.status,
                filled_qty=entry.filled_qty,
                filled_avg_price=price,
                submitted_at=entry.created_at or now,
            )
            self.store.upsert_position(
                entry.client_order_id,
                accession=self._accession(entry.client_order_id),
                symbol=sym,
                qty=bp.qty,
                entry_price=price,
                entry_time=fill_time,
                planned_exit_date=self._planned_exit(fill_time),
                tp_price=tp,
                sl_price=sl,
                now=now,
            )
            # re-link a working protection order if one exists
            for o in open_orders:
                if (
                    o.symbol == sym
                    and o.side == "sell"
                    and self._purpose(o.client_order_id) == "protect"
                ):
                    if self.store.get_order(o.client_order_id) is None:
                        self.store.insert_order_intent(
                            o.client_order_id,
                            accession=self._accession(o.client_order_id),
                            symbol=sym,
                            side="sell",
                            purpose="protect",
                            qty=o.qty,
                            limit_price=o.limit_price,
                            extended_hours=False,
                            now=now,
                        )
                    self.store.update_order(
                        o.client_order_id, now, broker_order_id=o.id, status=o.status
                    )
                    self.store.update_position(
                        entry.client_order_id,
                        now,
                        protect_client_order_id=o.client_order_id,
                    )
            stats["adopted"] += 1
            self.notifier.send(
                Alert(
                    f"Adopted position {sym}",
                    f"Rebuilt from broker order {entry.client_order_id}",
                    Severity.INFO,
                    ("reconcile",),
                )
            )

        # (c) our sell orders on symbols we no longer hold -> orphaned legs
        for o in open_orders:
            if (
                not o.client_order_id.startswith(self.coid_prefix + "-")
                or o.side != "sell"
            ):
                continue
            bp = positions.get(o.symbol)
            if bp is None or bp.qty <= 0:
                try:
                    self.broker.cancel_order(o.id)
                    stats["orphan_legs_cancelled"] += 1
                    log.warning(
                        "cancelled orphaned sell", extra={"coid": o.client_order_id}
                    )
                except BrokerError as e:
                    self.risk.record_api_error(f"cancel orphan {o.symbol}: {e}", e)
        # (d) our open BUY orders unknown to the store -> track them
        for o in open_orders:
            if (
                o.side == "buy"
                and self._purpose(o.client_order_id) == "entry"
                and self.store.get_order(o.client_order_id) is None
            ):
                self.store.insert_order_intent(
                    o.client_order_id,
                    accession=self._accession(o.client_order_id),
                    symbol=o.symbol,
                    side="buy",
                    purpose="entry",
                    qty=o.qty,
                    limit_price=o.limit_price,
                    extended_hours=o.extended_hours,
                    now=now,
                )
                self.store.update_order(
                    o.client_order_id,
                    now,
                    broker_order_id=o.id,
                    status=o.status,
                    submitted_at=o.created_at or now,
                )
        log.info("reconcile done", extra=stats)
        return stats

"""In-memory fakes for broker, market data, clock, poller and notifier."""

from __future__ import annotations

import itertools
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from typing import Optional

from src.live.broker import (
    Account,
    BrokerOrder,
    BrokerPosition,
    BrokerRejected,
    OrderRequest,
)
from src.live.edgar_feed import FetchResult
from src.live.market_calendar import ET
from src.live.market_data import DailyBar, IntradayBar, LiveSnapshot, Quote
from src.live.notify import Alert


def et(y: int, m: int, d: int, hh: int = 0, mm: int = 0, ss: int = 0) -> datetime:
    return datetime(y, m, d, hh, mm, ss, tzinfo=ET)


class FakeClock:
    def __init__(self, start: datetime) -> None:
        self.t = start

    def now(self) -> datetime:
        return self.t.astimezone(timezone.utc)

    def advance(self, **kw: float) -> None:
        self.t = self.t + timedelta(**kw)

    def set(self, t: datetime) -> None:
        self.t = t


class RecordingNotifier:
    def __init__(self) -> None:
        self.alerts: list[Alert] = []

    def send(self, alert: Alert) -> None:
        self.alerts.append(alert)

    def titles(self) -> list[str]:
        return [a.title for a in self.alerts]


class FakeMarketData:
    def __init__(self, clock: FakeClock) -> None:
        self.clock = clock
        self.bars: dict[str, list[DailyBar]] = {}
        self.snaps: dict[str, LiveSnapshot] = {}
        self.bar_calls = 0
        self.minute: dict[str, list[IntradayBar]] = {}
        self.minute_calls = 0
        self.sip: dict[str, list[Quote]] = {}  # historical SIP quotes

    def liquid(self, symbol: str, price: float = 50.0, volume: float = 1e6) -> None:
        start = date(2026, 1, 1)
        # like Alpaca: bars only on weekdays (holidays are ignored by the
        # session-aligned universe window)
        self.bars[symbol] = [
            DailyBar(start + timedelta(days=i), price, price, price, price, volume)
            for i in range(400)
            if (start + timedelta(days=i)).weekday() < 5
        ]
        self.quote(symbol, price - 0.02, price + 0.02)

    def quote(self, symbol: str, bid: float, ask: float, age_s: float = 1.0) -> None:
        ts = self.clock.now() - timedelta(seconds=age_s)
        self.snaps[symbol] = LiveSnapshot(Quote(bid, ask, 100, 100, ts), None, None)

    def daily_bars(self, symbol: str, before: date, lookback: int) -> list[DailyBar]:
        self.bar_calls += 1
        return [b for b in self.bars.get(symbol, []) if b.day < before][-lookback:]

    def minute_bars(
        self, symbol: str, start: datetime, end: datetime
    ) -> list[IntradayBar]:
        self.minute_calls += 1
        return [b for b in self.minute.get(symbol, []) if start <= b.ts < end]

    def sip_quote_at(self, symbol: str, at: datetime, lookback_s: float = 120.0):
        rows = [
            q
            for q in self.sip.get(symbol, [])
            if at - timedelta(seconds=lookback_s) <= q.ts <= at
        ]
        return max(rows, key=lambda q: q.ts) if rows else None

    def live_snapshot(self, symbol: str) -> LiveSnapshot:
        snap = self.snaps.get(symbol, LiveSnapshot(None, None, None))
        q = snap.quote
        if q is not None:  # keep quotes fresh relative to the fake clock
            q = replace(q, ts=self.clock.now() - timedelta(seconds=1))
        return LiveSnapshot(q, snap.trade, snap.bar)


class FakePoller:
    def __init__(self) -> None:
        self.queue: list[FetchResult] = []
        self.fail = False
        self.calls = 0

    def poll_once(self) -> list[FetchResult]:
        self.calls += 1
        if self.fail:
            raise ConnectionError("feed down")
        out, self.queue = self.queue, []
        return out


class FakeBroker:
    """Mimics the Alpaca behaviours the daemon relies on."""

    def __init__(self, clock: FakeClock, equity: float = 100_000.0) -> None:
        self.clock = clock
        self.account = Account(equity, equity, equity, equity * 2, "active", False)
        self.positions: dict[str, BrokerPosition] = {}
        self.orders: dict[str, BrokerOrder] = {}  # top-level by id
        self.submitted: list[OrderRequest] = []
        self.cancelled: list[str] = []
        self.fail_next_submit: Optional[Exception] = None
        self.fail_reads: Optional[Exception] = None
        self._ids = itertools.count(1)
        # opt-in: fills move account cash (cash-sweep tests)
        self.track_cash = False

    # -- internals ---------------------------------------------------- #
    def _all(self) -> list[BrokerOrder]:
        out: list[BrokerOrder] = []
        for o in self.orders.values():
            out.append(o)
            out.extend(o.legs)
        return out

    def _put(self, o: BrokerOrder) -> None:
        for pid, parent in self.orders.items():
            if pid == o.id:
                self.orders[pid] = o
                return
            if any(leg.id == o.id for leg in parent.legs):
                legs = tuple(o if leg.id == o.id else leg for leg in parent.legs)
                self.orders[pid] = replace(parent, legs=legs)
                return
        self.orders[o.id] = o

    def _read(self) -> None:
        if self.fail_reads:
            raise self.fail_reads

    # -- Broker protocol ------------------------------------------------ #
    def get_account(self) -> Account:
        self._read()
        return self.account

    def list_positions(self) -> list[BrokerPosition]:
        self._read()
        return list(self.positions.values())

    def list_open_orders(self) -> list[BrokerOrder]:
        self._read()
        return [o for o in self._all() if o.is_open]

    def list_orders_since(self, after: datetime) -> list[BrokerOrder]:
        self._read()
        return [
            o for o in self.orders.values() if o.created_at and o.created_at >= after
        ]

    def get_order_by_client_id(self, coid: str) -> Optional[BrokerOrder]:
        self._read()
        return next((o for o in self._all() if o.client_order_id == coid), None)

    def get_order(self, order_id: str) -> Optional[BrokerOrder]:
        self._read()
        return next((o for o in self._all() if o.id == order_id), None)

    def submit_order(self, req: OrderRequest) -> BrokerOrder:
        if self.fail_next_submit is not None:
            e, self.fail_next_submit = self.fail_next_submit, None
            raise e
        if any(o.client_order_id == req.client_order_id for o in self._all()):
            raise BrokerRejected("client_order_id must be unique")
        self.submitted.append(req)
        now = self.clock.now()
        oid = f"o{next(self._ids)}"
        legs: tuple[BrokerOrder, ...] = ()
        if req.order_class in ("bracket", "oco"):
            tp_side = "sell" if req.side == "buy" else "buy"
            stop = BrokerOrder(
                id=f"o{next(self._ids)}",
                client_order_id=f"{oid}-sl",
                symbol=req.symbol,
                side=tp_side if req.order_class == "bracket" else req.side,
                qty=req.qty,
                filled_qty=0,
                filled_avg_price=None,
                status="held" if req.order_class == "bracket" else "new",
                type="stop",
                order_class=req.order_class,
                stop_price=req.stop_loss_price,
                created_at=now,
            )
            if req.order_class == "bracket":
                tp = BrokerOrder(
                    id=f"o{next(self._ids)}",
                    client_order_id=f"{oid}-tp",
                    symbol=req.symbol,
                    side=tp_side,
                    qty=req.qty,
                    filled_qty=0,
                    filled_avg_price=None,
                    status="held",
                    type="limit",
                    order_class="bracket",
                    limit_price=req.take_profit_price,
                    created_at=now,
                )
                legs = (tp, stop)
            else:
                legs = (stop,)
        o = BrokerOrder(
            id=oid,
            client_order_id=req.client_order_id,
            symbol=req.symbol,
            side=req.side,
            qty=req.qty,
            filled_qty=0,
            filled_avg_price=None,
            status="new",
            type=req.type,
            order_class=req.order_class,
            limit_price=(
                req.take_profit_price if req.order_class == "oco" else req.limit_price
            ),
            extended_hours=req.extended_hours,
            created_at=now,
            legs=legs,
        )
        self.orders[oid] = o
        return o

    def cancel_order(self, order_id: str) -> None:
        o = self.get_order(order_id)
        if o is None or o.is_terminal:
            return
        self.cancelled.append(order_id)
        self._put(
            replace(
                o,
                status="canceled",
                legs=tuple(replace(leg, status="canceled") for leg in o.legs),
            )
        )

    # -- test controls ------------------------------------------------ #
    def fill(
        self,
        coid: str,
        price: float,
        qty: Optional[float] = None,
        status: str = "filled",
    ) -> BrokerOrder:
        o = next(o for o in self._all() if o.client_order_id == coid)
        q = o.qty if qty is None else qty
        filled = replace(
            o,
            status=status,
            filled_qty=q,
            filled_avg_price=price,
            filled_at=self.clock.now(),
        )
        if o.order_class == "oco":  # TP filled -> stop leg canceled
            filled = replace(
                filled, legs=tuple(replace(leg, status="canceled") for leg in o.legs)
            )
        if o.order_class == "bracket" and o.side == "buy":
            filled = replace(
                filled, legs=tuple(replace(leg, status="new") for leg in o.legs)
            )
        self._put(filled)
        self._move(o.symbol, o.side, q, price)
        return filled

    def fill_leg(self, parent_coid: str, leg_type: str, price: float) -> None:
        parent = next(
            o for o in self.orders.values() if o.client_order_id == parent_coid
        )
        legs = []
        leg_qty = 0.0
        for leg in parent.legs:
            if leg.type == leg_type:
                leg_qty = leg.qty
                legs.append(
                    replace(
                        leg,
                        status="filled",
                        filled_qty=leg.qty,
                        filled_avg_price=price,
                        filled_at=self.clock.now(),
                    )
                )
            else:
                legs.append(replace(leg, status="canceled"))
        new_parent = replace(parent, legs=tuple(legs))
        if parent.order_class == "oco":
            new_parent = replace(new_parent, status="canceled")
        self.orders[parent.id] = new_parent
        self._move(parent.symbol, "sell", leg_qty, price)

    def _move(self, symbol: str, side: str, qty: float, price: float) -> None:
        if self.track_cash:
            delta = -qty * price if side == "buy" else qty * price
            self.account = replace(self.account, cash=self.account.cash + delta)
        cur = self.positions.get(symbol)
        cur_qty = cur.qty if cur else 0.0
        new_qty = cur_qty + qty if side == "buy" else cur_qty - qty
        if new_qty <= 1e-9:
            self.positions.pop(symbol, None)
        else:
            avg = price if not cur else cur.avg_entry_price
            self.positions[symbol] = BrokerPosition(
                symbol, new_qty, avg, price, new_qty * price
            )


def make_filing(
    accession: str,
    accepted_at: datetime,
    *,
    ticker: str = "ACME",
    issuer_cik: str = "1000",
    owner_cik: str = "9001",
    owner_name: str = "Jane Doe",
    title: str = "Chief Executive Officer",
    is_director: bool = False,
    shares: float = 10_000,
    price: float = 50.0,
    code: str = "P",
    aff_10b5_1: bool | None = False,
    footnote: str = "",
):
    from types import MappingProxyType

    from src.live.form4 import Form4Filing, Form4Transaction, ReportingOwner

    owner = ReportingOwner(
        owner_cik, owner_name, bool(title), is_director, False, False, title
    )
    txn = Form4Transaction(
        "Common Stock",
        accepted_at.date(),
        code,
        shares,
        price,
        "A" if code == "P" else "D",
        shares * 3,
        "D",
        ("F1",) if footnote else (),
    )
    return Form4Filing(
        accession=accession,
        accepted_at=accepted_at.astimezone(ET),
        document_type="4",
        period_of_report=accepted_at.date(),
        issuer_cik=issuer_cik,
        issuer_name="Acme Corp",
        ticker=ticker,
        owners=(owner,),
        transactions=(txn,),
        footnotes=MappingProxyType({"F1": footnote} if footnote else {}),
        aff_10b5_1=aff_10b5_1,
    )


def snapshot_result(filing, accession: str) -> FetchResult:  # noqa: ANN001
    from src.live.edgar_feed import AtomEntry

    entry = AtomEntry(
        accession=accession,
        title="4 - X",
        form_type="4",
        index_url="https://www.sec.gov/x-index.htm",
        updated=filing.accepted_at or et(2026, 12, 1, 10),
        cik="1",
    )
    return FetchResult(entry=entry, filing=filing, error=None)

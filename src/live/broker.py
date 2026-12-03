"""Broker abstraction + Alpaca adapter for the live daemon.

Unlike v1's ``AlpacaTradingClient`` (which prints and returns None on errors),
every failure here RAISES a typed ``BrokerError`` so callers can count it toward
the circuit breaker, alert, and fail safe. ``BrokerRejected`` = the broker said
no (do not retry the same request); ``BrokerUnavailable`` = transport/5xx/429
(outcome unknown; reconcile by client_order_id before retrying).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Literal, Optional, Protocol

log = logging.getLogger(__name__)

OPEN_STATUSES = frozenset(
    {
        "new",
        "accepted",
        "pending_new",
        "partially_filled",
        "held",
        "accepted_for_bidding",
        "pending_cancel",
        "pending_replace",
        "calculated",
        "stopped",
        "suspended",
        "pending_review",
    }
)
TERMINAL_STATUSES = frozenset(
    {"filled", "canceled", "expired", "rejected", "replaced", "done_for_day"}
)


class BrokerError(RuntimeError):
    """Any broker failure."""


class BrokerRejected(BrokerError):
    """Broker refused the request (4xx other than 429). Do not blindly retry."""


class BrokerUnavailable(BrokerError):
    """Transport error / 5xx / 429: outcome unknown, reconcile before retry."""


class BrokerRateLimited(BrokerUnavailable):
    """HTTP 429. Not a health failure: back off for ``retry_after_s``."""

    def __init__(self, msg: str, retry_after_s: float = 10.0) -> None:
        super().__init__(msg)
        self.retry_after_s = retry_after_s


def _retry_after(exc: object, default: float = 10.0) -> float:
    for holder in (getattr(exc, "response", None), getattr(exc, "_http_error", None)):
        resp = getattr(holder, "response", holder)
        headers = getattr(resp, "headers", None) or {}
        try:
            v = headers.get("Retry-After")
            if v is not None:
                return max(1.0, min(float(v), 120.0))
        except (TypeError, ValueError, AttributeError):
            continue
    return default


class OrderNotFound(BrokerError):
    """Lookup by id/client id found nothing (404)."""


@dataclass(frozen=True)
class Account:
    equity: float
    last_equity: float  # equity at previous session close (Alpaca)
    cash: float
    buying_power: float
    status: str
    trading_blocked: bool


@dataclass(frozen=True)
class BrokerPosition:
    symbol: str
    qty: float
    avg_entry_price: float
    current_price: float
    market_value: float


@dataclass(frozen=True)
class BrokerOrder:
    id: str
    client_order_id: str
    symbol: str
    side: str  # buy | sell
    qty: float
    filled_qty: float
    filled_avg_price: Optional[float]
    status: str
    type: str  # market | limit | stop | stop_limit
    order_class: str  # simple | bracket | oco | oto
    limit_price: Optional[float] = None
    stop_price: Optional[float] = None
    extended_hours: bool = False
    created_at: Optional[datetime] = None
    filled_at: Optional[datetime] = None
    legs: tuple["BrokerOrder", ...] = field(default=())

    @property
    def is_open(self) -> bool:
        return self.status in OPEN_STATUSES

    @property
    def is_terminal(self) -> bool:
        return self.status in TERMINAL_STATUSES

    @property
    def is_filled(self) -> bool:
        return self.status == "filled"


@dataclass(frozen=True)
class OrderRequest:
    symbol: str
    side: Literal["buy", "sell"]
    qty: float
    client_order_id: str
    type: Literal["limit", "market"] = "limit"
    limit_price: Optional[float] = None
    time_in_force: Literal["day", "gtc"] = "day"
    extended_hours: bool = False
    order_class: Literal["simple", "bracket", "oco"] = "simple"
    take_profit_price: Optional[float] = None
    stop_loss_price: Optional[float] = None

    def __post_init__(self) -> None:
        if self.qty <= 0:
            raise ValueError("qty must be > 0")
        if self.type == "limit" and self.order_class != "oco" and not self.limit_price:
            raise ValueError("limit order needs limit_price")
        if self.extended_hours and (
            self.type != "limit"
            or self.order_class != "simple"
            or self.time_in_force != "day"
        ):
            raise ValueError("extended hours = simple DAY limit orders only")
        if self.order_class in ("bracket", "oco") and (
            self.take_profit_price is None or self.stop_loss_price is None
        ):
            raise ValueError(f"{self.order_class} needs take_profit and stop_loss")


class Broker(Protocol):
    def get_account(self) -> Account: ...
    def list_positions(self) -> list[BrokerPosition]: ...
    def list_open_orders(self) -> list[BrokerOrder]: ...
    def list_orders_since(self, after: datetime) -> list[BrokerOrder]: ...
    def get_order_by_client_id(self, client_order_id: str) -> Optional[BrokerOrder]: ...
    def get_order(self, order_id: str) -> Optional[BrokerOrder]: ...
    def submit_order(self, req: OrderRequest) -> BrokerOrder: ...
    def cancel_order(self, order_id: str) -> None: ...


# --------------------------------------------------------------------------- #
# Alpaca implementation (alpaca-py 0.43)
# --------------------------------------------------------------------------- #
def _enum_str(v: object) -> str:
    s = getattr(v, "value", v)
    return str(s).lower() if s is not None else ""


def _f(v: object) -> Optional[float]:
    return float(v) if v not in (None, "") else None  # type: ignore[arg-type]


def order_from_alpaca(o: object) -> BrokerOrder:
    legs = tuple(order_from_alpaca(leg) for leg in (getattr(o, "legs", None) or []))
    return BrokerOrder(
        id=str(getattr(o, "id")),
        client_order_id=str(getattr(o, "client_order_id", "") or ""),
        symbol=str(getattr(o, "symbol", "")),
        side=_enum_str(getattr(o, "side", "")),
        qty=_f(getattr(o, "qty", None)) or 0.0,
        filled_qty=_f(getattr(o, "filled_qty", None)) or 0.0,
        filled_avg_price=_f(getattr(o, "filled_avg_price", None)),
        status=_enum_str(getattr(o, "status", "")),
        type=_enum_str(getattr(o, "type", None) or getattr(o, "order_type", "")),
        order_class=_enum_str(getattr(o, "order_class", "")) or "simple",
        limit_price=_f(getattr(o, "limit_price", None)),
        stop_price=_f(getattr(o, "stop_price", None)),
        extended_hours=bool(getattr(o, "extended_hours", False)),
        created_at=getattr(o, "created_at", None),
        filled_at=getattr(o, "filled_at", None),
        legs=legs,
    )


class AlpacaBroker:
    """alpaca-py TradingClient adapter. Construct only in the daemon/CLI."""

    def __init__(self, api_key: str, secret_key: str, paper: bool) -> None:
        if not api_key or not secret_key:
            raise BrokerError("ALPACA_API_KEY / ALPACA_SECRET_KEY not set")
        from alpaca.trading.client import TradingClient

        self.paper = paper
        self._client = TradingClient(
            api_key=api_key, secret_key=secret_key, paper=paper
        )

    # -- error mapping ---------------------------------------------------- #
    def _call(self, what: str, fn, *args, **kwargs):  # noqa: ANN001
        from requests import RequestException

        from alpaca.common.exceptions import APIError

        try:
            return fn(*args, **kwargs)
        except APIError as e:
            code = getattr(e, "status_code", None)
            if code == 404:
                raise OrderNotFound(f"{what}: not found") from e
            if code is not None and int(code) == 429:
                raise BrokerRateLimited(f"{what}: HTTP 429", _retry_after(e)) from e
            if code is not None and 400 <= int(code) < 500 and int(code) != 429:
                raise BrokerRejected(f"{what}: HTTP {code}: {e}") from e
            raise BrokerUnavailable(f"{what}: HTTP {code}: {e}") from e
        except (RequestException, ConnectionError, TimeoutError) as e:
            raise BrokerUnavailable(f"{what}: {type(e).__name__}: {e}") from e

    # -- reads ------------------------------------------------------------ #
    def get_account(self) -> Account:
        a = self._call("get_account", self._client.get_account)
        return Account(
            equity=float(a.equity),
            last_equity=float(a.last_equity or a.equity),
            cash=float(a.cash),
            buying_power=float(a.buying_power),
            status=_enum_str(a.status),
            trading_blocked=bool(a.trading_blocked or a.account_blocked),
        )

    def list_positions(self) -> list[BrokerPosition]:
        ps = self._call("list_positions", self._client.get_all_positions)
        return [
            BrokerPosition(
                symbol=p.symbol,
                qty=float(p.qty),
                avg_entry_price=float(p.avg_entry_price),
                current_price=float(p.current_price or p.avg_entry_price),
                market_value=float(p.market_value or 0.0),
            )
            for p in ps
        ]

    def list_open_orders(self) -> list[BrokerOrder]:
        from alpaca.trading.enums import QueryOrderStatus
        from alpaca.trading.requests import GetOrdersRequest

        req = GetOrdersRequest(status=QueryOrderStatus.OPEN, limit=500, nested=True)
        return [
            order_from_alpaca(o)
            for o in self._call("list_open_orders", self._client.get_orders, req)
        ]

    def list_orders_since(
        self, after: datetime, page_size: int = 500, max_pages: int = 50
    ) -> list[BrokerOrder]:
        """All orders submitted after ``after``, paging newest -> oldest.

        Alpaca caps a page at 500; we walk back with ``until`` = the oldest
        ``created_at`` seen and dedupe by id (boundary timestamps repeat).
        """
        from alpaca.common.enums import Sort
        from alpaca.trading.enums import QueryOrderStatus
        from alpaca.trading.requests import GetOrdersRequest

        seen: dict[str, BrokerOrder] = {}
        until: Optional[datetime] = None
        prev_oldest: Optional[datetime] = None
        for _ in range(max_pages):
            req = GetOrdersRequest(
                status=QueryOrderStatus.ALL,
                after=after,
                until=until,
                limit=page_size,
                nested=True,
                direction=Sort.DESC,
            )
            page = [
                order_from_alpaca(o)
                for o in self._call("list_orders_since", self._client.get_orders, req)
            ]
            new = [o for o in page if o.id not in seen]
            for o in new:
                seen[o.id] = o
            if len(page) < page_size or not new:
                break
            oldest = min((o.created_at for o in page if o.created_at), default=None)
            if oldest is None or (prev_oldest is not None and oldest >= prev_oldest):
                break
            prev_oldest = oldest
            # ``until`` is exclusive: +1 us keeps orders sharing the boundary
            # timestamp (dupes are dropped by id above)
            until = oldest + timedelta(microseconds=1)
        else:
            log.warning(
                "list_orders_since hit max_pages=%d; history truncated", max_pages
            )
        return list(seen.values())

    def get_order_by_client_id(self, client_order_id: str) -> Optional[BrokerOrder]:
        try:
            o = self._call(
                "get_order_by_client_id",
                self._client.get_order_by_client_id,
                client_order_id,
            )
        except OrderNotFound:
            return None
        bo = order_from_alpaca(o)
        if bo.order_class in ("bracket", "oco", "oto") and not bo.legs:
            # by-client-id has no `nested` option; re-read by id to get legs
            return self.get_order(bo.id) or bo
        return bo

    def get_order(self, order_id: str) -> Optional[BrokerOrder]:
        from alpaca.trading.requests import GetOrderByIdRequest

        try:
            o = self._call(
                "get_order",
                self._client.get_order_by_id,
                order_id,
                GetOrderByIdRequest(nested=True),
            )
        except OrderNotFound:
            return None
        return order_from_alpaca(o)

    # -- writes ----------------------------------------------------------- #
    def submit_order(self, req: OrderRequest) -> BrokerOrder:
        from alpaca.trading.enums import OrderClass, OrderSide, TimeInForce
        from alpaca.trading.requests import (
            LimitOrderRequest,
            MarketOrderRequest,
            StopLossRequest,
            TakeProfitRequest,
        )

        kw: dict = dict(
            symbol=req.symbol,
            qty=req.qty,
            side=OrderSide.BUY if req.side == "buy" else OrderSide.SELL,
            time_in_force=(
                TimeInForce.DAY if req.time_in_force == "day" else TimeInForce.GTC
            ),
            client_order_id=req.client_order_id,
        )
        if req.order_class in ("bracket", "oco"):
            kw["order_class"] = (
                OrderClass.BRACKET if req.order_class == "bracket" else OrderClass.OCO
            )
            kw["take_profit"] = TakeProfitRequest(
                limit_price=round(req.take_profit_price, 2)  # type: ignore[arg-type]
            )
            kw["stop_loss"] = StopLossRequest(
                stop_price=round(req.stop_loss_price, 2)  # type: ignore[arg-type]
            )
        if req.extended_hours:
            kw["extended_hours"] = True
        if req.type == "limit":
            if req.limit_price is not None:
                kw["limit_price"] = round(req.limit_price, 2)
            order_req = LimitOrderRequest(**kw)
        else:
            order_req = MarketOrderRequest(**kw)
        o = self._call("submit_order", self._client.submit_order, order_req)
        return order_from_alpaca(o)

    def cancel_order(self, order_id: str) -> None:
        try:
            self._call("cancel_order", self._client.cancel_order_by_id, order_id)
        except BrokerRejected as e:
            # 422 = already filled/canceled -> treat as done; caller re-reads state
            log.warning("cancel_order %s rejected: %s", order_id, e)

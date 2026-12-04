"""Market data for the live daemon: daily bars (universe filter) + live prices.

Free Alpaca data plan: real-time = IEX only (thin, often stale/one-sided);
SIP is available only for data older than 15 minutes, which is fine for daily
bars that END before today. Live pricing therefore tolerates bad IEX quotes and
falls back to the latest trade / minute bar (see ``execution.resolve_entry_price``).
"""

from __future__ import annotations

import logging
import statistics
import threading
from collections import OrderedDict
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from typing import Optional, Protocol, Sequence

from src.live.broker import BrokerUnavailable
from src.live.market_calendar import ET

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class DailyBar:
    """RAW (as-traded, unadjusted) daily bar; ``vwap`` None if unknown."""

    day: date
    open: float
    high: float
    low: float
    close: float
    volume: float
    vwap: Optional[float] = None


@dataclass(frozen=True)
class Quote:
    bid: float
    ask: float
    bid_size: float
    ask_size: float
    ts: datetime

    @property
    def two_sided(self) -> bool:
        return self.bid > 0 and self.ask > 0 and self.ask >= self.bid

    @property
    def mid(self) -> float:
        return (self.bid + self.ask) / 2.0

    @property
    def spread_pct(self) -> float:
        return (self.ask - self.bid) / self.mid if self.two_sided else float("inf")


@dataclass(frozen=True)
class Trade:
    price: float
    ts: datetime


@dataclass(frozen=True)
class MinuteBar:
    close: float
    ts: datetime  # bar START time


@dataclass(frozen=True)
class IntradayBar:
    """Historical 1-minute bar; ``ts`` is the bar START (Alpaca convention)."""

    ts: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    vwap: Optional[float] = None


@dataclass(frozen=True)
class LiveSnapshot:
    quote: Optional[Quote]
    trade: Optional[Trade]
    bar: Optional[MinuteBar]


@dataclass(frozen=True)
class UniverseStats:
    last_close: float
    median_dollar_volume: float
    n_bars: int


class MarketData(Protocol):
    def daily_bars(self, symbol: str, before: date, lookback: int) -> list[DailyBar]:
        """Up to ``lookback`` completed daily bars strictly BEFORE ``before``."""

    def live_snapshot(self, symbol: str) -> LiveSnapshot:
        """Latest IEX quote / trade / minute bar (any may be None)."""


def _dollar_volume(b: DailyBar, price: str) -> float:
    px = b.vwap if price == "vwap" and b.vwap is not None and b.vwap > 0 else b.close
    return px * b.volume


def universe_stats(
    bars: list[DailyBar],
    lookback: int,
    *,
    sessions: Optional[Sequence[date]] = None,
    min_valid: int = 1,
    require_last: bool = False,
    price: str = "close",
) -> Optional[UniverseStats]:
    """Last close + median daily $-volume.

    Without ``sessions``: the last ``lookback`` usable bars. With ``sessions``
    (the exchange sessions of the window, oldest first, as research
    ``DailyPanel.liquidity_before``): only bars dated on those sessions count,
    at least ``min_valid`` of them must exist, and with ``require_last`` the
    last session must have a bar (its close is the "last close"); otherwise
    None (= not in the universe).
    """
    usable = sorted(
        (b for b in bars if b.close > 0 and b.volume >= 0), key=lambda b: b.day
    )
    if sessions is not None:
        days = set(sessions)
        window = [b for b in usable if b.day in days]
        if len(window) < min_valid:
            return None
        if require_last and (not sessions or window[-1].day != max(sessions)):
            return None
    else:
        window = usable[-lookback:]
        if len(window) < min_valid:
            return None
    if not window:
        return None
    dv = [_dollar_volume(b, price) for b in window]
    return UniverseStats(window[-1].close, float(statistics.median(dv)), len(window))


class AlpacaMarketData:
    """alpaca-py StockHistoricalDataClient with an in-memory daily-bar cache."""

    def __init__(self, api_key: str, secret_key: str, cache_size: int = 2048) -> None:
        from alpaca.data.historical import StockHistoricalDataClient

        self._client = StockHistoricalDataClient(api_key=api_key, secret_key=secret_key)
        self._cache: OrderedDict[tuple[str, date, int], list[DailyBar]] = OrderedDict()
        self._cache_size = cache_size
        self._lock = threading.Lock()

    def _guard(self, what: str, fn, *a, **kw):  # noqa: ANN001
        from requests import RequestException

        from alpaca.common.exceptions import APIError

        try:
            return fn(*a, **kw)
        except (APIError, RequestException, ConnectionError, TimeoutError) as e:
            raise BrokerUnavailable(f"market data {what}: {e}") from e

    def daily_bars(self, symbol: str, before: date, lookback: int) -> list[DailyBar]:
        key = (symbol, before, lookback)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
        from alpaca.data.enums import Adjustment, DataFeed
        from alpaca.data.requests import StockBarsRequest
        from alpaca.data.timeframe import TimeFrame

        # Calendar-day span generous enough for `lookback` sessions.
        start = datetime.combine(
            before - timedelta(days=lookback * 2 + 10), time(0), ET
        )
        end = datetime.combine(before, time(0), ET)  # exclusive of `before`
        req = StockBarsRequest(
            symbol_or_symbols=symbol,
            timeframe=TimeFrame.Day,
            start=start,
            end=end,
            # RAW = as traded, like the research bar store (data/bars/daily_raw):
            # "last close >= $10" is a raw-price rule; split-adjusted history
            # would rescale pre-split closes and volumes.
            adjustment=Adjustment.RAW,
            feed=DataFeed.SIP,  # >15 min old -> allowed on the free plan
        )
        barset = self._guard("daily_bars", self._client.get_stock_bars, req)
        data = getattr(barset, "data", {}) or {}
        out = [
            DailyBar(
                day=b.timestamp.astimezone(ET).date(),
                open=float(b.open),
                high=float(b.high),
                low=float(b.low),
                close=float(b.close),
                volume=float(b.volume),
                vwap=float(b.vwap) if getattr(b, "vwap", None) else None,
            )
            for b in data.get(symbol, [])
            if b.timestamp.astimezone(ET).date() < before
        ][-lookback:]
        with self._lock:
            self._cache[key] = out
            while len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
        return out

    def minute_bars(
        self, symbol: str, start: datetime, end: datetime
    ) -> list[IntradayBar]:
        """Historical 1-min RAW SIP bars starting in [start, end). SIP is fine
        on the free plan for data older than ~15 minutes (monitoring only)."""
        from alpaca.data.enums import Adjustment, DataFeed
        from alpaca.data.requests import StockBarsRequest
        from alpaca.data.timeframe import TimeFrame

        req = StockBarsRequest(
            symbol_or_symbols=symbol,
            timeframe=TimeFrame.Minute,
            start=start,
            end=end,
            adjustment=Adjustment.RAW,
            feed=DataFeed.SIP,
        )
        barset = self._guard("minute_bars", self._client.get_stock_bars, req)
        data = getattr(barset, "data", {}) or {}
        return [
            IntradayBar(
                ts=b.timestamp,
                open=float(b.open),
                high=float(b.high),
                low=float(b.low),
                close=float(b.close),
                volume=float(b.volume),
                vwap=float(b.vwap) if getattr(b, "vwap", None) else None,
            )
            for b in data.get(symbol, [])
            if start <= b.timestamp < end
        ]

    def sip_quote_at(
        self, symbol: str, at: datetime, lookback_s: float = 120.0
    ) -> Optional[Quote]:
        """Last historical SIP NBBO quote at or before ``at`` (within
        ``lookback_s``). Monitoring only: ``at`` must be >= 15 min old on the
        free plan."""
        from alpaca.common.enums import Sort
        from alpaca.data.enums import DataFeed
        from alpaca.data.requests import StockQuotesRequest

        req = StockQuotesRequest(
            symbol_or_symbols=symbol,
            start=at - timedelta(seconds=lookback_s),
            end=at,
            limit=1,
            sort=Sort.DESC,
            feed=DataFeed.SIP,
        )
        qs = self._guard("sip_quotes", self._client.get_stock_quotes, req)
        data = getattr(qs, "data", {}) or {}
        rows = [q for q in data.get(symbol, []) if q.timestamp <= at]
        if not rows:
            return None
        q = max(rows, key=lambda r: r.timestamp)
        return Quote(
            bid=float(q.bid_price or 0),
            ask=float(q.ask_price or 0),
            bid_size=float(q.bid_size or 0),
            ask_size=float(q.ask_size or 0),
            ts=q.timestamp,
        )

    def live_snapshot(self, symbol: str) -> LiveSnapshot:
        from alpaca.data.enums import DataFeed
        from alpaca.data.requests import (
            StockLatestBarRequest,
            StockLatestQuoteRequest,
            StockLatestTradeRequest,
        )

        q = self._guard(
            "quote",
            self._client.get_stock_latest_quote,
            StockLatestQuoteRequest(symbol_or_symbols=symbol, feed=DataFeed.IEX),
        ).get(symbol)
        t = self._guard(
            "trade",
            self._client.get_stock_latest_trade,
            StockLatestTradeRequest(symbol_or_symbols=symbol, feed=DataFeed.IEX),
        ).get(symbol)
        b = self._guard(
            "bar",
            self._client.get_stock_latest_bar,
            StockLatestBarRequest(symbol_or_symbols=symbol, feed=DataFeed.IEX),
        ).get(symbol)
        quote = (
            Quote(
                bid=float(q.bid_price or 0),
                ask=float(q.ask_price or 0),
                bid_size=float(q.bid_size or 0),
                ask_size=float(q.ask_size or 0),
                ts=q.timestamp,
            )
            if q is not None
            else None
        )
        trade = (
            Trade(float(t.price), t.timestamp) if t is not None and t.price else None
        )
        bar = (
            MinuteBar(float(b.close), b.timestamp)
            if b is not None and b.close
            else None
        )
        return LiveSnapshot(quote, trade, bar)

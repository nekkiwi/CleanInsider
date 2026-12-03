"""Exchange calendar + clock abstractions (NYSE holidays and half-days).

All datetimes returned are tz-aware America/New_York. The ``Clock`` protocol
lets tests drive the daemon with a fake time source.
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from functools import lru_cache
from typing import Protocol
from zoneinfo import ZoneInfo

import exchange_calendars as xcals
import pandas as pd

ET = ZoneInfo("America/New_York")
PRE_MARKET_OPEN = time(4, 0)
POST_MARKET_CLOSE = time(20, 0)
EARLY_CLOSE_POST_MARKET_END = time(17, 0)


class Clock(Protocol):
    def now(self) -> datetime:
        """Current tz-aware time."""


class SystemClock:
    def now(self) -> datetime:
        return datetime.now(timezone.utc)


def to_et(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        raise ValueError("naive datetime; pass a tz-aware value")
    return dt.astimezone(ET)


@lru_cache(maxsize=4)
def _calendar(name: str, start: str, end: str) -> xcals.ExchangeCalendar:
    return xcals.get_calendar(name, start=start, end=end)


class MarketCalendar:
    """Thin wrapper over exchange_calendars' XNYS sessions."""

    def __init__(
        self, name: str = "XNYS", start: date | None = None, end: date | None = None
    ) -> None:
        today = date.today()
        start = start or date(today.year - 2, 1, 1)
        end = end or date(today.year + 2, 12, 31)
        self._cal = _calendar(name, start.isoformat(), end.isoformat())

    # -- sessions -------------------------------------------------------- #
    def is_trading_day(self, d: date) -> bool:
        return bool(self._cal.is_session(pd.Timestamp(d)))

    def session_open(self, d: date) -> datetime:
        return self._cal.session_open(pd.Timestamp(d)).to_pydatetime().astimezone(ET)

    def session_close(self, d: date) -> datetime:
        return self._cal.session_close(pd.Timestamp(d)).to_pydatetime().astimezone(ET)

    def is_early_close(self, d: date) -> bool:
        return self.session_close(d).time() < time(16, 0)

    def next_trading_day(self, d: date) -> date:
        """First session strictly after ``d``."""
        return self._cal.date_to_session(
            pd.Timestamp(d + timedelta(days=1)), direction="next"
        ).date()

    def previous_trading_day(self, d: date) -> date:
        return self._cal.date_to_session(
            pd.Timestamp(d - timedelta(days=1)), direction="previous"
        ).date()

    def on_or_after(self, d: date) -> date:
        return self._cal.date_to_session(pd.Timestamp(d), direction="next").date()

    def add_trading_days(self, d: date, n: int) -> date:
        """Session ``n`` trading days after ``d`` (d rolled forward if closed)."""
        base = self.on_or_after(d)
        if n == 0:
            return base
        window = self._cal.sessions_window(pd.Timestamp(base), n + 1)
        return window[-1].date()

    def sessions_before(self, d: date, n: int) -> list[date]:
        """The last ``n`` sessions strictly before ``d`` (oldest first)."""
        if n <= 0:
            return []
        last = self.previous_trading_day(d)
        return [s.date() for s in self._cal.sessions_window(pd.Timestamp(last), -n)]

    def trading_days_between(self, a: date, b: date) -> int:
        """Number of sessions in (a, b]; 0 if b <= a."""
        if b <= a:
            return 0
        sessions = self._cal.sessions_in_range(
            pd.Timestamp(a + timedelta(days=1)), pd.Timestamp(b)
        )
        return len(sessions)

    # -- intraday -------------------------------------------------------- #
    def is_regular_hours(self, dt: datetime) -> bool:
        et = to_et(dt)
        d = et.date()
        if not self.is_trading_day(d):
            return False
        return self.session_open(d) <= et < self.session_close(d)

    def is_extended_hours(self, dt: datetime) -> bool:
        """Pre-market 04:00-open or post-market close-20:00 (17:00 on half days)."""
        et = to_et(dt)
        d = et.date()
        if not self.is_trading_day(d):
            return False
        pre_start = datetime.combine(d, PRE_MARKET_OPEN, ET)
        post_end_t = (
            EARLY_CLOSE_POST_MARKET_END if self.is_early_close(d) else POST_MARKET_CLOSE
        )
        post_end = datetime.combine(d, post_end_t, ET)
        open_, close = self.session_open(d), self.session_close(d)
        return pre_start <= et < open_ or close <= et < post_end

    def next_open_after(self, dt: datetime) -> datetime:
        """The first regular-session open strictly after ``dt``."""
        et = to_et(dt)
        d = et.date()
        if self.is_trading_day(d) and et < self.session_open(d):
            return self.session_open(d)
        return self.session_open(self.next_trading_day(d))

    def time_exit_at(self, d: date, minutes_before_close: int) -> datetime:
        return self.session_close(d) - timedelta(minutes=minutes_before_close)

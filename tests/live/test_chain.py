from datetime import datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

from src.live.chain import MIN_SESSION, chain_due
from src.live.market_calendar import MarketCalendar

ET = ZoneInfo("America/New_York")
REPORT = time(20, 5)


def _et(y, m, d, hh, mm):
    return datetime(y, m, d, hh, mm, tzinfo=ET).astimezone(timezone.utc)


def test_chains_midday_on_trading_day():
    now = _et(2026, 12, 3, 15, 5)  # Thursday
    ok, _ = chain_due(
        now, now - timedelta(hours=5, minutes=45), MarketCalendar(), REPORT
    )
    assert ok


def test_no_chain_after_daily_report():
    now = _et(2026, 12, 3, 20, 6)
    ok, reason = chain_due(now, now - timedelta(hours=5), MarketCalendar(), REPORT)
    assert not ok and "report" in reason


def test_no_chain_on_weekend_or_holiday():
    sat = _et(2026, 12, 5, 12, 0)
    xmas = _et(2026, 12, 25, 12, 0)
    for now in (sat, xmas):
        ok, _ = chain_due(now, now - timedelta(hours=5), MarketCalendar(), REPORT)
        assert not ok


def test_short_session_never_chains():
    now = _et(2026, 12, 3, 12, 0)
    started = now - MIN_SESSION + timedelta(seconds=1)
    ok, reason = chain_due(now, started, MarketCalendar(), REPORT)
    assert not ok and "minimum" in reason

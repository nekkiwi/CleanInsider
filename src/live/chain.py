"""Session self-chaining for the GitHub Actions deployment.

GitHub's cron is best-effort: newly registered schedules can stay silent for
hours, and a missed handoff leaves the market uncovered. Each session therefore
decides on exit whether it should dispatch its own successor. The workflow only
asks this module *whether* to chain; it dispatches with `gh workflow run` and
skips when another session of the same workflow is already queued or running.

Loop guards (a chain must never spin):
  * only after a session that exited cleanly (exit 0, i.e. it held the lease)
  * only if the session lasted at least MIN_SESSION
  * only on a trading day, before the daily report time (the last session of
    the day exits after the report and does not chain)
"""

from __future__ import annotations

from datetime import datetime, time, timedelta

from src.live.market_calendar import MarketCalendar, to_et

MIN_SESSION = timedelta(minutes=20)


def chain_due(
    now: datetime,
    session_started: datetime,
    cal: MarketCalendar,
    daily_report: time,
) -> tuple[bool, str]:
    """Return (dispatch_next_session, reason). `now`/`session_started` tz-aware."""
    if now - session_started < MIN_SESSION:
        return False, "session shorter than the minimum; not chaining"
    et = to_et(now)
    if not cal.is_trading_day(et.date()):
        return False, "not a trading day"
    if et.time() >= daily_report:
        return False, "daily report time passed; day done"
    return True, "coverage remaining today"

"""Paths and calendar helpers shared by the extended-hours study scripts.

Data root: env ``CI_DATA_ROOT`` (default ``data``) holds ``research/events.parquet``
and ``bars/``; caches go to ``<root>/research_ext_hours``. The bar store's module
path is pointed at the root here (the library default is unchanged for others).
"""

from __future__ import annotations

import os
import sys
from datetime import date

import pandas as pd

sys.path.insert(0, os.getcwd())
from src.research import bars  # noqa: E402

ET = "America/New_York"
DATA_ROOT = os.environ.get("CI_DATA_ROOT", "data")
bars.BAR_DIR = os.path.join(DATA_ROOT, "bars")
EVENTS_SRC = os.path.join(DATA_ROOT, "research", "events.parquet")
CACHE = os.path.join(DATA_ROOT, "research_ext_hours")
RES = os.path.join("results", "ext_hours")
EVENTS_OUT = os.path.join(CACHE, "events_ext.parquet")
FUNNEL_OUT = os.path.join(CACHE, "funnel.parquet")
TRADES_OUT = os.path.join(CACHE, "trades_ext.parquet")
MINCOV_OUT = os.path.join(CACHE, "minute_coverage.parquet")

IS_START = pd.Timestamp("2016-01-04", tz=ET)
HO_START = pd.Timestamp("2026-05-23", tz=ET)
IS_EXIT_END = pd.Timestamp("2026-05-22")
HO_EXIT_END = pd.Timestamp("2026-12-02")
SUBPERIODS = [
    ("2016-2020", "2016-01-01", "2021-01-01"),
    ("2021-2023", "2021-01-01", "2024-01-01"),
    ("2024-2026", "2024-01-01", "2026-05-23"),
]


def session_table(cal: pd.DatetimeIndex) -> dict:
    """{naive day: (open, close, ah_end)} tz-aware ET from the XNYS calendar
    (src/live/market_calendar.py; half days honoured, AH end 17:00 on them)."""
    from src.live.market_calendar import MarketCalendar

    mc = MarketCalendar(
        start=date(cal[0].year - 1, 1, 1), end=date(cal[-1].year + 1, 12, 31)
    )
    out = {}
    for d in cal:
        op = pd.Timestamp(mc.session_open(d.date())).tz_convert(ET)
        cl = pd.Timestamp(mc.session_close(d.date())).tz_convert(ET)
        ah_end = d.tz_localize(ET) + pd.Timedelta(
            hours=17 if mc.is_early_close(d.date()) else 20
        )
        out[d] = (op, cl, ah_end)
    return out

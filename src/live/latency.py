"""Detection latency per filing (monitoring only; never read by the trading path).

For every Form 4 the daemon fetched, the store keeps (``filings``):

* ``accepted_at``  - EDGAR acceptance (the filing index page, to the second)
* ``feed_updated`` - the atom entry's own ``<updated>`` timestamp
* ``feed_seen_at`` - when the poll that first listed the entry got the feed
* ``fetched_at``   - when its index page + XML were fetched and parsed

and, for accepted signals, the decision / order / fill times (``signals``,
``orders``). This module turns those into lag distributions measured from
acceptance, so the forward test can tell infrastructure delay apart from the
strategy: the pre-registered rule cancels unfilled entries at acceptance +
10 min, so every minute of detection lag is a minute of the entry window gone.

All times come from the daemon's clock (checked against Cloudflare's on every
dashboard push, ``dashboard.clock_skew_s``) and EDGAR's acceptance stamp.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from datetime import datetime
from typing import Iterable, Optional, Sequence

from src.live.market_calendar import MarketCalendar
from src.live.signal import acceptance_session
from src.live.store import FilingTiming, Store

__all__ = ["LagStats", "LatencyReport", "lag_stats", "latency_report"]


@dataclass(frozen=True)
class LagStats:
    """Seconds from acceptance; None fields when there is no sample."""

    n: int
    median_s: Optional[float]
    p90_s: Optional[float]
    max_s: Optional[float]

    def to_dict(self) -> dict:
        return {
            "n": self.n,
            "median_s": self.median_s,
            "p90_s": self.p90_s,
            "max_s": self.max_s,
        }

    def text(self) -> str:
        if not self.n:
            return "n/a"
        return f"median {_fmt(self.median_s)}, p90 {_fmt(self.p90_s)}, max {_fmt(self.max_s)} (n={self.n})"


def _fmt(s: Optional[float]) -> str:
    if s is None:
        return "n/a"
    if abs(s) < 120:
        return f"{s:.0f}s"
    return f"{s / 60:.1f}min"


def _quantile(xs: Sequence[float], q: float) -> float:
    """Nearest-rank quantile (no interpolation: a real observed lag)."""
    srt = sorted(xs)
    k = max(0, min(len(srt) - 1, int(round(q * (len(srt) - 1)))))
    return srt[k]


def lag_stats(samples: Iterable[float]) -> LagStats:
    xs = [float(x) for x in samples]
    if not xs:
        return LagStats(0, None, None, None)
    return LagStats(
        n=len(xs),
        median_s=round(statistics.median(xs), 1),
        p90_s=round(_quantile(xs, 0.9), 1),
        max_s=round(max(xs), 1),
    )


def _lag(t: Optional[datetime], accepted: datetime) -> Optional[float]:
    return (t - accepted).total_seconds() if t is not None else None


@dataclass(frozen=True)
class LatencyReport:
    start: datetime
    end: datetime
    n_filings: int
    n_window: int  # accepted inside the entry window (session 'rth')
    feed_lag: LagStats  # atom <updated> - acceptance (EDGAR dissemination)
    detect_all: LagStats  # first listed by a poll - acceptance
    detect_window: LagStats
    fetch_window: LagStats  # XML parsed - acceptance
    late_window: int  # window filings fetched after the entry deadline
    decision: LagStats  # accepted signals: decision - acceptance
    submit: LagStats  # accepted signals: entry submitted - acceptance
    fill: LagStats  # accepted signals: entry filled - acceptance
    entry_window_s: float
    worst: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "start": self.start.isoformat(),
            "end": self.end.isoformat(),
            "n_filings": self.n_filings,
            "n_window": self.n_window,
            "feed_lag": self.feed_lag.to_dict(),
            "detect_all": self.detect_all.to_dict(),
            "detect_window": self.detect_window.to_dict(),
            "fetch_window": self.fetch_window.to_dict(),
            "late_window": self.late_window,
            "decision": self.decision.to_dict(),
            "submit": self.submit.to_dict(),
            "fill": self.fill.to_dict(),
            "entry_window_s": self.entry_window_s,
            "worst": self.worst,
        }

    def lines(self) -> list[str]:
        if not self.n_filings:
            return ["latency: no filings with detection timestamps"]
        out = [
            f"latency detect (entry window): {self.detect_window.text()}",
            f"latency XML parsed (entry window): {self.fetch_window.text()}; "
            f"late (> {self.entry_window_s / 60:.0f} min): {self.late_window}/{self.n_window}",
        ]
        if self.submit.n:
            out.append(f"latency order submitted (signals): {self.submit.text()}")
        return out


def latency_report(
    store: Store,
    cal: MarketCalendar,
    start: datetime,
    end: datetime,
    *,
    entry_window_min: float = 10.0,
    last_before_close_min: int = 10,
    worst_n: int = 5,
) -> LatencyReport:
    """Lag distributions for filings accepted in [start, end)."""
    timings: list[FilingTiming] = [
        t for t in store.filing_timings(start, end) if t.feed_seen_at is not None
    ]
    window = [
        t
        for t in timings
        if acceptance_session(t.accepted_at, cal, last_before_close_min) == "rth"
    ]
    entry_window_s = entry_window_min * 60.0
    fetch_lags = [
        (t, x) for t in window if (x := _lag(t.fetched_at, t.accepted_at)) is not None
    ]
    decision, submit, fill = [], [], []
    for sig in store.signals_between(start, end):
        if not sig.accepted:
            continue
        ev = store.get_event(sig.accession)
        if ev is None:
            continue
        decision.append(_lag(sig.decided_at, ev.accepted_at))
        for o in store.orders_for(sig.accession, "entry"):
            if o.submitted_at is not None:
                submit.append(_lag(o.submitted_at, ev.accepted_at))
            if o.filled_at is not None and o.filled_qty > 0:
                fill.append(_lag(o.filled_at, ev.accepted_at))
            break  # first entry attempt
    worst = sorted(fetch_lags, key=lambda p: p[1], reverse=True)[:worst_n]
    return LatencyReport(
        start=start,
        end=end,
        n_filings=len(timings),
        n_window=len(window),
        feed_lag=lag_stats(
            x for t in timings if (x := _lag(t.feed_updated, t.accepted_at)) is not None
        ),
        detect_all=lag_stats(
            x for t in timings if (x := _lag(t.feed_seen_at, t.accepted_at)) is not None
        ),
        detect_window=lag_stats(
            x for t in window if (x := _lag(t.feed_seen_at, t.accepted_at)) is not None
        ),
        fetch_window=lag_stats(x for _, x in fetch_lags),
        late_window=sum(1 for _, x in fetch_lags if x > entry_window_s),
        decision=lag_stats(x for x in decision if x is not None),
        submit=lag_stats(x for x in submit if x is not None),
        fill=lag_stats(x for x in fill if x is not None),
        entry_window_s=entry_window_s,
        worst=[
            {
                "accession": t.accession,
                "ticker": t.ticker,
                "accepted_at": t.accepted_at.isoformat(),
                "fetch_lag_s": round(x, 1),
            }
            for t, x in worst
        ],
    )

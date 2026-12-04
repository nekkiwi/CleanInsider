"""Missed-filing audit against the EDGAR daily index (monitoring only).

The daemon learns about Form 4s from the atom ``getcurrent`` feed. Anything
it never saw - a session handover gap, a feed hiccup, a runner that started
late - is invisible to the forward test unless someone counts it. This audit
compares, for each past trading day, the SEC's own list of that day's filings
(``form.YYYYMMDD.idx``, published after the day ends) with the ``filings``
table and classifies every original Form 4 the daemon did not record:

* ``outside``: accepted outside the entry window (pre-market, after the
  10-minute pre-close cutoff, after hours): could not have been traded anyway.
* in the entry window, by what the pre-registered rule would have said:
  ``not_purchase`` (no open-market purchase), ``purchase`` (a purchase event
  the rule rejects, with reasons) or ``qualifying`` (passes every rule filter;
  cooldown and capacity are ignored because they depend on live state).
* ``unresolved``: the filing index could not be read.

It also counts filings the daemon DID record but too late to trade (parsed
after acceptance + the entry window) or with a fetch/parse error.

Nothing here feeds back into trading: a missed filing is not inserted into
``events`` / ``signals`` (so it never anchors the live cooldown; the report
says when the research rule would have). The audit runs outside regular hours,
a few SEC requests per step, through the daemon's rate-limited EDGAR client.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from datetime import date, datetime, timedelta
from typing import Protocol

from src.live.config import LiveConfig
from src.live.edgar_feed import (
    EdgarHTTPError,
    daily_index_url,
    filing_index_url,
    parse_daily_form4_index,
    parse_filing_index,
)
from src.live.form4 import Form4ParseError, parse_form4_xml
from src.live.market_calendar import Clock, MarketCalendar, to_et
from src.live.market_data import MarketData
from src.live.notify import Alert, Notifier, Severity
from src.live.signal import (
    acceptance_session,
    build_context,
    evaluate,
    event_from_filing,
    is_cooldown_anchor,
    universe_for,
)
from src.live.store import EventRow, Store

log = logging.getLogger(__name__)

__all__ = ["CoverageAuditor", "coverage_lines", "coverage_snapshot", "would_qualify"]

KV_RETRY_AT = "coverage:retry_at:"
# give up on a single filing after this many transient fetch errors
MAX_ITEM_ERRORS = 3


class _Getter(Protocol):
    def get(self, url: str) -> bytes: ...


def would_qualify(
    ev: EventRow, store: Store, md: MarketData, cal: MarketCalendar, cfg: LiveConfig
) -> tuple[bool, tuple[str, ...]]:
    """The pre-registered RULE filters for one event (as ``LiveDaemon.decide``),
    ignoring cooldown, holdings and risk gates (live state of another day).
    Returns (passes every rule filter, failing reasons)."""
    s = cfg.strategy
    history = store.events_for_issuer(
        ev.issuer_cik,
        ev.accepted_at - timedelta(days=s.cluster_window_days),
        ev.accepted_at,
    )
    ctx = build_context(
        ev,
        history=history,
        bars=[],
        cfg=s,
        cal=cal,
        last_entry_at=None,
        held_symbols=set(),
    )
    _, reasons = evaluate(ev, ctx, s)
    if "no_daily_bars" in reasons and is_cooldown_anchor(
        [r for r in reasons if r != "no_daily_bars"]
    ):
        bars = md.daily_bars(
            ev.ticker, to_et(ev.accepted_at).date(), s.universe.adv_lookback_days
        )
        ctx = replace(ctx, stats=universe_for(bars, ev.accepted_at, s, cal))
        _, reasons = evaluate(ev, ctx, s)
    else:
        reasons = tuple(r for r in reasons if r != "no_daily_bars")
    return is_cooldown_anchor(reasons) and "no_daily_bars" not in reasons, reasons


def _new_summary(now: datetime) -> dict:
    return {
        "started_at": now.isoformat(),
        "index_form4": 0,
        "seen": 0,
        "seen_error": 0,
        "seen_window": 0,
        "late_window": 0,
        "missing": 0,
        "queue": [],
        "item_errors": {},
        "outside": {},
        "window": {"not_purchase": 0, "purchase": 0, "qualifying": 0},
        "unresolved": 0,
        "missed_window": [],
    }


class CoverageAuditor:
    """One audit step per call (``step``); state lives in ``coverage_days`` so a
    session handover resumes where the last one stopped."""

    def __init__(
        self,
        cfg: LiveConfig,
        store: Store,
        client: _Getter,
        md: MarketData,
        cal: MarketCalendar,
        notifier: Notifier,
        clock: Clock,
    ) -> None:
        self.cfg = cfg
        self.mcfg = cfg.monitoring
        self.store = store
        self.client = client
        self.md = md
        self.cal = cal
        self.notifier = notifier
        self.clock = clock

    # ------------------------------------------------------------------ #
    def pending_days(self, today: date) -> list[date]:
        """Trading days before ``today`` (within the lookback, not before the
        store's first recorded filing) whose audit is not finished."""
        first = self.store.first_filing_seen_at()
        if first is None:
            return []
        first_day = to_et(first).date()
        out = []
        for back in range(self.mcfg.coverage_lookback_days, 0, -1):
            d = today - timedelta(days=back)
            if d < first_day or not self.cal.is_trading_day(d):
                continue
            st = self.store.coverage_day(d)
            if st is None or st[0] == "pending":
                out.append(d)
        return out

    def step(self) -> bool:
        """Do one unit of work if due; True if anything was done."""
        if not self.mcfg.coverage_enabled:
            return False
        now = self.clock.now()
        if self.cal.is_regular_hours(now):
            return False  # never compete with the entry path for SEC requests
        today = to_et(now).date()
        for day in self.pending_days(today):
            retry_at = self.store.kv_get(KV_RETRY_AT + day.isoformat())
            if retry_at and now < datetime.fromisoformat(retry_at):
                continue
            st = self.store.coverage_day(day)
            if st is None:
                return self._start_day(day, today, now)
            return self._work_day(day, st[1], now)
        return False

    # ------------------------------------------------------------------ #
    def _start_day(self, day: date, today: date, now: datetime) -> bool:
        try:
            raw = self.client.get(daily_index_url(day))
        except EdgarHTTPError as e:
            if (today - day).days >= self.mcfg.coverage_give_up_days:
                summary = _new_summary(now)
                summary["error"] = f"daily index unavailable (HTTP {e.status})"
                self.store.set_coverage_day(day, "unavailable", summary, now)
                log.warning("coverage audit: daily index unavailable, giving up")
            else:
                # not published yet (or throttled): try again in 30 minutes
                self.store.kv_set(
                    KV_RETRY_AT + day.isoformat(),
                    (now + timedelta(minutes=30)).isoformat(),
                )
            return True
        index = parse_daily_form4_index(raw.decode("latin-1", errors="replace"))
        summary = _new_summary(now)
        summary["index_form4"] = len(index)
        for acc, cik in sorted(index.items()):
            status = self.store.filing_status(acc)
            if status is None:
                summary["queue"].append([acc, cik])
            else:
                summary["seen"] += 1
                if status in ("parse_error", "error"):
                    summary["seen_error"] += 1
        summary["missing"] = len(summary["queue"])
        self._count_late(day, summary)
        self.store.set_coverage_day(day, "pending", summary, now)
        if not summary["queue"]:
            self._finish(day, summary, now)
        return True

    def _count_late(self, day: date, summary: dict) -> None:
        """Recorded filings accepted in the entry window, and how many were
        parsed after the entry deadline (or never parsed)."""
        open_ = self.cal.session_open(day)
        close = self.cal.session_close(day)
        window_s = self.cfg.execution.cancel_unfilled_after_min * 60.0
        cut = self.cfg.strategy.last_acceptance_before_close_min
        for t in self.store.filing_timings(open_, close):
            if acceptance_session(t.accepted_at, self.cal, cut) != "rth":
                continue
            summary["seen_window"] += 1
            if t.fetched_at is None:
                if t.status in ("parse_error", "error"):
                    summary["late_window"] += 1
                continue
            if (t.fetched_at - t.accepted_at).total_seconds() > window_s:
                summary["late_window"] += 1

    def _work_day(self, day: date, summary: dict, now: datetime) -> bool:
        queue: list = summary["queue"]
        done = 0
        while queue and done < self.mcfg.coverage_batch:
            acc, cik = queue[0]
            try:
                self._classify(acc, cik, summary)
            except EdgarHTTPError as e:
                errs = summary["item_errors"].get(acc, 0) + 1
                summary["item_errors"][acc] = errs
                if errs < MAX_ITEM_ERRORS and e.status not in (400, 404, 410):
                    break  # transient: keep it at the head, retry next step
                summary["unresolved"] += 1
            except Exception:  # noqa: BLE001 - one bad filing must not stall the audit
                log.warning(
                    "coverage audit: filing classification failed", exc_info=True
                )
                summary["unresolved"] += 1
            queue.pop(0)
            done += 1
        self.store.set_coverage_day(day, "pending", summary, now)
        if not queue:
            self._finish(day, summary, now)
        return True

    def _classify(self, acc: str, cik: str, summary: dict) -> None:
        html = self.client.get(filing_index_url(cik, acc)).decode(
            "utf-8", errors="replace"
        )
        xml_url, accepted_at = parse_filing_index(html)
        if accepted_at is None:
            summary["unresolved"] += 1
            return
        session = acceptance_session(
            accepted_at, self.cal, self.cfg.strategy.last_acceptance_before_close_min
        )
        if session != "rth":
            summary["outside"][session] = summary["outside"].get(session, 0) + 1
            return
        item = {"accession": acc, "accepted_at": accepted_at.isoformat()}
        if xml_url is None:
            summary["unresolved"] += 1
            return
        try:
            filing = parse_form4_xml(self.client.get(xml_url), acc, accepted_at)
        except Form4ParseError:
            summary["unresolved"] += 1
            return
        item["ticker"] = filing.ticker or None
        ev = event_from_filing(filing)
        if ev is None:
            summary["window"]["not_purchase"] += 1
            return
        ok, reasons = would_qualify(ev, self.store, self.md, self.cal, self.cfg)
        cls = "qualifying" if ok else "purchase"
        summary["window"][cls] += 1
        item.update(cls=cls, reasons=list(reasons), roles=list(ev.roles))
        summary["missed_window"].append(item)

    def _finish(self, day: date, summary: dict, now: datetime) -> None:
        summary["finished_at"] = now.isoformat()
        summary.pop("queue", None)
        summary.pop("item_errors", None)
        self.store.set_coverage_day(day, "done", summary, now)
        log.info(
            "coverage audit done",
            extra={
                "day": day.isoformat(),
                "index_form4": summary["index_form4"],
                "missing": summary["missing"],
                "qualifying": summary["window"]["qualifying"],
            },
        )
        qual = [m for m in summary["missed_window"] if m.get("cls") == "qualifying"]
        if qual:
            self.notifier.send(
                Alert(
                    f"Missed {len(qual)} qualifying filing(s) on {day.isoformat()}",
                    "The daemon never saw: "
                    + ", ".join(
                        f"{m.get('ticker') or '?'} "
                        f"{to_et(datetime.fromisoformat(m['accepted_at'])).strftime('%H:%M')} ET"
                        for m in qual
                    )
                    + ". Check session coverage for that day; the forward test "
                    "counts these as missed signals.",
                    Severity.WARNING,
                    ("coverage",),
                )
            )


def coverage_lines(store: Store, since: date) -> list[str]:
    """Daily-report / CLI summary over finished audit days since ``since``."""
    rows = store.coverage_days(since)
    done = [(d, s) for d, st, s in rows if st == "done"]
    pending = [d for d, st, _ in rows if st == "pending"]
    unavailable = [d for d, st, _ in rows if st == "unavailable"]
    if not done and not pending and not unavailable:
        return ["coverage audit: no days audited yet"]
    out = []
    if done:
        last_day, last = done[-1]
        out.append(
            f"coverage {last_day.isoformat()}: {last['seen']}/{last['index_form4']} "
            f"Form 4s seen; missed in entry window: "
            f"{sum(last['window'].values())} "
            f"(qualifying {last['window']['qualifying']}); "
            f"late in window: {last['late_window']}/{last['seen_window']}"
        )
        tot_q = sum(s["window"]["qualifying"] for _, s in done)
        tot_w = sum(sum(s["window"].values()) for _, s in done)
        tot_m = sum(s["missing"] for _, s in done)
        tot_i = sum(s["index_form4"] for _, s in done)
        out.append(
            f"coverage {len(done)}d: missed {tot_m}/{tot_i} Form 4s, "
            f"{tot_w} in entry window, {tot_q} qualifying"
        )
    if pending:
        out.append(f"coverage pending: {', '.join(d.isoformat() for d in pending)}")
    if unavailable:
        out.append(
            f"coverage unavailable: {', '.join(d.isoformat() for d in unavailable)}"
        )
    return out


def coverage_snapshot(store: Store, since: date) -> list[dict]:
    """Per-day audit summaries for the dashboard (no tickers beyond missed
    qualifying ones, which also appear in alerts)."""
    out = []
    for d, st, s in store.coverage_days(since):
        out.append(
            {
                "day": d.isoformat(),
                "status": st,
                "index_form4": s.get("index_form4"),
                "seen": s.get("seen"),
                "missing": s.get("missing"),
                "outside": sum((s.get("outside") or {}).values()),
                "window": s.get("window"),
                "unresolved": s.get("unresolved"),
                "seen_window": s.get("seen_window"),
                "late_window": s.get("late_window"),
                "seen_error": s.get("seen_error"),
                "missed_qualifying": [
                    {"ticker": m.get("ticker"), "accepted_at": m.get("accepted_at")}
                    for m in (s.get("missed_window") or [])
                    if m.get("cls") == "qualifying"
                ],
            }
        )
    return out

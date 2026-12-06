"""Schedule 13D event table (research, outcome-free, pre-registered definitions).

Inputs are the caches built by ``scripts/research/13d``: the EDGAR index
(``index_13d.parquet``), the fetched full submissions (``edgar/``), the PIT
CIK -> ticker map and the 13D daily bar store. Nothing here reads a price at or
after the acceptance date: liquidity uses bars strictly before the acceptance
calendar date, the ticker uses insider-filing observations strictly before it.

Definitions (fixed before any outcome was looked at; do not tune):

* ticker      ``TickerPIT.ticker_at(subject_cik, acceptance ET date)``.
* liquid      ``bars13d.is_liquid(panel, ticker, acceptance date, PRIMARY)``.
* session     exchange calendar (``src.live.market_calendar.MarketCalendar``,
              XNYS, the live daemon's convention): ``pre`` 04:00-09:30, ``rth``
              09:30-close, ``ah`` close-20:00 on a trading day; everything else
              (overnight, weekends, holidays) is ``night``.
* rth_entry_ok  trading day and open <= acceptance < close - 10 min, i.e. the
              last eligible minute is 15:49 (12:49 on early-close days); the same
              cut as the live ``last_acceptance_before_close_min = 10``.
* purpose_kw  Item 4 text (whitespace collapsed) matches any ``PURPOSE_PATTERNS``.
* stake_ge10  ``pct_class >= 10`` (NaN -> False).
* activist_*  ``activists_13d.is_activist`` over FILED BY names + group members.
* repeat_filer  a filer CIK appears as the non-subject CIK of >= 3 initial-13D
              accessions with distinct subjects in the 1,095 calendar days before
              the filing date (index based; subject = the one CIK with a PIT
              ticker on that date; ambiguous accessions skipped). Descriptive.
* dedupe      per stream (initial / amendment), on the liquid & ticker events in
              the sample window, acceptance order: keep the first event of a
              ticker; a later one within 5 trading days of a KEPT event is dropped.
* split       ``train`` if acceptance < 2022-01-01 ET else ``holdout``.
"""

from __future__ import annotations

import re
from datetime import date, datetime, time, timedelta
from typing import Iterable

import numpy as np
import pandas as pd

INITIAL_FORMS = frozenset({"SC 13D", "SCHEDULE 13D"})
AMEND_FORMS = frozenset({"SC 13D/A", "SCHEDULE 13D/A"})
FORMS_13D = INITIAL_FORMS | AMEND_FORMS

SAMPLE_START = date(2016, 1, 4)
SAMPLE_END = date(2026, 11, 24)  # inclusive
SPLIT_DATE = date(2022, 1, 1)
DEDUPE_TRADING_DAYS = 5
REPEAT_WINDOW_DAYS = 1095
REPEAT_MIN_SUBJECTS = 3
ENTRY_CUTOFF_MIN = 10  # acceptance must be strictly before close - 10 min

PRE_OPEN = time(4, 0)
AH_END = time(20, 0)

# Fixed, pre-registered Item 4 purpose keywords (case-insensitive).
PURPOSE_PATTERNS: dict[str, str] = {
    "strategic_alternative": r"strategic alternative",
    # word-bounded so "denominated" and "Nominating ... Committee" do not match
    # (fixed 2026-12-04, before the pre-registration and before any return).
    "nominate": r"\bnominat(?:e|es|ed|ion|ions)\b",
    "proxy": r"proxy (contest|fight|solicitation)|solicit\w* (of )?proxies",
    "board_seats": r"board representation|board seats?",
    "sale_of_company": r"(sale|sell) (of )?the (company|issuer)",
    "letter_to_board": (
        r"(letter|presentation) to the (board|company|issuer)"
        r"|(delivered|sent) (a|the) letter"
    ),
}
_PURPOSE_RX = {k: re.compile(v, re.I) for k, v in PURPOSE_PATTERNS.items()}


# ---------------------------------------------------------------------------
# Field helpers
# ---------------------------------------------------------------------------


def purpose_matches(text: str | None) -> list[str]:
    """Names of the ``PURPOSE_PATTERNS`` matching ``text`` (whitespace collapsed)."""
    if not text:
        return []
    s = " ".join(str(text).split())
    return [k for k, rx in _PURPOSE_RX.items() if rx.search(s)]


def stake_ge10(pct) -> bool:
    try:
        v = float(pct)
    except (TypeError, ValueError):
        return False
    return bool(np.isfinite(v) and v >= 10.0)


def split_of(acceptance_dt: datetime) -> str:
    return "train" if acceptance_dt.date() < SPLIT_DATE else "holdout"


def in_sample(acceptance_dt: datetime) -> bool:
    return SAMPLE_START <= acceptance_dt.date() <= SAMPLE_END


def filer_name_list(filer_names: Iterable[str], group_members: Iterable[str]) -> list:
    """FILED BY names then group members; blanks dropped, order kept, deduped."""
    out: list[str] = []
    seen: set[str] = set()
    for n in [*filer_names, *group_members]:
        n = " ".join(str(n or "").split())
        if n and n.upper() not in seen:
            seen.add(n.upper())
            out.append(n)
    return out


# ---------------------------------------------------------------------------
# Sessions
# ---------------------------------------------------------------------------


class SessionClassifier:
    """Session labels from tz-aware acceptance datetimes (XNYS calendar)."""

    def __init__(self, cal=None):
        if cal is None:
            from src.live.market_calendar import MarketCalendar

            cal = MarketCalendar(start=date(2012, 1, 1), end=date(2027, 12, 31))
        self.cal = cal
        self._day: dict[date, tuple | None] = {}

    def _bounds(self, d: date):
        if d not in self._day:
            if self.cal.is_trading_day(d):
                self._day[d] = (self.cal.session_open(d), self.cal.session_close(d))
            else:
                self._day[d] = None
        return self._day[d]

    def classify(self, acceptance_dt: datetime) -> tuple[str, bool, bool]:
        """(session, trading_day, rth_entry_ok) for one acceptance time."""
        from src.live.market_calendar import to_et

        et = to_et(acceptance_dt)
        b = self._bounds(et.date())
        if b is None:
            return "night", False, False
        open_, close = b
        t = et.time()
        if PRE_OPEN <= t and et < open_:
            sess = "pre"
        elif open_ <= et < close:
            sess = "rth"
        elif close <= et and t < AH_END:
            sess = "ah"
        else:
            sess = "night"
        entry_ok = open_ <= et < close - timedelta(minutes=ENTRY_CUTOFF_MIN)
        return sess, True, bool(entry_ok)


# ---------------------------------------------------------------------------
# Dedupe
# ---------------------------------------------------------------------------


def dedupe_keep(
    tickers: Iterable[str],
    acceptance: Iterable[datetime],
    trading_days_between,
    window: int = DEDUPE_TRADING_DAYS,
) -> np.ndarray:
    """Boolean keep mask. Events are processed in acceptance order (ties by
    input order); an event is dropped if a KEPT event of the same ticker lies
    within ``window`` trading days before it (same day counts as 0).

    ``trading_days_between(a, b)`` = number of sessions in (a, b] (dates).
    """
    tick = list(tickers)
    acc = list(acceptance)
    order = sorted(range(len(tick)), key=lambda i: (acc[i], i))
    keep = np.zeros(len(tick), dtype=bool)
    last_kept: dict[str, date] = {}
    for i in order:
        d = acc[i].date()
        prev = last_kept.get(tick[i])
        if prev is not None and trading_days_between(prev, d) <= window:
            continue
        keep[i] = True
        last_kept[tick[i]] = d
    return keep


# ---------------------------------------------------------------------------
# Repeat filer (index based)
# ---------------------------------------------------------------------------


def index_initial_pairs(index: pd.DataFrame, ticker_at) -> pd.DataFrame:
    """(accession, date_filed, subject_cik, filer_cik) for unambiguous initial
    13D accessions in the EDGAR index: exactly two CIK rows, exactly one of which
    has a PIT ticker on ``date_filed`` (that one is the subject)."""
    ix = index[index["form_type"].isin(INITIAL_FORMS)]
    rows = []
    for acc, g in ix.groupby("accession", sort=False):
        ciks = list(dict.fromkeys(int(c) for c in g["cik"]))
        if len(ciks) != 2:
            continue
        filed = g["date_filed"].iloc[0]
        has = [ticker_at(c, filed) is not None for c in ciks]
        if sum(has) != 1:
            continue
        subj = ciks[has.index(True)]
        filer = ciks[has.index(False)]
        rows.append((acc, filed, subj, filer))
    return pd.DataFrame(
        rows, columns=["accession", "date_filed", "subject_cik", "filer_cik"]
    )


class RepeatFiler:
    """``is_repeat(filer_ciks, day)``: some filer CIK was the non-subject CIK on
    initial 13Ds of >= 3 distinct subjects in [day - 1095 d, day)."""

    def __init__(self, pairs: pd.DataFrame):
        self._by: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        p = pairs.sort_values("date_filed")
        for filer, g in p.groupby("filer_cik", sort=False):
            self._by[int(filer)] = (
                pd.to_datetime(g["date_filed"]).to_numpy("datetime64[D]"),
                g["subject_cik"].to_numpy(np.int64),
            )

    def n_subjects(self, filer_cik: int, day) -> int:
        hit = self._by.get(int(filer_cik))
        if hit is None:
            return 0
        dates, subj = hit
        d = np.datetime64(pd.Timestamp(day).date(), "D")
        lo = np.searchsorted(dates, d - np.timedelta64(REPEAT_WINDOW_DAYS, "D"), "left")
        hi = np.searchsorted(dates, d, "left")
        return int(len(set(subj[lo:hi].tolist())))

    def is_repeat(self, filer_ciks: Iterable[int], day) -> bool:
        return any(
            self.n_subjects(c, day) >= REPEAT_MIN_SUBJECTS for c in filer_ciks if c
        )


# ---------------------------------------------------------------------------
# Parsed filings -> events
# ---------------------------------------------------------------------------


def parsed_record(rec: dict) -> dict:
    """Map an ``sec13d.parse_submission`` row to the parsed-filings schema."""
    filer_names = [n for n in (rec.get("filer_names") or "").split(";") if n]
    groups = [n for n in (rec.get("group_members") or "").split(";") if n]
    ciks = [int(c) for c in (rec.get("filer_ciks") or "").split(";") if c.isdigit()]
    form = (rec.get("submission_type") or "").strip().upper()
    item4 = rec.get("item4")
    return {
        "accession": rec.get("accession"),
        "form_type": form,
        "acceptance_dt": rec.get("acceptance_dt"),
        "filed_as_of": rec.get("filed_as_of"),
        "subject_cik": rec.get("subject_cik"),
        "subject_name": rec.get("subject_name"),
        "filer_ciks": ciks,
        "filer_names": filer_name_list(filer_names, groups),
        "n_filed_by": len(filer_names),
        "n_group_members": len(groups),
        "is_amendment": form in AMEND_FORMS,
        "amendment_no": rec.get("amendment_no"),
        "pct_class": rec.get("pct_max"),
        "pct_n": rec.get("pct_n", 0),
        "cusip": rec.get("cusip"),
        "item4_text": item4,
        "item4_present": bool(item4 and str(item4).strip()),
        "item4_heading": bool(rec.get("item4_heading")),
        "structured": bool(rec.get("structured")),
        "n_documents": rec.get("n_documents"),
        "header_ok": rec.get("acceptance_dt") is not None
        and rec.get("subject_cik") is not None,
    }


def build_events(
    parsed: pd.DataFrame,
    ticker_at,
    is_liquid,
    sessions: SessionClassifier,
    repeat: RepeatFiler,
    trading_days_between,
) -> pd.DataFrame:
    """Event table from parsed filings (13D forms only, header_ok rows).

    ``ticker_at(cik, day) -> PitTicker | None``; ``is_liquid(sym, day) -> bool``.
    Rows outside the sample window are kept with ``in_sample = False`` and never
    enter the dedupe or a hypothesis column.
    """
    from src.research.activists_13d import TIER_ORDER, is_activist

    df = parsed[parsed["form_type"].isin(FORMS_13D) & parsed["header_ok"]].copy()
    df = df.sort_values(["acceptance_dt", "accession"]).reset_index(drop=True)
    rec = []
    for r in df.itertuples(index=False):
        acc_dt = _py(r.acceptance_dt)
        day = acc_dt.date()
        hit = ticker_at(r.subject_cik, day)
        tick = hit.ticker if hit is not None else None
        liquid = bool(tick and is_liquid(tick, day))
        sess, tday, entry_ok = sessions.classify(acc_dt)
        names = list(r.filer_names)
        a_pri, canon, tier = is_activist(names, ("primary",))
        a_any = is_activist(names, TIER_ORDER)[0]
        kw = purpose_matches(r.item4_text)
        filed = (
            datetime.strptime(r.filed_as_of, "%Y%m%d").date()
            if isinstance(r.filed_as_of, str) and len(r.filed_as_of) == 8
            else day
        )
        rec.append(
            {
                "ticker": tick,
                "ticker_source": hit.source if hit is not None else None,
                "acceptance_date": day,
                "acceptance_sec_nonzero": acc_dt.second != 0,
                "liquid": liquid,
                "session": sess,
                "trading_day": tday,
                "rth_entry_ok": entry_ok,
                "activist_primary": bool(a_pri),
                "activist_any": bool(a_any),
                "activist_canonical": canon,
                "activist_tier": tier,
                "purpose_kw": bool(kw),
                "purpose_matched": ";".join(kw),
                "stake_ge10": stake_ge10(r.pct_class),
                "pct_nan": not _finite(r.pct_class),
                "repeat_filer": repeat.is_repeat(r.filer_ciks, filed),
                "in_sample": in_sample(acc_dt),
                "split": split_of(acc_dt),
            }
        )
    ev = pd.concat([df, pd.DataFrame(rec)], axis=1)
    ev["stream"] = np.where(ev["is_amendment"], "amendment", "initial")
    ev["eligible"] = ev["in_sample"] & ev["ticker"].notna() & ev["liquid"]
    ev["dedupe_keep"] = False
    for _, idx in ev[ev["eligible"]].groupby("stream").groups.items():
        sub = ev.loc[idx]
        keep = dedupe_keep(
            sub["ticker"], list(sub["acceptance_dt"]), trading_days_between
        )
        ev.loc[idx, "dedupe_keep"] = keep
    base = ev["eligible"] & ev["dedupe_keep"]
    init = base & (ev["stream"] == "initial")
    amend = base & (ev["stream"] == "amendment")
    ev["F0"] = init
    ev["F1"] = init & ev["activist_primary"]
    ev["F2"] = init & ev["purpose_kw"]
    ev["F3"] = init & ev["stake_ge10"]
    ev["F5"] = ev["F1"] & ev["purpose_kw"]
    ev["F4"] = amend & ev["activist_primary"] & ev["item4_present"] & ev["purpose_kw"]
    return ev


def _py(dt) -> datetime:
    """tz-aware ``datetime`` (ET) from a pandas Timestamp or datetime."""
    from src.live.market_calendar import to_et

    if hasattr(dt, "to_pydatetime"):
        dt = dt.to_pydatetime()
    return to_et(dt)


def _finite(x) -> bool:
    try:
        return bool(np.isfinite(float(x)))
    except (TypeError, ValueError):
        return False

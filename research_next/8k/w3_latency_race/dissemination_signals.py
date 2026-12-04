"""Signals of prior dissemination taken from the 8-K itself + acceptance-time clustering.

Signals per filing:
  pr_ref_date   : earliest date in a sentence that mentions a press release
                  ("On Nov. 20, 2026, the Company issued a press release ...",
                   "press release dated ...") - parsed from the main 8-K text
  dateline_date : first date in the first 400 characters of the EX-99 exhibit
                  (the wire dateline "CITY, State, Nov. 20, 2026 /PRNewswire/ --")
  wire          : wire-service marker in the first 1,500 characters of the exhibit
  wire_time     : an explicit clock time with an ET marker near the dateline
  stale         : min(pr_ref_date, dateline_date) < acceptance date (ET)
  acceptance clustering: minute-of-hour, distance to the last :00/:30, session.

Applies to the recent sample (events_recent.parquet via out/parsed_recent.parquet) and
to the historical samples of sibling workers w1_buyback / w2_departures (+ the
earnings-release subset of w1 as a historical control) - step 4.

Run from the repo root:  python research_next/8k/w3_latency_race/dissemination_signals.py
"""

from __future__ import annotations

import re
import sys
import warnings
from datetime import date, time
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from src.live.market_calendar import MarketCalendar  # noqa: E402

warnings.simplefilter("ignore", FutureWarning)
ET = ZoneInfo("America/New_York")
OUT = HERE / "out"

_MON = {
    "jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6, "jul": 7, "aug": 8,
    "sep": 9, "sept": 9, "oct": 10, "nov": 11, "dec": 12,
}
DATE_RE = re.compile(
    r"\b(Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|"
    r"Sep(?:t(?:ember)?)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?\s+(\d{1,2}),?\s+(\d{4})",
    re.I,
)
WIRES = {
    "BusinessWire": re.compile(r"business\s*wire", re.I),
    "PRNewswire": re.compile(r"pr\s*newswire|/CNW/|PRNewswire", re.I),
    "GlobeNewswire": re.compile(r"globe\s*newswire", re.I),
    "Accesswire": re.compile(r"access\s*wire|ACCESS Newswire", re.I),
    "Newsfile": re.compile(r"newsfile", re.I),
    "Other": re.compile(r"marketwired|EQS|NEWMEDIAWIRE|GLOBE NEWSWIRE|Investor Brand Network", re.I),
}
TIME_RE = re.compile(
    r"\b(\d{1,2}):(\d{2})\s*(a\.?m\.?|p\.?m\.?)\s*\(?(ET|EST|EDT|Eastern)", re.I
)
_D = DATE_RE.pattern
# A date tied to the act of issuing a press release (not a period-end date that happens
# to sit in the same sentence). Three phrasings; every variant is listed in README.
PR_REF_RES = [
    re.compile(r"\bOn\s+" + _D + r",?\s+[^.;]{0,200}?\b(issued|released|announced|published|"
               r"disseminated|distributed)\b[^.;]{0,120}?press release", re.I),
    re.compile(r"press release,?\s+(?:dated|issued on|released on|dated as of|issued|"
               r"disseminated on)\s+" + _D, re.I),
    re.compile(r"press release\s+(?:was\s+)?(?:issued|released|disseminated|published)"
               r"[^.;]{0,60}?\bon\s+" + _D, re.I),
]


def parse_date(m: re.Match, off: int = 0) -> date | None:
    """Date from the three DATE_RE groups starting at group index off+1."""
    try:
        mon = m.group(off + 1).lower().rstrip(".")
        mon = "sep" if mon.startswith("sep") else mon[:3]
        return date(int(m.group(off + 3)), _MON[mon], int(m.group(off + 2)))
    except (KeyError, ValueError, TypeError, IndexError):
        return None


def pr_ref_date(main: str) -> date | None:
    """Earliest press-release issue date stated in the 8-K body (None if not stated)."""
    best = None
    for rx in PR_REF_RES:
        for m in rx.finditer(main or ""):
            dm = DATE_RE.search(m.group(0))
            d = parse_date(dm) if dm else None
            if d and (best is None or d < best):
                best = d
    return best


def dateline(ex: str) -> tuple[date | None, str, str]:
    head = (ex or "")[:1500]
    wire = next((k for k, rx in WIRES.items() if rx.search(head)), "")
    m = DATE_RE.search(head[:400])
    d = parse_date(m) if m else None
    t = TIME_RE.search(head)
    wt = f"{t.group(1)}:{t.group(2)} {t.group(3)}" if t else ""
    return d, wire, wt


_CAL = None


def cal() -> MarketCalendar:
    global _CAL
    if _CAL is None:
        _CAL = MarketCalendar(start=date(2015, 1, 1), end=date(2027, 12, 31))
    return _CAL


def session_of(ts: pd.Timestamp) -> str:
    """PRE 04:00-09:30, RTH open-close, AH close-20:00, NIGHT 20:00-04:00 (ET), NT=non-trading day."""
    d = ts.date()
    c = cal()
    if not c.is_trading_day(d):
        return "NT"
    t = ts.timetz().replace(tzinfo=None)
    op = c.session_open(d).astimezone(ET).time()
    cl = c.session_close(d).astimezone(ET).time()
    if t < time(4, 0):
        return "NIGHT"
    if t < op:
        return "PRE"
    if t < cl:
        return "RTH"
    if t < time(20, 0):
        return "AH"
    return "NIGHT"


def add_signals(df: pd.DataFrame, main_col="main_text", ex_col="ex_text") -> pd.DataFrame:
    df = df.copy()
    acc = pd.to_datetime(df["accepted_et"].astype(str), utc=True).dt.tz_convert(ET)
    df["accepted_et"] = acc
    df["acc_date"] = acc.dt.date
    df["acc_hhmm"] = acc.dt.hour * 100 + acc.dt.minute
    df["acc_min_of_hour"] = acc.dt.minute
    df["min_after_halfhour"] = acc.dt.minute % 30 + acc.dt.second / 60
    df["session"] = [session_of(t) for t in acc]
    df["in_1600_1630"] = df.acc_hhmm.between(1600, 1629)
    df["in_0700_0930"] = df.acc_hhmm.between(700, 929)
    df["pr_ref_date"] = [pr_ref_date(t) for t in df[main_col].fillna("")]
    dl = [dateline(t) for t in df[ex_col].fillna("")]
    df["dateline_date"] = [x[0] for x in dl]
    df["wire"] = [x[1] for x in dl]
    df["wire_time"] = [x[2] for x in dl]
    df["mentions_pr"] = df[main_col].fillna("").str.contains("press release", case=False)
    first = [
        min([d for d in (a, b) if d is not None], default=None)
        for a, b in zip(df.pr_ref_date, df.dateline_date)
    ]
    df["pr_first_date"] = first
    # guard against far-past dates (e.g. an old program's announcement quoted in passing)
    lag = [(a - f).days if f is not None else np.nan for a, f in zip(df.acc_date, first)]
    df["pr_lag_days"] = lag
    # stale = press release issued 1..30 days before acceptance; > 30 days is a reference
    # to an older announcement (counted separately), < 0 = parse error / future date
    df["stale"] = [(1 <= x <= 30) if x == x else False for x in lag]
    df["stale_le7"] = [(1 <= x <= 7) if x == x else False for x in lag]
    df["old_pr_ref"] = [(x > 30) if x == x else False for x in lag]
    df["pr_same_day"] = [(x == 0) if x == x else False for x in lag]
    return df


def summarize(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    g = df.groupby(by)
    return pd.DataFrame(
        {
            "n": g.size(),
            "has_ex99": g.apply(lambda x: x.ex_text.fillna("").str.len().gt(0).mean()),
            "mentions_pr": g.mentions_pr.mean(),
            "wire_marker": g.apply(lambda x: (x.wire != "").mean()),
            "wire_time_stamp": g.apply(lambda x: (x.wire_time != "").mean()),
            "pr_date_found": g.apply(lambda x: x.pr_first_date.notna().mean()),
            "pr_same_day": g.pr_same_day.mean(),
            "stale_1to30d": g.stale.mean(),
            "old_pr_ref_gt30d": g.old_pr_ref.mean(),
            "stale_1to7d": g.stale_le7.mean(),
            "acc_1600_1629": g.in_1600_1630.mean(),
            "acc_0700_0929": g.in_0700_0930.mean(),
            "acc_le5min_after_00_30": g.apply(lambda x: (x.min_after_halfhour < 5).mean()),
            "acc_le15min_after_00_30": g.apply(lambda x: (x.min_after_halfhour < 15).mean()),
        }
    ).round(3)


def tod_hist(df: pd.DataFrame, by="group") -> pd.DataFrame:
    bins = [0, 400, 700, 800, 900, 930, 1000, 1200, 1400, 1600, 1615, 1630, 1700, 1800, 2000, 2400]
    labels = [
        "00-04", "04-07", "07-08", "08-09", "09-09:30", "09:30-10", "10-12", "12-14",
        "14-16", "16:00-16:15", "16:15-16:30", "16:30-17", "17-18",
        "18-20", "20-24",
    ]
    x = df.copy()
    x["tod"] = pd.cut(x.acc_hhmm, bins=bins, labels=labels, right=False)
    t = pd.crosstab(x.tod, x[by], normalize="columns").round(3)
    t.loc["n"] = x[by].value_counts()
    return t


# ------------------------------------------------------------------ historical samples
def historical() -> pd.DataFrame:
    w1 = pd.read_parquet(ROOT / "research_next/8k/w1_buyback/out/filings_raw.parquet")
    cls = pd.read_parquet(ROOT / "research_next/8k/w1_buyback/out/classified.parquet")
    keep = [c for c in ["adsh", "cls"] if c in cls.columns]
    w1 = w1.merge(cls[keep], on="adsh", how="left")
    w1["with_202"] = w1["items"].fillna("").str.contains("2.02", regex=False)
    # A: buyback authorisation as w1 classified it (NEW / INCREASE / ASR); with_202 flags
    # the ones announced inside an earnings release
    isa = w1["cls"].isin(["NEW", "INCREASE", "ASR"])
    a = w1[isa].copy()
    a["group"] = "A_buyback"
    # historical control: w1 earnings releases (Item 2.02 + EX-99) that only MENTION a
    # buyback (not an authorisation) - the closest thing to a random earnings 8-K we have
    c = w1[~isa & w1.with_202 & w1.ex_text.fillna("").str.len().gt(0)].copy()
    c["group"] = "C_earnings(w1 mention subset)"
    w2t = pd.read_parquet(ROOT / "research_next/8k/w2_departures/out/texts.parquet")
    w2c = pd.read_parquet(ROOT / "research_next/8k/w2_departures/out/classified_raw.parquet")
    b = w2t.merge(w2c, on="adsh", how="inner", suffixes=("", "_c"))
    b = b[b.role.isin(["CEO", "CFO"]) & b["type"].isin(["abrupt_resignation", "planned", "termination"])].copy()
    b["accepted_et"] = pd.to_datetime(b.accepted_et).dt.tz_localize(ET)  # naive ET in w2
    b = b.rename(columns={"sec502": "main_text", "ex99": "ex_text"})
    b["group"] = "B_departure"
    b["with_202"] = b["items"].fillna("").str.contains("2.02", regex=False)
    cols = ["adsh", "ticker", "accepted_et", "items", "group", "with_202", "main_text", "ex_text", "file_date"]
    parts = [a[cols], b[cols], c[cols]]
    hc_p = OUT / "hist_control_raw.parquet"
    if hc_p.exists():  # random Item 2.02 earnings 8-Ks on random days (build_recent hist_control)
        r = pd.read_parquet(hc_p)
        r = r[(r.ex_text.fillna("").str.len() > 0) & r.accepted_et.notna()].copy()
        r["accepted_et"] = pd.to_datetime(r.accepted_et.astype(str), utc=True).dt.tz_convert(ET)
        r["group"] = "C_earnings"
        r["with_202"] = True
        parts.append(r[cols])
    h = pd.concat(parts, ignore_index=True)
    h = h[pd.to_datetime(h.file_date) < "2026-11-03"]  # keep the recent month out
    return h


def main_hist() -> None:
    h = add_signals(historical())
    yr = pd.to_datetime(h.file_date).dt.year
    h["period"] = np.where(yr <= 2024, "hist 2018-2024", "hist 2025-2026-10")
    keep = [c for c in h.columns if c not in ("main_text", "ex_text")]
    h["has_ex"] = h.ex_text.fillna("").str.len() > 0
    h[keep + ["has_ex"]].to_parquet(OUT / "signals_hist.parquet")
    print(summarize(h, ["group"]).T)
    print(summarize(h, ["group", "period"]).T)
    print(tod_hist(h))


def main() -> None:
    rec = pd.read_parquet(OUT / "parsed_recent.parquet")
    rec = rec[rec.group.notna()]
    rec = add_signals(rec)
    rec["period"] = "recent 2026-11-03..12-03"
    keep = [c for c in rec.columns if c not in ("main_text", "ex_text")]
    rec[keep].to_parquet(OUT / "signals_recent.parquet")
    print(summarize(rec, ["group"]).T)
    print(tod_hist(rec))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "hist":
        main_hist()
    else:
        main()

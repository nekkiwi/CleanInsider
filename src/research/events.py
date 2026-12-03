"""R2: point-in-time event construction from row-level OpenInsider data.

Every quantity attached to an event is computable at the event's acceptance time:
  * cluster = distinct insiders (by insider CIK) with purchase filings for the same
    ticker accepted in [t - 30 calendar days, t]  (only filings accepted <= t);
  * liquidity = last raw close and 20-day median dollar volume from daily bars dated
    strictly BEFORE the acceptance calendar date.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

ET = "America/New_York"

# Word-boundary role regexes (v1 used bare substrings: 'vp' hit 'svp'-free words,
# 'dir' hit e.g. 'indirect'; 'cfo' could hit nothing else but keep boundaries).
CEO_RE = re.compile(r"(?<![a-z])ceo(?![a-z])|chief executive|principal executive", re.I)
CFO_RE = re.compile(r"(?<![a-z])cfo(?![a-z])|chief financial|principal financial", re.I)
PRES_RE = re.compile(r"(?<![a-z])pres(?:ident)?(?![a-z])", re.I)
VICE_RE = re.compile(r"vice\s*pres|(?<![a-z])[es]?vp(?![a-z])", re.I)
DIR_RE = re.compile(r"(?<![a-z])dir(?:ector)?(?![a-z])", re.I)
TEN_RE = re.compile(r"10%|ten percent", re.I)


def role_flags(title: pd.Series) -> pd.DataFrame:
    t = title.fillna("").astype(str)
    vice = t.str.contains(VICE_RE)
    return pd.DataFrame(
        {
            "is_ceo": t.str.contains(CEO_RE),
            "is_cfo": t.str.contains(CFO_RE),
            # 'President' but not only as part of 'Vice President'
            "is_pres": t.str.replace(VICE_RE, "", regex=True).str.contains(PRES_RE),
            "is_vp": vice,
            "is_dir": t.str.contains(DIR_RE),
            "is_10pct": t.str.contains(TEN_RE),
        },
        index=title.index,
    )


def session_of(ts: pd.Series, trading_days: set) -> pd.Series:
    """pre (<09:30) / rth / ah (16-20) / late (>=20) / nontrading."""
    from src.research.backtest_v2 import EARLY_CLOSES

    mins = ts.dt.hour * 60 + ts.dt.minute
    days = ts.dt.tz_localize(None).dt.normalize()
    cmin = np.where(days.isin(EARLY_CLOSES), 780, 960)
    lab = np.select(
        [mins < 570, mins < cmin, mins < 1200], ["pre", "rth", "ah"], default="late"
    )
    lab = pd.Series(lab, index=ts.index)
    nd = ~ts.dt.tz_localize(None).dt.normalize().isin(trading_days)
    lab[nd] = "nontrading"
    return lab


def build_filings(rows: pd.DataFrame) -> pd.DataFrame:
    """One record per (accession, insider) filing; roles OR-ed over its rows."""
    df = rows.dropna(subset=["acceptance_dt", "ticker"]).copy()
    df = df[df["ticker"].str.fullmatch(r"[A-Z][A-Z0-9.]{0,9}")]
    df = df.join(role_flags(df["title"]))
    df["insider_key"] = df["insider_cik"].fillna(df["insider_name"].str.upper())
    df["filing_key"] = df["accession"].fillna(
        df["acceptance_dt"].astype(str) + "|" + df["ticker"]
    )
    agg = {
        "acceptance_dt": "min",
        "trade_date": "min",
        "company": "first",
        "insider_name": "first",
        "title": "first",
        "price": "median",
        "qty": "sum",
        "value": "sum",
        "delta_own_pct": "max",
        "is_ceo": "max",
        "is_cfo": "max",
        "is_pres": "max",
        "is_vp": "max",
        "is_dir": "max",
        "is_10pct": "max",
        "sec_url": "first",
        "x_flags": lambda x: "".join(sorted(set("".join(x.fillna(""))))),
    }
    f = df.groupby(["filing_key", "ticker", "insider_key"], as_index=False).agg(agg)
    f = f.rename(columns={"filing_key": "accession"})
    f["ceo_cfo"] = f["is_ceo"] | f["is_cfo"]
    return f.sort_values("acceptance_dt").reset_index(drop=True)


def add_cluster(f: pd.DataFrame, window_days: int = 30) -> pd.DataFrame:
    """Distinct insiders for the ticker with acceptance in [t-window, t]."""
    f = f.sort_values(["ticker", "acceptance_dt"]).reset_index(drop=True)
    out = np.zeros(len(f), dtype=int)
    w = pd.Timedelta(days=window_days)
    for _, idx in f.groupby("ticker").indices.items():
        ts = f["acceptance_dt"].values[idx]
        ins = f["insider_key"].values[idx]
        lo = 0
        for j in range(len(idx)):
            while ts[lo] < ts[j] - w.to_timedelta64():
                lo += 1
            # all filings with acceptance <= ts[j] (ties included: same second)
            hi = j
            while hi + 1 < len(idx) and ts[hi + 1] == ts[j]:
                hi += 1
            out[idx[j]] = len(set(ins[lo:hi + 1]))
    f["cluster"] = out
    return f.sort_values("acceptance_dt").reset_index(drop=True)


def dedupe_trading_days(ev: pd.DataFrame, td_index: pd.Series, gap: int = 5) -> pd.DataFrame:
    """Keep an event only if no KEPT event for the same ticker occurred within the
    previous `gap` trading days. `td_index` = trading-day ordinal of each event."""
    ev = ev.assign(_td=td_index.values).sort_values("acceptance_dt")
    keep = np.zeros(len(ev), dtype=bool)
    last: dict[str, int] = {}
    for i, (tk, td) in enumerate(zip(ev["ticker"].values, ev["_td"].values)):
        if tk not in last or td - last[tk] >= gap:
            keep[i] = True
            last[tk] = td
    return ev[keep].drop(columns="_td")

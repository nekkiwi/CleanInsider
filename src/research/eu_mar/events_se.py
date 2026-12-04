"""Pre-registered Swedish PDMR purchase events (docs/PREREG_EU_MAR.md, section 2).

Pure logic only (no network): row filters, event aggregation, the XSTO time
split (intraday vs out-of-hours), the issuer cooldown, and the universe / data
guards computed from a daily bar frame. Prices come from
:mod:`src.research.eu_mar.prices`; returns and statistics from
:mod:`src.research.eu_mar.study`.

Personal names never leave this module's inputs: events carry counts only.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

TZ = "Europe/Stockholm"

# --- fixed parameters (PREREG section 2) ----------------------------------------
PUB_START = date(2016, 7, 4)
PUB_END = date(2026, 11, 25)  # inclusive, Stockholm publication date
MIN_EVENT_VALUE = 100_000.0  # SEK, sum of volume x price per event
COOLDOWN_SESSIONS = 5
UNIVERSE_WINDOW = 20  # sessions strictly before the publication date
UNIVERSE_MIN_VALID = 15
UNIVERSE_MIN_TURNOVER = 10e6  # SEK, median raw close x volume
UNIVERSE_MIN_PRICE = 2.0  # SEK, last raw close
GUARD_RATIO = (0.5, 2.0)  # last raw close / insider VWAP
LAST_MINUTES = 10  # the final 10 minutes of a session count as out-of-hours

# "venue is a trading venue (not Utanför handelsplats)". Besides the explicit
# off-venue label, labels that state OTC / off-exchange / no market are not
# trading venues either (conservative reading, see the report's deviations).
OFF_VENUE_RE = re.compile(
    r"utanf.r\s+handelsplats|^otc\b|\botc\s+market|other\s+otc|off[- ]exchange"
    r"|no\s+market|\bnasd\s+otc\b|otc\s+pink|otc\s+markets",
    re.I,
)
MAIN_MARKET_RE = re.compile(
    r"^(nasdaq stockholm ab|omx nordic exchange stockholm)", re.I
)
FIRST_NORTH_RE = re.compile(r"^first north sweden", re.I)


# --- rows -------------------------------------------------------------------------
def is_trading_venue(venue: pd.Series) -> pd.Series:
    v = venue.fillna("").astype(str).str.strip()
    return (v != "") & ~v.str.contains(OFF_VENUE_RE)


def market_segment(venue: object) -> str:
    v = (
        ""
        if venue is None or (isinstance(venue, float) and venue != venue)
        else str(venue)
    )
    if MAIN_MARKET_RE.search(v.strip()):
        return "main"
    if FIRST_NORTH_RE.search(v.strip()):
        return "first_north"
    return "other"


ROW_FILTERS = (
    "in publication window",
    "nature Förvärv",
    "instrument is a share",
    "not linked to a share programme",
    "trading venue (not off-venue)",
    "currency SEK",
    "volume unit Antal (shares)",
    "CEO or CFO",
)


def filter_rows(pit: pd.DataFrame) -> tuple[pd.DataFrame, list[tuple[str, int]]]:
    """Apply the section-2 row filters in order; return rows + funnel counts.

    ``pit`` must already be the loader's point-in-time frame
    (:func:`src.research.eu_mar.fi_se.point_in_time`).
    """
    d = pit["published_at"].dt.tz_convert(TZ).dt.date
    masks = [
        (d >= PUB_START) & (d <= PUB_END),
        pit["nature"] == "BUY",
        pit["is_share"].astype(bool),
        ~pit["share_program_linked"].astype(bool),
        is_trading_venue(pit["venue"]),
        pit["currency"].fillna("").str.upper() == "SEK",
        # value = volume x price needs volume in shares (``Belopp`` = an amount)
        pit["volume_unit"].fillna("").str.lower() == "antal",
        pit["is_ceo"].astype(bool) | pit["is_cfo"].astype(bool),
    ]
    funnel = [("point-in-time rows", len(pit))]
    m = pd.Series(True, index=pit.index)
    for name, mk in zip(ROW_FILTERS, masks):
        m &= mk.fillna(False).astype(bool)
        funnel.append((name, int(m.sum())))
    rows = pit.loc[m].copy()
    rows = rows.loc[rows["volume"].notna() & rows["price"].notna()]
    rows = rows.loc[(rows["volume"] > 0) & (rows["price"] > 0)]
    funnel.append(("volume and price present, > 0", len(rows)))
    return rows, funnel


def aggregate_events(rows: pd.DataFrame) -> pd.DataFrame:
    """One event = all qualifying rows of one ISIN with the same publication
    timestamp (to the second). No names are carried over."""
    r = rows.assign(_v=rows["volume"] * rows["price"])
    g = r.groupby(["isin", "published_at"], sort=True)
    ev = g.agg(
        issuer=("issuer", "first"),
        value=("_v", "sum"),
        volume=("volume", "sum"),
        n_rows=("_v", "size"),
        n_pdmr=("pdmr", "nunique"),
        any_ceo=("is_ceo", "any"),
        any_cfo=("is_cfo", "any"),
        all_related=("is_related_party", "all"),
        any_related=("is_related_party", "any"),
        venue=("venue", lambda s: s.mode().iat[0] if len(s.mode()) else s.iat[0]),
    ).reset_index()
    ev["vwap"] = ev["value"] / ev["volume"]
    ev["segment"] = ev["venue"].map(market_segment)
    ev["published_at"] = ev["published_at"].dt.tz_convert(TZ)
    return ev


# --- XSTO sessions ------------------------------------------------------------------
@dataclass(frozen=True)
class Sessions:
    """XSTO session table: ``dates`` (tz-naive midnight), local ``opens`` and
    ``closes`` (tz Europe/Stockholm), positional session indices."""

    dates: pd.DatetimeIndex
    opens: pd.DatetimeIndex
    closes: pd.DatetimeIndex

    @classmethod
    def xsto(cls, start: str = "2015-01-01", end: str | None = None) -> "Sessions":
        import exchange_calendars as xc

        cal = xc.get_calendar("XSTO", start=start, end=end)
        s = cal.schedule
        return cls.from_schedule(s)

    @classmethod
    def from_schedule(cls, s: pd.DataFrame) -> "Sessions":
        dates = pd.DatetimeIndex(pd.to_datetime(s.index).tz_localize(None)).normalize()
        opens = pd.DatetimeIndex(s["open"]).tz_convert(TZ)
        closes = pd.DatetimeIndex(s["close"]).tz_convert(TZ)
        return cls(dates, opens, closes)

    def __len__(self) -> int:
        return len(self.dates)

    def index_of(self, d) -> int:
        """Exact session index of date ``d`` (KeyError if not a session)."""
        return int(self.dates.get_loc(pd.Timestamp(d).normalize()))

    def last_before(self, d) -> int:
        """Index of the last session strictly before calendar date ``d``."""
        return int(self.dates.searchsorted(pd.Timestamp(d).normalize(), "left")) - 1


def classify_timing(pub: pd.Series, ses: Sessions) -> pd.DataFrame:
    """Time split (PREREG 2.8) by publication time and the XSTO session of that
    date. Returns columns ``timing`` ('intraday'/'ooh'), ``t0`` (session index
    of the publication session, intraday only, else -1), ``entry_idx`` (T0 for
    intraday, T1 = first session whose open is after publication for OOH) and
    ``pub_date`` (local calendar date, tz-naive).
    """
    loc = pd.DatetimeIndex(pub).tz_convert(TZ)
    pdate = loc.tz_localize(None).normalize()
    pos = ses.dates.searchsorted(pdate, "left")
    pos_c = np.minimum(pos, len(ses) - 1)
    is_session = (pos < len(ses)) & (ses.dates[pos_c] == pdate)
    opens = ses.opens[pos_c]
    closes = ses.closes[pos_c]
    cutoff = closes - pd.Timedelta(minutes=LAST_MINUTES)
    intraday = is_session & (loc >= opens) & (loc < cutoff)
    before_open = is_session & (loc < opens)
    # OOH: before the open of a session -> that session; otherwise the next one.
    entry = np.where(intraday | before_open, pos, np.where(is_session, pos + 1, pos))
    return pd.DataFrame(
        {
            "timing": np.where(intraday, "intraday", "ooh"),
            "t0": np.where(intraday, pos, -1),
            "entry_idx": entry.astype(int),
            "pub_date": pdate,
        },
        index=pub.index,
    )


def apply_cooldown(ev: pd.DataFrame, n: int = COOLDOWN_SESSIONS) -> pd.Series:
    """Keep-mask for the issuer cooldown (PREREG 2.5): per ISIN, an event whose
    entry session is within ``n`` sessions after (or equal to) the entry session
    of ANY earlier qualifying event, traded or not, is dropped.

    Because entry sessions are non-decreasing in publication time, comparing with
    the immediately preceding event of the same ISIN is sufficient.
    """
    o = ev.sort_values(["isin", "published_at"], kind="stable")
    prev = o.groupby("isin")["entry_idx"].shift(1)
    drop = prev.notna() & (o["entry_idx"] - prev <= n)
    return (~drop).reindex(ev.index)


# --- price-derived universe and guards ---------------------------------------------
def raw_close(daily: pd.DataFrame) -> pd.Series:
    """Un-split the yfinance ``Close`` (split-adjusted, not dividend-adjusted).

    Raw close on day d = Close_d x product of split ratios with ex-date > d
    (ratio = new/old shares as in yfinance ``Stock Splits``; 0.2 = 1:5 reverse).
    """
    sp = daily.get("Stock Splits", pd.Series(0.0, index=daily.index)).fillna(0.0)
    ratio = sp.where(sp > 0, 1.0)
    # product of ratios strictly after each row
    after = ratio[::-1].cumprod()[::-1].shift(-1, fill_value=1.0)
    return daily["Close"] * after


def pre_event_stats(daily: pd.DataFrame, pub_date, ses: Sessions) -> dict:
    """Universe inputs from daily bars strictly before ``pub_date``.

    ``daily`` is indexed by tz-naive session date with Close / Volume /
    raw_close columns. Turnover = Close x Volume (split-invariant, equals raw
    close x raw volume). A session is *valid* if its bar exists with a close and a
    volume; zero-volume sessions are valid with turnover 0 (conservative).
    """
    last = ses.last_before(pub_date)
    if last < 0:
        return {"n_valid": 0, "median_turnover": np.nan, "last_raw_close": np.nan}
    win = ses.dates[max(0, last - UNIVERSE_WINDOW + 1) : last + 1]
    b = daily.reindex(win)
    valid = b["Close"].notna() & b["Volume"].notna()
    turn = (b["Close"] * b["Volume"])[valid]
    before = daily.loc[daily.index < pd.Timestamp(pub_date).normalize()]
    before = before.loc[before["Close"].notna()]
    lrc = float(before["raw_close"].iat[-1]) if len(before) else np.nan
    return {
        "n_valid": int(valid.sum()),
        "median_turnover": float(turn.median()) if len(turn) else np.nan,
        "last_raw_close": lrc,
    }


def in_universe(stats: dict, min_turnover: float = UNIVERSE_MIN_TURNOVER) -> bool:
    return (
        stats["n_valid"] >= UNIVERSE_MIN_VALID
        and stats["median_turnover"] >= min_turnover
        and stats["last_raw_close"] >= UNIVERSE_MIN_PRICE
    )


def price_guard_ok(last_raw_close: float, vwap: float) -> bool:
    if not (np.isfinite(last_raw_close) and np.isfinite(vwap)) or vwap <= 0:
        return False
    r = last_raw_close / vwap
    return GUARD_RATIO[0] <= r <= GUARD_RATIO[1]


def adjustment_artifact(daily: pd.DataFrame, d0, d1) -> bool:
    """True if any day in [d0, d1] has |adjusted log-return| > 0.4 while |raw
    log-return| < 0.1 (PREREG 2.7). Returns are close-to-close vs the previous
    available bar; adjusted = ``Adj Close``, raw = :func:`raw_close`."""
    adj = np.log(daily["Adj Close"]).diff()
    raw = np.log(daily["raw_close"]).diff()
    m = (daily.index >= pd.Timestamp(d0)) & (daily.index <= pd.Timestamp(d1))
    bad = (adj[m].abs() > 0.4) & (raw[m].abs() < 0.1)
    return bool(bad.any())

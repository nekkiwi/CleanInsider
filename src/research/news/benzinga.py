"""Benzinga headline archive (Kaggle "Massive Stock News Analysis DB", HF mirror).

The raw sample has one row per (headline, ticker): ``published_utc`` (tz UTC),
``stock``, ``title``; minute precision for most rows. A multi-ticker roundup
("12 Stocks Moving In Thursday's Pre-Market Session") appears once per ticker with
the same title and stamp, so syndication is detected by counting the distinct
tickers that carry the same normalised title within +-30 minutes.

The archive is untrusted text: it is only parsed as data, never evaluated.

Coverage: the Kaggle dump caps rows per ticker (~3.3k, most recent kept), so a
heavily covered ticker only "starts" late. An event can only be judged "no prior
news" when the ticker's first headline lies at least one look-back window before
the event (see :func:`prior_news`); otherwise the answer is NaN (not covered).
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

from src.research.news.paths import data_root, news_dir

ET = "America/New_York"
SYNDICATION_WINDOW = pd.Timedelta(minutes=30)

RAW_PATH = "research_news/samples/benzinga_kaggle/benzinga_timed_headlines.parquet"  # relative to data_root()

# Roundup / market-wrap templates that can survive with a single ticker (the
# per-ticker cap drops the other tickers' rows). Matched on ``title_norm``.
ROUNDUP_RE = re.compile(
    r"\b(?:"
    r"stocks (?:that hit|which set|to watch|hitting|moving in|making)\b"
    r"|biggest (?:movers|mid ?day|price target|gainers|losers)"
    r"|(?:mid ?day|pre ?market|after ?hours|morning|afternoon) "
    r"(?:gainers|losers|movers)"
    r"|top (?:upgrades|downgrades|initiations|pre ?market|\d+ )"
    r"|benzinga s (?:top|volume movers|m a chatter)"
    r"|benzinga pro"
    r"|market update"
    r"|earnings scheduled for"
    r"|earnings expectations for the week"
    r"|the market in \d+ minutes"
    r"|a peek into the markets"
    r"|\d+ week (?:highs|lows)"
    r"|movers from"
    r")"
)


def normalize_title(s: pd.Series) -> pd.Series:
    """NFKC, lower case, non-alphanumerics -> single spaces, stripped."""
    s = s.fillna("").astype(str).map(lambda x: unicodedata.normalize("NFKC", x))
    return s.str.lower().str.replace(r"[^a-z0-9]+", " ", regex=True).str.strip()


def _syndication_counts(
    title_norm: pd.Series, t: pd.Series, ticker: pd.Series, window: pd.Timedelta
) -> np.ndarray:
    """Distinct tickers with the same ``title_norm`` stamped within +-window."""
    out = np.ones(len(title_norm), dtype=np.int64)
    pos = pd.Series(np.arange(len(title_norm)), index=title_norm.index)
    w = np.int64(window.value)
    tv = t.dt.tz_convert("UTC").to_numpy(dtype="datetime64[ns]").astype(np.int64)
    tk = ticker.to_numpy()
    dup = title_norm.duplicated(keep=False).to_numpy()
    if not dup.any():
        return out
    sub = pd.DataFrame(
        {"tn": title_norm.to_numpy()[dup], "i": pos.to_numpy()[dup]}
    ).sort_values(["tn", "i"])
    for _, g in sub.groupby("tn", sort=False):
        idx = g["i"].to_numpy()
        order = np.argsort(tv[idx], kind="stable")
        idx = idx[order]
        ts = tv[idx]
        if ts[-1] - ts[0] <= w:  # whole group inside one window
            out[idx] = len(set(tk[idx]))
            continue
        lo = np.searchsorted(ts, ts - w, side="left")
        hi = np.searchsorted(ts, ts + w, side="right")
        for j, (a, b) in enumerate(zip(lo, hi, strict=True)):
            out[idx[j]] = len(set(tk[idx[a:b]]))
    return out


def clean_benzinga(raw: pd.DataFrame) -> pd.DataFrame:
    """Raw (published_utc, stock, title) -> clean frame.

    Columns: published_utc, published_et, ticker, title, title_norm,
    n_tickers_same_title_30min, is_roundup. Rows without ticker/title/stamp and
    exact (ticker, title_norm, stamp) duplicates are dropped. ``is_roundup`` is
    True when >= 2 tickers carry the same title within +-30 min or the title
    matches a roundup template (:data:`ROUNDUP_RE`).
    """
    df = raw.rename(columns={"stock": "ticker"})[["published_utc", "ticker", "title"]]
    df = df.dropna(subset=["published_utc", "ticker", "title"]).copy()
    df["published_utc"] = pd.to_datetime(df["published_utc"], utc=True)
    df["ticker"] = df["ticker"].astype(str).str.strip().str.upper()
    df["title"] = df["title"].astype(str).str.strip()
    df = df[(df["ticker"] != "") & (df["title"] != "")]
    df["title_norm"] = normalize_title(df["title"])
    df = df.drop_duplicates(["ticker", "title_norm", "published_utc"])
    df = df.sort_values(["published_utc", "ticker"], kind="stable").reset_index(
        drop=True
    )
    df["published_et"] = df["published_utc"].dt.tz_convert(ET)
    df["n_tickers_same_title_30min"] = _syndication_counts(
        df["title_norm"], df["published_utc"], df["ticker"], SYNDICATION_WINDOW
    )
    tmpl = df["title_norm"].str.contains(ROUNDUP_RE, regex=True)
    df["is_roundup"] = (df["n_tickers_same_title_30min"] >= 2) | tmpl
    cols = [
        "published_utc",
        "published_et",
        "ticker",
        "title",
        "title_norm",
        "n_tickers_same_title_30min",
        "is_roundup",
    ]
    return df[cols]


def clean_path() -> Path:
    p = news_dir() / "benzinga"
    p.mkdir(parents=True, exist_ok=True)
    return p / "benzinga_clean.parquet"


def load_benzinga(rebuild: bool = False) -> pd.DataFrame:
    """Clean Benzinga frame, cached under ``news_dir()/benzinga/``."""
    fp = clean_path()
    if fp.exists() and not rebuild:
        df = pd.read_parquet(fp)
        df["published_et"] = df["published_utc"].dt.tz_convert(ET)
        return df
    df = clean_benzinga(pd.read_parquet(data_root() / RAW_PATH))
    df.drop(columns=["published_et"]).to_parquet(fp, index=False)
    return df


def coverage_table(news: pd.DataFrame) -> pd.DataFrame:
    """Per ticker: coverage_start (first headline), last headline, n headlines."""
    g = news.groupby("ticker")["published_utc"]
    return pd.DataFrame(
        {"coverage_start": g.min(), "last_headline": g.max(), "n_headlines": g.size()}
    )


def prior_news(
    events: pd.DataFrame,
    news: pd.DataFrame,
    hours: float,
    *,
    coverage: pd.DataFrame | None = None,
    data_end: pd.Timestamp | None = None,
    include_same_minute: bool = False,
    time_col: str = "acceptance_dt",
    ticker_col: str = "ticker",
) -> pd.DataFrame:
    """Headlines on the event's ticker in the look-back window before acceptance.

    Window rule (``a`` = acceptance, ``h`` = ``hours``): a headline stamped ``p``
    counts iff ``a - h < p < c``. The upper cutoff ``c`` is strict -- a headline
    stamped exactly at ``a`` never counts. With ``include_same_minute=False``
    (default, point-in-time safe) ``c = floor_minute(a)``: Benzinga stamps are
    mostly minute-floored, so a headline stamped in the acceptance minute may have
    been published after ``a`` and is excluded. With ``True``, ``c = a``.

    Coverage: the answer is NaN unless the ticker has a ``coverage_start`` with
    ``a >= coverage_start + h`` and ``a <= data_end`` (default: last stamp in
    ``coverage``'s source, i.e. the archive end). Pass ``coverage`` computed on the
    full archive when ``news`` is a filtered subset (e.g. non-roundups only).

    Returns a frame on ``events.index``: ``n_prior`` (float, NaN = not covered)
    and ``has_prior`` (nullable boolean).
    """
    w = pd.Timedelta(hours=hours)
    if coverage is None:
        coverage = coverage_table(news)
    if data_end is None:
        data_end = coverage["last_headline"].max()
    ev_t = pd.to_datetime(events[time_col]).dt.tz_convert("UTC")
    cut = ev_t if include_same_minute else ev_t.dt.floor("min")
    start = events[ticker_col].map(coverage["coverage_start"])
    covered = start.notna() & (ev_t >= start + w) & (ev_t <= data_end)

    n = pd.Series(np.nan, index=events.index, dtype=float)
    by = {
        k: np.sort(g.to_numpy(dtype="datetime64[ns]"))
        for k, g in news["published_utc"].dt.tz_convert("UTC").groupby(news["ticker"])
    }
    wv = np.timedelta64(int(w.value), "ns")
    for tk, idx in (
        events.index[covered.to_numpy()]
        .groupby(events.loc[covered, ticker_col])
        .items()
    ):
        arr = by.get(tk)
        a = ev_t.loc[idx].to_numpy(dtype="datetime64[ns]")
        c = cut.loc[idx].to_numpy(dtype="datetime64[ns]")
        if arr is None:
            n.loc[idx] = 0.0
            continue
        hi = np.searchsorted(arr, c, side="left")  # p < c
        lo = np.searchsorted(arr, a - wv, side="right")  # p > a - h
        n.loc[idx] = np.maximum(hi - lo, 0).astype(float)
    has = (n > 0).astype("boolean")
    has[n.isna()] = pd.NA
    return pd.DataFrame({"n_prior": n, "has_prior": has})

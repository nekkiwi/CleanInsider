"""Point-in-time issuer CIK -> ticker mapping.

Observations come from insider filings, which carry the issuer CIK and the issuer
trading symbol as reported at filing time:

  * SEC DERA Form 3/4/5 data sets, P/S rows (``form345_ps.parquet``): ISSUERCIK,
    ISSUERTRADINGSYMBOL, FILING_DATE (2013Q1+, free-text symbol, normalised here).
  * OpenInsider purchase rows (``openinsider_rows.parquet``): ``path_cik`` (the
    EDGAR archive path CIK, verified == ISSUERCIK on every accession shared with
    DERA), ``ticker``, ``acceptance_dt`` (ET).

An observation is (cik, ticker, date, source); ``date`` is the DERA filing date or
the ET acceptance date. ``TickerPIT.ticker_at(cik, day)`` uses only observations
dated STRICTLY before ``day`` and at most ``lookback_days`` old.

Tickers follow Alpaca's class-share convention (``BRK.B``: dot + class letter).
Source paths resolve under ``$CLEANINSIDER_DATA`` (default ``data``).
"""

from __future__ import annotations

import os
import re
from typing import NamedTuple

import numpy as np
import pandas as pd

from src.research.bars13d import D13_DIR, DATA_ROOT

ET = "America/New_York"
FORM345_PATH = os.path.join(DATA_ROOT, "research", "hyp", "form345_ps.parquet")
OI_PATH = os.path.join(DATA_ROOT, "raw", "openinsider_rows.parquet")
OBS_CACHE = os.path.join(D13_DIR, "ticker_pit_obs.parquet")
DEFAULT_LOOKBACK = 730

TICKER_RE = re.compile(r"^[A-Z]{1,5}(\.[A-Z]{1,2})?$")
_EXCHANGES = {
    "NYSE",
    "NASDAQ",
    "NASDAQGS",
    "NASDAQGM",
    "NASDAQCM",
    "NASDAQNM",
    "NASDAQSC",
    "NMS",
    "NGS",
    "AMEX",
    "NYSEAMERICAN",
    "NYSEMKT",
    "NYSEARCA",
    "ARCA",
    "OTC",
    "OTCBB",
    "OTCQB",
    "OTCQX",
    "OTCMKTS",
    "PINK",
    "CBOE",
    "BATS",
}
_BAD = _EXCHANGES | {
    "NONE",
    "NULL",
    "NA",
    "N.A",
    "TBD",
    "PVT",
    "PRIVATE",
    "INC",
    "CORP",
    "LTD",
    "LLC",
    "XXX",
    "XXXX",
    "XXXXX",
}
_OTC_SUFFIX = re.compile(r"\.(OB|PK|OTC|OTCBB|OTCQB|OTCQX|PINK)$")


def normalize_ticker(raw) -> str | None:
    """Free-text issuer symbol -> Alpaca-style ticker, or None if unusable.

    Exchange prefixes ("NYSE: CO", "(NASDAQ:FBC)") are dropped, foreign listings
    ("OV6:GR") rejected, multi-class lists ("LEN, LEN.B", "Z AND ZG", "MOGA/MOGB")
    reduced to the first symbol, class suffixes ("BRK-B", "BRK/B", "BF B") mapped
    to "BRK.B", OTC suffixes (".OB", ".PK") and trailing dots stripped.
    """
    if raw is None or (isinstance(raw, float) and np.isnan(raw)):
        return None
    s = re.sub(r"\s+", " ", str(raw).upper()).strip().strip("()[]\"' ")
    if not s:
        return None
    if ":" in s:
        left, right = (p.strip() for p in s.split(":", 1))
        if left.replace(" ", "").strip("(") not in _EXCHANGES:
            return None
        s = right.strip("()[]\"' ")
    s = re.sub(r"\s+AND\s+|[,;&|_]", ",", s)
    tok = s.split(",")[0].strip()
    if "/" in tok:
        a, b = (p.strip() for p in tok.split("/", 1))
        # "BRK/B" -> BRK.B; "NRCIA/B" (5-letter base) and "MOGA/MOGB" -> first
        tok = f"{a}.{b}" if re.fullmatch(r"[A-Z]", b) and len(a) <= 4 else a
    m = re.fullmatch(r"([A-Z]{1,4}) ([A-Z])", tok)
    if m:
        tok = f"{m[1]}.{m[2]}"
    elif " " in tok:
        return None
    tok = _OTC_SUFFIX.sub("", tok).replace("-", ".").rstrip(".")
    if tok in _BAD or not TICKER_RE.fullmatch(tok):
        return None
    return tok


def normalize_cik(cik) -> str | None:
    if cik is None or (isinstance(cik, float) and np.isnan(cik)):
        return None
    s = str(cik).strip().lstrip("0")
    if s.endswith(".0"):
        s = s[:-2]
    return s if s.isdigit() else None


def _to_day(day) -> pd.Timestamp:
    t = pd.Timestamp(day)
    if t.tzinfo is not None:
        t = t.tz_convert(ET).tz_localize(None)
    return t.normalize()


def _norm_frame(df: pd.DataFrame, source: str) -> pd.DataFrame:
    """[cik, raw_ticker, date] -> normalised observations (unique raw values mapped
    once for speed)."""
    df = df.dropna(subset=["cik", "raw_ticker", "date"])
    tick_map = {t: normalize_ticker(t) for t in df["raw_ticker"].unique()}
    cik_map = {c: normalize_cik(c) for c in df["cik"].unique()}
    out = pd.DataFrame(
        {
            "cik": df["cik"].map(cik_map),
            "ticker": df["raw_ticker"].map(tick_map),
            "date": df["date"],
            "source": source,
        }
    )
    return out.dropna(subset=["cik", "ticker"])


def build_observations(
    form345_path: str = FORM345_PATH, oi_path: str = OI_PATH
) -> pd.DataFrame:
    """Daily observations [cik, ticker, date, source, n] from both sources.

    ``source`` is 'form345', 'openinsider' or 'both'; ``n`` counts raw rows."""
    frames = []
    if form345_path and os.path.exists(form345_path):
        f = pd.read_parquet(
            form345_path, columns=["ISSUERCIK", "ISSUERTRADINGSYMBOL", "FILING_DATE"]
        )
        f = f.rename(
            columns={
                "ISSUERCIK": "cik",
                "ISSUERTRADINGSYMBOL": "raw_ticker",
                "FILING_DATE": "date",
            }
        )
        f["date"] = pd.to_datetime(f["date"]).dt.normalize()
        frames.append(_norm_frame(f, "form345"))
    if oi_path and os.path.exists(oi_path):
        o = pd.read_parquet(oi_path, columns=["path_cik", "ticker", "acceptance_dt"])
        o = o.rename(
            columns={"path_cik": "cik", "ticker": "raw_ticker", "acceptance_dt": "date"}
        )
        d = pd.to_datetime(o["date"])
        if d.dt.tz is not None:
            d = d.dt.tz_convert(ET).dt.tz_localize(None)
        o["date"] = d.dt.normalize()
        frames.append(_norm_frame(o, "openinsider"))
    if not frames:
        raise FileNotFoundError("no ticker observation source found")
    return aggregate_observations(pd.concat(frames, ignore_index=True))


def aggregate_observations(obs: pd.DataFrame) -> pd.DataFrame:
    """Collapse raw [cik, ticker, date, source] rows to one row per
    (cik, ticker, date) with merged source and row count ``n``."""
    obs = obs.copy()
    obs["cik"] = obs["cik"].map(normalize_cik)
    obs["date"] = pd.to_datetime(obs["date"]).dt.normalize()
    g = obs.groupby(["cik", "ticker", "date"], sort=True)
    src = g["source"].agg(lambda s: s.iloc[0] if s.nunique() == 1 else "both")
    out = pd.DataFrame({"source": src, "n": g.size()}).reset_index()
    return out.sort_values(["cik", "date", "ticker"], ignore_index=True)


class PitTicker(NamedTuple):
    ticker: str
    source: str
    days_since_last_seen: int


class TickerPIT:
    """Point-in-time CIK -> ticker lookups over daily observations."""

    def __init__(self, obs: pd.DataFrame, lookback_days: int = DEFAULT_LOOKBACK):
        if "n" not in obs.columns:
            obs = aggregate_observations(obs)
        self.obs = obs.reset_index(drop=True)
        self.lookback_days = lookback_days
        self._by_cik: dict[str, tuple] = {}
        for cik, g in self.obs.groupby("cik", sort=False):
            g = g.sort_values(["date", "ticker"])
            self._by_cik[cik] = (
                g["date"].to_numpy("datetime64[ns]"),
                g["ticker"].to_numpy(object),
                g["source"].to_numpy(object),
                g["n"].to_numpy(int),
            )
        self._by_ticker: dict[str, tuple] = {}
        for t, g in self.obs.groupby("ticker", sort=False):
            g = g.sort_values("date")
            self._by_ticker[t] = (
                g["date"].to_numpy("datetime64[ns]"),
                g["cik"].to_numpy(object),
            )

    @classmethod
    def load(
        cls,
        cache: str | None = OBS_CACHE,
        rebuild: bool = False,
        lookback_days: int = DEFAULT_LOOKBACK,
        **src,
    ) -> TickerPIT:
        """Load (or build and cache) the observation table from the sources."""
        if cache and os.path.exists(cache) and not rebuild:
            obs = pd.read_parquet(cache)
        else:
            obs = build_observations(**src)
            if cache:
                os.makedirs(os.path.dirname(cache), exist_ok=True)
                obs.to_parquet(cache, index=False)
        return cls(obs, lookback_days)

    def ticker_at(
        self,
        cik,
        day,
        lookback_days: int | None = None,
        guard_reuse: bool = True,
    ) -> PitTicker | None:
        """Ticker of ``cik`` as known before calendar date ``day``.

        Uses only observations dated strictly before ``day`` and within the prior
        ``lookback_days`` (default: the instance's, 730). The most recent
        observation date wins; several tickers on that date -> the one with more
        rows in the window (ties: alphabetical). With ``guard_reuse``, returns None
        if a DIFFERENT CIK was observed with that ticker after this CIK's last
        observation (and before ``day``): the symbol has moved on.
        """
        c = normalize_cik(cik)
        if c is None or c not in self._by_cik:
            return None
        lb = self.lookback_days if lookback_days is None else lookback_days
        d = _to_day(day)
        dates, ticks, srcs, ns = self._by_cik[c]
        lo = np.searchsorted(dates, np.datetime64(d - pd.Timedelta(days=lb)), "left")
        hi = np.searchsorted(dates, np.datetime64(d), "left")  # strictly before
        if hi <= lo:
            return None
        last = dates[hi - 1]
        at_last = np.flatnonzero(dates[lo:hi] == last) + lo
        if len(at_last) == 1:
            k = at_last[0]
        else:
            cnt: dict[str, int] = {}
            for t, n in zip(ticks[lo:hi], ns[lo:hi]):
                cnt[t] = cnt.get(t, 0) + int(n)
            k = min(at_last, key=lambda i: (-cnt[ticks[i]], ticks[i]))
        tick = ticks[k]
        if guard_reuse:
            tdates, tciks = self._by_ticker[tick]
            a = np.searchsorted(tdates, last, "right")
            b = np.searchsorted(tdates, np.datetime64(d), "left")
            if any(x != c for x in tciks[a:b]):
                return None
        days = int((np.datetime64(d) - last) / np.timedelta64(1, "D"))
        return PitTicker(tick, srcs[k], days)

    # -- tables / stats -----------------------------------------------------------
    def intervals(self) -> pd.DataFrame:
        """Run-length table [cik, ticker, first_seen, last_seen, n_obs]: one row per
        maximal run of consecutive observation dates carrying the same ticker."""
        o = self.obs.sort_values(["cik", "date", "ticker"])
        new_run = (o["cik"] != o["cik"].shift()) | (o["ticker"] != o["ticker"].shift())
        run = new_run.cumsum()
        out = o.groupby(run).agg(
            cik=("cik", "first"),
            ticker=("ticker", "first"),
            first_seen=("date", "min"),
            last_seen=("date", "max"),
            n_obs=("n", "sum"),
        )
        return out.reset_index(drop=True)

    def coverage(self, since: str | None = None) -> dict:
        o = self.obs if since is None else self.obs[self.obs["date"] >= since]
        per_ticker = o.groupby("ticker")["cik"].nunique()
        per_cik = o.groupby("cik")["ticker"].nunique()
        return {
            "n_obs_days": int(len(o)),
            "n_ciks": int(per_cik.size),
            "n_tickers": int(per_ticker.size),
            "share_tickers_multi_cik": float((per_ticker > 1).mean()),
            "share_ciks_multi_ticker": float((per_cik > 1).mean()),
            "by_source": o["source"].value_counts().to_dict(),
        }

    def tickers_since(self, since: str) -> list[str]:
        """All tickers with any observation dated >= ``since``."""
        return sorted(self.obs.loc[self.obs["date"] >= since, "ticker"].unique())

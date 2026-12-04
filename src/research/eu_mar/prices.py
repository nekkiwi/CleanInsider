"""Price data for the Swedish PDMR study: ISIN -> Yahoo ``.ST`` symbol and bars.

* OpenFIGI ``/v3/mapping`` without a key (25 requests/min, <= 10 jobs/request),
  exchange code ``SS`` (Nasdaq Stockholm / First North / Spotlight / NGM listings
  on Bloomberg's Swedish composite) -> Yahoo ``.ST``.
* Yahoo search by ISIN as a cross-check (live listings only).
* yfinance daily (``auto_adjust=False``, ``actions=True``, ``period="max"``) and
  60-minute bars (``period="730d"``), cached per symbol as parquet.

Every response is cached under the main checkout's
``data/research_eu_mar/`` (git-ignored); a cached miss is a cached empty frame.

yfinance conventions (verified, see results/eu_mar/evidence.md): ``Close`` and
``Open`` are split-adjusted but not dividend-adjusted; ``Adj Close`` is split +
dividend adjusted; the daily index is exchange-local midnight; intraday bar
stamps are bar START in exchange-local time.
"""

from __future__ import annotations

import json
import logging
import re
import time
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd
import requests

log = logging.getLogger(__name__)

UA = "Mozilla/5.0 (research script)"
OPENFIGI_URL = "https://api.openfigi.com/v3/mapping"
YAHOO_SEARCH_URL = "https://query2.finance.yahoo.com/v1/finance/search"
OPENFIGI_BATCH = 10
OPENFIGI_MIN_INTERVAL_S = 2.6  # 25 req / 60 s without a key
YAHOO_MIN_INTERVAL_S = 1.1


class Throttle:
    def __init__(self, min_interval: float) -> None:
        self.min_interval = min_interval
        self._last = 0.0

    def wait(self) -> None:
        dt = time.monotonic() - self._last
        if dt < self.min_interval:
            time.sleep(self.min_interval - dt)
        self._last = time.monotonic()


_FIGI_T = Throttle(OPENFIGI_MIN_INTERVAL_S)
_YAHOO_T = Throttle(YAHOO_MIN_INTERVAL_S)


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _save_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=0), encoding="utf-8")
    tmp.replace(path)


# --- OpenFIGI -------------------------------------------------------------------------
def openfigi_map(
    isins: list[str], cache_file: Path, session: requests.Session | None = None
) -> dict[str, list[dict]]:
    """ISIN -> list of OpenFIGI records (all exchanges); [] = no identifier."""
    cache = _load_json(cache_file)
    todo = [i for i in dict.fromkeys(isins) if i not in cache]
    s = session or requests.Session()
    for k in range(0, len(todo), OPENFIGI_BATCH):
        batch = todo[k : k + OPENFIGI_BATCH]
        jobs = [{"idType": "ID_ISIN", "idValue": i} for i in batch]
        for attempt in range(6):
            _FIGI_T.wait()
            try:
                r = s.post(
                    OPENFIGI_URL,
                    json=jobs,
                    headers={"Content-Type": "application/json", "User-Agent": UA},
                    timeout=30,
                )
            except requests.RequestException as exc:
                log.warning("openfigi error %s, retry", exc)
                time.sleep(5 * (attempt + 1))
                continue
            if r.status_code == 429:
                time.sleep(30)
                continue
            r.raise_for_status()
            res = r.json()
            for isin, item in zip(batch, res):
                cache[isin] = item.get("data", []) if isinstance(item, dict) else []
            break
        else:
            raise RuntimeError("OpenFIGI failed repeatedly")
        _save_json(cache_file, cache)
        log.info("openfigi %d/%d", min(k + OPENFIGI_BATCH, len(todo)), len(todo))
    return {i: cache.get(i, []) for i in isins}


def figi_ss_records(records: list[dict]) -> list[dict]:
    """Records on the Swedish exchange code ``SS`` (equity)."""
    return [
        r
        for r in records
        if r.get("exchCode") == "SS" and (r.get("marketSector") in (None, "Equity"))
    ]


# Bloomberg pan-European composites / MTF lines carry the home ticker. An ISIN
# that was replaced (e.g. at a share split) or delisted loses its ``SS`` line in
# OpenFIGI but keeps these, so they are the fallback source of the home ticker.
EURO_COMPOSITES = ("EO", "XS", "E1", "XJ", "X9", "EB", "S1", "QX", "B3", "L3")
_CCY_SUFFIX = re.compile(r"(EUR|USD|GBP|GBX|CHF|NOK|DKK)$")


def figi_home_tickers(records: list[dict]) -> tuple[list[str], str]:
    """Home (Stockholm) tickers for one ISIN and the source: ``'SS'`` (the
    pre-registered exchange code), ``'composite'`` (fallback, see
    :data:`EURO_COMPOSITES`) or ``'none'``."""
    eq = [r for r in records if r.get("marketSector") in (None, "Equity")]
    ss = [r["ticker"] for r in eq if r.get("exchCode") == "SS" and r.get("ticker")]
    if ss:
        return list(dict.fromkeys(ss)), "SS"
    comp = [
        r["ticker"]
        for r in eq
        if r.get("exchCode") in EURO_COMPOSITES
        and r.get("ticker")
        and not _CCY_SUFFIX.search(r["ticker"])
    ]
    if comp:
        return list(dict.fromkeys(comp)), "composite"
    return [], "none"


def figi_name(records: list[dict]) -> str:
    for r in records:
        if r.get("name"):
            return str(r["name"])
    return ""


def yahoo_candidates(figi_ticker: str) -> list[str]:
    """Yahoo ``.ST`` symbol candidates for a Bloomberg SS ticker.

    Bloomberg drops the share-class separator (``VOLVB`` = ``VOLV-B.ST``) or keeps
    a space (``SAAB B``); spaces become hyphens. Both the plain ticker and the
    class-split variant are returned (``ABB`` is a real symbol, not ``AB-B``).
    """
    t = figi_ticker.strip().upper()
    t = re.sub(r"\s+", "-", t)
    out = [t]
    if "-" not in t and len(t) >= 3 and t[-1] in "ABCDKLPRU":
        out.append(f"{t[:-1]}-{t[-1]}")
    out = [re.sub(r"[^A-Z0-9\-&]", "", x) for x in out]
    return [f"{x}.ST" for x in dict.fromkeys(out) if x]


# --- Yahoo search ------------------------------------------------------------------------
def yahoo_search(
    queries: list[str], cache_file: Path, session: requests.Session | None = None
) -> dict[str, list[dict]]:
    """query -> Yahoo search quotes (symbol, shortname, longname, exchange)."""
    cache = _load_json(cache_file)
    s = session or requests.Session()
    dirty = 0
    for q in dict.fromkeys(queries):
        if q in cache:
            continue
        quotes: list[dict] = []
        for attempt in range(4):
            _YAHOO_T.wait()
            try:
                r = s.get(
                    YAHOO_SEARCH_URL,
                    params={"q": q, "quotesCount": 10, "newsCount": 0},
                    headers={"User-Agent": UA},
                    timeout=20,
                )
                if r.status_code == 429:
                    time.sleep(20 * (attempt + 1))
                    continue
                r.raise_for_status()
                quotes = [
                    {
                        k: x.get(k)
                        for k in ("symbol", "shortname", "longname", "exchange")
                    }
                    for x in r.json().get("quotes", [])
                ]
                break
            except (requests.RequestException, ValueError) as exc:
                log.warning("yahoo search error %s", exc)
                time.sleep(3 * (attempt + 1))
        else:
            continue  # not cached: retried on the next run
        cache[q] = quotes
        dirty += 1
        if dirty % 25 == 0:
            _save_json(cache_file, cache)
    _save_json(cache_file, cache)
    return {q: cache.get(q, []) for q in queries}


# --- name cross-check ---------------------------------------------------------------------
_LEGAL = re.compile(
    r"\b(ab|publ|asa|oyj|plc|ltd|limited|inc|corp|corporation|holding|holdings"
    r"|group|se|sa|nv|a/s|as|the|class|ser|series|aktiebolag|b|a|c|d|sdb)\b"
)


def norm_name(s: object) -> str:
    if not isinstance(s, str):
        return ""
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"\(.*?\)", " ", s)
    s = re.sub(r"[^a-z0-9/ ]+", " ", s)
    s = _LEGAL.sub(" ", s)
    return re.sub(r"\s+", " ", s).strip()


def name_score(a: object, b: object) -> float:
    """Similarity in [0, 1] of two company names after dropping legal suffixes;
    1.0 if one normalised name's first token starts the other."""
    x, y = norm_name(a), norm_name(b)
    if not x or not y:
        return 0.0
    if x == y or x.startswith(y) or y.startswith(x):
        return 1.0
    tx, ty = x.split(), y.split()
    if tx[0] == ty[0] and len(tx[0]) >= 4:
        return 0.9
    return SequenceMatcher(None, x.replace(" ", ""), y.replace(" ", "")).ratio()


# --- yfinance bars ---------------------------------------------------------------------------
_YF_T = Throttle(1.1)


def _cache_name(symbol: str) -> str:
    return re.sub(r"[^A-Za-z0-9\-]", "_", symbol)


def fetch_bars(
    symbol: str, cache_dir: Path, interval: str = "1d", refresh: bool = False
) -> pd.DataFrame:
    """yfinance bars, cached as ``<cache_dir>/<symbol>.parquet`` (empty frame for
    a symbol Yahoo does not serve). Daily: full history; 60m: ``period=730d``."""
    import yfinance as yf

    cache_dir.mkdir(parents=True, exist_ok=True)
    p = cache_dir / f"{_cache_name(symbol)}.parquet"
    if p.exists() and not refresh:
        return pd.read_parquet(p)
    period = "max" if interval == "1d" else "730d"
    df = pd.DataFrame()
    meta: dict = {}
    for attempt in range(4):
        _YF_T.wait()
        try:
            tk = yf.Ticker(symbol)
            df = tk.history(
                period=period,
                interval=interval,
                auto_adjust=False,
                actions=True,
                raise_errors=False,
            )
            md = tk.history_metadata or {}
            meta = {
                k: md.get(k)
                for k in ("longName", "shortName", "currency", "exchangeName")
                if md.get(k) is not None
            }
            break
        except Exception as exc:  # yfinance raises assorted types
            msg = str(exc)
            log.warning("yfinance %s %s: %s", symbol, interval, msg[:120])
            if "Rate" in msg or "429" in msg:
                time.sleep(60 * (attempt + 1))
                continue
            df = pd.DataFrame()
            break
    if df is None:
        df = pd.DataFrame()
    df.to_parquet(p)
    if interval == "1d":
        p.with_suffix(".meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return df


def bars_meta(symbol: str, cache_dir: Path) -> dict:
    """Metadata saved alongside the daily bars by :func:`fetch_bars`."""
    p = cache_dir / f"{_cache_name(symbol)}.meta.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def prepare_daily(raw: pd.DataFrame) -> pd.DataFrame:
    """Daily yfinance frame -> tz-naive session-date index, with ``raw_close``
    (un-split), ``adj_factor`` = Adj Close / Close (dividends; Close is already
    split-adjusted) and ``adj_open`` = Open x adj_factor (total-return basis)."""
    from src.research.eu_mar.events_se import raw_close

    if raw is None or raw.empty:
        return pd.DataFrame(
            columns=["Open", "Close", "Adj Close", "Volume", "raw_close", "adj_factor"]
        )
    d = raw.copy()
    idx = pd.DatetimeIndex(d.index)
    if idx.tz is not None:
        idx = idx.tz_convert("Europe/Stockholm").tz_localize(None)
    d.index = idx.normalize()
    d = d[~d.index.duplicated(keep="last")].sort_index()
    for c in ("Open", "Close", "Adj Close"):
        d[c] = d[c].where(d[c] > 0)
    d["raw_close"] = raw_close(d)
    d["adj_factor"] = d["Adj Close"] / d["Close"]
    d["adj_open"] = d["Open"] * d["adj_factor"]
    return d


def prepare_intraday(raw: pd.DataFrame) -> pd.DataFrame:
    """60m frame -> Stockholm tz-aware bar-start index, positive Open only."""
    if raw is None or raw.empty:
        return pd.DataFrame(columns=["Open", "Close", "Volume"])
    d = raw.copy()
    d.index = pd.DatetimeIndex(d.index).tz_convert("Europe/Stockholm")
    d = d[~d.index.duplicated(keep="last")].sort_index()
    d = d.loc[d["Open"].notna() & (d["Open"] > 0)]
    return d


def index_open_quality(daily: pd.DataFrame, start, end) -> float:
    """Share of index sessions in [start, end] whose Open is missing or equal to
    the previous close (PREREG 1: > 20 % triggers the prior-close fallback)."""
    d = daily.loc[
        (daily.index >= pd.Timestamp(start)) & (daily.index <= pd.Timestamp(end))
    ]
    prev = daily["Close"].shift(1).reindex(d.index)
    bad = d["Open"].isna() | np.isclose(d["Open"], prev, rtol=0, atol=1e-6)
    return float(bad.mean()) if len(d) else float("nan")


NAME_MIN_SCORE = 0.5


def resolve_symbol(
    isin: str,
    issuer: str,
    records: list[dict],
    bars_dir: Path,
    yahoo_cache: Path,
    fetch: bool = True,
) -> dict:
    """ISIN -> Yahoo ``.ST`` symbol with daily history, cross-checked by name.

    Order: OpenFIGI home tickers (``SS``, else the composite fallback) converted
    by :func:`yahoo_candidates`; the first candidate with daily bars whose Yahoo
    name matches the FI issuer or the OpenFIGI name (score >= NAME_MIN_SCORE)
    wins. If none, a Yahoo ISIN search ``.ST`` hit is tried the same way.
    Returns a dict with ``symbol`` (or None), ``source``, ``mapped`` (OpenFIGI
    found the ISIN), ``name_score``, ``reason``.
    """
    tickers, src = figi_home_tickers(records)
    fname = figi_name(records)
    out = {
        "isin": isin,
        "mapped": bool(records),
        "figi_source": src,
        "symbol": None,
        "source": None,
        "name_score": np.nan,
        "reason": "no_candidate",
    }

    def _try(cands: list[str], source: str) -> bool:
        for sym in cands:
            p = bars_dir / f"{_cache_name(sym)}.parquet"
            if not fetch and not p.exists():
                continue
            df = fetch_bars(sym, bars_dir, "1d")
            if df is None or df.empty:
                out["reason"] = "no_prices"
                continue
            meta = bars_meta(sym, bars_dir)
            ynames = [meta.get("longName"), meta.get("shortName")]
            score = max(
                [name_score(issuer, y) for y in ynames]
                + [name_score(fname, y) for y in ynames]
                + [0.0]
            )
            if score >= NAME_MIN_SCORE:
                out.update(symbol=sym, source=source, name_score=score, reason="ok")
                return True
            out.update(reason="name_mismatch", name_score=score)
        return False

    cands = [c for t in tickers for c in yahoo_candidates(t)]
    if cands and _try(cands, f"figi_{src}"):
        return out
    if fetch or yahoo_cache.exists():
        hits = (
            yahoo_search([isin], yahoo_cache).get(isin, [])
            if fetch
            else (_load_json(yahoo_cache).get(isin, []))
        )
        ycands = [
            h["symbol"]
            for h in hits
            if isinstance(h.get("symbol"), str) and h["symbol"].endswith(".ST")
        ]
        ycands = [c for c in ycands if c not in cands]
        if ycands and _try(ycands, "yahoo_isin"):
            return out
    return out


# --- successor ISINs ------------------------------------------------------------------------
_CLASS_RE = re.compile(r"(?:^|\s)(?:SER\.?|SERIE|SERIES|CLASS|KLASS)?\s*([A-D])\s*$")


def share_class(instrument_name: object) -> str | None:
    """Share-class letter at the end of an instrument name ("Atlas Copco AB ser.
    A" -> "A", "SLOTT B" -> "B", "Haldex AB" -> None)."""
    if not isinstance(instrument_name, str):
        return None
    s = re.sub(r"[^A-Z0-9\. ]+", " ", instrument_name.upper()).strip()
    m = _CLASS_RE.search(s)
    return m.group(1) if m else None


def successor_isins(reg: pd.DataFrame, isin: str, min_score: float = 0.8) -> list[str]:
    """Other share ISINs of the same issuer (LEI) in the register whose
    instrument name matches ``isin``'s (same class letter, name score >=
    ``min_score``), most-used first. Swedish issuers often get a new ISIN at a
    split / redemption programme; the Yahoo ``.ST`` symbol stays the same.

    ``reg`` needs columns isin, lei, instrument_name, is_share.
    """
    own = reg.loc[reg["isin"] == isin]
    if own.empty or own["lei"].isna().all():
        return []
    lei = own["lei"].dropna().iat[0]
    name = own["instrument_name"].dropna().mode()
    if name.empty:
        return []
    name = name.iat[0]
    cls = share_class(name)
    oth = reg.loc[(reg["lei"] == lei) & (reg["isin"] != isin) & reg["is_share"]]
    out = []
    for y, g in oth.groupby("isin"):
        ny = g["instrument_name"].dropna().mode()
        if ny.empty:
            continue
        ny = ny.iat[0]
        if share_class(ny) != cls:
            continue
        a = re.sub(r"\b(ser|serie|series|class)\b\.?", " ", str(name), flags=re.I)
        b = re.sub(r"\b(ser|serie|series|class)\b\.?", " ", str(ny), flags=re.I)
        if name_score(a, b) >= min_score:
            out.append((len(g), y))
    return [y for _, y in sorted(out, reverse=True)]

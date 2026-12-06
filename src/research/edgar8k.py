"""EDGAR 8-K research data layer (outcome-free): SEC client, index, tickers, bodies.

Used by ``scripts/research/8k/*`` for the study pre-registered in
``docs/PREREG_8K.md``. Nothing here looks at prices after an event.

Data root
---------
All caches live under ``<main checkout>/data/research_8k/`` (git-ignored); override
with env ``RESEARCH_8K_DIR``. When run from a git worktree the main checkout is found
through the worktree's ``.git`` file, so worktrees share one cache.

SEC access
----------
``SecClient``: descriptive User-Agent from env ``SEC_USER_AGENT`` (loaded from the
main checkout's ``.env``), one thread-safe limiter per process (default 1.8 req/s;
when two processes run at once their rates must sum to <= 2 req/s), honours
429/503/Retry-After and SEC's 403 "rate threshold" page with backoff, and caches
every small response on disk (``http_cache/``) so a URL is never fetched twice.

Output table ``filings_8k.parquet`` (one row per 8-K / 8-K/A accession)
-----------------------------------------------------------------------
cik               int     filer CIK (the issuer for 8-Ks)
accession         str     0000000000-00-000000
form              str     "8-K" or "8-K/A"
is_amendment      bool    form == "8-K/A" (never triggers, PREREG §2)
filing_date       date    EDGAR filing date
acceptance_dt     ts[ET]  EDGAR acceptance, to the second, America/New_York
acceptance_raw    str     submissions ``acceptanceDateTime`` as published: genuine UTC
                          (verified on 88 filing headers 2016-2026 incl. DST-switch
                          weeks, ``verify_acceptance.py``; every fetched body header
                          is re-checked by ``describe.py``)
items             str     comma list of item codes as EDGAR lists them ("5.02,9.01")
primary_doc       str     primary document filename
ticker            str     point-in-time ticker (PREREG §2), None if unmapped
ticker_tier       str     "f345_before" | "f345_after" | "current_map" | None
ticker_reuse      bool    ticker maps to >= 2 issuer CIKs within +-1 year (drop)
close_prior       float   last raw close strictly before the acceptance date
adv20             float   median raw close x volume, last 20 sessions before the
                          acceptance date (>= 15 valid sessions, else NaN)
has_prior_bar     bool    ticker has a raw daily bar on the last session before the
                          acceptance date (PREREG §2 data guard)
liquid            bool    close_prior >= 5 and adv20 >= 1M
liquid_strict     bool    close_prior >= 10 and adv20 >= 5M
session           str     "pre" | "rth" | "ah" | "overnight" (PREREG §2 sessions)
excl_flags        str     comma list of global-exclusion items present (1.03, 2.01,
                          3.01, 5.01), "" if none
excluded          bool    excl_flags != "" or ticker missing or ticker_reuse or
                          not has_prior_bar
is_502            bool    items contain 5.02
is_bb_candidate   bool    accession hit by the EFTS buyback query set
efts_queries      str     "|"-joined query labels that hit the accession
efts_docs         str     "|"-joined matched document filenames
efts_file_types   str     "|"-joined matched document file types (8-K, EX-99.1, ...)
efts_items        str     items as reported by EFTS (cross-check)
efts_broad_frame  bool    hit by the broad "repurchase" query on one of the 80 sampled
                          weekdays (recall frame, PREREG §3.4)
"""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import os
import re
import threading
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from datetime import time as dtime
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Iterable, Iterator
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

logger = logging.getLogger(__name__)

ET = ZoneInfo("America/New_York")
UTC = ZoneInfo("UTC")
STUDY_START = date(2016, 1, 4)
STUDY_END = date(2026, 11, 24)
EXCLUSION_ITEMS = ("1.03", "2.01", "3.01", "5.01")

REPO_ROOT = Path(__file__).resolve().parents[2]


# ----------------------------------------------------------------------------- paths
def main_checkout(repo_root: Path = REPO_ROOT) -> Path:
    """Main checkout root (differs from ``repo_root`` inside a git worktree)."""
    git = repo_root / ".git"
    if git.is_file():
        m = re.match(r"gitdir:\s*(.+)", git.read_text().strip())
        if m:
            gd = Path(m.group(1).strip())
            # <main>/.git/worktrees/<name>
            if gd.parent.name == "worktrees":
                return gd.parent.parent.parent
    return repo_root


def data_dir() -> Path:
    env = os.environ.get("RESEARCH_8K_DIR")
    p = Path(env) if env else main_checkout() / "data" / "research_8k"
    p.mkdir(parents=True, exist_ok=True)
    return p


def main_data_dir() -> Path:
    """Read-only research data of the main checkout (bars, form345, ...)."""
    return main_checkout() / "data"


def load_env() -> None:
    """Load the main checkout's ``.env`` into os.environ (values never printed)."""
    from dotenv import load_dotenv

    load_dotenv(main_checkout() / ".env")


# ----------------------------------------------------------------------------- SEC
class RateLimiter:
    """Thread-safe minimum spacing between request starts."""

    def __init__(self, per_second: float = 1.8):
        if per_second <= 0 or per_second > 2.0:
            raise ValueError("SEC budget for this track is <= 2 req/s")
        self.interval = 1.0 / per_second
        self._lock = threading.Lock()
        self._next = 0.0

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            t = max(now, self._next)
            self._next = t + self.interval
        if t > now:
            time.sleep(t - now)

    def penalise(self, seconds: float) -> None:
        with self._lock:
            self._next = max(self._next, time.monotonic() + seconds)


class SecHTTPError(RuntimeError):
    def __init__(self, url: str, status: int):
        super().__init__(f"HTTP {status} for {url}")
        self.status = status
        self.url = url


def retry_after_seconds(value: str | None) -> float | None:
    if not value:
        return None
    value = value.strip()
    if value.isdigit():
        return float(value)
    try:
        dt = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    return max(0.0, (dt - datetime.now(dt.tzinfo or UTC)).total_seconds())


def _config_user_agent() -> str:
    """Fallback UA: the contact of ``config/live.yaml`` (as the live daemon does when
    SEC_USER_AGENT is unset), with a research app name."""
    import yaml

    try:
        cfg = yaml.safe_load((REPO_ROOT / "config" / "live.yaml").read_text())
        contact = str(cfg["sec"]["user_agent"]).split()[-1]
    except (OSError, KeyError, TypeError, IndexError):
        return ""
    return f"CleanInsider-research-8k {contact}"


class SecClient:
    """Rate-limited, disk-cached SEC fetcher (www.sec.gov, efts, data.sec.gov)."""

    def __init__(self, per_second: float = 1.8, cache: bool = True):
        load_env()
        ua = os.environ.get("SEC_USER_AGENT", "").strip() or _config_user_agent()
        if not ua or "@" not in ua:
            raise RuntimeError("SEC_USER_AGENT (with contact e-mail) not set")
        self._headers = {"User-Agent": ua, "Accept-Encoding": "gzip, deflate"}
        self.limiter = RateLimiter(per_second)
        self._local = threading.local()
        self.cache = cache
        self.cache_dir = data_dir() / "http_cache"
        self.n_requests = 0
        self.n_cache_hits = 0
        self._count_lock = threading.Lock()

    def _sess(self) -> requests.Session:
        if not hasattr(self._local, "s"):
            self._local.s = requests.Session()
        return self._local.s

    def cache_path(self, url: str) -> Path:
        h = hashlib.sha1(url.encode()).hexdigest()
        return self.cache_dir / h[:2] / f"{h}.gz"

    def _request(self, url: str, stream: bool = False) -> requests.Response:
        for attempt in range(10):
            self.limiter.wait()
            try:
                r = self._sess().get(
                    url, headers=self._headers, timeout=(20, 300), stream=stream
                )
            except requests.RequestException as e:
                logger.warning("request error %s (attempt %d): %s", url, attempt, e)
                time.sleep(min(120, 5 * 2**attempt))
                continue
            with self._count_lock:
                self.n_requests += 1
            if r.status_code == 200:
                return r
            throttled = r.status_code in (429, 503) or (
                r.status_code == 403 and b"Request Rate Threshold" in r.content[:4000]
            )
            if throttled:  # rate signal: every thread of the process backs off
                wait = retry_after_seconds(r.headers.get("Retry-After"))
                wait = min(900.0, (60.0 if wait is None else wait) * (1 + attempt))
                logger.warning(
                    "HTTP %d %s; global backoff %.0fs", r.status_code, url, wait
                )
                self.limiter.penalise(wait)
                continue
            if r.status_code in (500, 502, 504):  # server flake: this thread only
                wait = min(120.0, 3.0 * (1 + attempt))
                logger.warning("HTTP %d %s; retry in %.0fs", r.status_code, url, wait)
                time.sleep(wait)
                continue
            raise SecHTTPError(url, r.status_code)
        raise RuntimeError(f"giving up on {url}")

    def get(self, url: str, use_cache: bool | None = None) -> bytes:
        """GET ``url`` (bytes); cached forever on disk. 404 raises SecHTTPError."""
        use_cache = self.cache if use_cache is None else use_cache
        fp = self.cache_path(url)
        if use_cache and fp.exists():
            with self._count_lock:
                self.n_cache_hits += 1
            return gzip.decompress(fp.read_bytes())
        body = self._request(url).content
        if use_cache:
            fp.parent.mkdir(parents=True, exist_ok=True)
            tmp = fp.with_suffix(".tmp")
            tmp.write_bytes(gzip.compress(body, 6))
            os.replace(tmp, fp)
        return body

    def get_json(self, url: str, use_cache: bool | None = None):
        return json.loads(self.get(url, use_cache))

    def download(self, url: str, dest: Path) -> Path:
        """Stream a bulk file to ``dest`` once (skipped if it already exists)."""
        dest = Path(dest)
        if dest.exists() and dest.stat().st_size > 0:
            return dest
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        r = self._request(url, stream=True)
        n = 0
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
                n += len(chunk)
        os.replace(tmp, dest)
        logger.info("downloaded %s (%d bytes)", url, n)
        return dest


# ----------------------------------------------------------------------------- parsing
_HDR_ACC_RE = re.compile(r"<?ACCEPTANCE-DATETIME>?\s*:?\s*(\d{14})")


def parse_header_acceptance(text: str) -> datetime | None:
    """``ACCEPTANCE-DATETIME`` of an EDGAR ``.hdr.sgml`` / header (local ET)."""
    m = _HDR_ACC_RE.search(text)
    if not m:
        return None
    return datetime.strptime(m.group(1), "%Y%m%d%H%M%S").replace(tzinfo=ET)


def parse_submissions_acceptance(value: str, convention: str = "et") -> datetime:
    """Submissions-JSON ``acceptanceDateTime`` ("2024-01-05T16:30:15.000Z").

    ``convention="et"``: the wall-clock digits are Eastern time and the trailing
    "Z" is a mislabel; ``"utc"``: the value is genuine UTC. Which one holds is
    verified against filing headers by ``scripts/research/8k/verify_acceptance.py``.
    """
    s = value.strip().rstrip("Z")
    naive = datetime.fromisoformat(s.split(".")[0])
    if convention == "et":
        return naive.replace(tzinfo=ET)
    if convention == "utc":
        return naive.replace(tzinfo=UTC).astimezone(ET)
    raise ValueError(convention)


_ITEM_RE = re.compile(r"(\d{1,2})\.(\d{2})")


def parse_items(value) -> list[str]:
    """Normalise an EDGAR item list ("5.02,9.01", ["2.02"], "Item 5.2") -> codes."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    if isinstance(value, (list, tuple, np.ndarray)):
        value = ",".join(str(v) for v in value)
    out = []
    for m in _ITEM_RE.finditer(str(value)):
        code = f"{int(m.group(1))}.{m.group(2)}"
        if code not in out:
            out.append(code)
    return out


def exclusion_flags(items: Iterable[str]) -> str:
    s = set(items)
    return ",".join(i for i in EXCLUSION_ITEMS if i in s)


def accession_nodash(acc: str) -> str:
    return acc.replace("-", "")


def filing_base_url(cik: int, acc: str) -> str:
    return f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accession_nodash(acc)}"


def header_url(cik: int, acc: str) -> str:
    return f"{filing_base_url(cik, acc)}/{acc}.hdr.sgml"


# ----------------------------------------------------------------------------- sessions
RTH_START = dtime(9, 30)
RTH_LAST_ENTRY = dtime(15, 49, 59)
PRE_START = dtime(4, 0)
AH_END = dtime(20, 0)


def session_label(ts: datetime, cal) -> str:
    """PREREG §2 session of an acceptance time.

    rth: 09:30:00-15:49:59 (12:49:59 on early-close days); pre: 04:00-09:29:59;
    ah: 15:50:00 (12:50 on early closes)-20:00:00 inclusive; overnight otherwise,
    and every time on a non-session day. ``cal``: ``MarketCalendar``-like.
    """
    et = ts.astimezone(ET)
    d = et.date()
    if not cal.is_trading_day(d):
        return "overnight"
    close = cal.session_close(d).astimezone(ET)
    last_entry = (
        (close - timedelta(minutes=10, seconds=1)).time().replace(microsecond=0)
    )
    t = et.time().replace(microsecond=0)
    if RTH_START <= t <= last_entry:
        return "rth"
    if PRE_START <= t < RTH_START:
        return "pre"
    if last_entry < t <= AH_END:
        return "ah"
    return "overnight"


# ----------------------------------------------------------------------------- submissions
SUB_FIELDS = (
    "accessionNumber",
    "filingDate",
    "acceptanceDateTime",
    "form",
    "items",
    "primaryDocument",
)


def rows_from_columnar(block: dict, cik: int, forms=("8-K", "8-K/A")) -> list[tuple]:
    """Rows of a submissions columnar block (``filings.recent`` or a page file)."""
    if not block or "form" not in block:
        return []
    cols = [block.get(f) or [] for f in SUB_FIELDS]
    n = len(block["form"])
    out = []
    for i in range(n):
        if block["form"][i] in forms:
            out.append((cik,) + tuple(c[i] if i < len(c) else None for c in cols))
    return out


_SUB_NAME_RE = re.compile(r"CIK(\d{10})(?:-submissions-\d+)?\.json$")


def submissions_rows(raw: bytes, cik: int, forms=("8-K", "8-K/A")) -> list[tuple]:
    """8-K rows of one submissions JSON file (main file or ``-submissions-NNN``)."""
    if b'"8-K' not in raw:
        return []
    j = json.loads(raw)
    block = (j.get("filings") or {}).get("recent") if "filings" in j else j
    return rows_from_columnar(block or {}, cik, forms)


def _parse_zip_chunk(args) -> list[tuple]:
    import zipfile

    path, names, forms = args
    rows: list[tuple] = []
    with zipfile.ZipFile(path) as z:
        for name in names:
            m = _SUB_NAME_RE.match(name)
            if m:
                rows.extend(submissions_rows(z.read(name), int(m.group(1)), forms))
    return rows


def parse_submissions_zip(
    path: Path, forms=("8-K", "8-K/A"), workers: int = 6
) -> pd.DataFrame:
    """All 8-K / 8-K/A rows in the SEC ``submissions.zip`` bulk file."""
    import zipfile
    from concurrent.futures import ProcessPoolExecutor

    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if _SUB_NAME_RE.match(n)]
    step = 5000
    chunks = [
        (str(path), names[i : i + step], forms) for i in range(0, len(names), step)
    ]
    rows: list[tuple] = []
    with ProcessPoolExecutor(workers) as ex:
        for k, part in enumerate(ex.map(_parse_zip_chunk, chunks)):
            rows.extend(part)
            logger.info(
                "submissions: chunk %d/%d, rows %d", k + 1, len(chunks), len(rows)
            )
    df = pd.DataFrame(rows, columns=("cik",) + SUB_FIELDS)
    # co-registrant filings appear under several CIKs: keep each (accession, cik)
    return df.drop_duplicates(["accessionNumber", "cik"]).reset_index(drop=True)


# ----------------------------------------------------------------------------- tickers
@dataclass(frozen=True)
class TickerMap:
    """PIT issuer->ticker source: Form 3/4/5 symbols + the current SEC map."""

    f345: pd.DataFrame  # cik, symbol, filing_date (datetime64), sorted
    current: dict[int, str]


def clean_symbol(s) -> str | None:
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return None
    s = str(s).strip().upper()
    s = re.sub(r"^(NYSE|NASDAQ|NASD|AMEX|OTC|NYSEAMERICAN|NYSEMKT)\s*[:\-]\s*", "", s)
    if s in ("", "NONE", "N/A", "NA", "NULL", "N.A."):
        return None
    s = s.replace("-", ".").replace("/", ".")
    if not re.fullmatch(r"[A-Z][A-Z0-9.]{0,7}", s):
        return None
    return s


def prep_f345(df: pd.DataFrame) -> pd.DataFrame:
    """[ISSUERCIK, ISSUERTRADINGSYMBOL, FILING_DATE] -> cik, symbol, filing_date."""
    out = pd.DataFrame(
        {
            "cik": pd.to_numeric(df["ISSUERCIK"], errors="coerce"),
            "symbol": df["ISSUERTRADINGSYMBOL"].map(clean_symbol),
            "filing_date": pd.to_datetime(
                df["FILING_DATE"], format="mixed", errors="coerce"
            ),
        }
    ).dropna()
    out["cik"] = out["cik"].astype(np.int64)
    return (
        out.drop_duplicates(["cik", "symbol", "filing_date"])
        .sort_values(["cik", "filing_date"])
        .reset_index(drop=True)
    )


def map_tickers(
    events: pd.DataFrame,
    tm: TickerMap,
    before_days: int = 730,
    after_days: int = 365,
) -> pd.DataFrame:
    """PIT ticker per event (cols cik, event_date) -> ticker, ticker_tier.

    1. latest Form 3/4/5 symbol of the CIK filed on/before the event date (<= 2y);
    2. else the earliest filed after it (<= 1y); 3. else the current SEC map.
    """
    ev = events[["cik", "event_date"]].copy()
    ev["event_date"] = pd.to_datetime(ev["event_date"]).dt.normalize()
    ev["_i"] = np.arange(len(ev))
    ev["cik"] = ev["cik"].astype(np.int64)
    f = tm.f345[["cik", "symbol", "filing_date"]].copy()
    ticker = np.full(len(ev), None, dtype=object)
    tier = np.full(len(ev), None, dtype=object)
    evs = ev.sort_values("event_date")
    fs = f.sort_values("filing_date")
    b = pd.merge_asof(
        evs,
        fs.rename(columns={"filing_date": "fd"}),
        left_on="event_date",
        right_on="fd",
        by="cik",
        direction="backward",
        tolerance=pd.Timedelta(days=before_days),
    )
    a = pd.merge_asof(
        evs,
        fs.rename(columns={"filing_date": "fd"}),
        left_on="event_date",
        right_on="fd",
        by="cik",
        direction="forward",
        tolerance=pd.Timedelta(days=after_days),
        allow_exact_matches=False,
    )
    for frame, label in ((a, "f345_after"), (b, "f345_before")):
        ok = frame["symbol"].notna().to_numpy()
        idx = frame["_i"].to_numpy()[ok]
        ticker[idx] = frame["symbol"].to_numpy()[ok]
        tier[idx] = label
    miss = np.array([t is None for t in ticker])
    for i in np.where(miss)[0]:
        s = clean_symbol(tm.current.get(int(ev["cik"].iat[i])))
        if s:
            ticker[i] = s
            tier[i] = "current_map"
    return pd.DataFrame({"ticker": ticker, "ticker_tier": tier}, index=events.index)


def ticker_reuse_flags(
    events: pd.DataFrame, f345: pd.DataFrame, window_days: int = 365
) -> pd.Series:
    """True if the event's ticker is used by >= 2 issuer CIKs within +-window.

    Uses Form 3/4/5 filings (symbol, cik, filing_date) as the evidence of use; the
    event's own CIK counts as one issuer.
    """
    out = pd.Series(False, index=events.index)
    if events.empty:
        return out
    # Form 3/4/5 filing dates per (symbol, issuer cik), sorted
    dates = {
        k: np.sort(g["filing_date"].to_numpy(dtype="datetime64[D]"))
        for k, g in f345.groupby(["symbol", "cik"])
    }
    ciks_of: dict[str, list[int]] = {}
    for sym, cik in dates:
        ciks_of.setdefault(sym, []).append(int(cik))
    w = np.timedelta64(window_days, "D")
    tick = events["ticker"].to_numpy(dtype=object)
    own = events["cik"].astype(np.int64).to_numpy()
    day = pd.to_datetime(events["event_date"]).to_numpy(dtype="datetime64[D]")
    flags = np.zeros(len(events), dtype=bool)
    for i in range(len(events)):
        t = tick[i]
        if not isinstance(t, str) or t not in ciks_of:
            continue
        for c in ciks_of[t]:
            if c == own[i]:
                continue
            arr = dates[(t, c)]
            j = np.searchsorted(arr, day[i] - w, "left")
            if j < len(arr) and arr[j] <= day[i] + w:
                flags[i] = True
                break
    out[:] = flags
    return out


def load_current_ticker_map(raw: bytes) -> dict[int, str]:
    """``company_tickers.json`` -> {cik: ticker} (first listed ticker per CIK)."""
    j = json.loads(raw)
    out: dict[int, str] = {}
    for v in j.values():
        cik = int(v["cik_str"])
        out.setdefault(cik, v["ticker"])
    return out


# ----------------------------------------------------------------------------- EFTS
EFTS_URL = "https://efts.sec.gov/LATEST/search-index"


def efts_url(
    q: str, start: date, end: date, offset: int = 0, forms: str = "8-K"
) -> str:
    from urllib.parse import urlencode

    params = {
        "q": q,
        "forms": forms,
        "dateRange": "custom",
        "startdt": start.isoformat(),
        "enddt": end.isoformat(),
    }
    if offset:
        params["from"] = str(offset)
    return f"{EFTS_URL}?{urlencode(params)}"


def parse_efts_hits(j: dict) -> tuple[int, list[dict]]:
    """(total hits, [ {adsh, ciks, file_type, form, items, file_date, doc} ])."""
    hits = j.get("hits") or {}
    total = (hits.get("total") or {}).get("value", 0)
    out = []
    for h in hits.get("hits") or []:
        src = h.get("_source") or {}
        _id = h.get("_id", "")
        adsh, _, doc = _id.partition(":")
        out.append(
            {
                "adsh": src.get("adsh") or adsh,
                "ciks": [int(c) for c in (src.get("ciks") or []) if str(c).isdigit()],
                "file_type": src.get("file_type"),
                "form": src.get("form") or src.get("root_form"),
                "items": ",".join(src.get("items") or []),
                "file_date": src.get("file_date"),
                "doc": doc,
            }
        )
    return int(total), out


def efts_search(
    client: SecClient,
    q: str,
    start: date,
    end: date,
    page: int = 100,
    cap: int = 10_000,
) -> Iterator[dict]:
    """All hits for ``q`` in [start, end]; splits the date range when the 10k cap
    would truncate the result."""
    j = client.get_json(efts_url(q, start, end))
    total, hits = parse_efts_hits(j)
    if total >= cap and end > start:
        mid = start + (end - start) // 2
        yield from efts_search(client, q, start, mid, page, cap)
        yield from efts_search(client, q, mid + timedelta(days=1), end, page, cap)
        return
    yield from hits
    offset = len(hits)
    while offset < min(total, cap) and hits:
        j = client.get_json(efts_url(q, start, end, offset))
        _, hits = parse_efts_hits(j)
        yield from hits
        offset += len(hits)


# ----------------------------------------------------------------------------- bodies
def body_path(acc: str, filename: str) -> Path:
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", filename)
    return data_dir() / "bodies" / acc / f"{safe}.gz"


def parse_filing_index_json(j: dict) -> list[dict]:
    """``index.json`` of a filing directory -> [{name, size, type}] (files only)."""
    items = ((j.get("directory") or {}).get("item")) or []
    out = []
    for it in items:
        name = it.get("name", "")
        if not name or it.get("type") == "dir":
            continue
        size = it.get("size")
        out.append({"name": name, "size": int(size) if str(size).isdigit() else None})
    return out


_EX99_RE = re.compile(r"(?i)ex(?:hibit)?[-_ ]?99")


def is_ex99_name(name: str) -> bool:
    """Heuristic: filename looks like an EX-99.x exhibit (dex991.htm, ex99-1.htm)."""
    n = name.lower()
    return bool(_EX99_RE.search(n) or re.search(r"(?:^|[^a-z])d?ex99", n))


def is_text_doc(name: str) -> bool:
    return name.lower().endswith((".htm", ".html", ".txt"))

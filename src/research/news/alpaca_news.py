"""Alpaca historical news client with an on-disk per-day cache.

Endpoint: ``GET https://data.alpaca.markets/v1beta1/news`` (params ``symbols``,
``start``, ``end``, ``limit`` <= 50, ``sort``, ``page_token``, ``include_content``;
``next_page_token`` in the response while more results exist).

Cache layout (git-ignored, under ``news_dir()/alpaca``)::

    raw/YYYY-MM-DD.json.gz   all articles whose created_at falls on that UTC day,
                             exactly as returned by the API (content excluded)

A day is only cached once it lies completely in the past, so reruns are free and
never freeze a half-filled day. Article text never leaves the data directory.
"""

from __future__ import annotations

import gzip
import json
import os
import threading
import time
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

import pandas as pd
import requests

from src.research.bars import _RateLimiter
from src.research.news.paths import load_env, news_dir

URL = "https://data.alpaca.markets/v1beta1/news"
PAGE_LIMIT = 50
RETRY_STATUS = (429, 500, 502, 503, 504)
COLUMNS = [
    "id",
    "created_at",
    "updated_at",
    "source",
    "author",
    "symbols",
    "n_symbols",
    "headline",
    "summary",
    "url",
]


def _iso(ts) -> str:
    return pd.Timestamp(ts).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")


def _utc(ts) -> pd.Timestamp:
    t = pd.Timestamp(ts)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


class AlpacaNews:
    """Paginated, rate-limited, retrying client for the news endpoint."""

    def __init__(
        self,
        per_minute: int = 90,
        session: requests.Session | None = None,
        headers: dict | None = None,
        sleep: Callable[[float], None] = time.sleep,
        max_attempts: int = 8,
    ):
        if headers is None:
            load_env()
            k = os.environ.get("ALPACA_API_KEY")
            s = os.environ.get("ALPACA_SECRET_KEY")
            if not (k and s):
                raise RuntimeError("Alpaca keys missing from environment")
            headers = {"APCA-API-KEY-ID": k, "APCA-API-SECRET-KEY": s}
        self._h = headers
        self._shared = session
        self._local = threading.local()
        self._rl = _RateLimiter(per_minute)
        self._sleep = sleep
        self._max_attempts = max_attempts
        self.n_requests = 0

    def _sess(self):
        if self._shared is not None:
            return self._shared
        if not hasattr(self._local, "s"):
            self._local.s = requests.Session()
        return self._local.s

    def _get(self, params: dict) -> dict:
        for attempt in range(self._max_attempts):
            self._rl.wait()
            try:
                r = self._sess().get(URL, headers=self._h, params=params, timeout=60)
            except requests.RequestException:
                self._sleep(2 + 3 * attempt)
                continue
            self.n_requests += 1
            if r.status_code == 200:
                return r.json()
            if r.status_code in RETRY_STATUS:
                self._sleep(3 + 5 * attempt)
                continue
            raise RuntimeError(f"news HTTP {r.status_code}: {r.text[:200]}")
        raise RuntimeError("news request failed after retries")

    def iter_pages(
        self,
        start,
        end,
        symbols: Iterable[str] | None = None,
        sort: str = "asc",
        include_content: bool = False,
        limit: int = PAGE_LIMIT,
    ) -> Iterator[list[dict]]:
        """Yield one list of raw article dicts per page for [start, end]."""
        params = {
            "start": _iso(_utc(start)),
            "end": _iso(_utc(end)),
            "limit": min(int(limit), PAGE_LIMIT),
            "sort": sort,
            "include_content": "true" if include_content else "false",
        }
        if symbols:
            params["symbols"] = ",".join(symbols)
        while True:
            j = self._get(params)
            yield list(j.get("news") or [])
            tok = j.get("next_page_token")
            if not tok:
                return
            params["page_token"] = tok

    def fetch_window(self, start, end, **kw) -> list[dict]:
        out: list[dict] = []
        for page in self.iter_pages(start, end, **kw):
            out.extend(page)
        return out


# ----------------------------------------------------------------------------- cache
def cache_dir(root: Path | None = None) -> Path:
    p = (root or news_dir()) / "alpaca" / "raw"
    p.mkdir(parents=True, exist_ok=True)
    return p


def day_path(day, root: Path | None = None) -> Path:
    return cache_dir(root) / f"{pd.Timestamp(day):%Y-%m-%d}.json.gz"


def fetch_day(
    client: AlpacaNews | None,
    day,
    root: Path | None = None,
    now: pd.Timestamp | None = None,
) -> list[dict]:
    """Raw articles created on UTC calendar ``day``; cached once the day is over."""
    fp = day_path(day, root)
    if fp.exists():
        with gzip.open(fp, "rt", encoding="utf-8") as f:
            return json.load(f)
    if client is None:
        raise FileNotFoundError(fp)
    s = pd.Timestamp(day).normalize().tz_localize("UTC")
    e = s + pd.Timedelta(days=1)
    arts = client.fetch_window(s, e)
    keep, seen = [], set()
    for a in arts:
        t = _utc(a["created_at"])
        if s <= t < e and a["id"] not in seen:
            seen.add(a["id"])
            keep.append(a)
    now = now if now is not None else pd.Timestamp.now(tz="UTC")
    if e <= _utc(now) - pd.Timedelta(minutes=30):
        tmp = fp.with_suffix(".tmp")
        with gzip.open(tmp, "wt", encoding="utf-8") as f:
            json.dump(keep, f)
        os.replace(tmp, fp)
    return keep


def normalize(articles: list[dict]) -> pd.DataFrame:
    """Raw API dicts -> one row per article id (UTC tz-aware timestamps)."""
    if not articles:
        df = pd.DataFrame({c: pd.Series(dtype=object) for c in COLUMNS})
        for c in ("created_at", "updated_at"):
            df[c] = pd.to_datetime(df[c], utc=True)
        return df
    df = pd.DataFrame(
        {
            "id": [int(a["id"]) for a in articles],
            "created_at": [a.get("created_at") for a in articles],
            "updated_at": [a.get("updated_at") for a in articles],
            "source": [a.get("source") or "" for a in articles],
            "author": [a.get("author") or "" for a in articles],
            "symbols": [list(a.get("symbols") or []) for a in articles],
            "headline": [a.get("headline") or "" for a in articles],
            "summary": [a.get("summary") or "" for a in articles],
            "url": [a.get("url") or "" for a in articles],
        }
    )
    for c in ("created_at", "updated_at"):
        df[c] = pd.to_datetime(df[c], utc=True, format="ISO8601")
    df["n_symbols"] = df["symbols"].map(len)
    df = df.drop_duplicates("id").sort_values(["created_at", "id"])
    return df[COLUMNS].reset_index(drop=True)


def load_days(start, end, root: Path | None = None) -> pd.DataFrame:
    """Normalized articles from cached days in [start, end] (missing days skipped)."""
    arts: list[dict] = []
    for d in pd.date_range(pd.Timestamp(start), pd.Timestamp(end), freq="D"):
        fp = day_path(d, root)
        if fp.exists():
            arts.extend(fetch_day(None, d, root))
    return normalize(arts)

"""Cached, rate-limited HTTP GET shared by this worker and its sub-workers.

* Cache: data/research_next/http_cache/<sha1(url)> (body only; temp file + rename).
  The cache is checked first, so files fetched by other agents are reused.
* Rate limit: a cross-process file lock + timestamp file. SEC hosts: at most one
  request per 2 s for this worker *and* its sub-workers together. Yahoo: <= 1/s.
* User-Agent for SEC: "CleanInsider research admin@example.com".
"""

from __future__ import annotations

import fcntl
import hashlib
import os
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[3]
CACHE = ROOT / "data" / "research_next" / "http_cache"
CACHE.mkdir(parents=True, exist_ok=True)
STATE = ROOT / "data" / "research_next" / "w2_departures_state"
STATE.mkdir(parents=True, exist_ok=True)
UA = "CleanInsider research admin@example.com"

_INTERVAL = {"sec": 2.0, "yahoo": 1.0}
_session = requests.Session()
STATS = {"cache_hit": 0, "fetched": 0, "failed": 0}


def cache_path(url: str) -> Path:
    return CACHE / hashlib.sha1(url.encode()).hexdigest()


def _host_class(url: str) -> str:
    return "yahoo" if "yahoo.com" in url else "sec"


def _wait_slot(kind: str) -> None:
    lock = STATE / f"rl_{kind}.lock"
    stamp = STATE / f"rl_{kind}.ts"
    with open(lock, "a+") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            last = float(stamp.read_text()) if stamp.exists() else 0.0
        except ValueError:
            last = 0.0
        wait = last + _INTERVAL[kind] - time.time()
        if wait > 0:
            time.sleep(wait)
        stamp.write_text(str(time.time()))
        fcntl.flock(fh, fcntl.LOCK_UN)


def _neg_path(url: str) -> Path:
    return STATE / "neg" / hashlib.sha1(url.encode()).hexdigest()


def get(url: str, retries: int = 4, allow_neg: bool = True) -> bytes | None:
    """Return body bytes (cached) or None on permanent failure (404 etc.)."""
    p = cache_path(url)
    if p.exists() and p.stat().st_size > 0:
        STATS["cache_hit"] += 1
        return p.read_bytes()
    if allow_neg and _neg_path(url).exists():
        return None
    kind = _host_class(url)
    headers = {"User-Agent": UA, "Accept-Encoding": "gzip, deflate"}
    if kind == "yahoo":
        headers = {"User-Agent": "Mozilla/5.0 (research script)"}
    for attempt in range(retries + 1):
        _wait_slot(kind)
        try:
            r = _session.get(url, headers=headers, timeout=30)
        except requests.RequestException:
            time.sleep(2 * (attempt + 1))
            continue
        if r.status_code == 200:
            tmp = p.with_suffix(f".tmp{os.getpid()}")
            tmp.write_bytes(r.content)
            os.replace(tmp, p)
            STATS["fetched"] += 1
            return r.content
        if r.status_code in (400, 404, 410):
            np_ = _neg_path(url)
            np_.parent.mkdir(exist_ok=True)
            np_.write_text(str(r.status_code))
            STATS["failed"] += 1
            return None
        # 403/429/5xx: back off
        time.sleep(min(60, 5 * 2**attempt))
    STATS["failed"] += 1
    return None

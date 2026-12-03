"""Cached Alpaca SIP bar store (read-only market data).

Layout (git-ignored):
  data/bars/daily_raw/{SYM}.parquet   1Day, adjustment=raw   (as-traded prices/volume)
  data/bars/daily_all/{SYM}.parquet   1Day, adjustment=all   (split+dividend adjusted)
  data/bars/minute/{YYYY-MM-DD}.parquet  1Min raw bars for all event symbols whose
        acceptance date is that day, window [day 04:00 ET, next trading day 10:30 ET]
  data/bars/_empty_daily.txt           symbols Alpaca returned nothing for

Uses the Alpaca REST bars endpoint directly (same endpoint alpaca-py's
StockHistoricalDataClient wraps) for explicit pagination + rate limiting.
"""

from __future__ import annotations

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests
from dotenv import load_dotenv

ET = "America/New_York"
BASE = "https://data.alpaca.markets/v2/stocks/bars"
BAR_DIR = os.path.join("data", "bars")
DAILY_START = "2016-01-04"


class _RateLimiter:
    def __init__(self, per_minute: int = 180):
        self.interval = 60.0 / per_minute
        self.lock = threading.Lock()
        self.next_t = 0.0

    def wait(self) -> None:
        with self.lock:
            now = time.monotonic()
            t = max(now, self.next_t)
            self.next_t = t + self.interval
        if t > now:
            time.sleep(t - now)


class AlpacaBars:
    def __init__(self, per_minute: int = 180):
        load_dotenv(os.path.join(os.getcwd(), ".env"))
        k, s = os.environ.get("ALPACA_API_KEY"), os.environ.get("ALPACA_SECRET_KEY")
        if not (k and s):
            raise RuntimeError("Alpaca keys missing from environment")
        self._h = {"APCA-API-KEY-ID": k, "APCA-API-SECRET-KEY": s}
        self._rl = _RateLimiter(per_minute)
        self._local = threading.local()
        self.n_requests = 0

    def _sess(self) -> requests.Session:
        if not hasattr(self._local, "s"):
            self._local.s = requests.Session()
        return self._local.s

    def get(self, symbols, start, end, timeframe="1Day", adjustment="raw"):
        """Return DataFrame [sym,t,o,h,l,c,v,n,vw] (t tz-aware UTC)."""
        params = {
            "symbols": ",".join(symbols),
            "timeframe": timeframe,
            "start": start,
            "end": end,
            "feed": "sip",
            "limit": 10000,
            "adjustment": adjustment,
        }
        rows = []
        tok = None
        while True:
            if tok:
                params["page_token"] = tok
            for attempt in range(8):
                self._rl.wait()
                try:
                    r = self._sess().get(
                        BASE, headers=self._h, params=params, timeout=90
                    )
                except requests.RequestException:
                    time.sleep(2 + 3 * attempt)
                    continue
                self.n_requests += 1
                if r.status_code == 200:
                    break
                if r.status_code in (429, 500, 502, 503, 504):
                    time.sleep(3 + 5 * attempt)
                    continue
                raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
            else:
                raise RuntimeError("bars request failed after retries")
            j = r.json()
            for sym, bars in (j.get("bars") or {}).items():
                for b in bars:
                    b["sym"] = sym
                rows.extend(bars)
            tok = j.get("next_page_token")
            if not tok:
                break
        if not rows:
            return pd.DataFrame(
                columns=["sym", "t", "o", "h", "l", "c", "v", "n", "vw"]
            )
        df = pd.DataFrame(rows)
        df["t"] = pd.to_datetime(df["t"], utc=True)
        return df


# ----------------------------------------------------------------------------- daily
def daily_path(sym: str, adjustment: str) -> str:
    return os.path.join(
        BAR_DIR, f"daily_{adjustment}", f"{sym.replace('/', '_')}.parquet"
    )


def fetch_daily(
    symbols,
    end: str,
    adjustment: str = "raw",
    batch: int = 40,
    workers: int = 3,
    client: AlpacaBars | None = None,
) -> None:
    """Resumable per-symbol daily cache from DAILY_START to `end`."""
    client = client or AlpacaBars()
    os.makedirs(os.path.join(BAR_DIR, f"daily_{adjustment}"), exist_ok=True)
    empty_fp = os.path.join(BAR_DIR, f"_empty_daily_{adjustment}.txt")
    empty = set(open(empty_fp).read().split()) if os.path.exists(empty_fp) else set()
    todo = [
        s
        for s in sorted(set(symbols))
        if s not in empty and not os.path.exists(daily_path(s, adjustment))
    ]
    chunks = [todo[i : i + batch] for i in range(0, len(todo), batch)]
    lock = threading.Lock()

    def work(chunk):
        df = client.get(chunk, DAILY_START, end, "1Day", adjustment)
        got = set(df["sym"].unique()) if len(df) else set()
        for sym, g in df.groupby("sym") if len(df) else []:
            g = g.copy()
            g["date"] = g["t"].dt.tz_convert(ET).dt.tz_localize(None).dt.normalize()
            g.drop(columns=["sym"]).sort_values("date").to_parquet(
                daily_path(sym, adjustment), index=False
            )
        with lock:
            with open(empty_fp, "a") as f:
                for s in set(chunk) - got:
                    f.write(s + "\n")
        return len(chunk)

    done = 0
    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(work, c) for c in chunks]
        for fu in as_completed(futs):
            done += fu.result()
            if done % 400 < batch:
                print(
                    f"daily {adjustment}: {done}/{len(todo)} symbols, "
                    f"req={client.n_requests}",
                    flush=True,
                )


def load_daily(sym: str, adjustment: str = "raw") -> pd.DataFrame | None:
    fp = daily_path(sym, adjustment)
    if not os.path.exists(fp):
        return None
    return pd.read_parquet(fp)


# ----------------------------------------------------------------------------- minute
def minute_path(day) -> str:
    return os.path.join(BAR_DIR, "minute", f"{pd.Timestamp(day):%Y-%m-%d}.parquet")


def minute_window(day, next_trading_day) -> tuple[str, str]:
    s = pd.Timestamp(day).tz_localize(ET) + pd.Timedelta(hours=4)
    e = pd.Timestamp(next_trading_day).tz_localize(ET) + pd.Timedelta(
        hours=10, minutes=31
    )
    return (
        s.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ"),
        e.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ"),
    )


def fetch_minute(
    day_symbols: dict,
    next_td: dict,
    batch: int = 60,
    workers: int = 3,
    client: AlpacaBars | None = None,
) -> None:
    """day_symbols: {acceptance date (Timestamp) -> set(symbols)}; one file per day.

    Resumable: a day is skipped if its file exists and contains a superset of the
    requested symbols (symbols with no bars are recorded in column-free sidecar).
    """
    client = client or AlpacaBars()
    os.makedirs(os.path.join(BAR_DIR, "minute"), exist_ok=True)

    def work(day, syms):
        fp = minute_path(day)
        side = fp + ".syms"
        have = set(open(side).read().split()) if os.path.exists(side) else set()
        need = sorted(set(syms) - have)
        if not need:
            return 0
        s, e = minute_window(day, next_td[day])
        frames = [
            client.get(need[i : i + batch], s, e, "1Min", "raw")
            for i in range(0, len(need), batch)
        ]
        new = pd.concat([f for f in frames if len(f)] or [frames[0]], ignore_index=True)
        if os.path.exists(fp):
            new = pd.concat([pd.read_parquet(fp), new], ignore_index=True)
        new.to_parquet(fp, index=False)
        with open(side, "w") as f:
            f.write("\n".join(sorted(have | set(need))))
        return 1

    items = sorted(day_symbols.items())
    done = 0
    with ThreadPoolExecutor(workers) as ex:
        futs = [ex.submit(work, d, s) for d, s in items]
        for i, fu in enumerate(as_completed(futs)):
            done += fu.result()
            if i % 200 == 0:
                print(
                    f"minute: {i}/{len(items)} days, fetched={done}, "
                    f"req={client.n_requests}",
                    flush=True,
                )


def load_minute(day) -> pd.DataFrame | None:
    fp = minute_path(day)
    if not os.path.exists(fp):
        return None
    df = pd.read_parquet(fp)
    df["t"] = pd.to_datetime(df["t"], utc=True).dt.tz_convert(ET)
    return df

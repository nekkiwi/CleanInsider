"""Yahoo 1-minute bars (incl. pre/post market) in fixed 7-day chunks, cached.

Yahoo serves 1m bars only for the last ~30 days and at most 8 days per request.
Chunk boundaries are fixed (UTC midnights) so every URL is reproducible and cached
by sha1(url). Rate limit (<= 1 req/s) via httpcache.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import httpcache as hc  # noqa: E402

CHUNKS = [
    ("2026-11-05", "2026-11-12"),
    ("2026-11-12", "2026-11-19"),
    ("2026-11-19", "2026-11-26"),
    ("2026-11-26", "2026-12-03"),
    ("2026-12-03", "2026-12-05"),
]


def _ts(s: str) -> int:
    return int(datetime.fromisoformat(s).replace(tzinfo=timezone.utc).timestamp())


def chunk_url(sym: str, a: str, b: str) -> str:
    return (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}?interval=1m"
        f"&period1={_ts(a)}&period2={_ts(b)}&includePrePost=true"
    )


def chunks_for(day: str) -> list[tuple[str, str]]:
    """The chunk holding `day` and the one before it (baseline volume)."""
    idx = [i for i, (a, b) in enumerate(CHUNKS) if a <= day < b]
    if not idx:
        return []
    i = idx[0]
    return [CHUNKS[j] for j in (i - 1, i) if j >= 0]


def load(sym: str, chunks: list[tuple[str, str]], fetch: bool = True) -> pd.DataFrame:
    frames = []
    for a, b in chunks:
        u = chunk_url(sym, a, b)
        if not fetch and not hc.cache_path(u).exists():
            continue
        body = hc.get(u, retries=2)
        if body is None:
            continue
        try:
            d = json.loads(body)
            r = d["chart"]["result"][0]
        except (ValueError, KeyError, IndexError, TypeError):
            continue
        ts = r.get("timestamp") or []
        q = (r.get("indicators", {}).get("quote") or [{}])[0]
        if not ts:
            continue
        f = pd.DataFrame(
            {
                "t": pd.to_datetime(ts, unit="s", utc=True),
                "o": q.get("open"),
                "h": q.get("high"),
                "l": q.get("low"),
                "c": q.get("close"),
                "v": q.get("volume"),
            }
        )
        frames.append(f)
    if not frames:
        return pd.DataFrame(columns=["t", "o", "h", "l", "c", "v"])
    df = pd.concat(frames).dropna(subset=["c"]).drop_duplicates("t").sort_values("t")
    return df.reset_index(drop=True)


if __name__ == "__main__":
    for sym in sys.argv[1:]:
        df = load(sym, CHUNKS)
        print(sym, len(df), df.t.min(), df.t.max(), hc.STATS)

"""Yahoo daily OHLCV (split-adjusted, not dividend-adjusted) for sample tickers + SPY.

Cached via httpcache (<= 1 Yahoo request / s). Output out/prices.parquet with
columns ticker, date, open, high, low, close, volume, raw_close (close x later
split factors, i.e. the price that actually printed that day), dollar_vol.

Usage: python research_next/8k/w2_departures/prices.py [sample_candidates|sample]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import httpcache  # noqa: E402

OUT = HERE / "out"


def yurl(sym: str) -> str:
    return (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}"
        "?interval=1d&range=10y&events=div%7Csplit"
    )


def ysym(t: str) -> str:
    return t.replace(".", "-").replace("/", "-").upper()


def parse(sym: str, b: bytes) -> pd.DataFrame | None:
    try:
        res = json.loads(b)["chart"]["result"]
    except (ValueError, KeyError, TypeError):
        return None
    if not res or "timestamp" not in res[0]:
        return None
    r = res[0]
    q = r["indicators"]["quote"][0]
    idx = pd.to_datetime(r["timestamp"], unit="s", utc=True).tz_convert("America/New_York")
    df = pd.DataFrame(
        {k: q[k] for k in ("open", "high", "low", "close", "volume")}, index=idx.normalize().date
    )
    df.index.name = "date"
    df = df.dropna(subset=["open", "close"])
    df = df[~df.index.duplicated(keep="last")]
    fac = pd.Series(1.0, index=df.index)
    for sp in (r.get("events", {}) or {}).get("splits", {}).values():
        d = pd.Timestamp(sp["date"], unit="s", tz="UTC").tz_convert("America/New_York").date()
        ratio = sp["numerator"] / sp["denominator"]
        if ratio > 0:
            fac[fac.index < d] *= ratio
    df["raw_close"] = df["close"] * fac
    df["dollar_vol"] = df["close"] * df["volume"]
    df["ticker"] = sym
    return df.reset_index()


def main(src: str = "sample_candidates") -> None:
    samp = pd.read_parquet(OUT / f"{src}.parquet")
    tickers = ["SPY"] + sorted({ysym(t) for t in samp["ticker"].dropna()})
    frames, missing = [], []
    for i, t in enumerate(tickers):
        b = httpcache.get(yurl(t))
        df = parse(t, b) if b else None
        if df is None or df.empty:
            missing.append(t)
        else:
            frames.append(df)
        if i % 100 == 0:
            print(f"{i}/{len(tickers)} missing={len(missing)}", httpcache.STATS, flush=True)
    px = pd.concat(frames, ignore_index=True)
    px.to_parquet(OUT / "prices.parquet")
    pd.Series(missing, name="ticker").to_csv(OUT / "prices_missing.csv", index=False)
    print("done", len(tickers), "missing", len(missing), flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "sample_candidates")

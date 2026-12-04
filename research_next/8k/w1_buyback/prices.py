"""Yahoo daily OHLCV (+ splits) and reported shares outstanding for the sample.

Yahoo chart API (interval=1d, range=10y, events=div,split): OHLC are split-
adjusted, not dividend-adjusted. We rebuild the *raw* close (for the $10 filter
and market cap) by undoing later splits. Shares outstanding come from the
fundamentals-timeseries endpoint (annual/quarterly OrdinarySharesNumber; only
about the last 4-5 years, so older events use the nearest available value).

Writes data/research_next/w1_buyback/prices/<SYM>.parquet and shares.parquet.
<= 1 request / second (httpcache rate class "yahoo"), every response cached.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import httpcache as hc  # noqa: E402

PX = hc.ROOT / "data" / "research_next" / "w1_buyback" / "prices"
PX.mkdir(parents=True, exist_ok=True)


def yahoo_symbol(t: str) -> str:
    return t.replace(".", "-").replace("/", "-")


def chart_url(sym: str) -> str:
    return (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{sym}"
        "?interval=1d&range=10y&events=div%2Csplit"
    )


def shares_url(sym: str) -> str:
    return (
        "https://query1.finance.yahoo.com/ws/fundamentals-timeseries/v1/finance/"
        f"timeseries/{sym}?type=quarterlyOrdinarySharesNumber,annualOrdinarySharesNumber"
        "&period1=1420070400&period2=1798761600"
    )


def chart_url_alt(sym: str) -> str:
    # fallback when the range=10y response is truncated (Yahoo sometimes
    # returns a single bar): explicit period, other host
    return (
        f"https://query2.finance.yahoo.com/v8/finance/chart/{sym}"
        "?interval=1d&period1=1483228800&period2=1798761600&events=div%2Csplit"
    )


def _result(b: bytes | None):
    if b is None:
        return None
    try:
        r = json.loads(b)["chart"]["result"][0]
    except (KeyError, TypeError, IndexError, json.JSONDecodeError):
        return None
    if not r or len(r.get("timestamp") or []) < 20:
        return None
    return r


def load_chart(ticker: str) -> pd.DataFrame | None:
    sym = yahoo_symbol(ticker)
    r = _result(hc.get(chart_url(sym)))
    if r is None:
        r = _result(hc.get(chart_url_alt(sym)))
    if r is None:
        return None
    q = r["indicators"]["quote"][0]
    idx = pd.to_datetime(r["timestamp"], unit="s", utc=True).tz_convert(
        "America/New_York"
    ).normalize().tz_localize(None)
    df = pd.DataFrame(
        {k: q.get(k) for k in ["open", "high", "low", "close", "volume"]}, index=idx
    )
    df = df[~df.index.duplicated(keep="last")].dropna(subset=["open", "close"])
    # raw close = adjusted close * product of split ratios after that day
    splits = (r.get("events") or {}).get("splits") or {}
    df["split_factor_after"] = 1.0
    for s in splits.values():
        d = pd.Timestamp(s["date"], unit="s", tz="UTC").tz_convert(
            "America/New_York").normalize().tz_localize(None)
        ratio = float(s["numerator"]) / float(s["denominator"])
        if ratio > 0:
            df.loc[df.index < d, "split_factor_after"] *= ratio
    df["raw_close"] = df["close"] * df["split_factor_after"]
    df["currency"] = r["meta"].get("currency")
    df["exchange"] = r["meta"].get("exchangeName")
    return df


def load_shares(ticker: str) -> pd.DataFrame:
    b = hc.get(shares_url(yahoo_symbol(ticker)))
    rows = []
    if b:
        try:
            res = json.loads(b)["timeseries"]["result"]
        except (KeyError, json.JSONDecodeError):
            res = []
        for blk in res or []:
            for k, v in blk.items():
                if k.endswith("OrdinarySharesNumber") and isinstance(v, list):
                    for e in v:
                        if e and e.get("reportedValue"):
                            rows.append((e["asOfDate"], e["reportedValue"]["raw"]))
    return pd.DataFrame(rows, columns=["asof", "shares"]).drop_duplicates("asof")


def main(tickers: list[str]) -> None:
    tickers = sorted(set(tickers) | {"SPY"})
    sh_rows = []
    missing = []
    for i, t in enumerate(tickers):
        out = PX / f"{yahoo_symbol(t)}.parquet"
        if not out.exists():
            df = load_chart(t)
            if df is None or len(df) < 5:
                missing.append(t)
                continue
            df.to_parquet(out)
        if t != "SPY":
            s = load_shares(t)
            s["ticker"] = t
            sh_rows.append(s)
        if i % 50 == 0:
            print(i, len(tickers), t, hc.STATS, flush=True)
    pd.concat(sh_rows).to_parquet(PX.parent / "shares.parquet")
    pd.Series(missing, name="ticker").to_csv(PX.parent / "missing_tickers.csv", index=False)
    print("missing", len(missing), "of", len(tickers))


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=int, default=1300)
    ap.add_argument("--partial", action="store_true")
    a = ap.parse_args()
    from build_sample import selected

    sel = selected(a.cap, a.partial)
    main(sel.ticker.dropna().tolist())

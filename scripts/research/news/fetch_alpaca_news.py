"""Download all Alpaca news day by day into the cache and summarise it.

    python scripts/research/news/fetch_alpaca_news.py [--start 2026-04-29]
        [--end 2026-12-03] [--no-fetch]

Writes ``news_dir()/alpaca/news_all.parquet`` (git-ignored, contains text) and only
aggregate tables to ``results/news/alpaca_*.csv``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import requests

from src.research.news import alpaca_news as N
from src.research.news.paths import data_root, load_env, news_dir

ET = "America/New_York"
RESULTS = ROOT / "results" / "news"


def us_assets() -> set[str]:
    """US-equity symbols known to Alpaca (all statuses); cached once."""
    fp = news_dir() / "alpaca" / "assets_us_equity.json"
    if not fp.exists():
        load_env()
        h = {
            "APCA-API-KEY-ID": os.environ.get("ALPACA_API_KEY", ""),
            "APCA-API-SECRET-KEY": os.environ.get("ALPACA_SECRET_KEY", ""),
        }
        rows = None
        for base in ("https://paper-api.alpaca.markets", "https://api.alpaca.markets"):
            r = requests.get(
                f"{base}/v2/assets",
                headers=h,
                params={"status": "all", "asset_class": "us_equity"},
                timeout=120,
            )
            if r.status_code == 200:
                rows = r.json()
                break
        if rows is None:
            raise RuntimeError("assets endpoint unavailable")
        keep = [
            {
                "symbol": a["symbol"],
                "exchange": a.get("exchange"),
                "status": a["status"],
            }
            for a in rows
        ]
        fp.write_text(json.dumps(keep))
    return {
        a["symbol"]
        for a in json.loads(fp.read_text())
        if a.get("exchange") in ("NYSE", "NASDAQ", "AMEX", "ARCA", "BATS")
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2026-04-29")
    ap.add_argument("--end", default="2026-12-03")
    ap.add_argument("--no-fetch", action="store_true")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--per-minute", type=int, default=90)
    a = ap.parse_args()

    days = pd.date_range(a.start, a.end, freq="D")
    client = None if a.no_fetch else N.AlpacaNews(per_minute=a.per_minute)
    todo = [d for d in days if not N.day_path(d).exists()]
    if client is not None and todo:

        def work(d):
            return d, len(N.fetch_day(client, d))

        with ThreadPoolExecutor(a.workers) as ex:
            for fu in as_completed([ex.submit(work, d) for d in todo]):
                d, n = fu.result()
                print(
                    f"{d:%Y-%m-%d}: {n} articles, req={client.n_requests}", flush=True
                )
    df = N.load_days(a.start, a.end)
    out = news_dir() / "alpaca" / "news_all.parquet"
    df.to_parquet(out, index=False)
    RESULTS.mkdir(parents=True, exist_ok=True)

    print(f"\nTOTAL articles {len(df)}  ids unique {df['id'].is_unique}")
    print(f"created_at span {df['created_at'].min()} .. {df['created_at'].max()}")
    print("sources:", df["source"].value_counts().to_dict())

    # counts per UTC day
    per_day = (
        df.assign(day=df["created_at"].dt.strftime("%Y-%m-%d"))
        .groupby("day")
        .size()
        .reindex(days.strftime("%Y-%m-%d"), fill_value=0)
        .rename("n")
    )
    per_day.to_frame().rename_axis("day_utc").to_csv(
        RESULTS / "alpaca_counts_per_day.csv"
    )
    dow = pd.to_datetime(per_day.index).dayofweek
    print(
        f"per-day: mean {per_day.mean():.1f} median {per_day.median():.0f} "
        f"min {per_day.min()} max {per_day.max()} zero-days {(per_day == 0).sum()}; "
        f"weekday mean {per_day[dow < 5].mean():.1f} weekend mean {per_day[dow >= 5].mean():.1f}"
    )
    monthly = df.groupby(df["created_at"].dt.strftime("%Y-%m")).size()
    print("monthly:", monthly.to_dict())

    # symbols
    assets = us_assets()
    has_sym = df["n_symbols"] > 0
    has_us = df["symbols"].map(lambda s: any(x in assets for x in s))
    print(
        f"n_symbols dist: {df['n_symbols'].value_counts().sort_index().head(8).to_dict()}"
        f"; share >=1 symbol {has_sym.mean():.3f}; share >=1 US-listed symbol "
        f"{has_us.mean():.3f} (assets list {len(assets)} symbols)"
    )
    n_distinct = len({s for ss in df["symbols"] for s in ss})
    print(f"distinct symbols tagged {n_distinct}")

    # created vs updated
    dif = (df["updated_at"] - df["created_at"]).dt.total_seconds()
    print(
        f"updated-created: share equal {(dif == 0).mean():.3f}, share >0 "
        f"{(dif > 0).mean():.3f}, share <0 {(dif < 0).mean():.3f}, "
        f"q50/q90/q99 of >0 (s) {dif[dif > 0].quantile([0.5, 0.9, 0.99]).round(0).tolist()}"
    )

    # duplicates
    hl = df["headline"].str.strip().str.lower()
    dup = df[hl.duplicated(keep=False) & (hl != "")]
    print(
        f"duplicate headlines: {dup['id'].nunique()} articles in "
        f"{hl[dup.index].nunique()} headline groups "
        f"({len(dup) / len(df):.3%} of articles)"
    )
    same_sym = df.assign(h=hl, s=df["symbols"].map(lambda x: ",".join(sorted(x))))
    d2 = same_sym[same_sym.duplicated(["h", "s"], keep=False) & (same_sym["h"] != "")]
    print(f"  same headline AND same symbol set: {len(d2)} articles")

    # coverage of our liquid universe
    ev = pd.read_parquet(data_root() / "research" / "events.parquet")
    t0 = pd.Timestamp(a.start, tz=ET)
    ev = ev[(ev["acceptance_dt"] >= t0) & ev["liquid"].fillna(False).astype(bool)]
    ex = df[["created_at", "symbols"]].explode("symbols").dropna()
    ex["ns"] = ex["created_at"].dt.tz_convert("UTC").dt.tz_localize(None)
    by_sym = {
        s: np.sort(g["ns"].to_numpy("datetime64[ns]")) for s, g in ex.groupby("symbols")
    }

    def covered(row, days_back=3) -> bool:
        ts = by_sym.get(row["ticker"])
        if ts is None:
            return False
        acc = row["acceptance_dt"].tz_convert("UTC").tz_localize(None)
        lo = np.datetime64(acc - pd.Timedelta(days=days_back), "ns")
        hi = np.datetime64(acc, "ns")
        return bool(np.searchsorted(ts, hi) > np.searchsorted(ts, lo))

    ev = ev.assign(cov=ev.apply(covered, axis=1))
    ev["any_ever"] = ev["ticker"].isin(by_sym.keys())
    rows = []
    for name, g in [
        ("liquid", ev),
        ("liquid_ceo_cfo", ev[ev["ceo_cfo"].fillna(False).astype(bool)]),
    ]:
        rows.append(
            {
                "subset": name,
                "n_events": len(g),
                "n_tickers": g["ticker"].nunique(),
                "share_article_prior_3d": round(g["cov"].mean(), 4),
                "share_ticker_ever_tagged": round(g["any_ever"].mean(), 4),
            }
        )
    cov = pd.DataFrame(rows)
    cov.to_csv(RESULTS / "alpaca_coverage.csv", index=False)
    print("\ncoverage (events since start):\n" + cov.to_string(index=False))


if __name__ == "__main__":
    main()

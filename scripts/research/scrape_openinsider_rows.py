"""R1: scrape row-level OpenInsider purchases (value >= $10k), 2009-01 -> 2026-12-02.

Resumable: one parquet per month in data/raw/oi_months/. The current (last) month
is always re-fetched. Combined output: data/raw/openinsider_rows.parquet.

Run from repo root:  python scripts/research/scrape_openinsider_rows.py
"""

import os
import sys
from datetime import date, timedelta

import pandas as pd
import requests

sys.path.insert(0, os.getcwd())
from src.research.openinsider_rows import clean_rows, fetch_range  # noqa: E402

OUT_DIR = os.path.join("data", "raw", "oi_months")
OUT = os.path.join("data", "raw", "openinsider_rows.parquet")
END = date(2026, 12, 2)


def months(start: date, end: date):
    d = start
    while d <= end:
        nxt = date(d.year + (d.month == 12), d.month % 12 + 1, 1)
        yield d, min(nxt - timedelta(days=1), end)
        d = nxt


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    sess = requests.Session()
    total_req = 0
    for s, e in months(date(2009, 1, 1), END):
        fp = os.path.join(OUT_DIR, f"{s:%Y-%m}.parquet")
        if os.path.exists(fp) and e < END:
            continue
        raw, n = fetch_range(s, e, sess)
        total_req += n
        raw["range_start"] = str(s)
        raw.to_parquet(fp, index=False)
        print(f"{s:%Y-%m}: rows={len(raw)} req={n}", flush=True)
    frames = [
        pd.read_parquet(os.path.join(OUT_DIR, f))
        for f in sorted(os.listdir(OUT_DIR))
        if f.endswith(".parquet")
    ]
    raw = pd.concat([f for f in frames if not f.empty], ignore_index=True)
    df = clean_rows(raw)
    n0 = len(df)
    df = df.drop_duplicates(
        subset=[
            "accession",
            "ticker",
            "insider_cik",
            "trade_date_raw",
            "qty_raw",
            "price_raw",
        ]
    )
    df = df[df["trade_type"].str.startswith("P")]
    df = df.sort_values("acceptance_dt").reset_index(drop=True)
    df.to_parquet(OUT, index=False)
    print(f"total requests this run={total_req}; rows={n0} -> dedup {len(df)}")
    print(df.groupby(df["acceptance_dt"].dt.year).size().to_string())


if __name__ == "__main__":
    main()

"""Download + parse the EDGAR quarterly full index for Schedule 13D filings.

56 requests (2013Q1..2026Q4, ``master.idx``), <= 2 req/s, each cached gzipped
under ``data/research_13d/index/`` and never refetched. Writes
``data/research_13d/index_13d.parquet`` (one row per accession x CIK) and an
audit of every form-type string containing "13D".

Usage: python scripts/research/13d/fetch_index.py [--start 2013 1] [--end 2026 4]
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src.research import sec13d  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--start", nargs=2, type=int, default=[2013, 1])
    ap.add_argument("--end", nargs=2, type=int, default=[2026, 4])
    ap.add_argument("--cache-dir", type=Path, default=sec13d.DEFAULT_CACHE)
    args = ap.parse_args()

    client, session = sec13d.make_client(sec13d.user_agent())
    cache = args.cache_dir
    cache.mkdir(parents=True, exist_ok=True)

    frames, audit = [], {}
    for year, qtr in sec13d.quarters(tuple(args.start), tuple(args.end)):
        raw = sec13d.fetch_index(client, year, qtr, cache)
        text = raw.decode("latin-1")
        df = sec13d.parse_master_index(text)
        df["quarter"] = f"{year}Q{qtr}"
        frames.append(df)
        for form, n in sec13d.form_types_matching(text).items():
            audit[(year, form)] = audit.get((year, form), 0) + n
        print(f"{year}Q{qtr}: {len(df)} rows, {df['accession'].nunique()} accessions")

    idx = pd.concat(frames, ignore_index=True).drop_duplicates(
        ["accession", "form_type", "cik"]
    )
    out = cache / "index_13d.parquet"
    idx.to_parquet(out, index=False)
    pd.DataFrame(
        [(y, f, n) for (y, f), n in sorted(audit.items())],
        columns=["year", "form_type", "rows"],
    ).to_csv(cache / "form_type_audit_13d.csv", index=False)
    msg = (
        f"{datetime.now().isoformat(timespec='seconds')} fetch_index: "
        f"{len(idx)} rows, {idx['accession'].nunique()} accessions, "
        f"{session.n_requests} SEC requests"
    )
    with open(cache / "fetch_log.txt", "a", encoding="utf-8") as fh:
        fh.write(msg + "\n")
    print(msg)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

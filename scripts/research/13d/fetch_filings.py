"""Fetch Schedule 13D full submissions (header + all documents) for a list.

Input: a parquet or CSV with ``accession`` and ``cik`` columns (several rows per
accession are fine; the first CIK is used). Fetches
``Archives/edgar/data/{cik}/{acc_nodash}/{accession}.txt`` at <= 2 req/s,
caches each gzipped under ``data/research_13d/edgar/{yy}/`` and skips cached
accessions, so a rerun resumes. Progress goes to ``data/research_13d/fetch_log.txt``.

Optional ``--parse-out``: parse every listed (cached) submission into one
parquet row each (header + Item 4 / percent / amendment / CUSIP).

Usage: python scripts/research/13d/fetch_filings.py LIST.parquet [--limit N]
       [--parse-out parsed.parquet]
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src.research import sec13d  # noqa: E402


def read_list(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    missing = {"accession", "cik"} - set(df.columns)
    if missing:
        raise SystemExit(f"{path}: missing columns {sorted(missing)}")
    return df.drop_duplicates("accession")[["accession", "cik"]]


def parse_cached(accessions: list[str], cache: Path) -> pd.DataFrame:
    rows = []
    for acc in accessions:
        text = sec13d.load_submission(acc, cache)
        if text is None:
            continue
        rec = sec13d.parse_submission(text)
        rec["accession"] = rec["accession"] or acc
        rec["size_kb"] = len(text.encode("utf-8", errors="replace")) / 1024
        rows.append(rec)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("accession_list", type=Path)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--cache-dir", type=Path, default=sec13d.DEFAULT_CACHE)
    ap.add_argument("--parse-out", type=Path, default=None)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    todo = read_list(args.accession_list)
    if args.limit:
        todo = todo.head(args.limit)
    cache = args.cache_dir
    cache.mkdir(parents=True, exist_ok=True)
    log_path = cache / "fetch_log.txt"
    client, session = sec13d.make_client(sec13d.user_agent())
    stats = sec13d.fetch_submissions(
        client,
        zip(todo["accession"], todo["cik"].astype(int)),
        cache_dir=cache,
        log_path=log_path,
    )
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write(
            f"{datetime.now().isoformat(timespec='seconds')} fetch_filings "
            f"{args.accession_list.name}: {stats}, {session.n_requests} SEC requests\n"
        )
    print(stats, f"SEC requests: {session.n_requests}")
    if args.parse_out:
        parsed = parse_cached(list(todo["accession"]), cache)
        parsed.to_parquet(args.parse_out, index=False)
        print(f"parsed {len(parsed)} -> {args.parse_out}")


if __name__ == "__main__":
    main()

"""Download the Finansinspektionen insynsregister (MAR PDMR transactions).

Fetches CSV exports by adaptive publication-date window (the export truncates
at 1000 rows; capped windows are split; cached under ``<data-dir>/raw/``,
<= 1 request/s, closed windows never refetched) and writes the
parsed frame to ``<data-dir>/transactions.parquet`` (pickle if pyarrow is
missing). The parquet holds personal names: it stays in the git-ignored data dir.

    python scripts/research/eu_mar/fetch_fi_se.py --start 2016-07-01 --end today
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from datetime import date
from pathlib import Path

import requests

sys.path.insert(0, os.getcwd())
from src.research.eu_mar import fi_se  # noqa: E402

DEFAULT_DATA_DIR = Path("data") / "research_eu_mar" / "fi_se"


def _day(s: str) -> date:
    return date.today() if s == "today" else date.fromisoformat(s)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--start", type=_day, default=fi_se.MAR_START)
    ap.add_argument("--end", type=_day, default=date.today())
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument(
        "--target-rows",
        type=int,
        default=650,
        help="rows aimed at per request (export caps at 1000)",
    )
    ap.add_argument("--no-parse", action="store_true")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    raw_dir = args.data_dir / "raw"
    n = fi_se.download(
        args.start, args.end, raw_dir, requests.Session(), target_rows=args.target_rows
    )
    logging.info("fetched %d export windows", n)
    if args.no_parse:
        return
    df = fi_se.load_cached(raw_dir)
    out = args.data_dir / "transactions.parquet"
    try:
        df.to_parquet(out, index=False)
    except ImportError:
        out = out.with_suffix(".pkl")
        df.to_pickle(out)
    logging.info(
        "parsed %d rows (%s..%s) -> %s",
        len(df),
        df["published_at"].min(),
        df["published_at"].max(),
        out,
    )


if __name__ == "__main__":
    main()

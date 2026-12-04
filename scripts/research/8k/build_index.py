"""8-K index from the SEC submissions bulk file (outcome-free).

  step 1  raw:     submissions.zip -> data/research_8k/index_8k_raw.parquet
                   (every 8-K / 8-K/A row, acceptanceDateTime kept as the raw string)
  step 2  verify:  scripts/research/8k/verify_acceptance.py decides the time zone
                   convention of acceptanceDateTime against filing headers
  step 3  final:   apply the verified convention, keep acceptance in
                   2016-01-04 .. 2026-11-24 ET -> data/research_8k/index_8k.parquet

Usage: build_index.py raw | final --convention et|utc
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import pandas as pd  # noqa: E402

from src.research.edgar8k import (  # noqa: E402
    STUDY_END,
    STUDY_START,
    data_dir,
    parse_items,
    parse_submissions_acceptance,
    parse_submissions_zip,
)


def build_raw() -> None:
    src = data_dir() / "bulk" / "submissions.zip"
    df = parse_submissions_zip(src)
    df.to_parquet(data_dir() / "index_8k_raw.parquet", index=False)
    logging.info(
        "raw index: %d rows, %d accessions", len(df), df["accessionNumber"].nunique()
    )


def build_final(convention: str) -> None:
    df = pd.read_parquet(data_dir() / "index_8k_raw.parquet")
    df = df[df["acceptanceDateTime"].fillna("").str.len() >= 19].copy()
    acc = [
        parse_submissions_acceptance(v, convention) for v in df["acceptanceDateTime"]
    ]
    df["acceptance_dt"] = pd.DatetimeIndex(acc).tz_convert("America/New_York")
    d = df["acceptance_dt"].dt.date
    df = df[(d >= STUDY_START) & (d <= STUDY_END)].copy()
    df["items"] = df["items"].map(lambda v: ",".join(parse_items(v)))
    out = pd.DataFrame(
        {
            "cik": df["cik"].astype("int64"),
            "accession": df["accessionNumber"],
            "form": df["form"],
            "is_amendment": df["form"].eq("8-K/A"),
            "filing_date": pd.to_datetime(df["filingDate"]).dt.date,
            "acceptance_dt": df["acceptance_dt"],
            "acceptance_raw": df["acceptanceDateTime"],
            "items": df["items"],
            "primary_doc": df["primaryDocument"],
        }
    ).sort_values(["acceptance_dt", "accession", "cik"])
    out.to_parquet(data_dir() / "index_8k.parquet", index=False)
    logging.info(
        "final index (%s): %d rows, %d accessions, 8-K=%d 8-K/A=%d",
        convention,
        len(out),
        out["accession"].nunique(),
        int((out["form"] == "8-K").sum()),
        int((out["form"] == "8-K/A").sum()),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["raw", "final"])
    ap.add_argument("--convention", choices=["et", "utc"])
    a = ap.parse_args()
    if a.step == "raw":
        build_raw()
    else:
        if not a.convention:
            ap.error("final needs --convention (from verify_acceptance.py)")
        build_final(a.convention)

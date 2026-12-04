"""Verify the time-zone convention of submissions ``acceptanceDateTime`` (PREREG §2).

Samples 8-K filings across 2016-2026, both DST and standard-time months, morning /
RTH / after-hours raw times, fetches each filing's header (``.hdr.sgml``,
``ACCEPTANCE-DATETIME``, local Eastern time) and compares it with the submissions
value read as ET wall clock (``et``) and as genuine UTC (``utc``).

Writes data/research_8k/acceptance_verification.parquet and prints the verdict.
Usage: verify_acceptance.py [--n-per-cell 1]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import pandas as pd  # noqa: E402

from src.research.edgar8k import (  # noqa: E402
    SecClient,
    SecHTTPError,
    data_dir,
    filing_base_url,
    header_url,
    parse_header_acceptance,
    parse_submissions_acceptance,
)


def sample(df: pd.DataFrame, n_per_cell: int, seed: int = 8) -> pd.DataFrame:
    s = df["acceptanceDateTime"].fillna("")
    df = df[s.str.len() >= 19].copy()
    raw = pd.to_datetime(df["acceptanceDateTime"].str[:19])
    df["year"] = raw.dt.year
    df["month"] = raw.dt.month
    df["day"] = raw.dt.day
    df = df[(df["year"] >= 2016) & (df["year"] <= 2026)]
    # DST-switch weeks (2nd Sunday of March is day 8-14; 1st Sunday of Nov 1-7)
    trans = df[
        ((df["month"] == 3) & df["day"].between(8, 21))
        | ((df["month"] == 11) & df["day"].between(1, 14))
    ].copy()
    trans["dst"] = trans["month"].eq(3)
    trans["band"] = "dst_switch_week"
    trans = pd.concat(
        g.sample(1, random_state=seed)
        for _, g in trans.groupby(["year", "month"], observed=True)
    )
    df = df[df["month"].isin([1, 2, 7, 8])]
    df["dst"] = df["month"].isin([7, 8])
    h = raw.dt.hour + raw.dt.minute / 60
    df["band"] = pd.cut(
        h.loc[df.index], [-1, 9.5, 16, 24], labels=["early", "mid", "late"]
    )
    cells = df.groupby(["year", "dst", "band"], observed=True)
    parts = [g.sample(min(len(g), n_per_cell), random_state=seed) for _, g in cells]
    # 2016-2026 x dst x 3 raw (UTC-digit) bands ~ 66 at 1 per cell, + ~22 switch weeks
    return pd.concat(parts + [trans])


def main(n_per_cell: int) -> None:
    raw = pd.read_parquet(data_dir() / "index_8k_raw.parquet")
    raw = raw[raw["form"] == "8-K"]
    smp = sample(raw, n_per_cell)
    c = SecClient(per_second=1.5)
    rows = []
    for r in smp.itertuples():
        acc, cik = r.accessionNumber, int(r.cik)
        try:
            txt = c.get(header_url(cik, acc)).decode("latin-1")
        except SecHTTPError:
            txt = c.get(f"{filing_base_url(cik, acc)}/{acc}-index-headers.html").decode(
                "latin-1"
            )
        hdr = parse_header_acceptance(txt)
        et = parse_submissions_acceptance(r.acceptanceDateTime, "et")
        utc = parse_submissions_acceptance(r.acceptanceDateTime, "utc")
        rows.append(
            {
                "cik": cik,
                "accession": acc,
                "submissions_raw": r.acceptanceDateTime,
                "header_et": hdr,
                "dst": bool(r.dst),
                "band": str(r.band),
                "match_et": hdr is not None and hdr == et,
                "match_utc": hdr is not None and hdr == utc,
                "diff_et_s": None if hdr is None else (et - hdr).total_seconds(),
            }
        )
    out = pd.DataFrame(rows)
    out["header_et"] = out["header_et"].astype(str)
    out.to_parquet(data_dir() / "acceptance_verification.parquet", index=False)
    pd.set_option("display.width", 200)
    print(out.drop(columns=["cik"]).to_string(index=False))
    print(
        f"\nN={len(out)}  match_et={int(out.match_et.sum())}  "
        f"match_utc={int(out.match_utc.sum())}  "
        f"header_missing={int(out.diff_et_s.isna().sum())}  requests={c.n_requests}"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-per-cell", type=int, default=1)
    main(ap.parse_args().n_per_cell)

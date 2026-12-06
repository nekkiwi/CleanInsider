"""PIT shares outstanding from the XBRL companyfacts bulk file (PREREG §3.2).

data/research_8k/bulk/companyfacts.zip -> data/research_8k/shares_pit.parquet with
columns cik, tag, unit, val, end, filed, accn, form, fy, fp for
dei:EntityCommonStockSharesOutstanding and us-gaap:CommonStockSharesOutstanding.
Sizing later uses the latest fact FILED strictly before the acceptance date.
"""

from __future__ import annotations

import json
import logging
import re
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import pandas as pd  # noqa: E402

from src.research.edgar8k import data_dir  # noqa: E402

TAGS = (
    ("dei", "EntityCommonStockSharesOutstanding"),
    ("us-gaap", "CommonStockSharesOutstanding"),
)
_NAME = re.compile(r"CIK(\d{10})\.json$")


def facts_rows(raw: bytes, cik: int) -> list[dict]:
    if b"SharesOutstanding" not in raw:
        return []
    j = json.loads(raw)
    out = []
    for tax, tag in TAGS:
        node = ((j.get("facts") or {}).get(tax) or {}).get(tag) or {}
        for unit, facts in (node.get("units") or {}).items():
            for f in facts:
                out.append(
                    {
                        "cik": cik,
                        "tag": tag,
                        "unit": unit,
                        "val": f.get("val"),
                        "end": f.get("end"),
                        "filed": f.get("filed"),
                        "accn": f.get("accn"),
                        "form": f.get("form"),
                        "fy": f.get("fy"),
                        "fp": f.get("fp"),
                    }
                )
    return out


def _chunk(args) -> list[dict]:
    path, names = args
    rows: list[dict] = []
    with zipfile.ZipFile(path) as z:
        for n in names:
            rows.extend(facts_rows(z.read(n), int(_NAME.search(n).group(1))))
    return rows


def main() -> None:
    zp = data_dir() / "bulk" / "companyfacts.zip"
    with zipfile.ZipFile(zp) as z:
        names = [n for n in z.namelist() if _NAME.search(n)]
    chunks = [(str(zp), names[i : i + 1000]) for i in range(0, len(names), 1000)]
    rows: list[dict] = []
    with ProcessPoolExecutor(6) as ex:
        for k, part in enumerate(ex.map(_chunk, chunks)):
            rows.extend(part)
            if k % 20 == 0:
                logging.info(
                    "companyfacts chunk %d/%d rows %d", k, len(chunks), len(rows)
                )
    df = pd.DataFrame(rows)
    df["val"] = pd.to_numeric(df["val"], errors="coerce")
    df["end"] = pd.to_datetime(df["end"], errors="coerce")
    df["filed"] = pd.to_datetime(df["filed"], errors="coerce")
    df.to_parquet(data_dir() / "shares_pit.parquet", index=False)
    logging.info(
        "shares_pit: %d facts, %d ciks; by tag %s",
        len(df),
        df["cik"].nunique(),
        df["tag"].value_counts().to_dict(),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    main()

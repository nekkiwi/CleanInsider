"""Download the SEC bulk files of the 8-K study (one request each, resumable).

  submissions.zip    EDGAR submissions (8-K index with acceptanceDateTime + items)
  company_tickers    current SEC ticker map (last-resort ticker tier)
  form345 zips       DERA insider-transaction data sets, all codes (PIT tickers)
  companyfacts.zip   XBRL company facts (PIT shares outstanding)

Writes under data/research_8k/bulk/. Usage: fetch_bulk.py [all|submissions|...]
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.research.edgar8k import SecClient, SecHTTPError, data_dir  # noqa: E402

SUBMISSIONS = "https://www.sec.gov/Archives/edgar/daily-index/bulkdata/submissions.zip"
COMPANYFACTS = "https://www.sec.gov/Archives/edgar/daily-index/xbrl/companyfacts.zip"
TICKERS = "https://www.sec.gov/files/company_tickers.json"
F345 = (
    "https://www.sec.gov/files/structureddata/data/insider-transactions-data-sets/"
    "{y}q{q}_form345.zip"
)


def main(what: str = "all") -> None:
    bulk = data_dir() / "bulk"
    c = SecClient(per_second=1.0)
    if what in ("all", "tickers"):
        c.download(TICKERS, bulk / "company_tickers.json")
    if what in ("all", "submissions"):
        c.download(SUBMISSIONS, bulk / "submissions.zip")
    if what in ("all", "form345"):
        for y in range(2014, 2027):
            for q in range(1, 5):
                dest = bulk / "form345" / f"{y}q{q}_form345.zip"
                try:
                    c.download(F345.format(y=y, q=q), dest)
                    logging.info("form345 %dq%d ok", y, q)
                except SecHTTPError as e:
                    logging.info("form345 %dq%d unavailable (%d)", y, q, e.status)
    if what in ("all", "companyfacts"):
        c.download(COMPANYFACTS, bulk / "companyfacts.zip")
    logging.info("bulk done, requests=%d", c.n_requests)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.FileHandler(data_dir() / "fetch_bulk.log"),
            logging.StreamHandler(),
        ],
    )
    main(sys.argv[1] if len(sys.argv) > 1 else "all")

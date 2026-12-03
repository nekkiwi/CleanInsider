"""Build the offline source-parity fixture: research (OpenInsider) filings vs the
SEC Form 4 documents the live daemon parses.

Samples ~150 research filings accepted 2024-01-01..2026-12-02 (half that qualify
under the pre-registered rule, half CEO/CFO-free), fetches each filing's EDGAR
index page + primary Form 4 XML through the LIVE client/parsers
(``src.live.edgar_feed``) and stores everything gzipped under
``tests/live/fixtures/source_parity/sample.jsonl.gz`` so
``tests/live/test_source_parity.py`` re-checks agreement offline.

Read-only SEC fetches, <= 5 req/s, descriptive User-Agent. Run from repo root:
    python scripts/research/fetch_source_parity_sample.py [--n 150] [--seed 7]
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import sys

import pandas as pd

sys.path.insert(0, os.getcwd())
from src.live.edgar_feed import EdgarClient, parse_filing_index  # noqa: E402

UA = "CleanInsiderResearch research@example.com"
OUT = os.path.join("tests", "live", "fixtures", "source_parity", "sample.jsonl.gz")
ET = "America/New_York"
_FOLDER = re.compile(r"(https?://www\.sec\.gov/Archives/edgar/data/\d+/\d{18}/)")


def sample(n: int, seed: int) -> pd.DataFrame:
    ev = pd.read_parquet(os.path.join("data", "research", "events.parquet"))
    lo = pd.Timestamp("2024-01-01", tz=ET)
    hi = pd.Timestamp("2026-12-03", tz=ET)
    ev = ev[(ev["acceptance_dt"] >= lo) & (ev["acceptance_dt"] < hi)]
    ev = ev[ev["sec_url"].fillna("").str.contains("/Archives/edgar/data/")]
    q = ev[ev["r_liquid_ceocfo"]]
    nq = ev[~ev["ceo_cfo"] & ~ev["amended"]]
    half = n // 2
    return pd.concat(
        [
            q.sample(half, random_state=seed).assign(group="qualifying"),
            nq.sample(n - half, random_state=seed).assign(group="not_ceo_cfo"),
        ]
    ).reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    s = sample(a.n, a.seed)
    client = EdgarClient(UA, max_per_second=4)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    recs = []
    for i, r in enumerate(s.itertuples(index=False)):
        m = _FOLDER.search(r.sec_url.replace("http://", "https://"))
        rec = {
            "accession": r.accession,
            "group": r.group,
            "research": {
                "ticker": r.ticker,
                "acceptance_dt": r.acceptance_dt.isoformat(),
                "title": r.title,
                "insider_name": r.insider_name,
                "insider_key": str(r.insider_key),
                "value": float(r.value),
                "qty": float(r.qty),
                "price": float(r.price) if pd.notna(r.price) else None,
                "is_ceo": bool(r.is_ceo),
                "is_cfo": bool(r.is_cfo),
                "ceo_cfo": bool(r.ceo_cfo),
                "x_flags": r.x_flags,
            },
            "index_url": None,
            "xml_url": None,
            "accepted_at": None,
            "xml": None,
            "error": None,
        }
        try:
            if m is None:
                raise ValueError(f"no folder in {r.sec_url}")
            idx_url = m.group(1) + f"{r.accession}-index.htm"
            rec["index_url"] = idx_url
            html = client.get(idx_url).decode("utf-8", errors="replace")
            xml_url, acc_at = parse_filing_index(html)
            rec["xml_url"] = xml_url
            rec["accepted_at"] = acc_at.isoformat() if acc_at else None
            if xml_url is None:
                raise ValueError("no primary xml in index")
            rec["xml"] = client.get(xml_url).decode("utf-8", errors="replace")
        except Exception as e:  # noqa: BLE001 - recorded in the fixture
            rec["error"] = f"{type(e).__name__}: {e}"[:300]
        recs.append(rec)
        if (i + 1) % 25 == 0:
            print(f"{i + 1}/{len(s)}", flush=True)
    with gzip.open(OUT, "wt", encoding="utf-8") as fh:
        for rec in recs:
            fh.write(json.dumps(rec) + "\n")
    print(
        f"wrote {len(recs)} records ({sum(r['error'] is None for r in recs)} ok) "
        f"to {OUT}"
    )


if __name__ == "__main__":
    main()

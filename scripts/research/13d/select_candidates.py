"""Outcome-free candidate list of 13D accessions to fetch from SEC.

From ``D13/index_13d.parquet`` (date_filed 2016-01-04 .. 2026-12-03):

* (a) every initial 13D (``SC 13D`` / ``SCHEDULE 13D``) where some index CIK
  maps to a point-in-time ticker that passes the loose PREFILTER liquidity rule;
* (b) every amendment (``SC 13D/A`` / ``SCHEDULE 13D/A``) passing the same
  screen where another (non-subject) row's company name matches the activist
  list in any tier.

The ticker is looked up with ``ticker_at(cik, date_filed)`` and, for evening
filings dated the next day, also ``ticker_at(cik, date_filed - 1)``; liquidity
is judged on bars strictly before ``date_filed - 1`` (one calendar day of slack).
The screen only decides what to fetch; the event table re-applies the strict
rules on the acceptance timestamp. No prices after the anchor are read.

Usage: python scripts/research/13d/select_candidates.py [--out D13/candidates_13d.parquet]
"""

from __future__ import annotations

import argparse
import sys
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src.research import bars13d  # noqa: E402
from src.research.activists_13d import TIER_ORDER, is_activist  # noqa: E402
from src.research.ticker_pit import TickerPIT  # noqa: E402

START, END = date(2016, 1, 4), date(2026, 12, 3)
INITIAL = {"SC 13D", "SCHEDULE 13D"}
AMEND = {"SC 13D/A", "SCHEDULE 13D/A"}
EST_REQ_PER_S = 2.0


def screen(idx: pd.DataFrame, pit: TickerPIT, panel) -> pd.DataFrame:
    """One row per index row with ``prefilter_ok`` and ``activist_any_name``."""
    out = idx.copy()
    liq_cache: dict[tuple[str, date], bool] = {}
    ok, tick = [], []
    for cik, filed in zip(out["cik"], out["date_filed"]):
        anchor = filed - timedelta(days=1)
        syms = []
        for day in (filed, anchor):
            hit = pit.ticker_at(cik, day)
            if hit is not None and hit.ticker not in syms:
                syms.append(hit.ticker)
        passed = None
        for s in syms:
            key = (s, anchor)
            if key not in liq_cache:
                liq_cache[key] = bars13d.is_liquid(panel, s, anchor, bars13d.PREFILTER)
            if liq_cache[key]:
                passed = s
                break
        ok.append(passed is not None)
        tick.append(passed or (syms[0] if syms else None))
    out["prefilter_ok"] = ok
    out["pit_ticker"] = tick
    out["activist_any"] = [
        is_activist(n, TIER_ORDER)[0] for n in out["company_name"].fillna("")
    ]
    return out


def select(scr: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for acc, g in scr.groupby("accession", sort=False):
        form = g["form_type"].iloc[0]
        liquid = g[g["prefilter_ok"]]
        if liquid.empty:
            continue
        if form in INITIAL:
            stream = "a_initial"
        elif form in AMEND:
            # activist on a row other than the (liquid) putative subject row
            others = [
                bool(r.activist_any) and any(c != r.cik for c in liquid["cik"])
                for r in g.itertuples()
            ]
            if not any(others):
                continue
            stream = "b_amend_activist"
        else:
            continue
        rows.append(
            {
                "accession": acc,
                "cik": int(liquid["cik"].iloc[0]),
                "form_type": form,
                "date_filed": g["date_filed"].iloc[0],
                "stream": stream,
                "pit_ticker": liquid["pit_ticker"].iloc[0],
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--out", type=Path, default=Path(bars13d.D13_DIR) / "candidates_13d.parquet"
    )
    args = ap.parse_args()
    idx = pd.read_parquet(Path(bars13d.D13_DIR) / "index_13d.parquet")
    idx = idx[(idx["date_filed"] >= START) & (idx["date_filed"] <= END)]
    idx = idx[idx["form_type"].isin(INITIAL | AMEND)].reset_index(drop=True)
    pit = TickerPIT.load()
    panel = bars13d.panel()
    scr = screen(idx, pit, panel)
    cand = select(scr).sort_values(["date_filed", "accession"]).reset_index(drop=True)
    cand.to_parquet(args.out, index=False)
    n_idx = idx.groupby("form_type")["accession"].nunique().to_dict()
    counts = cand["stream"].value_counts().to_dict()
    print(f"index accessions in window: {n_idx}")
    print(f"candidates: {counts}; total {len(cand)}")
    hours = len(cand) / EST_REQ_PER_S / 3600
    print(f"estimated fetch time at {EST_REQ_PER_S:g} req/s: {hours:.2f} h")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()

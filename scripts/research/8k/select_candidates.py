"""Buyback candidates via EDGAR full-text search (EFTS) + candidate counts.

  efts    run the query set over 2016-01-01 .. 2026-11-30 in quarterly slices (split
          further when a slice hits the 10k cap), every page cached on disk
          -> data/research_8k/efts_hits.parquet (one row per query x document hit)
  broad   the single term "repurchase", all hits on 80 random weekdays (seed 8):
          recall frame for PREREG §3.4 (cluster sample by day), not used to select
          candidates; 0.2 req/s so it can run next to the body fetch
          -> data/research_8k/efts_hits_broad.parquet
  merge   aggregate hits per accession into filings_8k.parquet (is_bb_candidate,
          efts_*), print counts class x universe x session x period

Query set (labels): an accession is a buyback candidate if any NARROW query hits
one of its documents. EFTS matches exact phrases with light stemming.
Usage: select_candidates.py efts|broad|merge
"""

from __future__ import annotations

import logging
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import pandas as pd  # noqa: E402

from src.research.edgar8k import SecClient, data_dir, efts_search  # noqa: E402

NARROW = {
    "repurchase_program": '"repurchase program"',
    "share_repurchase": '"share repurchase"',
    "stock_repurchase": '"stock repurchase"',
    "repurchase_authorization": '"repurchase authorization" OR "repurchase authorisation"',
    "authorized_repurchase": '"authorized the repurchase" OR "approved the repurchase"'
    ' OR "authorized the company to repurchase" OR "to repurchase up to"',
    "buyback": '"buyback" OR "buy back" OR "buy-back"',
    "repurchase_plan": '"repurchase plan"',
    "purchase_program": '"share purchase program" OR "stock purchase program"'
    ' OR "normal course issuer bid"',
}
BROAD = {"broad_repurchase": "repurchase"}
START, END = date(2016, 1, 1), date(2026, 11, 30)


def quarters(start: date, end: date):
    d = start
    while d <= end:
        nxt = date(d.year + (d.month > 9), (d.month + 2) % 12 + 1, 1)
        yield d, min(end, nxt - timedelta(days=1))
        d = nxt


def sample_days(n: int = 80, seed: int = 8) -> list[tuple[date, date]]:
    """``n`` random weekdays in [START, END] (seed 8) as one-day slices."""
    days = pd.Series(pd.bdate_range(START, END))
    pick = days.sample(n, random_state=seed).sort_values()
    return [(d.date(), d.date()) for d in pick]


def run_queries(
    queries: dict, out_name: str, slices=None, rate: float = 1.5, workers: int = 3
) -> None:
    # EFTS is latency-bound: worker threads share one rate limiter
    c = SecClient(per_second=rate)
    slices = list(slices or quarters(START, END))
    tasks = [(lab, q, a, b) for lab, q in queries.items() for a, b in slices]

    def work(t):
        lab, q, a, b = t
        return [dict(h, query=lab) for h in efts_search(c, q, a, b)]

    rows = []
    with ThreadPoolExecutor(workers) as ex:
        for k, part in enumerate(ex.map(work, tasks)):
            rows.extend(part)
            if k % 20 == 0:
                logging.info(
                    "efts %d/%d slices, %d hits, requests=%d cache=%d",
                    k + 1,
                    len(tasks),
                    len(rows),
                    c.n_requests,
                    c.n_cache_hits,
                )
    df = pd.DataFrame(rows)
    df["ciks"] = df["ciks"].map(lambda v: ",".join(str(x) for x in v))
    df.to_parquet(data_dir() / out_name, index=False)
    logging.info("%s: %d rows, %d accessions", out_name, len(df), df["adsh"].nunique())


def period(ts: pd.Series) -> pd.Series:
    return pd.Series(
        ["IS" if t.year <= 2022 else "HO" for t in ts], index=ts.index, dtype=object
    )


def merge() -> None:
    fp = data_dir() / "filings_8k.parquet"
    ev = pd.read_parquet(fp)
    hits = pd.read_parquet(data_dir() / "efts_hits.parquet")
    agg = hits.groupby("adsh").agg(
        efts_queries=("query", lambda s: "|".join(sorted(set(s)))),
        efts_docs=("doc", lambda s: "|".join(sorted(set(s)))),
        efts_file_types=("file_type", lambda s: "|".join(sorted(set(map(str, s))))),
        efts_items=("items", "first"),
    )
    ev = ev.drop(
        columns=[
            "efts_queries",
            "efts_docs",
            "efts_file_types",
            "efts_items",
            "is_bb_candidate",
        ]
    ).merge(agg, left_on="accession", right_index=True, how="left")
    for col in ("efts_queries", "efts_docs", "efts_file_types", "efts_items"):
        ev[col] = ev[col].fillna("")
    ev["is_bb_candidate"] = ev["efts_queries"].ne("")
    broad = data_dir() / "efts_hits_broad.parquet"
    frame = set(pd.read_parquet(broad)["adsh"]) if broad.exists() else set()
    ev["efts_broad_frame"] = ev["accession"].isin(frame)
    tmp = fp.with_suffix(".tmp")
    ev.to_parquet(tmp, index=False)
    tmp.replace(fp)
    logging.info(
        "merged: %d accessions with hits (%d EFTS accessions unmatched in index)",
        int(ev["is_bb_candidate"].sum()),
        len(set(agg.index) - set(ev["accession"])),
    )
    report_counts(ev)


def bb_bucket(items: str) -> str:
    s = set(items.split(","))
    if "2.02" in s:
        return "bb_2.02"
    if s & {"8.01", "7.01"}:
        return "bb_8.01/7.01"
    return "bb_other"


def report_counts(ev: pd.DataFrame) -> pd.DataFrame:
    e = ev[~ev["is_amendment"] & ev["liquid"] & ~ev["excluded"]].copy()
    e["period"] = period(e["acceptance_dt"])
    e["universe"] = e["liquid_strict"].map({True: "strict", False: "liquid_only"})
    parts = []
    d = e[e["is_502"]].assign(cls="5.02")
    parts.append(d)
    b = e[e["is_bb_candidate"]].copy()
    b["cls"] = b["items"].map(bb_bucket)
    parts.append(b)
    x = pd.concat(parts)
    x["year"] = x["acceptance_dt"].dt.year
    tab = x.pivot_table(
        index=["cls", "universe", "period"],
        columns="session",
        values="accession",
        aggfunc="count",
        fill_value=0,
    )
    tab["total"] = tab.sum(axis=1)
    tab["rth_share"] = (tab.get("rth", 0) / tab["total"]).round(3)
    pd.set_option("display.width", 200)
    print(tab.to_string())
    yr = x.pivot_table(
        index=["cls", "universe"], columns="year", values="accession", aggfunc="count"
    )
    print(yr.fillna(0).astype(int).to_string())
    tab.to_csv(data_dir() / "candidate_counts.csv")
    yr.to_csv(data_dir() / "candidate_counts_by_year.csv")
    return tab


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(message)s",
        handlers=[
            logging.FileHandler(data_dir() / "logs" / "select_candidates.log"),
            logging.StreamHandler(),
        ],
    )
    step = sys.argv[1]
    if step == "efts":
        run_queries(NARROW, "efts_hits.parquet")
    elif step == "broad":
        # recall frame: all "repurchase" hits on 80 random weekdays (cluster sample)
        run_queries(BROAD, "efts_hits_broad.parquet", sample_days(), 0.2, 1)
    elif step == "merge":
        merge()

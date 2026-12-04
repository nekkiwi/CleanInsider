"""Build the SEC 8-K / 6-K news calendar and the event -> issuer-CIK map.

Reads ``data/research_8k/bulk/submissions.zip`` (read-only, streamed) and
``data/research/events.parquet``; writes under ``news_dir()/sec8k/``:

  raw_news.parquet      8-K, 8-K/A, 6-K, 6-K/A since 2015-06-01 (raw strings)
  raw_form4_hits.parquet  (cik, accession) of every CIK listing an event Form 4
  cik_meta.parquet      per-CIK metadata (name, current tickers, issuer flag, ...)
  sec8k.parquet         typed table (items list, acceptance_dt ET, flags)
  event_cik.parquet     event accession -> issuer CIK (+ method)
  tz_calibration.json   acceptanceDateTime offset statistics vs events
  prior_news_counts.csv outcome-free prior-8-K shares for r_liquid_ceocfo events

Usage (repo root or worktree, CLEANINSIDER_DATA set):
  python scripts/research/news/build_sec_8k.py [--rescan] [--n-proc 8]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from src.research.news import sec_8k  # noqa: E402
from src.research.news.paths import data_root, news_dir  # noqa: E402

PRIOR_START = "2016-01-04"
PRIOR_END = "2026-12-02"


def scan(out: Path, rescan: bool, n_proc: int, events: pd.DataFrame) -> None:
    fps = [out / f for f in ("raw_news.parquet", "raw_form4_hits.parquet")]
    if all(f.exists() for f in fps) and not rescan:
        print("scan: cached")
        return
    zp = data_root() / "research_8k" / "bulk" / "submissions.zip"
    t0 = time.time()
    news, hits, meta = sec_8k.scan_submissions(
        zp, accessions=set(events["accession"]), n_proc=n_proc
    )
    news.to_parquet(out / "raw_news.parquet", index=False)
    hits.to_parquet(out / "raw_form4_hits.parquet", index=False)
    meta.to_parquet(out / "cik_meta.parquet", index=False)
    print(
        f"scan: {len(news)} news rows, {len(hits)} form4 hits, "
        f"{len(meta)} ciks in {time.time() - t0:.0f}s"
    )


def prior_counts(events: pd.DataFrame, emap: pd.DataFrame, k8: pd.DataFrame):
    ev = events[
        events["r_liquid_ceocfo"]
        & (events["acceptance_dt"] >= pd.Timestamp(PRIOR_START, tz=sec_8k.ET))
        & (events["acceptance_dt"] < pd.Timestamp(PRIOR_END, tz=sec_8k.ET))
    ].merge(emap[["accession", "cik"]], on="accession", how="left")
    k8 = k8[~k8["is_6k"] & ~k8["is_amend"]]  # original 8-Ks only
    win = {"24h": pd.Timedelta("24h"), "3d": pd.Timedelta("3D")}
    parts = {
        "any": k8,
        "i202": k8[k8["item_202"]],
        "other": k8[~k8["item_202"]],
    }
    flags = [ev[["accession", "acceptance_dt", "cik"]]]
    for lab, sub in parts.items():
        f = sec_8k.prior_news_flags(ev, sub, win)
        flags.append(f.add_suffix(f"_{lab}"))
    fl = pd.concat(flags, axis=1)
    fl["year"] = fl["acceptance_dt"].dt.year
    fl["matched"] = fl["cik"].notna()
    cols = [c for c in fl.columns if c.startswith("prior_")]
    m = fl[fl["matched"]]
    per_year = m.groupby("year")[cols].mean().round(4)
    per_year.insert(0, "n_events", m.groupby("year").size())
    tot = m[cols].mean().round(4).to_frame("all").T
    tot.insert(0, "n_events", len(m))
    res = pd.concat([per_year, tot])
    res.index.name = "year"
    return res, len(fl), int(fl["matched"].sum())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rescan", action="store_true")
    ap.add_argument("--n-proc", type=int, default=8)
    a = ap.parse_args()
    out = news_dir() / "sec8k"
    out.mkdir(parents=True, exist_ok=True)
    events = pd.read_parquet(data_root() / "research" / "events.parquet")
    scan(out, a.rescan, a.n_proc, events)

    news = pd.read_parquet(out / "raw_news.parquet")
    hits = pd.read_parquet(out / "raw_form4_hits.parquet")
    meta = pd.read_parquet(out / "cik_meta.parquet")

    cal = sec_8k.acceptance_offset_stats(hits, events)
    (out / "tz_calibration.json").write_text(json.dumps(cal, indent=1))
    print("tz calibration:", json.dumps(cal))

    k8 = sec_8k.build_news_table(news)
    k8.to_parquet(out / "sec8k.parquet", index=False)
    yr = (
        k8.assign(y=k8["acceptance_dt"].dt.year)
        .groupby(["y", "is_6k"])
        .size()
        .unstack(fill_value=0)
        .rename(columns={False: "8K", True: "6K"})
    )
    yr["8K_i202"] = (
        k8[~k8["is_6k"] & k8["item_202"]].groupby(k8["acceptance_dt"].dt.year).size()
    )
    print("filings per year:\n", yr.to_string())

    emap = sec_8k.event_issuer_cik(events, hits, meta)
    emap.to_parquet(out / "event_cik.parquet", index=False)
    e2 = events.merge(emap, on="accession", how="left")
    sel = e2[
        e2["r_liquid_ceocfo"]
        & (e2["acceptance_dt"] >= pd.Timestamp(PRIOR_START, tz=sec_8k.ET))
    ]
    print("event->cik method (all events):", emap["method"].value_counts().to_dict())
    print(
        "event->cik match rate r_liquid_ceocfo: "
        f"{sel['cik'].notna().mean():.4f} of {len(sel)}; methods",
        sel["method"].value_counts().to_dict(),
    )
    f345 = sorted((data_root() / "research_8k" / "bulk" / "form345").glob("*.zip"))
    if f345:
        v = sec_8k.form345_issuer_cik(f345, sel["accession"])
        vv = sel[["accession", "cik", "method"]].merge(v, on="accession")
        ok = vv["cik"].astype("Int64") == vv["cik_form345"]
        print(
            f"form345 validation (r_liquid_ceocfo): {len(vv)} covered, "
            f"agree {ok.mean():.4f}; disagree by method",
            vv.loc[~ok.fillna(False), "method"].value_counts().to_dict(),
        )
        vv.to_parquet(out / "event_cik_form345_check.parquet", index=False)

    res, n_ev, n_m = prior_counts(events, emap, k8)
    res.to_csv(out / "prior_news_counts.csv")
    rdir = ROOT / "results" / "news"
    rdir.mkdir(parents=True, exist_ok=True)
    res.to_csv(rdir / "sec8k_prior_news_counts.csv")
    print(f"prior news (outcome-free), {n_m}/{n_ev} events matched:")
    print(res.to_string())


if __name__ == "__main__":
    main()

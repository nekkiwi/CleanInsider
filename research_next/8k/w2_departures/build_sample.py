"""Build the 8-K Item 5.02 CEO/CFO departure candidate sample.

Stages (each idempotent, all HTTP cached under data/research_next/http_cache):

  search  : EDGAR full-text search (efts) quarter by quarter 2018Q1..2026-11, a fixed
            list of officer x departure queries, first page (top 100 by relevance)
            each. Keep hits whose items include 5.02, original 8-K only, dedupe adsh.
  sample  : stratified random sample (by quarter) of ticker-bearing candidates,
            capped at N_CAP, written in random priority order.
  fetch   : download the full submission text (<adsh>.txt: SGML header with
            ACCEPTANCE-DATETIME + every document, incl. the 8-K body and EX-99.x)
            in priority order. One SEC request per filing, <= 1 request / 2 s.

Usage (repo root):
  python research_next/8k/w2_departures/build_sample.py search
  python research_next/8k/w2_departures/build_sample.py sample
  python research_next/8k/w2_departures/build_sample.py fetch [--limit N]
"""

from __future__ import annotations

import json
import re
import sys
import urllib.parse as up
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import httpcache  # noqa: E402

OUT = HERE / "out"
OUT.mkdir(exist_ok=True)
N_CAP = 2400
SEED = 20261204

QUERIES = [
    '"Chief Executive Officer" resign',
    '"Chief Financial Officer" resign',
    '"Chief Executive Officer" resigned',
    '"Chief Financial Officer" resigned',
    'terminated "Chief Executive Officer"',
    '"effective immediately" "Chief Executive Officer"',
    '"effective immediately" "Chief Financial Officer"',
    'retirement "Chief Executive Officer"',
]


def quarters() -> list[tuple[str, str]]:
    out = []
    for y in range(2018, 2027):
        for qs, qe in (("01-01", "03-31"), ("04-01", "06-30"), ("07-01", "09-30"), ("10-01", "12-31")):
            s, e = f"{y}-{qs}", f"{y}-{qe}"
            if s > "2026-11-30":
                continue
            if e > "2026-11-30":
                e = "2026-11-30"
            out.append((s, e))
    return out


def search_url(q: str, s: str, e: str, frm: int = 0) -> str:
    u = (
        "https://efts.sec.gov/LATEST/search-index?q="
        + up.quote(q)
        + f"&forms=8-K&startdt={s}&enddt={e}"
    )
    if frm:
        u += f"&from={frm}"
    return u


TICK_RE = re.compile(r"^(.*?)\s+\(([^()]*)\)\s+\(CIK (\d+)\)$")


def parse_display(dn: str) -> tuple[str, str | None, str]:
    m = TICK_RE.match(dn.strip())
    if m:
        name, ticks, cik = m.groups()
        t = ticks.split(",")[0].strip() or None
        return name.strip(), t, cik
    m2 = re.match(r"^(.*?)\s+\(CIK (\d+)\)$", dn.strip())
    if m2:
        return m2.group(1).strip(), None, m2.group(2)
    return dn, None, ""


def stage_search() -> pd.DataFrame:
    rows = []
    qs = quarters()
    for qi, (s, e) in enumerate(qs):
        for q in QUERIES:
            b = httpcache.get(search_url(q, s, e))
            if b is None:
                print("search failed", q, s, flush=True)
                continue
            d = json.loads(b)
            for h in d["hits"]["hits"]:
                src = h["_source"]
                items = src.get("items") or []
                rows.append(
                    {
                        "adsh": src["adsh"],
                        "form": src.get("form"),
                        "file_type": src.get("file_type"),
                        "doc": h["_id"].split(":", 1)[1],
                        "file_date": src.get("file_date"),
                        "items": ",".join(items),
                        "display": (src.get("display_names") or [""])[0],
                        "n_filers": len(src.get("ciks") or []),
                        "query": q,
                        "quarter": s[:7],
                        "total_hits": d["hits"]["total"]["value"],
                    }
                )
        print(f"{s} done ({qi + 1}/{len(qs)}), rows={len(rows)}", httpcache.STATS, flush=True)
    raw = pd.DataFrame(rows)
    raw.to_parquet(OUT / "search_hits_raw.parquet")
    return raw


def stage_sample() -> pd.DataFrame:
    raw = pd.read_parquet(OUT / "search_hits_raw.parquet")
    raw = raw[raw["form"] == "8-K"]
    raw = raw[raw["items"].str.split(",").apply(lambda xs: "5.02" in xs)]
    # aggregate per adsh: which queries hit it, main doc name
    g = raw.groupby("adsh")
    agg = g.agg(
        file_date=("file_date", "first"),
        items=("items", "first"),
        display=("display", "first"),
        n_filers=("n_filers", "max"),
        quarter=("quarter", "first"),
        queries=("query", lambda x: "|".join(sorted(set(x)))),
    ).reset_index()
    parsed = agg["display"].apply(parse_display)
    agg["company"] = [p[0] for p in parsed]
    agg["ticker"] = [p[1] for p in parsed]
    agg["cik"] = [p[2] for p in parsed]
    agg.to_parquet(OUT / "candidates_all.parquet")
    print("unique 5.02 8-K candidates:", len(agg), "with ticker:", agg["ticker"].notna().sum())
    cand = agg[agg["ticker"].notna() & (agg["n_filers"] == 1)].copy()
    rng = np.random.default_rng(SEED)
    cand["u"] = rng.random(len(cand))
    nq = cand["quarter"].nunique()
    per_q = int(np.ceil(N_CAP / nq))
    samp = cand.sort_values("u").groupby("quarter").head(per_q)
    samp = samp.sort_values("u").head(N_CAP).reset_index(drop=True)
    samp["priority"] = np.arange(len(samp))
    samp.drop(columns="u").to_parquet(OUT / "sample_candidates.parquet")
    print("sampled:", len(samp), "per quarter cap", per_q)
    print(samp.groupby(samp["file_date"].str[:4]).size().to_string())
    return samp


def txt_url(cik: str, adsh: str) -> str:
    return f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{adsh.replace('-', '')}/{adsh}.txt"


def stage_fetch(limit: int | None = None, start: int = 0) -> None:
    """Second process may start at ``start`` (shared file-lock limiter keeps <= 1 req/2 s)."""
    samp = pd.read_parquet(OUT / "sample_candidates.parquet")
    if limit:
        samp = samp.head(limit)
    samp = samp.iloc[start:]
    ok = 0
    for i, r in enumerate(samp.itertuples()):
        b = httpcache.get(txt_url(r.cik, r.adsh))
        ok += b is not None
        if i % 50 == 0:
            print(f"fetch {i}/{len(samp)} ok={ok}", httpcache.STATS, flush=True)
    print("fetch done", ok, httpcache.STATS, flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "search":
        stage_search()
    elif cmd == "sample":
        stage_sample()
    elif cmd == "fetch":
        lim = int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[2] == "--limit" else None
        st = int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[2] == "--start" else 0
        stage_fetch(lim, st)

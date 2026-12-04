"""Build the buyback-8-K candidate sample.

Stages (each idempotent, all HTTP cached + rate-limited via httpcache.py):

  search : EDGAR full-text search (efts) quarter by quarter 2018Q1..2026Q4,
           several buyback phrases, forms=8-K, paginated with &from=N.
           -> out/efts_hits.parquet (one row per hit document), candidates.parquet
  fetch  : for a capped, shuffled candidate list fetch the filing index page
           (Accepted time, Items, document list), the hit document and the
           EX-99.1 / main 8-K companion. Order is randomised so a partial run is
           still a representative sample.
  parse  : -> out/filings_raw.parquet (adsh, cik, ticker, accepted_et, items,
           text of the 8-K body and press release)

Run from the repo root:
  python research_next/8k/w1_buyback/build_sample.py search
  python research_next/8k/w1_buyback/build_sample.py fetch --cap 1500
  python research_next/8k/w1_buyback/build_sample.py parse
"""

from __future__ import annotations

import argparse
import html as html_lib
import json
import re
import sys
import urllib.parse
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2]))
import httpcache as hc  # noqa: E402
from src.live.edgar_feed import filing_index_url, parse_filing_index  # noqa: E402

OUT = HERE / "out"
OUT.mkdir(exist_ok=True)
ET = ZoneInfo("America/New_York")

PHRASES = [
    "authorized the repurchase",
    "new share repurchase program",
    "new stock repurchase program",
    "approved a stock repurchase program",
    "approved a new share repurchase",
    "authorized a new share repurchase",
    "increase to its share repurchase",
    "increase in its share repurchase",
    "increased its share repurchase",
    "accelerated share repurchase",
]
KEEP_TYPES = re.compile(r"^(8-K|EX-99)", re.I)


def quarters(start=2018, end=(2026, 4)):
    for y in range(start, end[0] + 1):
        for q in range(1, 5):
            if (y, q) > end:
                return
            s = date(y, 3 * q - 2, 1)
            e = date(y, 3 * q, {1: 31, 2: 30, 3: 30, 4: 31}[q])
            yield s, min(e, date(2026, 11, 30))


def efts_url(phrase: str, s: date, e: date, frm: int = 0) -> str:
    u = (
        "https://efts.sec.gov/LATEST/search-index?q="
        + urllib.parse.quote(f'"{phrase}"')
        + f"&forms=8-K&startdt={s}&enddt={e}"
    )
    return u + (f"&from={frm}" if frm else "")


_TICK_RE = re.compile(r"\(([A-Z0-9.\-, ]+)\)\s+\(CIK")


def parse_ticker(display_names: list[str]) -> str | None:
    for dn in display_names or []:
        m = _TICK_RE.search(dn)
        if m:
            t = m.group(1).split(",")[0].strip()
            if t:
                return t
    return None


def stage_search(cache_only: bool = False) -> None:
    rows = []
    n_req = 0
    for s, e in quarters():
        if s > date(2026, 11, 30):
            break
        for ph in PHRASES:
            frm = 0
            while True:
                u = efts_url(ph, s, e, frm)
                if cache_only and not hc.cache_path(u).exists():
                    break
                body = hc.get(u)
                n_req += 1
                if body is None:
                    break
                try:
                    d = json.loads(body)
                except json.JSONDecodeError:
                    break
                hits = d.get("hits", {}).get("hits", [])
                total = d.get("hits", {}).get("total", {}).get("value", 0)
                for h in hits:
                    src = h["_source"]
                    adsh, _, doc = h["_id"].partition(":")
                    rows.append(
                        dict(
                            adsh=adsh,
                            doc=doc,
                            cik=(src.get("ciks") or [None])[0],
                            ticker=parse_ticker(src.get("display_names")),
                            display_name=(src.get("display_names") or [""])[0],
                            file_date=src.get("file_date"),
                            items=",".join(src.get("items") or []),
                            file_type=src.get("file_type"),
                            form=src.get("form"),
                            phrase=ph,
                        )
                    )
                frm += len(hits)
                if not hits or frm >= total or frm >= 1000:
                    break
        print(s, "rows so far", len(rows), "requests", n_req, hc.STATS, flush=True)
    df = pd.DataFrame(rows)
    if not cache_only:
        df.to_parquet(OUT / "efts_hits.parquet")
    # candidate list: original 8-K (not 8-K/A), hit in 8-K body or EX-99.x
    c = df[(df.form == "8-K") & df.file_type.fillna("").str.match(KEEP_TYPES)]
    agg = (
        c.sort_values(["adsh", "file_type"])
        .groupby("adsh")
        .agg(
            cik=("cik", "first"),
            ticker=("ticker", "first"),
            display_name=("display_name", "first"),
            file_date=("file_date", "first"),
            items=("items", "first"),
            docs=("doc", lambda x: "|".join(sorted(set(x)))),
            types=("file_type", lambda x: "|".join(sorted(set(x)))),
            phrases=("phrase", lambda x: "|".join(sorted(set(x)))),
        )
        .reset_index()
    )
    agg.to_parquet(OUT / ("candidates_partial.parquet" if cache_only else "candidates.parquet"))
    print("hits", len(df), "unique adsh", df.adsh.nunique(), "candidates", len(agg))
    print(agg.file_date.str[:4].value_counts().sort_index())


def doc_url(cik: str, adsh: str, doc: str) -> str:
    return f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{adsh.replace('-', '')}/{doc}"


_ROW_RE = re.compile(r"<tr[^>]*>(.*?)</tr>", re.S | re.I)
_TD_RE = re.compile(r"<td[^>]*>(.*?)</td>", re.S | re.I)
_HREF_RE = re.compile(r'href="([^"]+)"', re.I)
_TAG = re.compile(r"<[^>]+>")


def index_docs(html: str) -> list[tuple[str, str, str]]:
    """(description, filename, type) rows of the document table."""
    out = []
    for row in _ROW_RE.findall(html):
        tds = _TD_RE.findall(row)
        if len(tds) < 4:
            continue
        href = _HREF_RE.search(tds[2])
        if not href:
            continue
        fname = href.group(1).split("/")[-1]
        if fname.startswith("ix?doc="):
            fname = fname.split("/")[-1]
        typ = html_lib.unescape(_TAG.sub("", tds[3])).strip()
        desc = html_lib.unescape(_TAG.sub("", tds[1])).strip()
        out.append((desc, fname, typ))
    return out


def index_items(html: str) -> str:
    text = html_lib.unescape(_TAG.sub(" ", html))
    return ",".join(sorted(set(re.findall(r"Item\s+(\d\.\d\d)", text))))


def selected(cap: int, partial: bool = False) -> pd.DataFrame:
    """Deterministic random subsample: r = sha1(adsh), capped per calendar year
    (2018 gets half weight, 2019-2026 equal weight), so each year's selection
    does not depend on other years."""
    import hashlib

    name = "candidates_partial.parquet" if partial else "candidates.parquet"
    c = pd.read_parquet(OUT / name)
    c = c[c.ticker.notna() & c.cik.notna()].copy()
    c["year"] = c.file_date.str[:4].astype(int)
    c["r"] = c.adsh.map(lambda a: int(hashlib.sha1(a.encode()).hexdigest()[:8], 16) / 16**8)
    c = c.sort_values("r")
    c["rank_in_year"] = c.groupby("year").cumcount()
    per = cap / 8.5  # years 2018 (x0.5) .. 2026
    lim = {y: int(per * (0.5 if y == 2018 else 1.0)) for y in range(2018, 2027)}
    c = c[c.apply(lambda r: r.rank_in_year < lim.get(r.year, 0), axis=1)]
    return c.sort_values("r").reset_index(drop=True)


def stage_fetch(cap: int, partial: bool = False, years: str = "") -> None:
    c = selected(cap, partial)
    if years:
        c = c[c.year.isin([int(y) for y in years.split(",")])]
    print("fetching", len(c), "filings", flush=True)
    for i, r in c.iterrows():
        idx_url = filing_index_url(r.cik, r.adsh)
        h = hc.get(idx_url)
        if h is None:
            continue
        html = h.decode("utf-8", "replace")
        docs = index_docs(html)
        hit_docs = r.docs.split("|")
        want = list(hit_docs)
        ex99 = [d for d in docs if d[2].upper().startswith("EX-99")]
        main = [d for d in docs if d[2].upper().startswith("8-K")]
        if ex99 and ex99[0][1] not in want:
            want.append(ex99[0][1])
        if main and main[0][1] not in want and len(want) < 2:
            want.append(main[0][1])
        for d in want[:3]:
            if d.lower().endswith((".htm", ".html", ".txt")):
                hc.get(doc_url(r.cik, r.adsh, d))
        if i % 25 == 0:
            print(i, r.adsh, hc.STATS, datetime.now().strftime("%H:%M:%S"), flush=True)
    print("done", hc.STATS)


def html_to_text(b: bytes) -> str:
    s = b.decode("utf-8", "replace")
    s = re.sub(r"(?is)<(script|style|ix:header)[^>]*>.*?</\1>", " ", s)
    s = re.sub(r"(?i)<br\s*/?>|</p>|</div>|</tr>", "\n", s)
    s = html_lib.unescape(_TAG.sub(" ", s))
    s = s.replace("\xa0", " ")
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n\s*\n+", "\n", s)
    return s.strip()


def stage_parse(cap: int, partial: bool = False) -> None:
    c = selected(cap, partial)
    rows = []
    for _, r in c.iterrows():
        p = hc.cache_path(filing_index_url(r.cik, r.adsh))
        if not p.exists():
            continue
        html = p.read_text("utf-8", "replace")
        _, acc = parse_filing_index(html)
        if acc is None:
            continue
        docs = index_docs(html)
        main_txt, ex_txt = "", ""
        for desc, fname, typ in docs:
            cp = hc.cache_path(doc_url(r.cik, r.adsh, fname))
            if not cp.exists():
                continue
            t = html_to_text(cp.read_bytes())
            if typ.upper().startswith("8-K") and not main_txt:
                main_txt = t
            elif typ.upper().startswith("EX-99"):
                ex_txt += "\n" + t
        if not (main_txt or ex_txt):
            continue
        rows.append(
            dict(
                adsh=r.adsh,
                cik=r.cik,
                ticker=r.ticker,
                display_name=r.display_name,
                file_date=r.file_date,
                accepted_et=acc,
                items=index_items(html) or r["items"],
                hit_types=r.types,
                phrases=r.phrases,
                main_text=main_txt[:60000],
                ex_text=ex_txt[:120000],
            )
        )
    df = pd.DataFrame(rows)
    df["accepted_et"] = pd.to_datetime(df.accepted_et.astype(str), utc=True).dt.tz_convert(ET)
    df.to_parquet(OUT / "filings_raw.parquet")
    print("parsed", len(df))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["search", "fetch", "parse"])
    ap.add_argument("--cap", type=int, default=1300)
    ap.add_argument("--partial", action="store_true")
    ap.add_argument("--years", default="")
    a = ap.parse_args()
    if a.stage == "search":
        stage_search(cache_only=a.partial)
    elif a.stage == "fetch":
        stage_fetch(a.cap, a.partial, a.years)
    else:
        stage_parse(a.cap, a.partial)

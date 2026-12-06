"""Resumable 8-K body cache (one SEC request per filing).

For each candidate accession the complete submission text file
(``.../{acc}.txt``: SEC header + every document) is fetched once and split; kept:
the primary 8-K document, every EX-99.x exhibit and every document EFTS matched
(buyback candidates). Each kept document is stored raw, gzip'd, at
``data/research_8k/bodies/{accession}/{filename}.gz``; the SEC header goes to
``_header.sgml.gz``. One JSON line per accession is appended to
``bodies/manifest.jsonl`` (resume marker); ``manifest`` compacts it into
``data/research_8k/bodies_manifest.parquet`` (one row per kept document).

Priority, stable pseudo-random order (seed 8) within a tier; candidates =
5.02, buyback 8.01/7.01 and buyback 2.02 in liquid_strict, not excluded:
  1 every candidate accepted in RTH (all years)
  2 random 2,000 non-RTH 5.02 + random 2,000 non-RTH buyback 8.01/7.01 (seed 8)
    + 8.01/7.01 filings of the broad "repurchase" recall frame (§3.4)
  3 remaining 5.02   4 remaining buyback 8.01/7.01   5 remaining buyback 2.02
  6 the rest of the liquid universe   7 globally excluded liquid filings
Only form 8-K, acceptance 2016-01-04 .. 2026-11-24.

Usage: fetch_bodies.py run [--max-requests N_FILINGS] [--rate 1.8] [--workers 4]
       | plan | manifest
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import logging
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.research.edgar8k import (  # noqa: E402
    SecClient,
    SecHTTPError,
    body_path,
    data_dir,
    filing_base_url,
    parse_header_acceptance,
)

BODY_DIR = data_dir() / "bodies"
MANIFEST = BODY_DIR / "manifest.jsonl"

_DOC_RE = re.compile(rb"<DOCUMENT>(.*?)</DOCUMENT>", re.S)
_TAG_RE = {
    k: re.compile(rb"<" + k.encode() + rb">([^\r\n<]*)")
    for k in ("TYPE", "SEQUENCE", "FILENAME", "DESCRIPTION")
}
_TEXT_RE = re.compile(rb"<TEXT>(.*)</TEXT>", re.S)


def split_submission(raw: bytes) -> tuple[bytes, list[dict]]:
    """Complete submission text -> (SEC header bytes, [document dicts])."""
    end = raw.find(b"</SEC-HEADER>")
    header = raw[: end + len(b"</SEC-HEADER>")] if end >= 0 else raw[:20000]
    docs = []
    for m in _DOC_RE.finditer(raw):
        block = m.group(1)
        meta = {}
        for k, rx in _TAG_RE.items():
            mm = rx.search(block[:2000])
            meta[k.lower()] = mm.group(1).decode("latin-1").strip() if mm else ""
        t = _TEXT_RE.search(block)
        meta["body"] = t.group(1) if t else block
        docs.append(meta)
    return header, docs


def keep_doc(doc: dict, matched: set[str]) -> bool:
    typ = doc["type"].upper()
    return (
        typ in ("8-K", "8-K/A") or typ.startswith("EX-99") or doc["filename"] in matched
    )


def priority_table(ev: pd.DataFrame) -> pd.DataFrame:
    e = ev[(ev["form"] == "8-K") & ev["liquid"]].copy()
    items = e["items"].fillna("").str.split(",")
    s8 = items.map(lambda s: bool({"8.01", "7.01"} & set(s)))
    s202 = items.map(lambda s: "2.02" in s)
    strict, bb, d502 = e["liquid_strict"], e["is_bb_candidate"], e["is_502"]
    excl = e["excluded"]
    frame = (
        e["efts_broad_frame"] if "efts_broad_frame" in e else pd.Series(False, e.index)
    )
    recall = strict & frame & s8 & ~s202 & ~bb
    ok = strict & ~excl
    a502 = ok & d502
    b801 = ok & bb & s8 & ~s202
    c202 = ok & bb & s202
    rth = e["session"].eq("rth")
    sample = pd.Series(False, index=e.index)
    for m in (a502 & ~rth, b801 & ~rth):  # random 2,000 non-RTH each (seed 8)
        accs = np.sort(e.loc[m, "accession"].to_numpy())
        pick = np.random.default_rng(8).choice(
            accs, min(2000, len(accs)), replace=False
        )
        sample |= e["accession"].isin(set(pick)) & m
    pr = np.select(
        [
            ~(bb | d502 | recall),
            excl,
            (a502 | b801 | c202) & rth,
            sample | (recall & ~excl),
            a502,
            b801,
            c202,
        ],
        [0, 7, 1, 2, 3, 4, 5],
        default=6,
    )
    e["priority"] = pr
    e = e[e["priority"] > 0].copy()
    # stable pseudo-random order within a tier (seed "8"), independent of the plan
    e["_r"] = [hashlib.sha1(f"8:{a}".encode()).hexdigest() for a in e["accession"]]
    return e.sort_values(["priority", "_r"]).drop(columns="_r")


def load_done() -> set[str]:
    done = set()
    if MANIFEST.exists():
        for line in MANIFEST.read_text().splitlines():
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("status") in ("ok", "404"):
                done.add(rec["accession"])
    return done


def fetch_one(c: SecClient, row) -> dict:
    acc, cik = row.accession, int(row.cik)
    url = f"{filing_base_url(cik, acc)}/{acc}.txt"
    rec = {
        "accession": acc,
        "cik": cik,
        "priority": int(row.priority),
        "t": time.time(),
    }
    try:
        raw = c.get(url, use_cache=False)
    except SecHTTPError as e:
        rec["status"] = "404" if e.status == 404 else f"http{e.status}"
        return rec
    header, docs = split_submission(raw)
    matched = set(filter(None, (row.efts_docs or "").split("|")))
    out_dir = BODY_DIR / acc
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "_header.sgml.gz").write_bytes(gzip.compress(header, 6))
    hdr = parse_header_acceptance(header.decode("latin-1"))
    kept = []
    for d in docs:
        if not keep_doc(d, matched):
            continue
        fp = body_path(acc, d["filename"] or f"seq{d['sequence']}.txt")
        fp.write_bytes(gzip.compress(d["body"], 6))
        kept.append(
            {
                "filename": d["filename"],
                "type": d["type"],
                "sequence": d["sequence"],
                "description": d["description"][:200],
                "n_bytes": len(d["body"]),
                "efts_matched": d["filename"] in matched,
            }
        )
    rec.update(
        status="ok",
        txt_bytes=len(raw),
        n_docs=len(docs),
        hdr_acceptance=hdr.isoformat() if hdr else None,
        docs=kept,
        all_types=[d["type"] for d in docs],
    )
    return rec


def run(max_requests: int | None, rate: float, workers: int = 4) -> None:
    ev = pd.read_parquet(data_dir() / "filings_8k.parquet")
    plan = priority_table(ev)
    done = load_done()
    todo = plan[~plan["accession"].isin(done)]
    logging.info(
        "plan %d accessions, done %d, todo %d; todo by priority %s",
        len(plan),
        len(done),
        len(todo),
        todo["priority"].value_counts().sort_index().to_dict(),
    )
    c = SecClient(per_second=rate, cache=False)
    t0 = time.time()
    BODY_DIR.mkdir(parents=True, exist_ok=True)
    rows = list(todo.itertuples())
    if max_requests is not None:
        rows = rows[:max_requests]

    def safe(row):
        try:
            return row, fetch_one(c, row)
        except Exception as e:  # keep the long run alive; logged + retried later
            logging.exception("failed %s: %s", row.accession, e)
            return row, {
                "accession": row.accession,
                "status": "error",
                "t": time.time(),
            }

    # downloads are latency-bound: `workers` threads share the one rate limiter;
    # submit in bounded windows so the priority order is kept
    with open(MANIFEST, "a") as mf, ThreadPoolExecutor(workers) as ex:
        window = workers * 4
        for start in range(0, len(rows), window):
            for k, (row, rec) in enumerate(
                ex.map(safe, rows[start : start + window]), start
            ):
                mf.write(json.dumps(rec) + "\n")
                mf.flush()
                _progress(k, len(rows), row, c, t0)
    logging.info("run finished: requests=%d", c.n_requests)


def _progress(k: int, n: int, row, c: SecClient, t0: float) -> None:
    if k % 200 == 0:
        el = time.time() - t0
        r = (k + 1) / el if el else 0
        logging.info(
            "%d/%d done (prio %d), req=%d, %.2f filings/s, ETA %.1f h",
            k + 1,
            n,
            row.priority,
            c.n_requests,
            r,
            (n - k - 1) / r / 3600 if r else float("nan"),
        )


def plan_only() -> None:
    ev = pd.read_parquet(data_dir() / "filings_8k.parquet")
    plan = priority_table(ev)
    done = load_done()
    plan["done"] = plan["accession"].isin(done)
    print(plan.groupby("priority")["done"].agg(["count", "sum"]).to_string())


def manifest() -> None:
    rows = []
    for line in MANIFEST.read_text().splitlines():
        rec = json.loads(line)
        if rec.get("status") != "ok":
            rows.append({"accession": rec["accession"], "status": rec.get("status")})
            continue
        for d in rec["docs"]:
            rows.append(
                {
                    "accession": rec["accession"],
                    "cik": rec["cik"],
                    "priority": rec["priority"],
                    "status": "ok",
                    "hdr_acceptance": rec.get("hdr_acceptance"),
                    "txt_bytes": rec.get("txt_bytes"),
                    **d,
                }
            )
    df = pd.DataFrame(rows).drop_duplicates(["accession", "filename"], keep="last")
    df.to_parquet(data_dir() / "bodies_manifest.parquet", index=False)
    print(f"manifest: {len(df)} rows, {df['accession'].nunique()} accessions")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "plan", "manifest"])
    ap.add_argument("--max-requests", type=int)
    ap.add_argument("--rate", type=float, default=1.8)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    (data_dir() / "logs").mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[
            logging.FileHandler(data_dir() / "logs" / "bodies.log"),
            logging.StreamHandler(),
        ],
    )
    if a.cmd == "run":
        run(a.max_requests, a.rate, a.workers)
    elif a.cmd == "plan":
        plan_only()
    else:
        manifest()

"""Run the frozen 8-K text classifiers (PREREG_8K §3) over every cached body.

Candidates: form 8-K filings with Item 5.02, buyback candidates (EFTS query set) and
the broad "repurchase" recall frame, all universes and sessions. Bodies come from
``data/research_8k/bodies/`` (``manifest.jsonl`` written by ``fetch_bodies.py``);
filings without a body get ``has_body=False`` and empty labels. Re-runnable: it
always classifies the whole current cache from scratch.

Output ``data/research_8k/events_classified.parquet`` (one row per accession):
  accession, cik, ticker, acceptance_dt, session, liquid, liquid_strict, excluded,
  items, is_502, is_bb_candidate, efts_broad_frame, has_body, registrant,
  dep_is_departure, dep_role, dep_class, dep_evidence, dep_ex99_only, dep_cues,
  bb_positive, bb_kind, bb_size_usd, bb_size_shares, bb_size_pct, bb_size_source,
  bb_evidence, bb_ex99_only, bb_excluded_by, shares_out, shares_tag,
  with_earnings, earnings_markers_n, text_only_in_ex99, mentions_repurchase
No price or return data is read (close_prior only for the §3.2 market cap).

Usage: classify_events.py [--workers 6] [--limit N]
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.research import classify8k as C  # noqa: E402
from src.research import text8k as T  # noqa: E402
from src.research.edgar8k import (  # noqa: E402
    STUDY_END,
    STUDY_START,
    body_path,
    data_dir,
    parse_items,
)

OUT = data_dir() / "events_classified.parquet"
MANIFEST = data_dir() / "bodies" / "manifest.jsonl"
_REG_NAME = re.compile(r"COMPANY CONFORMED NAME:\s*([^\r\n]+)")
_REPURCHASE = re.compile(r"repurchase", re.I)


def load_manifest() -> dict[str, dict]:
    """{accession: last ok manifest record}."""
    out: dict[str, dict] = {}
    if not MANIFEST.exists():
        return out
    for line in MANIFEST.read_text().splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if rec.get("status") == "ok":
            out[rec["accession"]] = rec
    return out


def load_texts(acc: str, rec: dict) -> tuple[str, list[str], str | None]:
    """(primary text, [EX-99 texts], registrant name) of one cached filing."""
    primary, ex99 = "", []
    for d in rec.get("docs") or []:
        typ = str(d.get("type") or "").upper()
        if not (typ.startswith("8-K") or typ.startswith("EX-99")):
            continue
        name = d.get("filename") or f"seq{d.get('sequence')}.txt"
        if not T.is_text_name(name):
            continue
        fp = body_path(acc, name)
        if not fp.exists():
            continue
        text = T.read_body(fp)
        if typ.startswith("8-K"):
            primary = primary + "\n" + text if primary else text
        else:
            ex99.append(text)
    reg = None
    hp = body_path(acc, "_header.sgml")
    if hp.exists():
        m = _REG_NAME.search(gzip.decompress(hp.read_bytes()).decode("latin-1"))
        if m:
            reg = m.group(1).strip()
    return primary, ex99, reg


def classify_one(args) -> dict:
    row, rec, shares_rows = args
    acc = row["accession"]
    out = {"accession": acc, "has_body": rec is not None}
    if rec is None:
        return out
    try:
        primary, ex99, reg = load_texts(acc, rec)
    except Exception as e:  # corrupt body: report, keep the run alive
        logging.warning("read failed %s: %s", acc, e)
        out["has_body"] = False
        return out
    if not primary and not ex99:
        out["has_body"] = False
        return out
    acc_date = pd.Timestamp(row["acceptance_dt"]).date()
    items = parse_items(row["items"])
    out["registrant"] = reg
    texts = [primary] + ex99
    we, n = C.earnings_confound(items, texts)
    out["with_earnings"], out["earnings_markers_n"] = we, n
    out["mentions_repurchase"] = any(_REPURCHASE.search(t) for t in texts)
    dep_ex99 = bb_ex99 = False
    if row["is_502"]:
        d = C.classify_departure(primary, ex99, acc_date, reg)
        out.update(
            dep_is_departure=d.is_departure,
            dep_role=d.role,
            dep_class=d.cls,
            dep_evidence=d.evidence,
            dep_ex99_only=d.ex99_only,
            dep_cues=",".join(k for k, v in d.cues.items() if v),
            dep_prev_announced=d.prev_announced,
        )
        dep_ex99 = d.is_departure and d.ex99_only
    b = C.classify_buyback(primary, ex99, acc_date)
    out.update(
        bb_positive=b.positive,
        bb_kind=b.kind,
        bb_size_usd=b.size_usd,
        bb_size_shares=b.size_shares,
        bb_size_source=b.size_source,
        bb_evidence=b.evidence,
        bb_ex99_only=b.ex99_only,
        bb_excluded_by=b.excluded_by,
    )
    bb_ex99 = b.positive and b.ex99_only
    if b.positive:
        sh, tag = (
            C.pit_shares(shares_rows, int(row["cik"]), acc_date)
            if shares_rows is not None
            else (None, None)
        )
        out["shares_out"], out["shares_tag"] = sh, tag
        out["bb_size_pct"] = C.size_pct(b, sh, row["close_prior"])
    out["text_only_in_ex99"] = bool(dep_ex99 or bb_ex99)
    return out


def candidates() -> pd.DataFrame:
    ev = pd.read_parquet(data_dir() / "filings_8k.parquet")
    d = ev["acceptance_dt"].dt.date
    m = (
        (ev["form"] == "8-K")
        & (d >= STUDY_START)
        & (d <= STUDY_END)
        & (ev["is_502"] | ev["is_bb_candidate"] | ev["efts_broad_frame"])
    )
    cols = [
        "accession",
        "cik",
        "ticker",
        "acceptance_dt",
        "session",
        "liquid",
        "liquid_strict",
        "excluded",
        "items",
        "is_502",
        "is_bb_candidate",
        "efts_broad_frame",
        "close_prior",
    ]
    return ev.loc[m, cols].drop_duplicates("accession").reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )
    t0 = time.time()
    cand = candidates()
    man = load_manifest()
    shares = pd.read_parquet(data_dir() / "shares_pit.parquet")
    by_cik = {int(k): g for k, g in shares.groupby("cik")}
    rows = cand.to_dict("records")
    if a.limit:
        rows = [r for r in rows if r["accession"] in man][: a.limit]
    jobs = [(r, man.get(r["accession"]), by_cik.get(int(r["cik"]))) for r in rows]
    logging.info(
        "candidates %d, with body %d", len(jobs), sum(j[1] is not None for j in jobs)
    )
    res = []
    with ProcessPoolExecutor(a.workers) as ex:
        for k, r in enumerate(ex.map(classify_one, jobs, chunksize=64)):
            res.append(r)
            if k % 5000 == 0:
                logging.info("%d/%d", k, len(jobs))
    lab = pd.DataFrame(res)
    out = pd.DataFrame(rows).drop(columns=["close_prior"]).merge(lab, on="accession")
    for c in ("dep_is_departure", "bb_positive", "with_earnings", "text_only_in_ex99"):
        if c not in out:
            out[c] = False
        out[c] = out[c].fillna(False).astype(bool)
    for c in (
        "dep_role",
        "dep_class",
        "dep_evidence",
        "bb_kind",
        "bb_size_source",
        "bb_evidence",
        "bb_excluded_by",
        "registrant",
        "dep_cues",
        "shares_tag",
    ):
        if c not in out:
            out[c] = None
    for c in ("bb_size_usd", "bb_size_shares", "bb_size_pct", "shares_out"):
        if c not in out:
            out[c] = np.nan
    out.to_parquet(OUT, index=False)
    s = out[out["liquid_strict"] & ~out["excluded"] & out["has_body"]]
    logging.info(
        "wrote %s: %d rows, %d with body (%.0fs); strict: departures %d (%s), "
        "buyback positives %d",
        OUT,
        len(out),
        int(out["has_body"].sum()),
        time.time() - t0,
        int(s["dep_is_departure"].sum()),
        s.loc[s["dep_is_departure"], "dep_class"].value_counts().to_dict(),
        int(s["bb_positive"].sum()),
    )


if __name__ == "__main__":
    main()

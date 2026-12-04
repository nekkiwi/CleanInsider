"""Data feasibility fetch for docs/PREREG_HYPOTHESES.md (no outcomes involved).

  form345  SEC DERA insider-transactions data sets (quarterly zips) -> open-market
           P/S transactions with reporting-owner CIK, issuer CIK, filing date and the
           10b5-1 flag where present: data/research/hyp/form345_ps.parquet
  shares   SEC XBRL companyconcept dei:EntityCommonStockSharesOutstanding (fallback
           us-gaap:CommonStockSharesOutstanding) per issuer CIK, with FILED dates:
           data/research/hyp/shares_outstanding.parquet

Only writes under data/research/hyp/. Rate limited well below SEC's 10 req/s.
"""

from __future__ import annotations

import io
import os
import sys
import time
import zipfile

import pandas as pd
import requests

sys.path.insert(0, os.getcwd())

OUT = os.path.join("data", "research", "hyp")
UA = {"User-Agent": "CleanInsider-research/1.0 research-client admin@example.com"}
F345 = (
    "https://www.sec.gov/files/structureddata/data/insider-transactions-data-sets/"
    "{y}q{q}_form345.zip"
)
CONCEPT = "https://data.sec.gov/api/xbrl/companyconcept/CIK{cik:010d}/{tax}/{tag}.json"


def _get(url: str, sess: requests.Session, pause: float = 0.15) -> requests.Response:
    for attempt in range(6):
        try:
            r = sess.get(url, headers=UA, timeout=120)
        except requests.RequestException:
            time.sleep(3 * (attempt + 1))
            continue
        time.sleep(pause)
        if r.status_code in (429, 500, 502, 503):
            time.sleep(10 * (attempt + 1))
            continue
        return r
    raise RuntimeError(f"failed {url}")


def _tsv(z: zipfile.ZipFile, name: str, cols: list[str]) -> pd.DataFrame:
    fn = next(n for n in z.namelist() if n.upper().endswith(name))
    head = pd.read_csv(z.open(fn), sep="\t", nrows=0).columns
    use = [c for c in cols if c in head]
    return pd.read_csv(
        z.open(fn), sep="\t", usecols=use, dtype=str, quoting=3, on_bad_lines="skip"
    )


def fetch_form345(y0: int = 2013, y1: int = 2026) -> None:
    os.makedirs(OUT, exist_ok=True)
    sess = requests.Session()
    frames = []
    for y in range(y0, y1 + 1):
        for q in range(1, 5):
            r = _get(F345.format(y=y, q=q), sess, pause=0.5)
            if r.status_code != 200 or not r.content.startswith(b"PK"):
                print(f"{y}q{q}: not available ({r.status_code})", flush=True)
                continue
            z = zipfile.ZipFile(io.BytesIO(r.content))
            sub = _tsv(
                z,
                "SUBMISSION.TSV",
                [
                    "ACCESSION_NUMBER",
                    "FILING_DATE",
                    "DOCUMENT_TYPE",
                    "ISSUERCIK",
                    "ISSUERTRADINGSYMBOL",
                    "AFF10B5ONE",
                ],
            )
            own = _tsv(z, "REPORTINGOWNER.TSV", ["ACCESSION_NUMBER", "RPTOWNERCIK"])
            tr = _tsv(
                z,
                "NONDERIV_TRANS.TSV",
                [
                    "ACCESSION_NUMBER",
                    "TRANS_DATE",
                    "TRANS_CODE",
                    "TRANS_SHARES",
                    "TRANS_PRICEPERSHARE",
                ],
            )
            tr = tr[tr["TRANS_CODE"].isin(["P", "S"])]
            df = tr.merge(sub, on="ACCESSION_NUMBER").merge(own, on="ACCESSION_NUMBER")
            df["quarter"] = f"{y}q{q}"
            frames.append(df)
            print(f"{y}q{q}: {len(df)} P/S owner-transaction rows", flush=True)
    out = pd.concat(frames, ignore_index=True)
    out["FILING_DATE"] = pd.to_datetime(
        out["FILING_DATE"], format="mixed", errors="coerce"
    )
    out["TRANS_DATE"] = pd.to_datetime(
        out["TRANS_DATE"], format="mixed", errors="coerce"
    )
    out.to_parquet(os.path.join(OUT, "form345_ps.parquet"), index=False)
    print(f"form345 done: {len(out)} rows", flush=True)


def _concept_rows(j: dict, tag: str) -> list[dict]:
    rows = []
    for unit, facts in (j.get("units") or {}).items():
        for f in facts:
            rows.append(
                {
                    "tag": tag,
                    "unit": unit,
                    "end": f.get("end"),
                    "val": f.get("val"),
                    "filed": f.get("filed"),
                    "form": f.get("form"),
                    "accn": f.get("accn"),
                }
            )
    return rows


def fetch_shares() -> None:
    os.makedirs(OUT, exist_ok=True)
    ev = pd.read_parquet(os.path.join("data", "research", "events.parquet"))
    rows = pd.read_parquet(
        os.path.join("data", "raw", "openinsider_rows.parquet"),
        columns=["accession", "path_cik"],
    ).drop_duplicates("accession")
    ev = ev.merge(rows, on="accession", how="left")
    base = ev[(ev["px_prev"] >= 5) & (ev["adv20"] >= 1e6) & ~ev["amended"]]
    ciks = sorted({int(c) for c in base["path_cik"].dropna().unique()})
    fp = os.path.join(OUT, "shares_outstanding.parquet")
    done = set()
    acc: list[dict] = []
    if os.path.exists(fp):
        old = pd.read_parquet(fp)
        acc = old.to_dict("records")
        done = set(old["cik"].unique())
    sess = requests.Session()
    for i, cik in enumerate(ciks):
        if cik in done:
            continue
        got = []
        for tax, tag in [
            ("dei", "EntityCommonStockSharesOutstanding"),
            ("us-gaap", "CommonStockSharesOutstanding"),
        ]:
            r = _get(CONCEPT.format(cik=cik, tax=tax, tag=tag), sess, pause=0.13)
            if r.status_code == 200:
                got += _concept_rows(r.json(), tag)
        if not got:
            got = [{"tag": None}]
        for g in got:
            g["cik"] = cik
        acc += got
        if i % 250 == 0:
            print(f"shares: {i}/{len(ciks)}", flush=True)
            pd.DataFrame(acc).to_parquet(fp, index=False)
    pd.DataFrame(acc).to_parquet(fp, index=False)
    print(f"shares done: {len(ciks)} ciks", flush=True)


if __name__ == "__main__":
    {"form345": fetch_form345, "shares": fetch_shares}[sys.argv[1]]()

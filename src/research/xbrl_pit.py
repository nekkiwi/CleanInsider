"""Point-in-time XBRL fundamentals from the SEC bulk ``companyfacts.zip``.

Pre-registered in docs/PREREG_IDLE_CASH.md (§2 "S3a details"). Only the tags the
S3a factor sleeve needs are extracted into a compact parquet::

    cik, tag, unit, val, start, end, fy, fp, form, filed, accn

Point-in-time rules (``XbrlPIT``):

* a fact is visible at ``t`` only if its ``filed`` date is STRICTLY before ``t``;
* for each (cik, tag, period) the FIRST-filed value wins among the visible facts, so
  a later restatement (a 10-K/A, or the comparative column of the next 10-K) never
  changes what was known earlier;
* ``shares_asof``: latest period end among visible ``dei:EntityCommonStockShares
  Outstanding`` facts (fallback ``us-gaap:CommonStockSharesOutstanding``) with the
  period end at most 400 days before ``t``; only facts from 10-K / 10-Q family
  forms count (US domestic filers: the sleeve holds US common stocks);
* ``gp_to_assets_asof``: latest fiscal year (form 10-K / 10-K/A, ``fp == FY``,
  duration 350-380 days, fiscal year end at most 548 days before ``t``) with a gross
  profit: ``GrossProfit``, else revenue (``Revenues``,
  ``RevenueFromContractWithCustomerExcludingAssessedTax``, ``SalesRevenueNet``) minus
  cost of revenue (``CostOfRevenue``, ``CostOfGoodsAndServicesSold``,
  ``CostOfGoodsSold``), divided by ``Assets`` at that fiscal year end.

CLI (from the repo root, ``$CLEANINSIDER_DATA`` -> data root)::

    python -m src.research.xbrl_pit download   # resume-safe stream to CACHE/sec/
    python -m src.research.xbrl_pit extract    # -> CACHE/sec/xbrl_facts.parquet
"""

from __future__ import annotations

import json
import os
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from typing import NamedTuple

import numpy as np
import pandas as pd
import requests

DATA_ROOT = os.environ.get("CLEANINSIDER_DATA", "data")
CACHE = os.path.join(DATA_ROOT, "research_idle_cash")
SEC_DIR = os.path.join(CACHE, "sec")
ZIP_PATH = os.path.join(SEC_DIR, "companyfacts.zip")
FACTS_PATH = os.path.join(SEC_DIR, "xbrl_facts.parquet")
URL = "https://www.sec.gov/Archives/edgar/daily-index/xbrl/companyfacts.zip"
FALLBACK_USER_AGENT = "CleanInsiderResearch research@example.com"  # src/config.py

SHARES_TAGS = (
    ("dei", "EntityCommonStockSharesOutstanding"),
    ("us-gaap", "CommonStockSharesOutstanding"),
)
GP_TAG = "GrossProfit"
REV_TAGS = (
    "Revenues",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "SalesRevenueNet",
)
COGS_TAGS = ("CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold")
ASSETS_TAG = "Assets"
USGAAP_TAGS = (
    ("CommonStockSharesOutstanding", GP_TAG, ASSETS_TAG) + REV_TAGS + COGS_TAGS
)
WANTED = {("dei", "EntityCommonStockSharesOutstanding")} | {
    ("us-gaap", t) for t in USGAAP_TAGS
}
COLUMNS = ["cik", "tag", "unit", "val", "start", "end", "fy", "fp", "form", "filed"]
COLUMNS += ["accn"]

SHARES_MAX_AGE = 400  # days between period end and t
FY_MAX_AGE = 548  # days between fiscal year end and t
FY_MIN_DUR, FY_MAX_DUR = 350, 380
ANNUAL_FORMS = ("10-K", "10-K/A")
DOMESTIC_FORM_PREFIX = "10-"


def user_agent() -> str:
    ua = os.environ.get("SEC_USER_AGENT", "").strip()
    return ua or FALLBACK_USER_AGENT


# ----------------------------------------------------------------------- download
def download(
    dest: str = ZIP_PATH, url: str = URL, chunk: int = 1 << 20, retries: int = 20
) -> str:
    """Stream ``url`` to ``dest`` (via ``dest + '.part'``, HTTP Range resume).

    One logical download; each retry resumes from the bytes already on disk."""
    if os.path.exists(dest):
        return dest
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    part = dest + ".part"
    headers = {"User-Agent": user_agent(), "Accept-Encoding": "identity"}
    total = None
    for attempt in range(retries):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        h = dict(headers)
        if have:
            h["Range"] = f"bytes={have}-"
        try:
            with requests.get(url, headers=h, stream=True, timeout=120) as r:
                if r.status_code == 416:  # already complete
                    break
                if r.status_code not in (200, 206):
                    raise RuntimeError(f"HTTP {r.status_code}")
                if r.status_code == 200 and have:
                    have = 0  # server ignored Range: restart
                mode = "ab" if have else "wb"
                if total is None:
                    cl = r.headers.get("Content-Length")
                    total = int(cl) + have if cl else None
                done = have
                last = time.monotonic()
                with open(part, mode) as f:
                    for b in r.iter_content(chunk):
                        f.write(b)
                        done += len(b)
                        if time.monotonic() - last > 30:
                            print(f"companyfacts: {done / 1e6:.0f} MB", flush=True)
                            last = time.monotonic()
            if total is None or os.path.getsize(part) >= total:
                break
        except (requests.RequestException, RuntimeError) as e:
            print(f"download retry {attempt}: {type(e).__name__}", flush=True)
            time.sleep(min(60, 5 * (attempt + 1)))
    else:
        raise RuntimeError("companyfacts download failed")
    with zipfile.ZipFile(part) as z:  # integrity: central directory readable
        if not z.namelist():
            raise RuntimeError("empty companyfacts archive")
    os.replace(part, dest)
    return dest


# ------------------------------------------------------------------------ extract
def facts_from_json(doc: dict) -> list[tuple]:
    """Rows (COLUMNS order) for the wanted tags of one companyfacts document."""
    cik = doc.get("cik")
    if cik is None:
        return []
    cik = int(cik)
    rows = []
    facts = doc.get("facts") or {}
    for ns, tag in WANTED:
        node = (facts.get(ns) or {}).get(tag)
        if not node:
            continue
        for unit, items in (node.get("units") or {}).items():
            for it in items:
                rows.append(
                    (
                        cik,
                        tag,
                        unit,
                        it.get("val"),
                        it.get("start"),
                        it.get("end"),
                        it.get("fy"),
                        it.get("fp"),
                        it.get("form"),
                        it.get("filed"),
                        it.get("accn"),
                    )
                )
    return rows


def _extract_members(args) -> pd.DataFrame:
    zip_path, names = args
    rows: list[tuple] = []
    with zipfile.ZipFile(zip_path) as z:
        for n in names:
            with z.open(n) as f:
                try:
                    doc = json.load(f)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    continue
            rows.extend(facts_from_json(doc))
    return facts_frame(rows)


def facts_frame(rows: list[tuple]) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=COLUMNS)
    df["cik"] = df["cik"].astype("int64")
    df["val"] = pd.to_numeric(df["val"], errors="coerce")
    for c in ("start", "end", "filed"):
        df[c] = pd.to_datetime(df[c], errors="coerce")
    df["fy"] = pd.to_numeric(df["fy"], errors="coerce").astype("Int64")
    for c in ("tag", "unit", "fp", "form", "accn"):
        df[c] = df[c].astype("string")
    return df


def extract(
    zip_path: str = ZIP_PATH, out: str = FACTS_PATH, workers: int = 6
) -> pd.DataFrame:
    with zipfile.ZipFile(zip_path) as z:
        names = sorted(n for n in z.namelist() if n.endswith(".json"))
    chunks = [(zip_path, names[i : i + 300]) for i in range(0, len(names), 300)]
    frames = []
    with ProcessPoolExecutor(workers) as ex:
        for i, df in enumerate(ex.map(_extract_members, chunks)):
            frames.append(df)
            if i % 10 == 0:
                print(f"extract: {i + 1}/{len(chunks)} chunks", flush=True)
    df = pd.concat(frames, ignore_index=True)
    df = df.dropna(subset=["val", "end", "filed"])
    df.to_parquet(out, index=False)
    return df


# --------------------------------------------------------------------- PIT access
class SharesFact(NamedTuple):
    shares: float
    end: pd.Timestamp
    filed: pd.Timestamp
    tag: str


class GPAFact(NamedTuple):
    gpa: float
    gp: float
    assets: float
    fy_end: pd.Timestamp
    filed: pd.Timestamp
    method: str  # 'GrossProfit' or 'Rev-COGS'


def _first_filed(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Keep the earliest-filed row per ``keys`` (ties: smallest accession)."""
    return df.sort_values(["filed", "accn"]).drop_duplicates(keys, keep="first")


def _day(t) -> np.datetime64:
    ts = pd.Timestamp(t)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("America/New_York").tz_localize(None)
    return np.datetime64(ts.normalize(), "ns")


class XbrlPIT:
    """Point-in-time accessors over the extracted facts table."""

    def __init__(self, facts: pd.DataFrame):
        f = facts.dropna(subset=["val", "end", "filed"]).copy()
        f["cik"] = f["cik"].astype("int64")
        f["accn"] = f["accn"].fillna("").astype(str)
        f["form"] = f["form"].fillna("").astype(str)
        f["fp"] = f["fp"].fillna("").astype(str)
        # US domestic filers only (10-K / 10-Q family): 20-F / 40-F / 6-K filers
        # are foreign issuers whose ordinary-share counts do not match ADR prices
        sh = f[
            f["tag"].isin([t for _, t in SHARES_TAGS])
            & (f["unit"] == "shares")
            & f["form"].str.startswith(DOMESTIC_FORM_PREFIX)
        ].copy()
        sh["pri"] = np.where(sh["tag"] == SHARES_TAGS[0][1], 0, 1)
        # several values for one (accession, tag, end) = per-class amounts of a
        # multi-class issuer that companyfacts reports without dimensions: summed
        keys = ["cik", "pri", "tag", "end", "accn", "filed"]
        sh = sh.drop_duplicates(keys + ["val"])
        sh = sh.groupby(keys)["val"].sum().reset_index()
        sh = sh.sort_values(["cik", "filed", "accn"])
        self._shares = {
            c: (
                g["filed"].to_numpy("datetime64[ns]"),
                g["end"].to_numpy("datetime64[ns]"),
                g["pri"].to_numpy(int),
                g["val"].to_numpy(float),
                g["tag"].to_numpy(object),
            )
            for c, g in sh.groupby("cik", sort=False)
        }
        money = f[
            (f["unit"] == "USD")
            & f["form"].isin(ANNUAL_FORMS)
            & (f["fp"] == "FY")
            & f["tag"].isin([GP_TAG, ASSETS_TAG, *REV_TAGS, *COGS_TAGS])
        ].copy()
        dur = (money["end"] - money["start"]).dt.days
        is_flow = money["tag"] != ASSETS_TAG
        money = money[
            (is_flow & dur.between(FY_MIN_DUR, FY_MAX_DUR))
            | (~is_flow & money["start"].isna())
        ]
        money = money.sort_values(["cik", "filed", "accn"])
        self._money = {
            c: (
                g["filed"].to_numpy("datetime64[ns]"),
                g["end"].to_numpy("datetime64[ns]"),
                g["tag"].to_numpy(object),
                g["val"].to_numpy(float),
            )
            for c, g in money.groupby("cik", sort=False)
        }

    @classmethod
    def load(cls, path: str = FACTS_PATH) -> XbrlPIT:
        return cls(pd.read_parquet(path))

    @property
    def ciks(self) -> list[int]:
        return sorted(set(self._shares) | set(self._money))

    @property
    def share_ciks(self) -> list[int]:
        """CIKs with at least one shares-outstanding fact."""
        return sorted(self._shares)

    def shares_asof(self, cik, t) -> SharesFact | None:
        """Latest shares-outstanding fact filed strictly before ``t`` whose period
        end is within ``SHARES_MAX_AGE`` days of ``t`` (dei tag first)."""
        a = self._shares.get(int(cik))
        if a is None:
            return None
        filed, end, pri, val, tag = a
        d = _day(t)
        hi = np.searchsorted(filed, d, "left")  # strictly before t
        if hi == 0:
            return None
        lo_end = d - np.timedelta64(SHARES_MAX_AGE, "D")
        ok = np.flatnonzero((end[:hi] >= lo_end) & (val[:hi] > 0))
        if ok.size == 0:
            return None
        best_pri = pri[ok].min()
        ok = ok[pri[ok] == best_pri]
        # latest period end; for that end the first-filed value (rows are sorted by
        # filed, so the first index with the max end is the first-filed one)
        e_max = end[ok].max()
        k = ok[end[ok] == e_max][0]
        return SharesFact(
            float(val[k]), pd.Timestamp(end[k]), pd.Timestamp(filed[k]), tag[k]
        )

    def gp_to_assets_asof(self, cik, t) -> GPAFact | None:
        """Gross profit / total assets of the latest qualifying fiscal year whose
        facts were filed strictly before ``t`` (first-filed value per period)."""
        a = self._money.get(int(cik))
        if a is None:
            return None
        filed, end, tag, val = a
        d = _day(t)
        hi = np.searchsorted(filed, d, "left")
        if hi == 0:
            return None
        lo_end = d - np.timedelta64(FY_MAX_AGE, "D")
        idx = np.flatnonzero(end[:hi] >= lo_end)
        if idx.size == 0:
            return None
        # first-filed value per (tag, fiscal-year end): rows are sorted by filed
        first: dict[tuple, int] = {}
        for i in idx:
            first.setdefault((tag[i], end[i]), i)
        for e in sorted({end[i] for i in idx}, reverse=True):
            gp, method, src = None, "", []
            k = first.get((GP_TAG, e))
            if k is not None:
                gp, method, src = val[k], "GrossProfit", [k]
            else:
                kr = next((first[(r, e)] for r in REV_TAGS if (r, e) in first), None)
                kc = next((first[(c, e)] for c in COGS_TAGS if (c, e) in first), None)
                if kr is not None and kc is not None:
                    gp, method, src = val[kr] - val[kc], "Rev-COGS", [kr, kc]
            ka = first.get((ASSETS_TAG, e))
            if gp is None or ka is None or not val[ka] > 0:
                continue
            fl = max(filed[i] for i in src + [ka])
            return GPAFact(
                float(gp / val[ka]),
                float(gp),
                float(val[ka]),
                pd.Timestamp(e),
                pd.Timestamp(fl),
                method,
            )
        return None


def main(argv: list[str]) -> None:
    cmd = argv[0] if argv else ""
    if cmd == "download":
        print(download())
    elif cmd == "extract":
        df = extract()
        print(df.shape, df["cik"].nunique())
    else:
        print(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])

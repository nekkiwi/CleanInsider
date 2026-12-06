"""SEC 8-K (and 6-K) filings as a point-in-time company-news calendar.

Source: the EDGAR bulk submissions archive (``submissions.zip``: one
``CIK##########.json`` per filer with ``filings.recent`` plus
``CIK##########-submissions-###.json`` overflow files holding older filings).
The archive is read streaming, member by member; it is never extracted.

Timestamps
----------
``acceptanceDateTime`` carries a ``Z`` suffix. Calibrated against the events table
(Form 4 acceptance times verified to the second against EDGAR, America/New_York),
the suffix is genuine: the value is UTC and converts to ET with the DST-aware
offset (see ``ACCEPTANCE_MODE`` and ``acceptance_offset_stats``). The conversion
is a single function, ``parse_acceptance``, so a different calibration result only
changes one constant.

Issuer CIK of an insider event
------------------------------
A Form 4 is listed under every CIK it names: the issuer and each reporting owner.
``event_issuer_cik`` maps each event accession to the candidate CIKs that list it
and keeps the one flagged as an issuer (``insiderTransactionForIssuerExists``),
falling back to a ticker / name match. The map is point-in-time by construction:
it uses the Form 4 itself, not the issuer's *current* ticker.
"""

from __future__ import annotations

import json
import re
import zipfile
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ET = "America/New_York"
FORMS_8K = frozenset({"8-K", "8-K/A"})
FORMS_6K = frozenset({"6-K", "6-K/A"})
FORMS_4 = frozenset({"4", "4/A"})
DEFAULT_SINCE = "2015-06-01"
# "utc": the trailing Z is real (calibrated, see module docstring).
# "et": the clock reading is ET mislabelled as Z.
ACCEPTANCE_MODE = "utc"

_CIK_RE = re.compile(r"CIK(\d{10})")
_META_KEYS = (
    "name",
    "entityType",
    "sic",
    "insiderTransactionForIssuerExists",
    "insiderTransactionForOwnerExists",
)


# ---------------------------------------------------------------- parsing
def split_items(raw: str | None) -> list[str]:
    """Split the submissions ``items`` field ("2.02,9.01") into item codes."""
    if not raw:
        return []
    out: list[str] = []
    for tok in str(raw).replace(";", ",").split(","):
        tok = tok.strip()
        if tok and tok not in out:
            out.append(tok)
    return out


def cik_from_member(name: str) -> int:
    """Return the CIK encoded in a submissions archive member name."""
    m = _CIK_RE.search(name)
    if not m:
        raise ValueError(f"no CIK in member name: {name}")
    return int(m.group(1))


def extract_block(
    block: dict,
    cik: int,
    *,
    since: str = DEFAULT_SINCE,
    forms: frozenset[str] = FORMS_8K | FORMS_6K,
    accessions: frozenset[str] | set[str] = frozenset(),
) -> tuple[list[tuple], list[tuple]]:
    """Pull rows out of one columnar filings block (``recent`` or overflow).

    Returns ``(news_rows, acc_rows)``: ``news_rows`` are filings whose form is in
    ``forms`` with ``filingDate >= since`` as tuples ``(cik, accession, form,
    items, acceptance_raw, filing_date, primary_document)``; ``acc_rows`` are
    Form 4 / 4/A filings whose accession is in ``accessions`` as
    ``(cik, accession, form, acceptance_raw)``.
    """
    acc = block.get("accessionNumber") or []
    form = block.get("form") or []
    n = len(acc)
    if not n:
        return [], []
    fdate = block.get("filingDate") or [""] * n
    accept = block.get("acceptanceDateTime") or [""] * n
    items = block.get("items") or [""] * n
    prim = block.get("primaryDocument") or [""] * n
    news: list[tuple] = []
    hits: list[tuple] = []
    for i in range(n):
        f = form[i]
        if f in forms and fdate[i] >= since:
            news.append((cik, acc[i], f, items[i], accept[i], fdate[i], prim[i]))
        elif accessions and f in FORMS_4 and acc[i] in accessions:
            hits.append((cik, acc[i], f, accept[i]))
    return news, hits


def parse_member(
    name: str,
    raw: bytes,
    *,
    since: str = DEFAULT_SINCE,
    forms: frozenset[str] = FORMS_8K | FORMS_6K,
    accessions: frozenset[str] | set[str] = frozenset(),
) -> tuple[list[tuple], list[tuple], dict | None]:
    """Parse one archive member (main or overflow file).

    Returns ``(news_rows, acc_rows, meta)``; ``meta`` is None for overflow files.
    """
    cik = cik_from_member(name)
    d = json.loads(raw)
    if "filings" in d:  # main file: metadata + filings.recent
        block = (d.get("filings") or {}).get("recent") or {}
        meta = {"cik": cik}
        for k in _META_KEYS:
            meta[k] = d.get(k)
        meta["tickers"] = "|".join(t for t in (d.get("tickers") or []) if t)
        meta["exchanges"] = "|".join(e for e in (d.get("exchanges") or []) if e)
    else:  # overflow file: the block itself
        block, meta = d, None
    news, hits = extract_block(
        block, cik, since=since, forms=forms, accessions=accessions
    )
    return news, hits, meta


def _scan_chunk(args) -> tuple[list, list, list]:
    zip_path, names, since, forms, accessions = args
    news, hits, metas = [], [], []
    with zipfile.ZipFile(zip_path) as z:
        for nm in names:
            if not nm.endswith(".json") or "CIK" not in nm:
                continue
            n, h, m = parse_member(
                nm, z.read(nm), since=since, forms=forms, accessions=accessions
            )
            news.extend(n)
            hits.extend(h)
            if m is not None:
                metas.append(m)
    return news, hits, metas


NEWS_COLS = [
    "cik",
    "accession",
    "form",
    "items_raw",
    "acceptance_raw",
    "filing_date",
    "primary_document",
]
ACC_COLS = ["cik", "accession", "form", "acceptance_raw"]


def scan_submissions(
    zip_path: str | Path,
    *,
    since: str = DEFAULT_SINCE,
    forms: Iterable[str] = FORMS_8K | FORMS_6K,
    accessions: Iterable[str] = (),
    n_proc: int = 8,
    n_chunks: int = 32,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stream every member of ``submissions.zip``.

    Returns ``(news, form4_hits, meta)`` with raw (unconverted) acceptance strings.
    """
    zip_path = str(zip_path)
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
    forms = frozenset(forms)
    accessions = frozenset(accessions)
    chunks = [names[i::n_chunks] for i in range(n_chunks)]
    jobs = [(zip_path, c, since, forms, accessions) for c in chunks]
    news, hits, metas = [], [], []
    if n_proc <= 1:
        results = map(_scan_chunk, jobs)
    else:
        ex = ProcessPoolExecutor(max_workers=n_proc)
        results = ex.map(_scan_chunk, jobs)
    for n, h, m in results:
        news.extend(n)
        hits.extend(h)
        metas.extend(m)
    if n_proc > 1:
        ex.shutdown()
    news_df = pd.DataFrame(news, columns=NEWS_COLS)
    news_df = news_df.drop_duplicates(["cik", "accession"]).reset_index(drop=True)
    hits_df = pd.DataFrame(hits, columns=ACC_COLS).drop_duplicates(["cik", "accession"])
    meta_df = pd.DataFrame(metas)
    return news_df, hits_df.reset_index(drop=True), meta_df


# ------------------------------------------------------------- timestamps
def parse_acceptance(raw: pd.Series, mode: str = ACCEPTANCE_MODE) -> pd.Series:
    """Convert ``acceptanceDateTime`` strings to tz-aware America/New_York.

    ``mode="utc"``: the trailing Z is honoured (UTC -> ET, DST-aware).
    ``mode="et"``: the clock reading is taken as ET wall time (Z ignored).
    Empty / malformed values become NaT.
    """
    s = pd.Series(raw, copy=False).astype("string")
    if mode == "utc":
        t = pd.to_datetime(s, utc=True, errors="coerce", format="ISO8601")
        return t.dt.tz_convert(ET)
    if mode == "et":
        naive = pd.to_datetime(
            s.str.replace(r"(Z|[+-]\d\d:?\d\d)$", "", regex=True),
            errors="coerce",
            format="ISO8601",
        )
        return naive.dt.tz_localize(ET, ambiguous="NaT", nonexistent="NaT")
    raise ValueError(f"unknown acceptance mode: {mode}")


def acceptance_offset_stats(hits: pd.DataFrame, events: pd.DataFrame) -> dict:
    """Compare raw Form 4 acceptance strings with the events' ET ground truth.

    Returns a dict: per-mode share of exact (|diff| <= 1 s) matches, the
    distribution of (raw clock reading as naive) - (ET wall time) in hours, split
    by DST vs standard time.
    """
    ev = events[["accession", "acceptance_dt"]].drop_duplicates("accession")
    h = hits.drop_duplicates("accession").merge(ev, on="accession", how="inner")
    if h.empty:
        return {"n": 0}
    truth = h["acceptance_dt"].dt.tz_convert(ET)
    naive_raw = pd.to_datetime(
        h["acceptance_raw"].astype(str).str.replace("Z", "", regex=False),
        errors="coerce",
        format="ISO8601",
    )
    off_h = (naive_raw - truth.dt.tz_localize(None)).dt.total_seconds() / 3600
    dst = truth.map(lambda t: bool(t.dst()))
    out: dict = {"n": int(len(h))}
    for mode in ("utc", "et"):
        conv = parse_acceptance(h["acceptance_raw"], mode)
        d = (conv - truth).dt.total_seconds().abs()
        out[f"exact_{mode}"] = float((d <= 1).mean())
        out[f"within60s_{mode}"] = float((d <= 60).mean())
    for lab, m in (("dst", dst), ("std", ~dst)):
        vc = off_h[m].round(2).value_counts(normalize=True).head(5)
        out[f"offset_hours_{lab}"] = {
            float(k): round(float(v), 5) for k, v in vc.items()
        }
        out[f"n_{lab}"] = int(m.sum())
    return out


# ------------------------------------------------------------- 8-K table
def build_news_table(news: pd.DataFrame, mode: str = ACCEPTANCE_MODE) -> pd.DataFrame:
    """Typed news table: items as list, acceptance_dt tz-aware ET, flags."""
    df = news.copy()
    df["items"] = df["items_raw"].map(split_items)
    df["acceptance_dt"] = parse_acceptance(df["acceptance_raw"], mode)
    df["filing_date"] = pd.to_datetime(df["filing_date"], errors="coerce")
    df["is_6k"] = df["form"].isin(FORMS_6K)
    df["is_amend"] = df["form"].str.endswith("/A")
    df["item_202"] = df["items"].map(lambda xs: "2.02" in xs)
    cols = [
        "cik",
        "accession",
        "form",
        "items",
        "acceptance_dt",
        "filing_date",
        "primary_document",
        "is_6k",
        "is_amend",
        "item_202",
    ]
    return (
        df[cols]
        .sort_values(["acceptance_dt", "cik", "accession"])
        .reset_index(drop=True)
    )


# -------------------------------------------------------- event -> issuer
def _norm_name(s: str | None) -> str:
    s = re.sub(r"[^a-z0-9 ]", " ", str(s or "").lower())
    drop = {"inc", "corp", "corporation", "co", "ltd", "plc", "llc", "lp", "the"}
    return " ".join(w for w in s.split() if w not in drop)


def event_issuer_cik(
    events: pd.DataFrame, hits: pd.DataFrame, meta: pd.DataFrame
) -> pd.DataFrame:
    """Map each event accession to its issuer CIK via the Form 4 listing.

    ``hits``: (cik, accession) pairs from ``scan_submissions`` (every CIK whose
    filing list contains the event's Form 4). ``meta``: per-CIK metadata.
    Returns one row per event accession: ``accession, cik, n_candidates, method``
    where method is one of ``single``, ``issuer_flag``, ``ticker``, ``name``,
    ``ambiguous`` (cik = lowest issuer-flagged candidate) or ``unmatched``.
    """
    ev = events[["accession", "ticker", "company"]].drop_duplicates("accession")
    m = meta.set_index("cik")
    cand = hits[["accession", "cik"]].drop_duplicates()
    groups = cand.groupby("accession")["cik"].apply(list).to_dict()
    rows = []
    for acc, tic, comp in ev.itertuples(index=False):
        cs = sorted(groups.get(acc, []))
        if not cs:
            rows.append((acc, pd.NA, 0, "unmatched"))
            continue
        if len(cs) == 1:
            rows.append((acc, cs[0], 1, "single"))
            continue

        def flag(c):
            return c in m.index and bool(m.at[c, "insiderTransactionForIssuerExists"])

        iss = [c for c in cs if flag(c)]
        if len(iss) == 1:
            rows.append((acc, iss[0], len(cs), "issuer_flag"))
            continue
        pool = iss or cs
        t_hit = [
            c
            for c in pool
            if c in m.index
            and str(tic).upper() in str(m.at[c, "tickers"] or "").upper().split("|")
        ]
        if len(t_hit) == 1:
            rows.append((acc, t_hit[0], len(cs), "ticker"))
            continue
        nm = _norm_name(comp)
        n_hit = [c for c in pool if c in m.index and _norm_name(m.at[c, "name"]) == nm]
        if len(n_hit) == 1:
            rows.append((acc, n_hit[0], len(cs), "name"))
            continue
        rows.append((acc, pool[0], len(cs), "ambiguous"))
    out = pd.DataFrame(rows, columns=["accession", "cik", "n_candidates", "method"])
    out["cik"] = out["cik"].astype("Int64")
    return out


# --------------------------------------------------------- prior windows
def prior_news_flags(
    events: pd.DataFrame,
    news: pd.DataFrame,
    windows: dict[str, pd.Timedelta],
    *,
    event_time: str = "acceptance_dt",
    news_time: str = "acceptance_dt",
) -> pd.DataFrame:
    """Flag events with >= 1 news filing by the same CIK in ``[t - w, t)``.

    ``events`` needs ``cik`` and ``event_time``; ``news`` needs ``cik`` and
    ``news_time``. Strictly before the event (a filing at exactly ``t`` does not
    count). Returns ``events`` index with one bool column per window
    (``prior_<name>``) plus the count (``n_<name>``).
    """
    out = pd.DataFrame(index=events.index)
    for k in windows:
        out[f"n_{k}"] = 0
    nt = news.dropna(subset=["cik", news_time])
    by = {
        c: np.sort(g[news_time].dt.tz_convert("UTC").to_numpy(dtype="datetime64[ns]"))
        for c, g in nt.groupby("cik")
    }
    ev = events.dropna(subset=["cik", event_time])
    tv = ev[event_time].dt.tz_convert("UTC").to_numpy(dtype="datetime64[ns]")
    for (idx, c), t in zip(ev["cik"].items(), tv, strict=True):
        arr = by.get(c)
        if arr is None:
            continue
        hi = np.searchsorted(arr, t, side="left")  # strictly before t
        for k, w in windows.items():
            lo = np.searchsorted(arr, t - np.timedelta64(int(w.value), "ns"), "left")
            out.at[idx, f"n_{k}"] = int(hi - lo)
    for k in windows:
        out[f"prior_{k}"] = out[f"n_{k}"] > 0
    return out


def form345_issuer_cik(zip_paths: Iterable[str | Path], accessions) -> pd.DataFrame:
    """Issuer CIK per accession from the SEC Form 3/4/5 bulk datasets.

    Used only to validate ``event_issuer_cik`` (the quarterly datasets lag, so
    they cannot serve the most recent events). Returns ``accession,
    cik_form345, symbol_form345``.
    """
    want = set(accessions)
    parts = []
    for zp in zip_paths:
        with zipfile.ZipFile(zp) as z, z.open("SUBMISSION.tsv") as f:
            d = pd.read_csv(
                f,
                sep="\t",
                usecols=["ACCESSION_NUMBER", "ISSUERCIK", "ISSUERTRADINGSYMBOL"],
                dtype=str,
            )
        parts.append(d[d["ACCESSION_NUMBER"].isin(want)])
    if not parts:
        return pd.DataFrame(columns=["accession", "cik_form345", "symbol_form345"])
    out = pd.concat(parts, ignore_index=True).drop_duplicates("ACCESSION_NUMBER")
    out.columns = ["accession", "cik_form345", "symbol_form345"]
    out["cik_form345"] = pd.to_numeric(out["cik_form345"], errors="coerce").astype(
        "Int64"
    )
    return out

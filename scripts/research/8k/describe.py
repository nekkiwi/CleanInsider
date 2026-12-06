"""Outcome-free descriptives of the 8-K candidates (PREREG §6 "Descriptive").

  * RTH share of acceptance by class x universe x period
  * where the relevant text sits: primary 8-K document vs only an EX-99 exhibit
    (detection latency: an exhibit-only event needs the exhibit fetched)
      buybacks: EFTS matched-document types (all candidates)
      5.02:     CEO/CFO role terms in the fetched bodies (fetched subset)

Prints tables; writes data/research_8k/describe_*.csv. No prices are read.
"""

from __future__ import annotations

import gzip
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import pandas as pd  # noqa: E402

from src.research.edgar8k import body_path, data_dir  # noqa: E402

ROLE = re.compile(
    r"chief\s+(?:executive|financial)\s+officer|\bC[EF]O\b|"
    r"principal\s+(?:executive|financial)\s+officer",
    re.I,
)
BUYBACK = re.compile(r"repurchase|buy[\s-]?back", re.I)
_TAG = re.compile(r"<[^>]+>")


def strip(raw: bytes) -> str:
    t = raw.decode("utf-8", "replace")
    t = _TAG.sub(" ", t).replace("&nbsp;", " ").replace("&#160;", " ")
    return re.sub(r"\s+", " ", t)


def where_text(acc: str, docs: pd.DataFrame, rx: re.Pattern) -> str:
    """'primary' | 'ex99_only' | 'none' for one fetched accession."""
    in_primary = in_ex99 = False
    for d in docs.itertuples():
        fp = body_path(acc, d.filename or f"seq{d.sequence}.txt")
        if not fp.exists():
            continue
        hit = bool(rx.search(strip(gzip.decompress(fp.read_bytes()))))
        if str(d.type).upper().startswith("8-K"):
            in_primary |= hit
        elif str(d.type).upper().startswith("EX-99"):
            in_ex99 |= hit
    return "primary" if in_primary else ("ex99_only" if in_ex99 else "none")


def main() -> None:
    ev = pd.read_parquet(data_dir() / "filings_8k.parquet")
    e = ev[(ev["form"] == "8-K") & ev["liquid"] & ~ev["excluded"]].copy()
    e["period"] = ["IS" if t.year <= 2022 else "HO" for t in e["acceptance_dt"]]
    e["universe"] = e["liquid_strict"].map({True: "strict", False: "liquid_only"})
    pd.set_option("display.width", 200)

    # buybacks: EFTS matched types
    b = e[e["is_bb_candidate"]].copy()
    types = b["efts_file_types"].str.split("|")
    b["text_in"] = types.map(
        lambda ts: (
            "primary"
            if any(t.upper().startswith("8-K") for t in ts)
            else (
                "ex99_only"
                if all(t.upper().startswith("EX-99") for t in ts)
                else "other"
            )
        )
    )
    items = b["items"].str.split(",").map(set)
    b["bucket"] = [
        "2.02" if "2.02" in s else ("8.01/7.01" if s & {"8.01", "7.01"} else "other")
        for s in items
    ]
    b["rth"] = b["session"].eq("rth")
    tb = pd.crosstab(
        [b["bucket"], b["universe"], b["period"]], b["text_in"], normalize="index"
    ).round(3)
    tb["n"] = b.groupby(["bucket", "universe", "period"]).size()
    tb["rth_ex99_only"] = (
        b[b["rth"]]
        .groupby(["bucket", "universe", "period"])["text_in"]
        .apply(lambda s: (s == "ex99_only").mean())
        .round(3)
    )
    print("buyback candidates: where EFTS matched the text\n", tb.to_string())
    tb.to_csv(data_dir() / "describe_bb_text_location.csv")

    # 5.02 from fetched bodies
    mp = data_dir() / "bodies_manifest.parquet"
    if mp.exists():
        man = pd.read_parquet(mp)
        man = man[man["status"] == "ok"]
        # large-scale acceptance check: SEC header of every fetched filing vs index
        h = man.drop_duplicates("accession")[["accession", "hdr_acceptance"]].merge(
            ev[["accession", "acceptance_dt"]], on="accession"
        )
        hdr = pd.to_datetime(h["hdr_acceptance"], utc=True)
        same = hdr == h["acceptance_dt"].dt.tz_convert("UTC")
        print(
            f"header vs index acceptance: {int(same.sum())}/{len(h)} identical, "
            f"{int(hdr.isna().sum())} headers without ACCEPTANCE-DATETIME"
        )
        d = e[e["is_502"] & e["accession"].isin(set(man["accession"]))].copy()
        groups = dict(tuple(man.groupby("accession")))
        d["text_in"] = [where_text(a, groups[a], ROLE) for a in d["accession"]]
        d["has_ex99"] = [
            groups[a]["type"].str.upper().str.startswith("EX-99").any()
            for a in d["accession"]
        ]
        td = pd.crosstab(
            [d["universe"], d["period"]], d["text_in"], normalize="index"
        ).round(3)
        td["n"] = d.groupby(["universe", "period"]).size()
        td["has_ex99"] = d.groupby(["universe", "period"])["has_ex99"].mean().round(3)
        print("\n5.02 (fetched): where CEO/CFO role terms appear\n", td.to_string())
        td.to_csv(data_dir() / "describe_502_text_location.csv")


if __name__ == "__main__":
    main()

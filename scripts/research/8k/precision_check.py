"""PREREG_8K §3.4 precision / recall check of the frozen 8-K classifiers.

``sample``: draws (seed 8) from liquid_strict, non-excluded filings with a cached body
(any session, all years) and writes label-blind excerpts for hand review:
  * precision: 60 departures, 40 abrupt, 40 planned, 60 buyback positives;
  * recall: 40 random Item 5.02 filings, 40 Item 8.01/7.01 buyback candidates that
    mention "repurchase" but are classified negative.
Items are de-duplicated by accession, shuffled and split into chunks. Output in
``data/research_8k/precision/``: ``chunk_<k>.md`` (excerpts, no labels) and
``key.csv`` (id -> accession, sample buckets, classifier labels; never shown to
reviewers).

``score``: joins ``labels_*.csv`` (hand labels written by reviewers) to the key and
prints precision / recall per gate with Wilson 95 % CIs, size accuracy and the
disagreements by type.

Text only: no price, return or bar data is read.

Usage: precision_check.py sample [--chunks 3] | score
"""

from __future__ import annotations

import argparse
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import classify_events as CE  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.research import text8k as T  # noqa: E402
from src.research.edgar8k import data_dir  # noqa: E402

SEED = 8
OUT = data_dir() / "precision"
EXCERPT = 1500
_AUTH = re.compile(
    r"repurchase[^.]{0,250}(?:authori[sz]|approv)|"
    r"(?:authori[sz]|approv)[^.]{0,250}repurchase",
    re.I,
)
_REP = re.compile(r"repurchase", re.I)


def _pool() -> pd.DataFrame:
    df = pd.read_parquet(CE.OUT)
    return df[df["liquid_strict"] & ~df["excluded"] & df["has_body"]].copy()


def _window(text: str, pos: int, before: int = 350) -> str:
    a = max(0, pos - before)
    s = text[a : a + EXCERPT]
    return ("..." if a else "") + s + ("..." if a + EXCERPT < len(text) else "")


def _find(texts: list[str], needle: str) -> tuple[int, int]:
    """(text index, offset) of ``needle``'s first 80 chars, else (-1, -1)."""
    key = needle[:80]
    for k, t in enumerate(texts):
        p = t.find(key) if key else -1
        if p >= 0:
            return k, p
    return -1, -1


def _headlines(ex99: list[str]) -> str:
    return "\n".join(
        f"[EX-99 #{k + 1} opening] " + t[:350].replace("\n", " ")
        for k, t in enumerate(ex99[:3])
    )


def excerpt(row: pd.Series, kind: str, man: dict) -> str:
    primary, ex99, reg = CE.load_texts(row["accession"], man[row["accession"]])
    texts = [primary] + ex99
    if kind == "D":
        sec = T.item_section(primary, "5.02") or primary
        k, p = _find([sec] + ex99, row["dep_evidence"] or "")
        if k < 0:
            body = sec[:EXCERPT] + ("..." if len(sec) > EXCERPT else "")
        else:
            body = _window(([sec] + ex99)[k], p)
            if k > 0:
                body = "[from EX-99]\n" + body
    else:
        k, p = _find(texts, row["bb_evidence"] or "")
        if k < 0:
            for k, t in enumerate(texts):
                m = _AUTH.search(t) or _REP.search(t)
                if m:
                    p = m.start()
                    break
            else:
                k, p = 0, 0
        body = _window(texts[k], p)
        if k > 0:
            body = "[from EX-99]\n" + body
    head = (
        f"Registrant: {reg}\nAcceptance date: {row['acceptance_dt']:%Y-%m-%d}\n"
        f"8-K items: {row['items']}\n"
    )
    hl = _headlines(ex99)
    return head + (hl + "\n" if hl else "") + "--- excerpt ---\n" + body


def sample(chunks: int) -> None:
    rng = np.random.default_rng(SEED)
    s = _pool()

    def draw(mask, n):
        idx = s.index[mask].to_numpy()
        return list(rng.choice(idx, size=min(n, len(idx)), replace=False))

    items = s["items"].astype(str)
    buckets = {
        "dep": draw(s["dep_is_departure"].fillna(False), 60),
        "abrupt": draw(s["dep_class"].eq("abrupt"), 40),
        "planned": draw(s["dep_class"].eq("planned"), 40),
        "bb": draw(s["bb_positive"], 60),
        "rec502": draw(s["is_502"], 40),
        "recbb": draw(
            (s["is_bb_candidate"] | s["efts_broad_frame"])
            & ~s["bb_positive"]
            & s["mentions_repurchase"].fillna(False)
            & items.str.contains(r"8\.01|7\.01"),
            40,
        ),
    }
    rows: dict[int, dict] = {}
    for b, idx in buckets.items():
        kind = "B" if b in ("bb", "recbb") else "D"
        for i in idx:
            r = rows.setdefault(i, {"kind": set(), "buckets": []})
            r["kind"].add(kind)
            r["buckets"].append(b)
    order = list(rows)
    rng.shuffle(order)
    man = CE.load_manifest()
    OUT.mkdir(parents=True, exist_ok=True)
    key, parts = [], [[] for _ in range(chunks)]
    for n, i in enumerate(order):
        row = s.loc[i]
        iid = f"X{n + 1:03d}"
        kinds = sorted(rows[i]["kind"])
        text = "\n\n".join(excerpt(row, k, man) for k in kinds)
        task = "+".join(kinds)
        parts[n % chunks].append(f"=== {iid} | task {task} ===\n{text}\n")
        key.append(
            {
                "id": iid,
                "accession": row["accession"],
                "task": task,
                "buckets": ",".join(rows[i]["buckets"]),
                "session": row["session"],
                "dep_is_departure": bool(row["dep_is_departure"]),
                "dep_role": row["dep_role"],
                "dep_class": row["dep_class"],
                "bb_positive": bool(row["bb_positive"]),
                "bb_kind": row["bb_kind"],
                "bb_size_usd": row["bb_size_usd"],
                "bb_size_shares": row["bb_size_shares"],
                "with_earnings": bool(row["with_earnings"]),
            }
        )
    for k, p in enumerate(parts):
        (OUT / f"chunk_{k + 1}.md").write_text("\n".join(p), encoding="utf-8")
    pd.DataFrame(key).to_csv(OUT / "key.csv", index=False)
    print({b: len(v) for b, v in buckets.items()}, "unique", len(order))


# ----------------------------------------------------------------------------- score
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, c - h, c + h


def _yes(x) -> bool:
    return str(x).strip().upper() in ("Y", "YES", "TRUE", "1")


def _num(x) -> float:
    try:
        v = float(str(x).replace(",", "").replace("$", ""))
    except ValueError:
        return float("nan")
    return v


def score() -> None:
    key = pd.read_csv(OUT / "key.csv")
    lab = pd.concat(
        [pd.read_csv(f, dtype=str) for f in sorted(OUT.glob("labels_*.csv"))]
    )
    lab = lab.drop_duplicates("id", keep="last")
    df = key.merge(lab, on="id", how="left", suffixes=("", "_h"))
    miss = df["h_departure"].isna() & df["h_buyback"].isna()
    print(f"labelled {int((~miss).sum())}/{len(df)}")
    df = df[~miss]
    has = df["buckets"].str.split(",")

    def gate(name, mask, ok):
        sub = df[mask]
        k, n = int(ok(sub).sum()), len(sub)
        p, lo, hi = wilson(k, n)
        print(f"| {name} | {k}/{n} | {p:.1%} | [{lo:.1%}, {hi:.1%}] |")
        return sub[~ok(sub)]

    print("| gate | correct | rate | Wilson 95% CI |\n|---|---|---|---|")
    hd = df["h_departure"].map(_yes)
    hb = df["h_buyback"].map(_yes)
    hcls = df["h_class"].str.strip().str.lower()
    errs = {}
    errs["dep"] = gate(
        "departure precision", has.map(lambda b: "dep" in b), lambda d: hd[d.index]
    )
    errs["abrupt"] = gate(
        "abrupt precision",
        has.map(lambda b: "abrupt" in b),
        lambda d: hd[d.index] & hcls[d.index].eq("abrupt"),
    )
    errs["planned"] = gate(
        "planned precision",
        has.map(lambda b: "planned" in b),
        lambda d: hd[d.index] & hcls[d.index].eq("planned"),
    )
    errs["bb"] = gate(
        "buyback precision", has.map(lambda b: "bb" in b), lambda d: hb[d.index]
    )
    pos = df["dep_is_departure"] | df["bb_positive"]
    errs["we"] = gate(
        "with-earnings flag accuracy (positives)",
        pos,
        lambda d: df.loc[d.index, "with_earnings"].astype(bool)
        == df.loc[d.index, "h_with_earnings"].map(_yes),
    )
    r502 = has.map(lambda b: "rec502" in b) & hd
    errs["rec502"] = gate(
        "departure recall (random 5.02, true departures)",
        r502,
        lambda d: d["dep_is_departure"].astype(bool),
    )
    rbb = has.map(lambda b: "recbb" in b)
    errs["recbb"] = gate(
        "buyback negatives truly negative", rbb, lambda d: ~hb[d.index]
    )
    # class agreement on all true departures
    tdep = df[hd & df["dep_is_departure"].astype(bool)]
    agree = (tdep["dep_class"].str.lower() == hcls[tdep.index]).mean()
    print(f"\nclass agreement on true departures: {agree:.1%} (n={len(tdep)})")
    print(pd.crosstab(tdep["dep_class"], hcls[tdep.index]))
    # size accuracy
    tb = df[hb & df["bb_positive"].astype(bool)]
    hu, hs = tb["h_size_usd"].map(_num), tb["h_size_shares"].map(_num)
    cu, cs = tb["bb_size_usd"].astype(float), tb["bb_size_shares"].astype(float)
    hv = np.where(hu.notna(), hu, hs)
    cv = np.where(hu.notna(), cu, cs)
    ok = np.abs(cv - hv) <= 0.1 * np.abs(hv)
    valid = ~np.isnan(hv)
    print(f"size within 10%: {int(ok[valid].sum())}/{int(valid.sum())}")
    kind_ok = tb["bb_kind"].str.lower() == tb["h_kind"].str.strip().str.lower()
    print(f"kind agreement: {int(kind_ok.sum())}/{len(tb)}")
    bad = tb[valid & ~ok]
    for name, e in list(errs.items()) + [("size", bad)]:
        if len(e):
            print(f"\n## errors {name}")
            cols = [
                c
                for c in (
                    "id",
                    "accession",
                    "dep_role",
                    "dep_class",
                    "bb_kind",
                    "bb_size_usd",
                    "bb_size_shares",
                    "h_departure",
                    "h_class",
                    "h_buyback",
                    "h_kind",
                    "h_size_usd",
                    "h_size_shares",
                    "h_with_earnings",
                    "with_earnings",
                    "h_note",
                )
                if c in e
            ]
            print(e[cols].to_string(index=False, max_colwidth=120))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sample", "score"])
    ap.add_argument("--chunks", type=int, default=3)
    a = ap.parse_args()
    sample(a.chunks) if a.cmd == "sample" else score()


if __name__ == "__main__":
    main()

"""Parser validation on a stratified random sample of 13D full submissions.

Draws (seed 13) 5 legacy accessions per year 2016-2024 (2 ``SC 13D`` + 3
``SC 13D/A``), 13 structured 2025-2026 (6 ``SCHEDULE 13D`` + 7
``SCHEDULE 13D/A``) and 2 late legacy ``SC 13D/A`` from 2025-2026 = 60, fetches
them (<= 2 req/s, cached), parses them and prints parse-success rates and the
submission size distribution. Outcome-free: no prices or returns.

Usage: python scripts/research/13d/sample_validation.py [--seed 13]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src.research import sec13d  # noqa: E402


def draw_sample(idx: pd.DataFrame, seed: int) -> pd.DataFrame:
    u = idx.drop_duplicates("accession").copy()
    u["year"] = pd.to_datetime(u["date_filed"]).dt.year
    plan = [((y, "SC 13D"), 2) for y in range(2016, 2025)]
    plan += [((y, "SC 13D/A"), 3) for y in range(2016, 2025)]
    parts = []
    for (year, form), n in plan:
        pool = u[(u["year"] == year) & (u["form_type"] == form)]
        parts.append(pool.sample(n, random_state=seed))
    late = u[u["year"] >= 2025]
    for form, n in (("SCHEDULE 13D", 6), ("SCHEDULE 13D/A", 7), ("SC 13D/A", 2)):
        parts.append(late[late["form_type"] == form].sample(n, random_state=seed))
    return pd.concat(parts, ignore_index=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--cache-dir", type=Path, default=sec13d.DEFAULT_CACHE)
    args = ap.parse_args()
    cache = args.cache_dir

    idx = pd.read_parquet(cache / "index_13d.parquet")
    sample = draw_sample(idx, args.seed)
    sample.to_parquet(cache / "sample_60.parquet", index=False)
    client, session = sec13d.make_client(sec13d.user_agent())
    stats = sec13d.fetch_submissions(
        client,
        zip(sample["accession"], sample["cik"]),
        cache_dir=cache,
        log_path=cache / "fetch_log.txt",
    )
    print(stats, f"SEC requests: {session.n_requests}")

    rows = []
    for acc, form, year in zip(
        sample["accession"], sample["form_type"], sample["year"]
    ):
        text = sec13d.load_submission(acc, cache)
        if text is None:
            continue
        rec = sec13d.parse_submission(text)
        rec.update(index_form=form, year=year, size_kb=len(text.encode("utf-8")) / 1024)
        rows.append(rec)
    p = pd.DataFrame(rows)
    p.to_parquet(cache / "sample_60_parsed.parquet", index=False)

    checks = {
        "acceptance_dt": p["acceptance_dt"].notna(),
        "subject_cik": p["subject_cik"].notna(),
        "filer_cik": p["filer_ciks"].str.len() > 0,
        "form_matches_index": p["submission_type"] == p["index_form"],
        "item4_heading": p["item4_heading"],
        "item4": p["item4_len"] > 0,
        "item4|heading": p["item4_len"] > 0,  # among docs that have an Item 4
        "pct_of_class": p["pct_max"].notna(),
        "cusip": p["cusip"].notna(),
        "amendment_no(/A only)": p["amendment_no"].notna(),
    }
    is_amend = p["index_form"].str.endswith("/A")
    print(f"\nparsed {len(p)} submissions")
    for fmt, mask in (("all", p.index == p.index), ("legacy", ~p["structured"]),
                      ("structured", p["structured"])):  # fmt: skip
        sub = p[mask]
        line = [f"{fmt:<10} n={len(sub):>2}"]
        for name, ok in checks.items():
            m = ok[mask]
            if name.startswith("amendment"):
                m = ok[mask & is_amend]
            elif name == "item4|heading":
                m = ok[mask & p["item4_heading"]]
            line.append(f"{name}={m.mean():.0%}")
        print("  ".join(line))
    print(
        f"\nsize KB: median={p['size_kb'].median():.0f} "
        f"mean={p['size_kb'].mean():.0f} p90={p['size_kb'].quantile(0.9):.0f}"
    )
    print(p.groupby("structured")["size_kb"].median().round(0).to_string())


if __name__ == "__main__":
    main()

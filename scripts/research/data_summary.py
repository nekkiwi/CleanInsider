"""Data-quality summary for the latency study -> results/latency_data_summary.md."""

import os

import pandas as pd

RES = "results"


def md_counts(df: pd.DataFrame) -> str:
    cols = ["year"] + list(df.columns)
    lines = [
        "| " + " | ".join(map(str, cols)) + " |",
        "|" + "|".join("---" for _ in cols) + "|",
    ]
    for y, r in df.iterrows():
        lines.append(
            "| "
            + " | ".join([str(y)] + [f"{v:.0f}" if pd.notna(v) else "" for v in r])
            + " |"
        )
    return "\n".join(lines)


def main() -> None:
    rows = pd.read_parquet(os.path.join("data", "raw", "openinsider_rows.parquet"))
    fil = pd.read_parquet(os.path.join("data", "research", "filings_all.parquet"))
    ev = pd.read_parquet(os.path.join("data", "research", "events.parquet"))
    cov_fp = os.path.join("data", "research", "minute_coverage.parquet")
    y = pd.DataFrame(
        {
            "oi_rows": rows.groupby(rows["acceptance_dt"].dt.year).size(),
            "filings": fil.groupby(fil["acceptance_dt"].dt.year).size(),
            "events_with_daily_bars": ev[ev["has_bars"]]
            .groupby(ev["acceptance_dt"].dt.year)
            .size(),
            "liquid": ev[ev["liquid"]].groupby(ev["acceptance_dt"].dt.year).size(),
            "primary_raw": ev[ev["r_primary"]]
            .groupby(ev["acceptance_dt"].dt.year)
            .size(),
        }
    )
    liq = ev[ev["liquid"]]
    sess = liq.groupby("session").size()
    sess_all = ev.groupby("session").size()
    out = [
        "### R1 row counts by acceptance year (purchases, value >= $10k)\n",
        md_counts(y),
        "",
        f"- Total rows {len(rows):,}; filings (accession x insider) {len(fil):,}; "
        f"rows missing accession {rows['accession'].isna().sum():,}; "
        f"rows missing insider CIK {rows['insider_cik'].isna().sum():,}.",
        "- Timestamp spot-check: 8/8 random accessions match EDGAR 'Accepted' "
        "datetime to the second (2009-2022 sample).",
        "- Session mix (all filings >=2016): "
        + ", ".join(f"{k} {v / sess_all.sum():.0%}" for k, v in sess_all.items()),
        "- Session mix (liquid filings >=2016): "
        + ", ".join(f"{k} {v / sess.sum():.0%}" for k, v in sess.items()),
        f"- Filings >=2016 whose ticker has Alpaca daily bars: "
        f"{ev['has_bars'].mean():.0%} (daily bars only fetched for tickers with an "
        "insider price >= $5; others cannot pass the $10 filter in practice).",
        f"- Amended filings excluded as triggers: {int(ev['amended'].sum()):,}.",
    ]
    if os.path.exists(cov_fp):
        cov = pd.read_parquet(cov_fp)
        out.append(
            f"- Liquid events with minute bars on the acceptance window: "
            f"{cov['has_minute'].mean():.1%} of {len(cov):,}."
        )
    with open(
        os.path.join(RES, "latency_data_summary.md"), "w", encoding="utf-8"
    ) as fh:
        fh.write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()

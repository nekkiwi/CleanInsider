"""Assemble report.md from out/*.parquet|csv, labels and the hand-written
report_header.md / report_footer.md (verdict, limitations)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"


def md(df: pd.DataFrame, floatfmt: int = 1) -> str:
    df = df.copy()
    for c in df.columns:
        if df[c].dtype.kind == "f":
            df[c] = df[c].map(lambda v: "" if pd.isna(v) else f"{v:.{floatfmt}f}")
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(v) for v in r.values) + " |")
    return "\n".join(lines)


def fmt_cell(r) -> str:
    if r.n == 0 or pd.isna(r.mean_bps):
        return "–"
    t = "" if pd.isna(r.t_clu) else f"{r.t_clu:.1f}"
    return f"{r.mean_bps:+.0f} / {r.median_bps:+.0f} [{t}] {100 * r.hit:.0f}% n={int(r.n)}"


def event_table(res, filt="all", classes=("ANNOUNCE", "NEW", "INCREASE", "ASR", "MENTION"), costs=("gross", "net1x")):
    out = []
    order = {"PRE": 0, "RTH": 1, "AH": 2}
    sub = res[(res["filter"] == filt) & res.cls.isin(classes) & res.cost.isin(costs)].copy()
    sub["so"] = sub.session.map(order)
    for (sess, win, cost), g in sub.sort_values(["so"]).groupby(["session", "window", "cost"], sort=False):
        row = {"session": sess, "window": win, "cost": cost}
        for p in ("IS", "HO"):
            for c in classes:
                x = g[(g.period == p) & (g.cls == c)]
                row[f"{c} {p}"] = fmt_cell(x.iloc[0]) if len(x) else "–"
        out.append(row)
    df = pd.DataFrame(out)
    return df


def main() -> None:
    cl = pd.read_parquet(OUT / "events.parquet")
    res = pd.read_csv(OUT / "event_study_full.csv")
    parts = []
    hdr = HERE / "report_header.md"
    if hdr.exists():
        parts.append(hdr.read_text())

    parts.append("## 1. Sample\n")
    parts.append(
        f"Candidates from full-text search: see README. Classified filings with acceptance "
        f"timestamps: **{len(cl)}** (one per issuer per day-0); with usable Yahoo prices: "
        f"**{int((cl.has_px == True).sum())}**.\n"  # noqa: E712
    )
    cl["year"] = pd.to_datetime(cl.accepted_et.astype(str), utc=True).dt.year
    t = pd.crosstab(cl.year, cl.cls, margins=True)
    parts.append("### By year x class\n\n" + md(t.reset_index()) + "\n")
    t = pd.crosstab(cl.session, cl.cls, margins=True)
    parts.append("### By acceptance session x class\n\n" + md(t.reset_index()) + "\n")
    ann = cl[cl.cls.isin(["NEW", "INCREASE", "ASR"])]
    t = pd.DataFrame({
        "share": [ann.conf_earnings.mean(), ann.conf_dividend.mean(), ann.conf_ma.mean(), ann.confounded.mean(),
                  ann.liquid.mean(), ann.amount_pct_mcap.notna().mean()],
    }, index=["earnings confound", "dividend change", "M&A", "any confound", "liquid (>= $10, >= $5M)", "amount % mcap known"])
    parts.append("### Announcements (NEW+INCREASE+ASR): flags\n\n" + md(t.reset_index(), 2) + "\n")
    q = ann.amount_pct_mcap.dropna()
    if len(q):
        parts.append(
            f"Amount as % of market cap (n={len(q)}): median {100 * q.median():.1f}%, "
            f"terciles at {100 * q.quantile(1 / 3):.1f}% / {100 * q.quantile(2 / 3):.1f}%.\n"
        )
    lab = HERE / "labels" / "accuracy_summary.csv"
    if lab.exists():
        parts.append("## 2. Classifier accuracy (hand labels)\n\n" + md(pd.read_csv(lab), 2) + "\n")

    parts.append(
        "## 3. Event study\n\nCell = mean bps / median bps [t, clustered by day-0 date] hit-rate n. "
        "Abnormal = stock - SPY (price return, split-adjusted, no dividends). net1x = minus round-trip "
        "cost 2 x (10 bps + half-spread proxy). Non-tradable windows (gap_ref, gap, RTH oc0) gross only. "
        "IS = 2018-2024, HO = 2025-2026-11 (not tuned).\n"
    )
    for filt, title in [("all", "All filings"), ("liquid", "Liquid subset (raw close >= $10, 20d median $-vol >= $5M)"),
                        ("clean", "Unconfounded (no earnings / dividend change / M&A)"),
                        ("liquid_clean", "Liquid and unconfounded")]:
        parts.append(f"### 3.{['all','liquid','clean','liquid_clean'].index(filt)+1} {title}\n")
        parts.append(md(event_table(res, filt)) + "\n")
    parts.append("### 3.5 Announcements, cost stress (net 2x / 3x), all and liquid\n")
    for filt in ["all", "liquid"]:
        parts.append(f"**{filt}**\n\n" + md(event_table(res, filt, classes=("ANNOUNCE",), costs=("net1x", "net2x", "net3x"))) + "\n")
    parts.append("### 3.6 Announcements by amount tercile (% of market cap) and confound, gross\n")
    rows = []
    for f in ["amt_T1", "amt_T2", "amt_T3", "clean", "confounded"]:
        g = res[(res["filter"] == f) & (res.cls == "ANNOUNCE") & (res.cost == "gross")]
        for _, r in g.iterrows():
            rows.append({"filter": f, "period": r.period, "session": r.session, "window": r.window, "cell": fmt_cell(r)})
    if rows:
        d = pd.DataFrame(rows).pivot_table(index=["session", "window", "period"], columns="filter", values="cell", aggfunc="first").reset_index()
        parts.append(md(d) + "\n")
    cfg = pd.read_csv(HERE / "configs_tried.csv")
    parts.append(
        f"## 4. Configurations\n\n{len(cfg)} cells evaluated (period x class-set x filter x session x window), "
        f"each also at up to 4 cost levels -> {len(res)} rows in out/event_study_full.csv. "
        f"With this many cells, |t| about 3 is expected somewhere by chance; nothing here was selected "
        f"before seeing results except the window/session design given in the brief.\n"
    )
    ftr = HERE / "report_footer.md"
    if ftr.exists():
        parts.append(ftr.read_text())
    text = "\n".join(parts)
    if "--write" in sys.argv:  # only on explicit request
        (HERE / "report.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()

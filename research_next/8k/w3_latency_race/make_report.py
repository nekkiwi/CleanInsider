"""Build report tables (markdown snippets in out/report_tables.md) from the stage outputs."""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2]))
from dissemination_signals import summarize, tod_hist  # noqa: E402

warnings.simplefilter("ignore")
OUT = HERE / "out"


def md(df: pd.DataFrame, floatfmt: str = "{:.3g}") -> str:
    d = df.copy()
    d = d.reset_index() if not isinstance(d.index, pd.RangeIndex) else d
    cols = [str(c) for c in d.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in d.iterrows():
        cells = []
        for v in r.values:
            if isinstance(v, float):
                cells.append("" if np.isnan(v) else floatfmt.format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def bucket(k: float) -> str:
    if k != k:
        return "none"
    if k <= -6:
        return "<=-6 (>=5 min before)"
    if k <= 0:
        return "-5..0 (before acc. minute)"
    if k == 1:
        return "+1 (acc. minute)"
    if k <= 5:
        return "+2..+5"
    return "+6..+60"


ORDER = ["<=-6 (>=5 min before)", "-5..0 (before acc. minute)", "+1 (acc. minute)", "+2..+5", "+6..+60"]


def jump_table(r: pd.DataFrame, col: str) -> pd.DataFrame:
    x = r[r[col].notna()].copy()
    x["b"] = x[col].map(bucket)
    t = pd.crosstab([x.group, x.session], x.b, normalize="index").reindex(columns=ORDER).fillna(0)
    t = t.round(2)
    t.insert(0, "n_jump", x.groupby(["group", "session"]).size())
    tot = r.groupby(["group", "session"]).size()
    t.insert(0, "n_events", tot.reindex(t.index))
    t["median_k"] = x.groupby(["group", "session"])[col].median()
    return t


def move_shares(r: pd.DataFrame, min_abs_bps: float) -> pd.DataFrame:
    """Directional shares of the -60..+60 abnormal move (sign = sign of CAR(+60))."""
    x = r[r.car_tot.abs() >= min_abs_bps / 1e4].copy()
    s = np.sign(x.car_tot)
    x["d_pre"] = s * x.car_pre
    x["d_0_1"] = s * x.car_0_1
    x["d_1_5"] = s * x.car_1_5
    x["d_5_60"] = s * x.car_5_60
    x["absM"] = x.car_tot.abs()
    g = x.groupby(["group", "session"])
    out = pd.DataFrame(
        {
            "n": g.size(),
            "mean_abs_move_bps": g.absM.mean() * 1e4,
            "share_done_by_t0": g.d_pre.sum() / g.absM.sum(),
            "share_in_acc_minute": g.d_0_1.sum() / g.absM.sum(),
            "share_left_after_t+1": (g.d_1_5.sum() + g.d_5_60.sum()) / g.absM.sum(),
            "share_left_after_t+5": g.d_5_60.sum() / g.absM.sum(),
            "median_event_share_pre": g.apply(lambda z: np.median(z.d_pre / z.absM)),
        }
    )
    return out.round(3)


def postmove_bps(r: pd.DataFrame) -> pd.DataFrame:
    """Unconditional mean |CAR| over windows (bps), all events with bars."""
    g = r.groupby(["group", "session"])
    return pd.DataFrame(
        {
            "n": g.size(),
            "liquid_share": g.liquid.mean(),
            "mean|CAR(-60->0)|": g.car_pre.apply(lambda z: z.abs().mean() * 1e4),
            "mean|CAR(0->+1)|": g.car_0_1.apply(lambda z: z.abs().mean() * 1e4),
            "mean|CAR(+1->+5)|": g.car_1_5.apply(lambda z: z.abs().mean() * 1e4),
            "mean|CAR(+5->+60)|": g.car_5_60.apply(lambda z: z.abs().mean() * 1e4),
            "median $vol t+1..t+5": g.dvol_p1_p5.median(),
        }
    ).round(1)


def main() -> None:
    parts = []
    sr = pd.read_parquet(OUT / "signals_recent.parquet")
    sh = pd.read_parquet(OUT / "signals_hist.parquet")
    sr["ex_text"] = np.where(sr.has_ex99, "x", "")
    sh["ex_text"] = np.where(sh.has_ex, "x", "")
    parts.append("## Sample\n")
    parts.append(md(sr.groupby(["group", "session"]).size().unstack(fill_value=0)))
    parts.append("\n### Dissemination signals, recent month\n")
    parts.append(md(summarize(sr, ["group"]).T))
    parts.append("\n### Dissemination signals, recent month, standalone (no Item 2.02)\n")
    parts.append(md(summarize(sr[~sr.with_202], ["group"]).T))
    parts.append("\n### Dissemination signals, historical (sibling samples)\n")
    parts.append(md(summarize(sh, ["group", "period"]).T))
    parts.append("\n### Acceptance time of day (share of filings), recent month\n")
    parts.append(md(tod_hist(sr)))
    parts.append("\n### Acceptance time of day, historical\n")
    parts.append(md(tod_hist(sh)))
    sr["mod"] = sr.acc_min_of_hour
    mh = pd.crosstab(pd.cut(sr["mod"], [0, 1, 5, 10, 15, 30, 31, 35, 40, 45, 60], right=False), sr.group, normalize="columns").round(3)
    parts.append("\n### Minute-of-hour of acceptance, recent month\n")
    parts.append(md(mh))
    wn = OUT / "wire_news.parquet"
    if wn.exists():
        w = pd.read_parquet(wn).merge(sr[["adsh", "group", "session", "with_202"]], on="adsh")
        w["matched"] = w.wire_lead_min.notna()
        w["wire_cat"] = pd.cut(w.wire_lead_min, [-1e9, -1.5, 1.5, 15, 60, 1440, 1e9],
                               labels=["wire after EDGAR (>1 min)", "within +-1 min", "wire 2-15 min before",
                                       "wire 15-60 min before", "wire 1-24 h before", "wire >24 h before"])
        t = pd.crosstab(w[w.matched].group, w[w.matched].wire_cat, normalize="index").round(3)
        t.insert(0, "n_matched", w[w.matched].groupby("group").size())
        t.insert(0, "n_events", w.groupby("group").size())
        t["median_lead_min"] = w[w.matched].groupby("group").wire_lead_min.median().round(1)
        parts.append("\n### Wire press-release time (Yahoo news) minus EDGAR acceptance\n")
        parts.append(md(t))
        t2 = pd.crosstab([w[w.matched].group, w[w.matched].session], w[w.matched].wire_cat).fillna(0)
        parts.append("\n(counts by session)\n")
        parts.append(md(t2))
    er = OUT / "event_race.parquet"
    if er.exists():
        r = pd.read_parquet(er)
        r = r[r.has_bars == True]  # noqa: E712
        for sub, name in ((r, "all"), (r[r.liquid == True], "liquid ($10, $5M/day)")):  # noqa: E712
            parts.append(f"\n## Intraday race - {name}\n")
            parts.append(md(postmove_bps(sub)))
            for c in ["half_move100", "half_move200", "jump_abs100", "jump_z6", "jump_vol10"]:
                parts.append(f"\n### Jump time minus acceptance minute: {c} ({name})\n")
                parts.append(md(jump_table(sub, c)))
            for thr in (0, 100, 200):
                parts.append(f"\n### Share of the -60..+60 min abnormal move by time ({name}, |CAR|>={thr} bps)\n")
                parts.append(md(move_shares(sub, thr)))
    (OUT / "report_tables.md").write_text("\n".join(parts))
    print("\n".join(parts))


if __name__ == "__main__":
    main()

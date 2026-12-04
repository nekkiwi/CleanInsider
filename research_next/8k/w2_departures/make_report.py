"""Assemble the markdown tables for report.md from sample.parquet, event_tables.csv and
labeling/eval_v3_all.csv. Prints markdown to stdout (pasted / included into report.md)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def md(df: pd.DataFrame, floatfmt: str = "{:.1f}") -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append("" if pd.isna(v) else (f"{v:.2f}" if c in ("t_cl", "short_net_t") else
                                                    (f"{v:.2f}" if c.startswith("hit") else floatfmt.format(v))))
            else:
                cells.append(str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def main() -> None:
    s = pd.read_parquet(HERE / "sample.parquet")
    s["year"] = pd.to_datetime(s["accepted_et"]).dt.year
    d = s[s["is_departure"]]
    print("## Counts\n")
    print(f"Filings classified: {len(s)}; CEO/CFO departures: {len(d)}\n")
    ct = pd.crosstab(d["year"], d["session"], margins=True)
    print(md(ct.reset_index()), "\n")
    ct2 = pd.crosstab(d["type"], d["role"], margins=True)
    print(md(ct2.reset_index()), "\n")
    flags = d[["eff_immediately", "no_disagreement", "successor_named", "interim_named", "confound_202",
               "confound_402", "confound_ma", "investigation"]].mean().round(3)
    print(md(flags.rename("share").reset_index().rename(columns={"index": "flag"}), "{:.3f}"), "\n")
    print(md(pd.crosstab(s["year"], s["is_departure"]).reset_index()), "\n")

    # classifier accuracy
    ev = pd.read_csv(HERE / "labeling" / "eval_v3_all.csv")
    rows = []
    for f, g in ev.groupby("label_file"):
        tp = (g.dep & g.p_dep).sum()
        rows.append({"label_set": f, "n": len(g), "true_dep": int(g.dep.sum()), "pred_dep": int(g.p_dep.sum()),
                     "precision": tp / max(1, g.p_dep.sum()), "recall": tp / max(1, g.dep.sum()),
                     "dep_acc": (g.dep == g.p_dep).mean(), "type_acc(4cls)": (g.type4 == g.p_type4).mean(),
                     "role_acc": (g.role3 == g.p_role3).mean()})
    print("## Classifier v3\n")
    print(md(pd.DataFrame(rows), "{:.3f}"), "\n")
    t = ev[ev.label_file == "labels_test.csv"]
    print(md(pd.crosstab(t.type4, t.p_type4, rownames=["true"], colnames=["pred"]).reset_index()), "\n")
    f = ev[ev.label_file == "labels_fresh.csv"]
    print(md(pd.crosstab(f.type4, f.p_type4, rownames=["true"], colnames=["pred"]).reset_index()), "\n")
    both = ev[ev.dep & ev.p_dep & (ev.label_file != "labels_dev.csv")]
    print(f"Flags on correctly detected departures (test+fresh, n={len(both)}): eff_immediately acc "
          f"{(both.eff_immediately == both.p_eff).mean():.3f}, successor_named acc "
          f"{(both.successor_named == both.p_succ).mean():.3f}\n")

    # event tables
    r = pd.read_csv(HERE / "event_tables.csv")
    keep = ["period", "session", "window", "n", "mean_bps", "median_bps", "t_cl", "hit_neg",
            "short_net_bps", "long_net_bps"]
    order = {"gap_ref": 0, "open_close_ub": 1, "entry_to_close": 2, "close_to_nextopen": 3,
             "moc_to_d5": 4, "entry_to_d5": 5, "pre_drift_ref": 6}
    for uni in ("liquid", "all_px"):
        for split in ("all", "abrupt", "planned"):
            x = r[(r.universe == uni) & (r.split == split) & (r.cost_mult == 1)].copy()
            x["o"] = x["window"].map(order)
            x["so"] = x["session"].map({"PRE": 0, "RTH": 1, "AH": 2, "ALL": 3})
            x = x.sort_values(["period", "so", "o"])
            print(f"## Event study: universe={uni}, split={split} (costs x1)\n")
            print(md(x[keep]), "\n")
    # splits for pooled first-tradable entry -> day 5
    print("## Splits, pooled first tradable entry (session=ALL)\n")
    for uni in ("liquid", "all_px"):
        x = r[(r.universe == uni) & (r.session == "ALL") & (r.cost_mult == 1)]
        x = x.sort_values(["window", "split", "period"])
        print(f"### universe={uni}\n")
        print(md(x[["split", "window", "period", "n", "mean_bps", "median_bps", "t_cl", "hit_neg",
                    "short_net_bps", "short_net_t"]]), "\n")
    print("## Cost stress (short side net), pooled entry->day5\n")
    x = r[(r.session == "ALL") & (r.window == "entry_to_d5") & r.split.isin(["all", "abrupt", "abrupt_clean"])]
    print(md(x.sort_values(["universe", "split", "period", "cost_mult"])[
        ["universe", "split", "period", "cost_mult", "n", "mean_bps", "cost_rt_bps", "short_net_bps",
         "short_net_t", "long_net_bps"]]), "\n")


if __name__ == "__main__":
    main()

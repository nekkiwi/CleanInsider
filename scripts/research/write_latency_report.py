"""Render results/latency_study.md tables from the latency_* result files.

The executive verdict lives in results/latency_verdict.md (written by hand after
reading the tables) and is spliced in at the top.
"""

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
RES = "results"
RD = os.path.join("data", "research")
MODES = [
    "d1_fall",
    "d5_fall",
    "d15_fall",
    "d30_fall",
    "d60_fall",
    "d1_skip",
    "d5_skip",
    "d15_skip",
    "d30_skip",
    "d60_skip",
    "d1_pfall",
    "d5_pfall",
    "d15_pfall",
    "d1_pskip",
    "d5_pskip",
    "d15_pskip",
    "same_close",
    "next_open",
    "next_close",
]
RULES = [
    "r_primary",
    "r_liquid_ceocfo",
    "r_liquid_cluster2",
    "r_liquid_all",
    "r_primary_issuerday",
]
PERIODS = ["2016-2020", "2021-2023", "2024-2026"]
SESS = ["pre", "rth", "ah", "late"]


def md(df: pd.DataFrame, fmt: dict | None = None, index: bool = True) -> str:
    fmt = fmt or {}
    d = df.reset_index() if index else df
    cols = list(d.columns)

    def f(c, v):
        if isinstance(v, (float, np.floating)):
            if not np.isfinite(v):
                return ""
            return format(v, fmt.get(c, ".2f"))
        return str(v)

    lines = [
        "| " + " | ".join(map(str, cols)) + " |",
        "|" + "|".join("---" for _ in cols) + "|",
    ]
    for _, r in d.iterrows():
        lines.append("| " + " | ".join(f(c, r[c]) for c in cols) + " |")
    return "\n".join(lines)


def main() -> None:
    ev = pd.read_parquet(os.path.join(RES, "latency_event_stats.parquet"))
    pt = pd.read_parquet(os.path.join(RES, "latency_portfolio_stats.parquet"))
    yr = pd.read_parquet(os.path.join(RES, "latency_portfolio_by_year.parquet"))
    car = pd.read_csv(os.path.join(RES, "latency_car_path.csv"))
    dsr = json.load(open(os.path.join(RES, "latency_dsr.json")))
    counts = pd.read_csv(os.path.join(RES, "latency_rule_counts.csv"))
    data_sum = (
        open(os.path.join(RES, "latency_data_summary.md")).read()
        if os.path.exists(os.path.join(RES, "latency_data_summary.md"))
        else ""
    )
    verdict = (
        open(os.path.join(RES, "latency_verdict.md")).read()
        if os.path.exists(os.path.join(RES, "latency_verdict.md"))
        else "_(pending)_"
    )
    out = [
        "# Latency study (phase R) — insider purchases, event-driven entry\n",
        verdict,
        "\n",
        "## Pre-registered design\n",
        "- Primary rule: liquid (px>=$10, 20d median $vol>=$5M, both from daily bars "
        "strictly before the acceptance date) AND filing insider is CEO/CFO AND "
        "cluster>=2 (distinct insiders, 30 calendar days, PIT). Event per filing, "
        "issuer dedupe 5 trading days; amended filings never trigger.",
        "- Headline config (fixed before results): entry `d5_fall` (VWAP of 1-min "
        "bars in [t+5, t+10) min after acceptance, $100k window $vol, else next RTH "
        "open), exit fixed 5-trading-day hold at close, costs RTH 7 bps / ext 25 bps "
        "one-way (x1). Metric: net excess return vs SPY total return; portfolio "
        "Sharpe of 10%-slot, gross<=100% book.",
        "- In-sample (IS) = acceptance 2016-01-04 .. 2026-05-22. Hold-out (HO) = "
        "2026-05-23 .. 2026-12-02 (exits must complete by 2026-12-02), reported only.",
        "- Event t-stats `t_cl` cluster by non-overlapping blocks of entry trading "
        "days equal to the hold length.\n",
        "## Data\n",
        data_sum,
        "\n### Events per rule (after dedupe)\n",
        md(counts, index=False),
        "\n",
    ]

    base = (ev["cost_mult"] == 1) & (ev["exit"] == "h5")
    pbase = (pt["cost_mult"] == 1) & (pt["exit"] == "h5") & (pt["subset"] == "all")
    out.append("## 1. Latency curve (IS, exit h5, costs x1)\n")
    for rule in RULES:
        e = ev[
            base & (ev["rule"] == rule) & (ev["split"] == "IS") & (ev["dim"] == "all")
        ]
        p = pt[pbase & (pt["rule"] == rule) & (pt["split"] == "IS")]
        if e.empty:
            continue
        t = e.set_index("mode")[
            [
                "ex_n",
                "ex_mean_bps",
                "ex_median_bps",
                "ex_t_cl",
                "ex_hit",
                "raw_mean_bps",
                "bh_mean_bps",
                "fallthrough_share",
            ]
        ]
        t = t.join(
            p.set_index("mode")[["sharpe", "sharpe_hedged", "cagr", "maxdd", "avg_pos"]]
        )
        t = t.reindex([m for m in MODES if m in t.index])
        out += [
            f"### {rule}\n",
            md(
                t,
                {
                    "ex_n": ".0f",
                    "ex_hit": ".2f",
                    "fallthrough_share": ".2f",
                    "cagr": ".3f",
                    "maxdd": ".3f",
                    "avg_pos": ".1f",
                    "ex_mean_bps": ".1f",
                    "ex_median_bps": ".1f",
                    "raw_mean_bps": ".1f",
                    "bh_mean_bps": ".1f",
                },
            ),
            "\n",
        ]

    out.append(
        "## 2. By acceptance session (IS, h5, x1): net excess mean bps "
        "[t_cl] (n) and session-only portfolio Sharpe\n"
    )
    for rule in RULES[:4]:
        e = ev[
            base
            & (ev["rule"] == rule)
            & (ev["split"] == "IS")
            & (ev["dim"] == "session")
        ]
        if e.empty:
            continue
        e = e.assign(
            cell=lambda x: x["ex_mean_bps"].map("{:.0f}".format)
            + " ["
            + x["ex_t_cl"].map("{:.1f}".format)
            + "] ("
            + x["ex_n"].map("{:.0f}".format)
            + ")"
        )
        t = e.pivot(index="mode", columns="group", values="cell")
        ps = pt[
            (pt["rule"] == rule)
            & (pt["cost_mult"] == 1)
            & (pt["exit"] == "h5")
            & (pt["split"] == "IS")
            & pt["subset"].isin(SESS)
        ]
        sp = ps.pivot(index="mode", columns="subset", values="sharpe")
        sp.columns = [f"SR_{c}" for c in sp.columns]
        t = t.reindex(columns=[s for s in SESS if s in t.columns]).join(sp)
        t = t.reindex([m for m in MODES if m in t.index])
        out += [f"### {rule}\n", md(t), "\n"]

    out.append(
        "## 3. By period (IS, h5, x1): net excess mean bps [t_cl] and "
        "portfolio Sharpe within period\n"
    )
    for rule in RULES[:4]:
        e = ev[
            base
            & (ev["rule"] == rule)
            & (ev["split"] == "IS")
            & (ev["dim"] == "period")
        ]
        if e.empty:
            continue
        e = e.assign(
            cell=lambda x: x["ex_mean_bps"].map("{:.0f}".format)
            + " ["
            + x["ex_t_cl"].map("{:.1f}".format)
            + "]"
        )
        t = e.pivot(index="mode", columns="group", values="cell")
        p = pt[pbase & (pt["rule"] == rule) & (pt["split"] == "IS")].set_index("mode")
        t = t.join(p[[f"sharpe_{q}" for q in PERIODS]])
        t = t.reindex([m for m in MODES if m in t.index])
        out += [f"### {rule}\n", md(t), "\n"]

    out.append("## 4. Cost sensitivity — primary, portfolio Sharpe (IS, h5)\n")
    p = pt[
        (pt["rule"] == "r_primary")
        & (pt["exit"] == "h5")
        & (pt["split"] == "IS")
        & (pt["subset"] == "all")
    ]
    t = p.pivot(index="mode", columns="cost_mult", values="sharpe")
    t.columns = [f"SR_cost_x{c}" for c in t.columns]
    e = ev[
        (ev["rule"] == "r_primary")
        & (ev["exit"] == "h5")
        & (ev["split"] == "IS")
        & (ev["dim"] == "all")
    ].pivot(index="mode", columns="cost_mult", values="ex_mean_bps")
    e.columns = [f"bps_cost_x{c}" for c in e.columns]
    t = t.join(e).reindex([m for m in MODES if m in t.index])
    out += [md(t), "\n"]

    out.append("## 5. Exit sensitivity — primary, portfolio Sharpe (IS, x1)\n")
    p = pt[
        (pt["rule"] == "r_primary")
        & (pt["cost_mult"] == 1)
        & (pt["split"] == "IS")
        & (pt["subset"] == "all")
    ]
    t = p.pivot(index="mode", columns="exit", values="sharpe")
    e = ev[
        (ev["rule"] == "r_primary")
        & (ev["cost_mult"] == 1)
        & (ev["split"] == "IS")
        & (ev["dim"] == "all")
    ].pivot(index="mode", columns="exit", values="ex_mean_bps")
    e.columns = [f"bps_{c}" for c in e.columns]
    t = t.join(e).reindex([m for m in MODES if m in t.index])
    out += [md(t), "\n"]

    out.append("## 6. Per-year — primary, h5, x1 (portfolio return / Sharpe)\n")
    y = yr[
        (yr["rule"] == "r_primary")
        & (yr["exit"] == "h5")
        & yr["mode"].isin(["d1_fall", "d5_fall", "d15_fall", "next_open", "same_close"])
    ]
    t = y.pivot(index="year", columns="mode", values="ret")
    t.columns = [f"ret_{c}" for c in t.columns]
    s = y.pivot(index="year", columns="mode", values="sharpe")
    s.columns = [f"SR_{c}" for c in s.columns]
    out += [md(t.join(s), {c: ".3f" for c in t.columns}), "\n"]

    out.append("## 7. Portfolio detail — headline and next_open (IS, h5, x1)\n")
    p = pt[pbase & (pt["split"] == "IS") & pt["mode"].isin(["d5_fall", "next_open"])]
    cols = [
        "rule",
        "mode",
        "cagr",
        "vol",
        "sharpe",
        "sortino",
        "maxdd",
        "sharpe_hedged",
        "cagr_hedged",
        "turnover_ann",
        "avg_pos",
        "avg_gross",
        "top10w_pnl_share",
        "n_days",
    ]
    out += [
        md(p[cols].sort_values(["rule", "mode"]), {"n_days": ".0f"}, index=False),
        "\n",
    ]

    out.append(
        "## 8. HOLD-OUT 2026-05-23 .. 2026-12-02 (h5, x1) — not used for "
        "any decision\n"
    )
    e = ev[
        base
        & (ev["split"] == "HO")
        & ev["mode"].isin(
            [
                "d1_fall",
                "d5_fall",
                "d15_fall",
                "d60_fall",
                "same_close",
                "next_open",
                "next_close",
            ]
        )
    ]
    t = e[
        [
            "rule",
            "mode",
            "ex_n",
            "ex_mean_bps",
            "ex_median_bps",
            "ex_t",
            "ex_hit",
            "raw_mean_bps",
        ]
    ]
    p = pt[pbase & (pt["split"] == "HO")][["rule", "mode", "sharpe", "cagr", "maxdd"]]
    t = t.merge(p, on=["rule", "mode"], how="left").sort_values(["rule", "mode"])
    out += [md(t, {"ex_n": ".0f"}, index=False), "\n"]

    out.append(
        "## 9. Cumulative abnormal return path from acceptance — primary rule "
        "(bps vs SPY; minutes are clock minutes after acceptance, last trade "
        "carried forward; day k = k-th regular close after acceptance)\n"
    )
    cols = (
        ["split", "session", "n"]
        + [c for c in car.columns if c.startswith("m")]
        + ["next_open"]
        + [f"day{k}" for k in (1, 2, 3, 5, 10, 15, 21)]
    )
    out += [
        md(
            car[cols].sort_values(["split", "session"]),
            {c: ".0f" for c in cols if c not in ("split", "session")},
            index=False,
        ),
        "\n",
    ]

    out.append(
        "## 10. POST-HOC: top-12 in-sample configs by portfolio Sharpe "
        "(selected on IS only; HO shown afterwards; DSR uses all trials and the "
        "config's own skew/kurtosis). Exploratory — not the pre-registered test.\n"
    )
    from src.research.backtest_v2 import deflated_sharpe  # noqa: E402

    reg = pd.read_parquet(os.path.join(RES, "latency_config_registry.parquet"))
    is_ = pt[(pt["split"] == "IS") & (pt["subset"] == "all")]
    ho = pt[pt["split"] == "HO"][["rule", "mode", "exit", "sharpe", "cagr"]].rename(
        columns={"sharpe": "HO_sharpe", "cagr": "HO_cagr"}
    )
    hon = ev[(ev["split"] == "HO") & (ev["dim"] == "all") & (ev["cost_mult"] == 1)][
        ["rule", "mode", "exit", "ex_n", "ex_mean_bps"]
    ].rename(columns={"ex_n": "HO_n", "ex_mean_bps": "HO_ex_bps"})
    top = (
        is_.sort_values("sharpe", ascending=False)
        .head(12)
        .merge(ho, on=["rule", "mode", "exit"], how="left")
        .merge(hon, on=["rule", "mode", "exit"], how="left")
    )
    top["dsr"] = [
        deflated_sharpe(
            r.sharpe / np.sqrt(252),
            reg["sharpe_d"].values,
            int(r.n_days),
            r.skew,
            r.kurt,
        )[0]
        for r in top.itertuples()
    ]
    cols = [
        "rule",
        "mode",
        "exit",
        "cost_mult",
        "sharpe",
        "sharpe_hedged",
        "cagr",
        "maxdd",
        "avg_pos",
        "sharpe_2016-2020",
        "sharpe_2021-2023",
        "sharpe_2024-2026",
        "dsr",
        "HO_n",
        "HO_ex_bps",
        "HO_sharpe",
        "HO_cagr",
    ]
    out += [
        md(
            top[cols],
            {"HO_n": ".0f", "cost_mult": ".0f", "avg_pos": ".1f", "HO_ex_bps": ".0f"},
            index=False,
        ),
        "\n",
    ]

    out.append("## 11. Deflated Sharpe (Bailey & Lopez de Prado)\n")
    out.append("```\n" + json.dumps(dsr, indent=2, default=str) + "\n```\n")
    with open(os.path.join(RES, "latency_study.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(out))
    print("wrote results/latency_study.md")


if __name__ == "__main__":
    main()

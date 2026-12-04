"""Markdown tables for results/hypotheses.md from results/hypotheses_*.csv."""

from __future__ import annotations

import os
import sys

import pandas as pd

RES = "results"


def _fmt(v, nd=2):
    if isinstance(v, (bool,)) or str(v) in ("True", "False"):
        return "✓" if str(v) == "True" else "✗"
    try:
        f = float(v)
    except (TypeError, ValueError):
        return str(v)
    if f != f:
        return ""
    return f"{f:.{nd}f}"


def table(df: pd.DataFrame, cols: list[tuple[str, str, int]]) -> str:
    head = "| " + " | ".join(h for _, h, _ in cols) + " |"
    sep = "|" + "---|" * len(cols)
    lines = [head, sep]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(_fmt(r[c], nd) for c, _, nd in cols) + " |")
    return "\n".join(lines)


def main() -> None:
    d = pd.read_csv(os.path.join(RES, "hypotheses_configs.csv"))
    d["alpha_pct"] = d["alpha_ann"] * 100
    d["alpha_iwm_pct"] = d["alpha_iwm_ann"] * 100
    d["cagr_pct"] = d["cagr"] * 100
    d["mdd_pct"] = d["maxdd"] * 100
    for n in ("2016-20", "2021-23", "2024-26"):
        d[f"a_{n}"] = d[f"alpha_{n}"] * 100
    d["ho_ret_pct"] = d["ho_total_ret"] * 100
    d["ho_spy_pct"] = d["ho_spy_ret"] * 100
    out = []
    for uni in ("liquid", "strict"):
        x = d[d["universe"] == uni]
        out.append(f"\n### Main table — {uni} universe (IS 2016-01 … 2026-05-22)\n")
        out.append(
            table(
                x,
                [
                    ("config", "config", 0),
                    ("n_signals", "signals", 0),
                    ("n_trades", "trades", 0),
                    ("sharpe", "SR net", 2),
                    ("spy_sharpe", "SR SPY", 2),
                    ("sharpe_hedged", "SR hedged", 2),
                    ("cagr_pct", "CAGR %", 1),
                    ("mdd_pct", "MaxDD %", 0),
                    ("alpha_pct", "α SPY %/yr", 1),
                    ("alpha_t", "t(α) NW", 2),
                    ("alpha_iwm_pct", "α IWM %/yr", 1),
                    ("alpha_iwm_t", "t(α IWM)", 2),
                    ("dsr", "DSR", 2),
                    ("ev_n", "ev n", 0),
                    ("ev_mean_bps", "ev net-ex bps", 0),
                    ("ev_t_cl", "ev t_cl", 2),
                    ("verdict", "verdict", 0),
                ],
            )
        )
        out.append(f"\n#### Sub-periods, placebo, capacity — {uni}\n")
        out.append(
            table(
                x,
                [
                    ("config", "config", 0),
                    ("a_2016-20", "α 16-20 %", 1),
                    ("a_2021-23", "α 21-23 %", 1),
                    ("a_2024-26", "α 24-26 %", 1),
                    ("sharpe_hedged", "SR hedged", 2),
                    ("pa_median", "P-A med", 2),
                    ("pa_p95", "P-A p95", 2),
                    ("pa_post_p95", "P-A post p95*", 2),
                    ("pb_median", "P-B med", 2),
                    ("pb_p95", "P-B p95", 2),
                    ("cap_median_pct", "pos % ADV", 3),
                    ("sharpe_cost2", "SR cost×2", 2),
                    ("alpha_t_cost2", "t(α) cost×2", 2),
                    ("sharpe_delist30", "SR delist−30%", 2),
                    ("ev_early_share", "early-end share", 3),
                ],
            )
        )
        out.append(f"\n#### Criteria — {uni}\n")
        out.append(
            table(
                x,
                [
                    ("config", "config", 0),
                    ("c1_sharpe", "C1 SR≥0.8 & >SPY", 0),
                    ("c2_alpha_t", "C2 t≥2", 0),
                    ("c3_subperiods", "C3 ≥2/3 sub", 0),
                    ("c4_dsr", "C4 DSR≥0.9", 0),
                    ("c5_placebo", "C5 placebo", 0),
                    ("c6_capacity", "C6 capacity", 0),
                    ("verdict", "verdict", 0),
                ],
            )
        )
        out.append(
            f"\n#### Hold-out (2026-05-23 … 2026-12-02, burned, descriptive) — {uni}\n"
        )
        out.append(
            table(
                x,
                [
                    ("config", "config", 0),
                    ("ho_n_signals", "signals", 0),
                    ("ho_trades", "trades", 0),
                    ("ho_ret_pct", "book ret %", 1),
                    ("ho_spy_pct", "SPY %", 1),
                    ("ho_ev_n", "complete ev n", 0),
                    ("ho_ev_mean_bps", "ev net-ex bps", 0),
                ],
            )
        )
    t = os.path.join(RES, "hypotheses_10b5_1.csv")
    if os.path.exists(t):
        out.append("\n### 10b5-1 (descriptive, liquid H1-officer-63, 2023-04+)\n")
        out.append(pd.read_csv(t).round(1).to_string(index=False))
    sys.stdout.reconfigure(encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()

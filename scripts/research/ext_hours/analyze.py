"""Stage 3: metrics, family-wise correction and the mechanical §8 verdict.

  CI_DATA_ROOT=<repo>/data python scripts/research/ext_hours/analyze.py

In : events_ext.parquet, trades_ext.parquet, minute_coverage.parquet, funnel.parquet
Out: results/ext_hours/tables.md, grid.csv, primary.csv, verdict.csv
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ext_common as C  # noqa: E402
import ext_model as M  # noqa: E402

from src.research.market import DailyPanel  # noqa: E402

GROUPS = ("AH", "PRE")
YEARS = {
    "IS": (C.IS_EXIT_END - C.IS_START.tz_localize(None)).days / 365.25,
    "HO": (C.HO_EXIT_END - C.HO_START.tz_localize(None)).days / 365.25,
}
A_EXPECTATION_BPS = 64.0

DEVIATIONS = """\
- None to the pre-registered procedure. Implementation choices where the
  pre-registration is silent (fixed before any return was computed):
  - TP on days after S1: an open >= TP also exits at TP (no gap credit), as on S1.
  - Period membership uses the *scheduled* time-exit day (S1 + 5), the latest
    possible exit, so every config and NO share one event set per period.
  - The factor-jump guard is evaluated per event on [order day, S1 + 5] and drops
    the event from every config and from NO alike.
  - Reference search: the minute store starts at 04:00 ET of the acceptance date, so
    for pre-market / [00:00, 04:00) / non-trading-day events the prior evening's
    after-hours prints are not available; the reference then falls back to the last
    raw daily close (= the last RTH close), as specified.
  - SPY entry for ext fills = SPY close of the last minute bar ending at or before the
    start of the first fill bar (fallback: the last SPY daily close before the fill);
    SPY exit = adjusted close of the trade's exit day (for delisted trades the
    scheduled exit day, as backtest_v2.fixed_exit).
  - Limits are not rounded to the $0.01 tick (effect < 1 bp at >= $10 prices).
  - Events with no SIP minute bars at all for the symbol in the store window are
    excluded (data gap; counted in the funnel), as the latency study.
  - RTH reference: OCO armed on the fill day's remaining RTH minute bars after the
    bar completing the fill (SL wins ties), then daily bars; time exit close F + 5."""


# ------------------------------------------------------------------ helpers
def bp(x, nd=1):
    return "" if x is None or not np.isfinite(x) else f"{x * 1e4:+.{nd}f}"


def pct(x, nd=1):
    return "" if x is None or not np.isfinite(x) else f"{x * 100:.{nd}f}%"


def num(x, nd=2):
    return "" if x is None or not np.isfinite(x) else f"{x:.{nd}f}"


def md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        out.append("| " + " | ".join("" if v is None else str(v) for v in r) + " |")
    return "\n".join(out)


def add_returns(t: pd.DataFrame, cm: float = 1.0, stress: bool = False) -> pd.DataFrame:
    t = t.copy()
    is_no = t["cfg"] == "NO"
    c_in = np.where(is_no, M.NO_ENTRY_COST, M.ENTRY_COST) * cm
    if stress:
        c_in = c_in + np.where(is_no, 0.0, M.EXT_STRESS)
    t["net"] = t["gross"] - c_in - M.EXIT_COST * cm
    t["ex"] = t["net"] - t["spy_ret"]
    return t


def stats_block(sig: pd.DataFrame, no: pd.DataFrame | None, period: str) -> dict:
    """sig: one config's rows for the signal set (one row per signal event)."""
    n_sig = len(sig)
    f = sig[(sig["shares"] > 0) & sig["ex"].notna()]
    out = {
        "N_sig": n_sig,
        "any_fill": len(f) / n_sig if n_sig else np.nan,
        "notional_fill": (
            (sig["shares"] * sig["limit"]).sum() / (sig["target"] * sig["limit"]).sum()
            if n_sig
            else np.nan
        ),
        "N_filled": len(f),
    }
    s = M.wstats(f["ex"], f["frac"], f["cl"])
    out.update(
        mean=s["mean"],
        median=s["median"],
        hit=s["hit"],
        t_cl=s["t_cl"],
        raw_mean=(
            M.wmean(f["net"].to_numpy(), f["frac"].to_numpy()) if len(f) else np.nan
        ),
        trades_yr=len(f) / YEARS[period] if period in YEARS else np.nan,
    )
    out["ci_lo"], out["ci_hi"] = M.week_bootstrap(f["ex"], f["frac"], f["week"])
    if no is not None and len(f):
        p = f.merge(no[["event_id", "ex"]], on="event_id", suffixes=("", "_no"))
        d = p["ex"] - p["ex_no"]
        out["N_paired"] = len(p)
        out["delta"] = M.wmean(d.to_numpy(), p["frac"].to_numpy())
        out["delta_lo90"], out["delta_hi90"] = M.week_bootstrap(
            d, p["frac"], p["week"], level=0.90
        )
        out["no_mean_paired"] = M.wmean(p["ex_no"].to_numpy(), p["frac"].to_numpy())
    return out


def subset_mean(sig: pd.DataFrame) -> tuple[float, float, int]:
    f = sig[(sig["shares"] > 0) & sig["ex"].notna()]
    s = M.wstats(f["ex"], f["frac"], f["cl"])
    return s["mean"], s["t_cl"], len(f)


# ------------------------------------------------------------------ main
def main() -> None:
    os.makedirs(C.RES, exist_ok=True)
    ev = pd.read_parquet(C.EVENTS_OUT)
    tr = pd.read_parquet(C.TRADES_OUT)
    cov = pd.read_parquet(C.MINCOV_OUT)
    funnel = pd.read_parquet(C.FUNNEL_OUT)
    cal = DailyPanel().cal

    ev = ev.merge(cov, on="event_id", how="left")
    ev["has_bars"] = ev["has_bars"].fillna(False).astype(bool)
    ev["s1_day"] = [cal[j] if j < len(cal) else pd.NaT for j in ev["s1_idx"]]
    ev["cl"] = ev["s1_idx"] // 5
    ev["week"] = ev["s1_day"].dt.to_period("W").astype(str)
    ev["year"] = ev["acceptance_dt"].dt.year
    sp = pd.Series("", index=ev.index)
    for lab, a, b in C.SUBPERIODS:
        m = (ev["acceptance_dt"] >= pd.Timestamp(a, tz=C.ET)) & (
            ev["acceptance_dt"] < pd.Timestamp(b, tz=C.ET)
        )
        sp[m] = lab
    ev["subperiod"] = sp

    # ---- funnel continuation
    sig_mask = (~ev["factor_guard"]) & ev["period"].isin(["IS", "HO"])
    fun_rows = funnel.fillna(0).to_dict("records")
    for step, m in [
        ("factor guard + period kept", sig_mask),
        ("with SIP minute bars (signals)", sig_mask & ev["has_bars"]),
    ]:
        fun_rows.append(
            {"step": step, "n": int(m.sum())} | ev[m]["sub"].value_counts().to_dict()
        )
    no_min = ev[sig_mask & ~ev["has_bars"]]
    sigs = ev[sig_mask & ev["has_bars"]]
    meta = sigs[
        ["event_id", "period", "subperiod", "cl", "week", "s1_idx", "acceptance_dt"]
    ]
    tr = tr.merge(meta, on="event_id", how="inner")

    def returns(cm=1.0, stress=False):
        return add_returns(tr, cm, stress)

    T1, T2, TS = returns(), returns(2.0), returns(1.0, True)

    def rows_of(T, group, cfg, k=None, n=None, period="IS", sub=None, extra=None):
        q = (T["group"] == group) & (T["cfg"] == cfg) & (T["period"] == period)
        if k is not None:
            q &= (T["k"] == k) & (T["N"] == n)
        if sub is not None:
            q &= T["sub"] == sub
        if extra is not None:
            q &= extra(T)
        return T[q]

    def no_rows(T, group, period="IS", sub=None):
        return rows_of(T, group, "NO", period=period, sub=sub)

    # ---- grid (24 configs) IS + HO, plus subperiods
    grid = []
    for g in GROUPS:
        for k in M.K_GRID:
            for n in M.N_GRID:
                nn = -1 if n is None else n
                for period in ("IS", "HO"):
                    sig = rows_of(T1, g, "grid", k, nn, period)
                    row = {"group": g, "k": k, "N": "end" if n is None else n}
                    row["period"] = period
                    row.update(stats_block(sig, no_rows(T1, g, period), period))
                    row["mean_x2"] = subset_mean(rows_of(T2, g, "grid", k, nn, period))[
                        0
                    ]
                    row["mean_stress"] = subset_mean(
                        rows_of(TS, g, "grid", k, nn, period)
                    )[0]
                    if period == "IS":
                        for lab, _, _ in C.SUBPERIODS:
                            m_, t_, n_ = subset_mean(sig[sig["subperiod"] == lab])
                            row[f"mean_{lab}"], row[f"t_{lab}"], row[f"n_{lab}"] = (
                                m_,
                                t_,
                                n_,
                            )
                    row["primary"] = (k, n) == M.PRIMARY
                    grid.append(row)
    grid = pd.DataFrame(grid)
    gi = grid[grid["period"] == "IS"].copy()
    gi["p_one_sided"] = [M.p_one_sided(t) for t in gi["t_cl"]]
    gi["p_holm24"] = M.holm(gi["p_one_sided"].to_numpy())
    grid = grid.merge(
        gi[["group", "k", "N", "p_one_sided", "p_holm24"]],
        on=["group", "k", "N"],
        how="left",
    )
    grid.to_csv(os.path.join(C.RES, "grid.csv"), index=False)

    # ---- verdict (§7, §8)
    prim = {
        g: grid[(grid.group == g) & grid.primary & (grid.period == "IS")].iloc[0]
        for g in GROUPS
    }
    hop = {
        g: grid[(grid.group == g) & grid.primary & (grid.period == "HO")].iloc[0]
        for g in GROUPS
    }
    holm_pass = dict(zip(GROUPS, M.holm_primary(prim["AH"].t_cl, prim["PRE"].t_cl)))
    verdict = {}
    for g in GROUPS:
        p, h = prim[g], hop[g]
        nb = {
            kk: gi[(gi.group == g) & (gi.k == kk) & (gi.N == 60)].iloc[0]["mean"]
            for kk in (25, 100)
        }
        subs = [p[f"mean_{lab}"] for lab, _, _ in C.SUBPERIODS]
        ho_veto = bool(np.isfinite(h["mean"]) and h["mean"] < 0 and h["t_cl"] < -1.0)
        crit = {
            "G1": bool(p.N_filled >= 100 and p.any_fill >= 0.20),
            "G2": bool(p["mean"] > 0 and holm_pass[g]),
            "G3": bool(p["delta"] > 0 and p["delta_lo90"] > 0),
            "G4": bool(p["mean"] >= 0.0030 and p["mean_x2"] > 0),
            "G5": bool(sum(np.nan_to_num(subs, nan=-1) > 0) >= 2 and not ho_veto),
            "G6": bool(nb[25] > 0 and nb[100] > 0),
        }
        crit["ALL"] = all(crit.values())
        crit["ho_veto"] = ho_veto
        crit["k25_mean"], crit["k100_mean"] = nb[25], nb[100]
        crit["subperiods_pos"] = int(sum(np.nan_to_num(subs, nan=-1) > 0))
        verdict[g] = crit
    go = any(verdict[g]["ALL"] for g in GROUPS)
    incon = False
    if not go:
        for g in GROUPS:
            v, p = verdict[g], prim[g]
            g46 = v["G4"] and v["G5"] and v["G6"]
            strong = p["mean"] >= 0.0030 and p["t_cl"] >= 1.0 and g46
            only_g1 = (not v["G1"]) and all(
                v[c] for c in ("G2", "G3", "G4", "G5", "G6")
            )
            if strong or only_g1:
                incon = True
    overall = "GO" if go else ("INCONCLUSIVE" if incon else "NO-GO")
    pd.DataFrame(
        [{"group": g, **{k: v for k, v in verdict[g].items()}} for g in GROUPS]
    ).assign(overall=overall).to_csv(os.path.join(C.RES, "verdict.csv"), index=False)

    # ---- NO counterfactual, FALL, subgroups, sensitivities, RTH reference
    def no_stats(T, g, period, sub=None):
        x = no_rows(T, g, period, sub)
        s = M.wstats(x["ex"], np.ones(len(x)), x["cl"])
        lo, hi = M.week_bootstrap(x["ex"], np.ones(len(x)), x["week"])
        return s | {"ci_lo": lo, "ci_hi": hi}

    def fall_stats(g, period, k, n, sub=None):
        e = rows_of(T1, g, "grid", k, n, period, sub)
        x = e.merge(
            no_rows(T1, g, period, sub)[["event_id", "ex"]],
            on="event_id",
            suffixes=("", "_no"),
        )
        filled = (x["shares"] > 0) & x["ex"].notna()
        r = (
            np.where(filled, x["frac"] * x["ex"].fillna(0), 0.0)
            + (1 - np.where(filled, x["frac"], 0.0)) * x["ex_no"]
        )
        return M.wstats(r, np.ones(len(r)), x["cl"]) | {"N_sig": len(x)}

    k0, n0 = M.PRIMARY
    sens = []
    for g in GROUPS:
        for lab, cfg, T in [
            ("primary L=2 $10k", "grid", T1),
            ("L=5", "L5", T1),
            ("$50k notional", "usd50k", T1),
            ("primary, costs x2", "grid", T2),
            ("primary, +25 bps ext entry stress", "grid", TS),
        ]:
            sig = rows_of(T, g, cfg, k0, n0, "IS")
            s = stats_block(sig, no_rows(T, g, "IS"), "IS")
            sens.append({"group": g, "variant": lab} | s)
    sens = pd.DataFrame(sens)

    subg = []
    for sub in ("premarket", "overnight"):
        for period in ("IS", "HO"):
            sig = rows_of(T1, "PRE", "grid", k0, n0, period, sub)
            s = stats_block(sig, no_rows(T1, "PRE", period, sub), period)
            ns = no_stats(T1, "PRE", period, sub)
            subg.append(
                {"subgroup": sub, "period": period}
                | s
                | {"no_mean_all": ns["mean"], "no_t": ns["t_cl"], "no_n": ns["n"]}
            )
    subg = pd.DataFrame(subg)

    rth = rows_of(T1, "RTH", "rthref", 25, 10, "IS")
    rth_s = stats_block(rth, None, "IS")
    rth_ho = stats_block(rows_of(T1, "RTH", "rthref", 25, 10, "HO"), None, "HO")

    # ---- fill-rate breakdown (all grid configs, IS)
    brk = (
        T1[(T1.cfg == "grid") & (T1.period == "IS") & T1.group.isin(GROUPS)]
        .groupby(["group", "k", "N"])["reason"]
        .value_counts(normalize=True)
        .unstack(fill_value=0.0)
        .reset_index()
    )
    brk["N"] = brk["N"].replace({-1: "end"})

    # ---- exit reasons / delisted / reference source (primary, IS)
    pr = T1[(T1.cfg == "grid") & (T1.k == k0) & (T1.N == n0) & T1.group.isin(GROUPS)]
    pf = pr[(pr.shares > 0) & pr.ex.notna()]
    exits = pf.groupby(["group", "period"])["exit_reason"].value_counts().unstack(0)
    early_all = T1[(T1.shares > 0) & T1.ex.notna() & T1.early]
    early_n = early_all.groupby(["group", "cfg"])["event_id"].nunique()
    refsrc = pr.groupby(["group", "sub"])["ref_src"].value_counts(normalize=True)
    no_fac = int((T1.reason == "no_factor").sum())

    # ---- primary table
    prim_df = pd.DataFrame(
        [
            {"group": g} | prim[g].to_dict() | {"HO_" + k: v for k, v in hop[g].items()}
            for g in GROUPS
        ]
    )
    prim_df.to_csv(os.path.join(C.RES, "primary.csv"), index=False)

    # ------------------------------------------------------------ markdown
    L = []
    L.append("# Extended-hours limit orders on out-of-RTH Form 4 purchases: tables\n")
    L.append(
        "Pre-registration: `docs/PREREG_EXT_HOURS.md` (commit 68957d2). Code: "
        "`scripts/research/ext_hours/` (build_events -> simulate -> analyze). "
        "Returns are per trade, net of costs, in excess of SPY total return; means are "
        "fill-weighted (weight = filled fraction of the target shares). t_cl clusters by "
        "non-overlapping 5-trading-day blocks of S1; CIs = block bootstrap over S1 "
        f"calendar weeks ({M.BOOT_DRAWS:,} draws, seed {M.SEED}). bps unless noted.\n"
    )
    L.append(f"## Verdict (§8, mechanical): **{overall}**\n")
    vt = []
    for g in GROUPS:
        v = verdict[g]
        vt.append(
            {
                "group": g,
                **{
                    c: "pass" if v[c] else "FAIL"
                    for c in ("G1", "G2", "G3", "G4", "G5", "G6")
                },
                "all": "PASS" if v["ALL"] else "fail",
            }
        )
    L.append(md(pd.DataFrame(vt)) + "\n")
    L.append(
        f"Holm (primary family, one-sided): larger t_cl needs >= 1.96, the other >= "
        f"1.645. t_cl AH = {num(prim['AH'].t_cl)}, PRE = {num(prim['PRE'].t_cl)} -> "
        f"pass AH = {holm_pass['AH']}, PRE = {holm_pass['PRE']}.\n"
    )
    for g in GROUPS:
        v = verdict[g]
        p = prim[g]
        L.append(
            f"- **{g}**: G1 N_filled {int(p.N_filled)}, any-fill {pct(p.any_fill)}; "
            f"G2 mean {bp(p['mean'])}, t_cl {num(p.t_cl)}; G3 delta {bp(p.delta)} "
            f"(90% CI {bp(p.delta_lo90)} .. {bp(p.delta_hi90)}); G4 x1 {bp(p['mean'])}, "
            f"x2 {bp(p.mean_x2)}; G5 positive sub-periods {v['subperiods_pos']}/3, HO "
            f"veto {v['ho_veto']}; G6 k=25 {bp(v['k25_mean'])}, k=100 "
            f"{bp(v['k100_mean'])}."
        )
    L.append("")

    L.append("## Primary configs (k = 50 bps, N = 60 min, L = 2 min, $10k), IS\n")
    rows = []
    for g in GROUPS:
        p, h = prim[g], hop[g]
        rows.append(
            {
                "group": g,
                "N_sig": int(p.N_sig),
                "any-fill": pct(p.any_fill),
                "notional fill": pct(p.notional_fill),
                "N_filled": int(p.N_filled),
                "mean": bp(p["mean"]),
                "median": bp(p["median"]),
                "hit": pct(p.hit),
                "raw net": bp(p.raw_mean),
                "t_cl": num(p.t_cl),
                "95% CI": f"{bp(p.ci_lo)} .. {bp(p.ci_hi)}",
                "trades/yr": num(p.trades_yr, 1),
                "delta vs NO (90% CI)": f"{bp(p.delta)} ({bp(p.delta_lo90)} .. "
                f"{bp(p.delta_hi90)})",
                "NO on same events": bp(p.no_mean_paired),
                "x2 costs": bp(p.mean_x2),
                "+25bp stress": bp(p.mean_stress),
            }
        )
    L.append(md(pd.DataFrame(rows)) + "\n")
    rows = []
    for g in GROUPS:
        p, h = prim[g], hop[g]
        r = {"group": g}
        for lab, _, _ in C.SUBPERIODS:
            r[lab] = (
                f"{bp(p[f'mean_{lab}'])} (t {num(p[f't_{lab}'])}, n {int(p[f'n_{lab}'])})"
            )
        r["HO mean"] = bp(h["mean"])
        r["HO t_cl"] = num(h.t_cl)
        r["HO N_filled / N_sig"] = f"{int(h.N_filled)} / {int(h.N_sig)}"
        r["HO any-fill"] = pct(h.any_fill)
        r["HO delta vs NO"] = bp(h.get("delta", np.nan))
        rows.append(r)
    L.append("Sub-periods (IS) and hold-out:\n")
    L.append(md(pd.DataFrame(rows)) + "\n")

    L.append("## Next-open counterfactual (NO), all signals\n")
    rows = []
    for g in GROUPS:
        for period in ("IS", "HO"):
            s = no_stats(T1, g, period)
            rows.append(
                {
                    "group": g,
                    "period": period,
                    "n": s["n"],
                    "mean": bp(s["mean"]),
                    "median": bp(s["median"]),
                    "hit": pct(s["hit"]),
                    "t_cl": num(s["t_cl"]),
                    "95% CI": f"{bp(s['ci_lo'])} .. {bp(s['ci_hi'])}",
                }
            )
    L.append(md(pd.DataFrame(rows)) + "\n")

    L.append("## Fall-through (FALL, descriptive): ext fill + remainder at S1 open\n")
    rows = []
    for g in GROUPS:
        for k in M.K_GRID:
            for n in M.N_GRID:
                s = fall_stats(g, "IS", k, -1 if n is None else n)
                rows.append(
                    {
                        "group": g,
                        "k": k,
                        "N": "end" if n is None else n,
                        "N_sig": s["N_sig"],
                        "mean per signal": bp(s["mean"]),
                        "t_cl": num(s["t_cl"]),
                    }
                )
    L.append(md(pd.DataFrame(rows)) + "\n")

    L.append("## Full grid (K = 24), IS, costs x1 (secondary family)\n")
    gtab = gi.copy()
    gtab = gtab.assign(
        **{
            "any-fill": gtab.any_fill.map(pct),
            "notional fill": gtab.notional_fill.map(pct),
            "mean_": gtab["mean"].map(bp),
            "t_cl_": gtab.t_cl.map(num),
            "95% CI": [f"{bp(a)} .. {bp(b)}" for a, b in zip(gtab.ci_lo, gtab.ci_hi)],
            "delta vs NO": gtab.delta.map(bp),
            "delta 90% lo": gtab.delta_lo90.map(bp),
            "x2": gtab.mean_x2.map(bp),
            "p (1-sided)": gtab.p_one_sided.map(lambda x: num(x, 3)),
            "Holm p (24)": gtab.p_holm24.map(lambda x: num(x, 3)),
        }
    )
    L.append(
        md(
            gtab[
                [
                    "group",
                    "k",
                    "N",
                    "N_sig",
                    "any-fill",
                    "notional fill",
                    "N_filled",
                    "mean_",
                    "t_cl_",
                    "95% CI",
                    "delta vs NO",
                    "delta 90% lo",
                    "x2",
                    "p (1-sided)",
                    "Holm p (24)",
                ]
            ].rename(columns={"mean_": "mean", "t_cl_": "t_cl"})
        )
        + "\n"
    )
    L.append("Grid hold-out (descriptive):\n")
    gh = grid[grid.period == "HO"]
    L.append(
        md(
            pd.DataFrame(
                {
                    "group": gh.group,
                    "k": gh.k,
                    "N": gh.N,
                    "N_sig": gh.N_sig,
                    "any-fill": gh.any_fill.map(pct),
                    "N_filled": gh.N_filled,
                    "mean": gh["mean"].map(bp),
                    "t_cl": gh.t_cl.map(num),
                }
            )
        )
        + "\n"
    )

    L.append("## PRE subgroups (primary config)\n")
    L.append(
        md(
            pd.DataFrame(
                {
                    "subgroup": subg.subgroup,
                    "period": subg.period,
                    "N_sig": subg.N_sig,
                    "any-fill": subg.any_fill.map(pct),
                    "notional fill": subg.notional_fill.map(pct),
                    "N_filled": subg.N_filled,
                    "mean": subg["mean"].map(bp),
                    "t_cl": subg.t_cl.map(num),
                    "delta vs NO": subg.delta.map(bp) if "delta" in subg else "",
                    "NO (all signals)": subg.no_mean_all.map(bp),
                    "NO t_cl": subg.no_t.map(num),
                }
            )
        )
        + "\n"
    )

    L.append("## Sensitivities (primary config, IS, descriptive)\n")
    L.append(
        md(
            pd.DataFrame(
                {
                    "group": sens.group,
                    "variant": sens.variant,
                    "N_sig": sens.N_sig,
                    "any-fill": sens.any_fill.map(pct),
                    "notional fill": sens.notional_fill.map(pct),
                    "N_filled": sens.N_filled,
                    "mean": sens["mean"].map(bp),
                    "t_cl": sens.t_cl.map(num),
                    "95% CI": [
                        f"{bp(a)} .. {bp(b)}" for a, b in zip(sens.ci_lo, sens.ci_hi)
                    ],
                    "delta vs NO": sens.delta.map(bp),
                }
            )
        )
        + "\n"
    )

    L.append(
        "## RTH reference (descriptive): variant A's RTH events, k = 25, N = 10, L = 2\n"
    )
    rr = []
    for lab, s in (("IS", rth_s), ("HO", rth_ho)):
        rr.append(
            {
                "period": lab,
                "N_sig": s["N_sig"],
                "any-fill": pct(s["any_fill"]),
                "notional fill": pct(s["notional_fill"]),
                "N_filled": s["N_filled"],
                "mean": bp(s["mean"]),
                "median": bp(s["median"]),
                "t_cl": num(s["t_cl"]),
                "95% CI": f"{bp(s['ci_lo'])} .. {bp(s['ci_hi'])}",
            }
        )
    L.append(md(pd.DataFrame(rr)) + "\n")
    L.append(
        f"Variant A's pre-registered expectation: +{A_EXPECTATION_BPS:.0f} bps net excess "
        "per trade.\n"
    )

    L.append("## Fill-rate breakdown (share of signals, IS)\n")
    L.append(
        "filled = full target; partial = some shares (volume cap / cancel); no_bars = no "
        "print in the order window; ran_away = prints but none below the limit; "
        "cap_zero = trade-through only in bars with < 10 shares; target_zero = limit > "
        "notional.\n"
    )
    bcols = [c for c in brk.columns if c not in ("group", "k", "N")]
    bt = brk.copy()
    for c in bcols:
        bt[c] = bt[c].map(pct)
    L.append(md(bt) + "\n")

    L.append("## Exit reasons (primary config, filled trades)\n")
    L.append(md(exits.fillna(0).astype(int).reset_index()) + "\n")
    L.append(
        "Delisted / early-ended trades (prices end before the time exit; exit at the last "
        "available close), filled trades by group x config: "
        + ", ".join(f"{g}/{c}: {n}" for (g, c), n in early_n.items())
        + (" (none)" if early_n.empty else "")
        + f". Filled orders without a fill-day factor (not evaluable): {no_fac}.\n"
    )
    L.append("Reference price source (primary config, share of signals):\n")
    L.append(
        md(
            refsrc.rename("share")
            .reset_index()
            .assign(share=lambda x: x["share"].map(pct))
        )
        + "\n"
    )

    L.append("## Event funnel\n")
    fdf = pd.DataFrame(fun_rows).fillna(0)
    for c in fdf.columns:
        if c != "step":
            fdf[c] = fdf[c].astype(int)
    L.append(md(fdf) + "\n")
    L.append(
        f"Events (after guards, in a period) without any SIP minute bars for the symbol: "
        f"{len(no_min)} ({no_min['sub'].value_counts().to_dict()}); missing minute file: "
        f"{int((~no_min['has_file'].fillna(False).astype(bool)).sum())}.\n"
    )
    L.append("## Deviations / fixes\n")
    L.append(DEVIATIONS + "\n")
    with open(os.path.join(C.RES, "tables.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L))
    summary = {
        "overall": overall,
        "verdict": {
            g: {
                k: (bool(v) if isinstance(v, (bool, np.bool_)) else float(v))
                for k, v in verdict[g].items()
            }
            for g in GROUPS
        },
    }
    print(json.dumps(summary, indent=1))
    print("\n".join(L[:40]))


if __name__ == "__main__":
    main()

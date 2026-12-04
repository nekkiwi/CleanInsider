"""8-K return study, run once over the fixed configuration list (PREREG_8K Ã‚Â§4-Ã‚Â§7).

K = 7 hypotheses x 5 exits = 35 configs on liquid_strict RTH acceptances; entry =
VWAP of the d5 window with the decision-time liquidity gate (pskip); long and
mirrored short brackets; costs 7 bps one-way, shorts + borrow 1 bp / calendar day
and +10 bps when the entry is <= 90 % of the prior close (SSR). Metric = net excess
return vs SPY entered at its own VWAP in the same window. IS 2016-2022, HO 2023+.
Plus the descriptive tables (reaction paths, RTH share, latency, sensitivities).

Outputs: data/research_8k/study/*.parquet (trades, paths),
results/8k/configs.csv, results/8k/paths.csv, results/8k/study.md.

Usage: run_study.py [--smoke N SCRATCH_DIR]   (smoke = crash test, outputs unread)
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.research import study8k as S  # noqa: E402
from src.research.backtest_v2 import (  # noqa: E402
    RTH_COST,
    fixed_exit,
    perf_stats,
    rth_remainder,
    vwap_entry,
)
from src.research.bars8k import LayeredPanel, load_minute_8k  # noqa: E402
from src.research.edgar8k import STUDY_END, STUDY_START, data_dir  # noqa: E402

OUT_DIR = data_dir() / "study"
RES = ROOT / "results" / "8k"
ET = "America/New_York"
DELAYS = (1, 2, 5, 15, 30)
EXITS = {
    "E1": ("br", 0.05),
    "E2": ("br", 0.03),
    "E3": ("fx", 0),
    "E4": ("fx", 1),
    "E5": ("fx", 5),
}
HYPS = {  # id: (event set, side)
    "B1": ("B1", 1),
    "B2": ("B2", 1),
    "B3": ("B3", 1),
    "D1": ("ABR", -1),
    "D2": ("ABR", 1),
    "D3": ("PLN", 1),
    "D4": ("PLN", -1),
}
PRECISION_PASS = {"B1": True, "B2": True, "B3": True, "ABR": False, "PLN": True}
N_TRIALS, SIGMA_ANN = 1652 + 35, 0.28


# ============================================================== event sets
def base_mask(ev: pd.DataFrame) -> pd.Series:
    d = ev["acceptance_dt"].dt.date
    return (
        ev["liquid_strict"]
        & ~ev["excluded"]
        & ~ev["ticker_reuse"].fillna(True)
        & ev["has_prior_bar"].fillna(False)
        & ev["has_body"]
        & (ev["form"] == "8-K")
        & (d >= STUDY_START)
        & (d <= STUDY_END)
    )


def event_sets(ev, cal, window: bool = True) -> dict[str, pd.Index]:
    """PREREG Ã‚Â§5 sets on RTH base events, Ã‚Â§3.3 window rule, Ã‚Â§2 cooldown per set."""
    b = ev[base_mask(ev) & (ev["session"] == "rth")]
    std = ~b["with_earnings"]
    win = b["earn_window"] if window else pd.Series(False, b.index)
    bb = b["bb_positive"]
    dep = b["dep_is_departure"]
    raw = {
        "B1": bb & std & ~win,
        "B2": bb & std & ~win & (b["bb_size_pct"] >= 5.0),
        "B3": bb & b["with_earnings"],
        "ABR": dep & (b["dep_class"] == "abrupt") & std & ~win,
        "PLN": dep & (b["dep_class"] == "planned") & std & ~win,
    }
    out = {}
    for k, m in raw.items():
        e = b[m]
        out[k] = e.index[S.apply_cooldown(e, cal).to_numpy()]
        out[k + "_precool"] = e.index
    return out


def tier2_sample(filings: pd.DataFrame) -> pd.DataFrame:
    """Reconstruct the seed-8 non-RTH random samples of fetch_bodies.py (tier 2)
    with their inclusion probabilities. Returns accession, s502, s801, p_incl."""
    spec = importlib.util.spec_from_file_location(
        "fetch_bodies", ROOT / "scripts" / "research" / "8k" / "fetch_bodies.py"
    )
    fb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fb)
    plan = fb.priority_table(filings)
    e = filings[(filings["form"] == "8-K") & filings["liquid"]].copy()
    items = e["items"].fillna("").str.split(",")
    s8 = items.map(lambda s: bool({"8.01", "7.01"} & set(s)))
    s202 = items.map(lambda s: "2.02" in s)
    ok = e["liquid_strict"] & ~e["excluded"]
    a502 = ok & e["is_502"]
    b801 = ok & e["is_bb_candidate"] & s8 & ~s202
    rth = e["session"].eq("rth")
    rows = {}
    probs = []
    for name, m in (("s502", a502 & ~rth), ("s801", b801 & ~rth)):
        accs = np.sort(e.loc[m, "accession"].to_numpy())
        n_pick = min(2000, len(accs))
        pick = np.random.default_rng(8).choice(accs, n_pick, replace=False)
        rows[name] = set(pick)
        probs.append((name, m, n_pick / max(1, len(accs))))
    e = e.drop_duplicates("accession")
    a502, b801, rth = a502.loc[e.index], b801.loc[e.index], rth.loc[e.index]
    out = e[["accession"]].copy()
    q = np.ones(len(e))
    for name, m, p in probs:
        out[name] = e["accession"].isin(rows[name]).to_numpy()
        q *= np.where(m.loc[e.index].to_numpy(), 1 - p, 1.0)
    out["p_incl"] = 1 - q
    out["in_pop502"] = (a502 & ~rth).to_numpy()
    out["in_pop801"] = (b801 & ~rth).to_numpy()
    sampled = out[out["s502"] | out["s801"]]
    pr = plan.set_index("accession")["priority"]
    bad = (pr.reindex(sampled["accession"]) != 2).sum()
    assert bad == 0, f"tier-2 reconstruction mismatch: {bad}"
    return out


# ============================================================== trades
def build_trades(ev: pd.DataFrame, ids: pd.Index, panel, last_idx: int):
    cal, pos = panel.cal, panel.pos
    spy = panel.get("SPY")
    sub = ev.loc[ids]
    days = [S.event_day(t, cal) for t in sub["acceptance_dt"]]
    sub = sub.assign(day=days)
    fills, rows = [], []
    t0 = time.time()
    for n, (day, g) in enumerate(sub.groupby("day")):
        mb = load_minute_8k(day)
        by = {}
        if mb is not None and len(mb):
            mb = mb.sort_values(["sym", "t"])
            by = {s: x.reset_index(drop=True) for s, x in mb.groupby("sym")}
        spy_b = by.get("SPY")
        for ix, r in g.iterrows():
            d = panel.get(r["ticker"])
            bars = by.get(r["ticker"])
            t = r["acceptance_dt"]
            rec = {"ix": ix, "has_minute": bars is not None and len(bars) > 0}
            fw = (
                vwap_entry(bars, t, 5, pos, gate="window") if bars is not None else None
            )
            rec["fill_window"] = fw is not None
            for dl in DELAYS:
                f = (
                    vwap_entry(bars, t, dl, pos, gate="prior")
                    if bars is not None
                    else None
                )
                ok = (
                    f is not None
                    and d is not None
                    and np.isfinite(d["factor"][f.day_idx])
                )
                rec[f"fill_d{dl}"] = bool(ok)
                if not ok:
                    continue
                sf = vwap_entry(spy_b, f.ts, 0, pos, min_dollars=0.0)
                spy_px = sf.price if sf is not None else np.nan
                if not np.isfinite(spy_px):  # fallback: prior close (adj units)
                    spy_px = (
                        spy["rc"][f.day_idx - 1]
                        * spy["factor"][f.day_idx - 1]
                        / spy["factor"][f.day_idx]
                    )
                spy_e = spy_px * spy["factor"][f.day_idx]
                e_adj = f.price * d["factor"][f.day_idx]
                prior_rc = d["rc"][f.day_idx - 1] if f.day_idx > 0 else np.nan
                rem = rth_remainder(bars, f) if f.kind == "rth" else (None, None)
                beta = panel.beta_before(r["ticker"], day, spy)
                exits = EXITS if dl == 5 else {"E1": EXITS["E1"]}
                for ex, (kind, par) in exits.items():
                    for side in (1, -1):
                        if kind == "br":
                            res = S.tpsl_exit_side(
                                f, d, last_idx, par, side, rem_hi=rem[0], rem_lo=rem[1]
                            )
                            if res is None:
                                continue
                            x_idx, x_adj, why = res
                        else:
                            res = fixed_exit(f, d, par, last_idx)
                            if res is None:
                                continue
                            (x_idx, x_adj), why = res, "time"
                        c = S.trade_costs(
                            side,
                            f.price,
                            prior_rc,
                            cal[f.day_idx],
                            cal[x_idx],
                            f.cost,
                            RTH_COST,
                        )
                        rows.append(
                            {
                                "ix": ix,
                                "delay": dl,
                                "exit": ex,
                                "side": side,
                                "entry_idx": f.day_idx,
                                "entry_ts": f.ts,
                                "exit_idx": x_idx,
                                "e_adj": e_adj,
                                "x_adj": x_adj,
                                "reason": why,
                                "gross_long": x_adj / e_adj - 1,
                                "spy_ret": spy["ac"][x_idx] / spy_e - 1,
                                "spy_fallback": sf is None,
                                "kind": f.kind,
                                "after_close": f.after_close,
                                "beta": beta,
                                **c,
                            }
                        )
            fills.append(rec)
        if n % 200 == 0:
            print(f"day {n}  trades={len(rows)}  {time.time() - t0:.0f}s", flush=True)
    tr = pd.DataFrame(rows)
    fl = pd.DataFrame(fills).set_index("ix")
    # v2 data-quality guard: adjustment factor moves > 10 % inside the hold
    fr = np.ones(len(tr))
    tick = ev.loc[tr["ix"], "ticker"].to_numpy()
    for sym in np.unique(tick):
        m = tick == sym
        ff = pd.Series(panel.get(sym)["factor"]).ffill().to_numpy()
        fr[m] = ff[tr["exit_idx"].to_numpy()[m]] / ff[tr["entry_idx"].to_numpy()[m]]
    tr["factor_guard"] = ~(np.abs(np.log(fr)) <= 0.10)
    return tr, fl


def add_metrics(tr: pd.DataFrame, ev: pd.DataFrame) -> pd.DataFrame:
    tr = tr.copy()
    for cm in (1, 2):
        net = S.net_return(
            tr["side"], tr["gross_long"], tr["c_in"], tr["c_out"], tr["borrow"], cm
        )
        tr[f"net{cm}"] = net
        tr[f"ex{cm}"] = net - tr["side"] * tr["spy_ret"]
    tr["gross_s"] = tr["side"] * tr["gross_long"]
    tr["acceptance_dt"] = ev.loc[tr["ix"], "acceptance_dt"].to_numpy()
    tr["sym"] = ev.loc[tr["ix"], "ticker"].to_numpy()
    tr["week"] = S.week_key(pd.to_datetime(tr["entry_ts"]))
    tr["is_is"] = tr["acceptance_dt"] < S.IS_END
    return tr


# ============================================================== config stats
def portfolio(tr, panel, spy_ac, cm, lo, hi):
    if len(tr) < 5:
        return {}
    t = tr.copy()
    t["c_in"], t["c_out"], t["borrow"] = (
        t["c_in"] * cm,
        t["c_out"] * cm,
        t["borrow"] * cm,
    )
    res = S.simulate_portfolio_sided(
        t, len(panel.cal), spy_ac, ac_lookup=lambda s: panel.get(s)["ac"]
    )
    res.index = panel.cal
    res = res[(res.index >= lo) & (res.index < hi)]
    s = perf_stats(res["ret"])
    if not s:
        return {}
    sh = perf_stats(res["ret_hedged"])
    act = res.dropna(subset=["ret"])
    return {
        "sharpe": s["sharpe"],
        "sharpe_hedged": sh.get("sharpe"),
        "maxdd": s["maxdd"],
        "cagr": s["cagr"],
        "avg_pos": float(act["n_pos"].mean()),
        "n_days": s["n_days"],
        "skew": s["skew"],
        "kurt": s["kurt"],
    }


def stats_block(g: pd.DataFrame, col: str = "ex1") -> dict:
    x = g[col]
    n = len(x)
    if n == 0:
        return {"n": 0}
    out = {
        "n": n,
        "mean": x.mean(),
        "median": x.median(),
        "sd": x.std(ddof=1) if n > 1 else np.nan,
        "hit": float((x > 0).mean()),
    }
    out["t_cl"] = S.clustered_t(x, g["week"]) if n > 1 else np.nan
    return out


def config_table(tr, fl, sets, panel, last_day):
    spy_ac = panel.get("SPY")["ac"]
    rows = []
    port_store = {}
    for h, (sname, side) in HYPS.items():
        ids = sets[sname]
        elig = fl.loc[fl.index.intersection(ids)]
        is_mask = np.array([i in IS_IDX for i in elig.index], dtype=bool)
        fr_all = float(elig["fill_d5"].mean()) if len(elig) else np.nan
        fr_is = float(elig.loc[is_mask, "fill_d5"].mean()) if is_mask.any() else np.nan
        fr_ho = (
            float(elig.loc[~is_mask, "fill_d5"].mean()) if (~is_mask).any() else np.nan
        )
        frw = float(elig["fill_window"].mean()) if len(elig) else np.nan
        for ex in EXITS:
            g = tr[
                tr["ix"].isin(ids)
                & (tr["delay"] == 5)
                & (tr["exit"] == ex)
                & (tr["side"] == side)
            ]
            gi, gh = g[g["is_is"]], g[~g["is_is"]]
            si, sh_ = stats_block(gi), stats_block(gh)
            row = {
                "hyp": h,
                "exit": ex,
                "side": "long" if side == 1 else "short",
                "n_eligible": len(elig),
                "n_eligible_is": int(is_mask.sum()),
                "fill_rate": fr_all,
                "fill_rate_is": fr_is,
                "fill_rate_ho": fr_ho,
                "fill_rate_window100k": frw,
                "n_is": si["n"],
                "n_ho": sh_["n"],
                "gross_mean_is": gi["gross_s"].mean() if len(gi) else np.nan,
                "net_mean_is": gi["net1"].mean() if len(gi) else np.nan,
                "ex_mean_is": si.get("mean", np.nan),
                "ex_median_is": si.get("median", np.nan),
                "ex_sd_is": si.get("sd", np.nan),
                "hit_is": si.get("hit", np.nan),
                "t_cl_is": si.get("t_cl", np.nan),
                "ex2_mean_is": gi["ex2"].mean() if len(gi) else np.nan,
                "net2_mean_is": gi["net2"].mean() if len(gi) else np.nan,
                "ex_mean_ho": sh_.get("mean", np.nan),
                "net_mean_ho": gh["net1"].mean() if len(gh) else np.nan,
                "t_cl_ho": sh_.get("t_cl", np.nan),
                "share_tp": (
                    float(gi["reason"].str.startswith("tp").mean())
                    if len(gi)
                    else np.nan
                ),
                "share_sl": (
                    float(gi["reason"].str.startswith("sl").mean())
                    if len(gi)
                    else np.nan
                ),
                "share_time": (
                    float((gi["reason"] == "time").mean()) if len(gi) else np.nan
                ),
                "ssr_share": (
                    float(gi["ssr"].mean()) if (len(gi) and side == -1) else np.nan
                ),
            }
            row["p_is"] = S.one_sided_p(row["t_cl_is"])
            lo, hi = (
                S.block_bootstrap_ci(gi["ex1"], gi["week"])
                if len(gi) > 1
                else (np.nan, np.nan)
            )
            row["ci_lo_is"], row["ci_hi_is"] = lo, hi
            for pname, a, b in S.SUB_PERIODS:
                m = (gi["acceptance_dt"] >= pd.Timestamp(a, tz=ET)) & (
                    gi["acceptance_dt"] < pd.Timestamp(b, tz=ET)
                )
                row[f"ex_mean_{pname}"] = gi.loc[m, "ex1"].mean() if m.any() else np.nan
                row[f"n_{pname}"] = int(m.sum())
                row[f"net_mean_{pname}"] = (
                    gi.loc[m, "net1"].mean() if m.any() else np.nan
                )
            pis = portfolio(
                gi, panel, spy_ac, 1, panel.cal[0], pd.Timestamp("2023-01-01")
            )
            pho = portfolio(gh, panel, spy_ac, 1, pd.Timestamp("2023-01-01"), last_day)
            for k in ("sharpe", "sharpe_hedged", "maxdd", "avg_pos"):
                row[f"port_{k}_is"] = pis.get(k, np.nan)
                row[f"port_{k}_ho"] = pho.get(k, np.nan)
            port_store[(h, ex)] = pis
            rows.append(row)
    cf = pd.DataFrame(rows)
    cf["p_holm_is"] = S.holm(cf["p_is"].to_numpy())
    # PREREG Ã‚Â§7 gates (metric = net excess per trade)
    cf["g1_holm"] = (cf["ex_mean_is"] > 0) & (cf["p_holm_is"] < 0.05)
    cf["g2_ci"] = cf["ci_lo_is"] > 0
    sub = cf[[f"ex_mean_{p}" for p, _, _ in S.SUB_PERIODS]]
    cf["g3_subperiods"] = (sub > 0).sum(axis=1) >= 2
    cf["g4_x2cost"] = cf["ex2_mean_is"] > 0
    cf["g5_holdout"] = (
        (cf["n_ho"] >= 25) & (cf["ex_mean_ho"] > 0) & (cf["t_cl_ho"] >= 1.645)
    )
    cf["g6_fill"] = cf["fill_rate"] >= 0.70
    cf["g7_n"] = cf["n_is"] >= 50
    cf["g8_precision"] = cf["hyp"].map(lambda h: PRECISION_PASS[HYPS[h][0]]) & (
        cf["hyp"] != "B3"
    )
    gates = [c for c in cf.columns if c.startswith("g") and c[1].isdigit()]
    cf["passes"] = cf[gates].all(axis=1)
    cf["dsr"] = np.nan
    cf["dsr_sr0_ann"] = np.nan
    for i, r in cf[cf["passes"]].iterrows():
        p = port_store.get((r["hyp"], r["exit"]), {})
        if p and np.isfinite(p.get("sharpe", np.nan)):
            dsr, sr0 = S.dsr_sigma(
                p["sharpe"] / math.sqrt(252),
                N_TRIALS,
                SIGMA_ANN,
                int(p["n_days"]),
                p["skew"],
                p["kurt"],
            )
            cf.loc[i, "dsr"], cf.loc[i, "dsr_sr0_ann"] = dsr, sr0
    return cf


def verdicts(cf: pd.DataFrame) -> dict:
    out = {}
    for typ, hyps in (
        ("Buybacks", ["B1", "B2", "B3"]),
        ("Departures", ["D1", "D2", "D3", "D4"]),
    ):
        c = cf[cf["hyp"].isin(hyps)]
        go_h = [h for h in hyps if h != "B3"]
        if c["passes"].any():
            v = "GO"
            why = "passing configs: " + ", ".join(
                f"{r.hyp}-{r.exit}" for r in c[c["passes"]].itertuples()
            )
        else:
            e1 = c[(c["exit"] == "E1") & c["hyp"].isin(go_h)]
            gate_ok = all(PRECISION_PASS[HYPS[h][0]] for h in go_h)
            n_ok = bool((e1["n_is"] >= 100).all())
            if gate_ok and n_ok:
                v, why = (
                    "NO-GO",
                    "no config passes; precision gates pass; E1 N_IS >= 100",
                )
            else:
                need = []
                if not gate_ok:
                    bad = sorted(
                        {HYPS[h][0] for h in go_h if not PRECISION_PASS[HYPS[h][0]]}
                    )
                    need.append(
                        f"better classifier ({', '.join(bad)} failed precision)"
                    )
                small = e1[e1["n_is"] < 100]
                if len(small):
                    need.append(
                        "more events (E1 N_IS < 100: "
                        + ", ".join(f"{r.hyp}={r.n_is}" for r in small.itertuples())
                        + ")"
                    )
                v, why = "INCONCLUSIVE", "no config passes; needs " + "; ".join(need)
        out[typ] = {"verdict": v, "why": why}
    return out


# ============================================================== descriptive
def paths(ev, ids, panel, last_idx):
    cal, pos = panel.cal, panel.pos
    spy = panel.get("SPY")
    sub = ev.loc[ids].assign(
        day=[S.event_day(t, cal) for t in ev.loc[ids, "acceptance_dt"]]
    )
    out = []
    for day, g in sub.groupby("day"):
        mb = load_minute_8k(day)
        by = {}
        if mb is not None and len(mb):
            mb = mb.sort_values(["sym", "t"])
            by = {s: x.reset_index(drop=True) for s, x in mb.groupby("sym")}
        for ix, r in g.iterrows():
            d = panel.get(r["ticker"])
            if d is None:
                continue
            rec = S.reaction_path(
                r["acceptance_dt"],
                by.get(r["ticker"]),
                by.get("SPY"),
                d,
                spy,
                cal,
                pos,
                last_idx,
            )
            if rec is not None:
                rec["ix"] = ix
                out.append(rec)
    return pd.DataFrame(out).set_index("ix")


def fmt(x, kind="bps"):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "-"
    if kind == "bps":
        return f"{x * 1e4:+.0f}"
    if kind == "pct":
        return f"{x * 100:.0f}%"
    if kind == "f2":
        return f"{x:.2f}"
    if kind == "p":
        return f"{x:.3f}" if x >= 0.001 else f"{x:.1e}"
    return str(x)


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for r in df.itertuples(index=False):
        lines.append("| " + " | ".join(str(v) for v in r) + " |")
    return "\n".join(lines)


# ============================================================== main
IS_IDX: set = set()


def main() -> None:
    global IS_IDX, OUT_DIR, RES
    smoke = int(sys.argv[sys.argv.index("--smoke") + 1]) if "--smoke" in sys.argv else 0
    if smoke:  # crash test on a few events; outputs go to a scratch dir, unread
        OUT_DIR = RES = Path(sys.argv[sys.argv.index("--smoke") + 2])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ev = S.load_events()
    filings = pd.read_parquet(data_dir() / "filings_8k.parquet")
    panel = LayeredPanel()
    cal = panel.cal
    last_idx = len(cal) - 1
    last_day = cal[-1] + pd.Timedelta(days=1)
    print(f"calendar ends {cal[-1]:%Y-%m-%d}; events {len(ev)}", flush=True)
    ev["earn_window"] = False
    wm = base_mask(ev) & (ev["session"] == "rth")
    ev.loc[wm, "earn_window"] = S.earnings_window_flag(ev[wm], filings, cal)
    ev["cls"] = [S.event_class(r) for r in ev.to_dict("records")]
    IS_IDX = set(ev.index[ev["acceptance_dt"] < S.IS_END])
    sets = event_sets(ev, cal)
    sets_nowin = event_sets(ev, cal, window=False)
    sets["B1_nowin"] = sets_nowin["B1"]
    union = pd.Index(
        sorted(
            set().union(
                *[sets[k] for k in ("B1", "B2", "B3", "ABR", "PLN", "B1_nowin")]
            )
        )
    )
    print({k: len(v) for k, v in sets.items()}, flush=True)
    if smoke:
        union = union[:smoke]

    # ---- trades (RTH hypothesis events)
    tr, fl = build_trades(ev, union, panel, last_idx)
    guard = tr["factor_guard"]
    n_guard_ev = tr.loc[guard, "ix"].nunique()
    tr = add_metrics(tr[~guard], ev)
    tr.to_parquet(OUT_DIR / "trades.parquet", index=False)
    fl.to_parquet(OUT_DIR / "fills.parquet")

    cf = config_table(tr, fl, sets, panel, last_day)
    cf.to_csv(RES / "configs.csv", index=False)
    ver = verdicts(cf)
    print(json.dumps(ver, indent=1), flush=True)

    # ---- latency sensitivity (E1 per hypothesis)
    lat = []
    for h, (sname, side) in HYPS.items():
        ids = sets[sname]
        elig = fl.loc[fl.index.intersection(ids)]
        for dl in DELAYS:
            g = tr[
                tr["ix"].isin(ids)
                & (tr["delay"] == dl)
                & (tr["exit"] == "E1")
                & (tr["side"] == side)
            ]
            for split, gg in (
                ("all", g),
                ("IS", g[g["is_is"]]),
                ("HO", g[~g["is_is"]]),
            ):
                s = stats_block(gg)
                lat.append(
                    {
                        "hyp": h,
                        "delay": dl,
                        "split": split,
                        "fill_rate": (
                            float(elig[f"fill_d{dl}"].mean()) if len(elig) else np.nan
                        ),
                        "n": s["n"],
                        "ex_mean": s.get("mean", np.nan),
                        "t_cl": s.get("t_cl", np.nan),
                        "ext_share": (
                            float((gg["kind"] == "ext").mean()) if len(gg) else np.nan
                        ),
                    }
                )
    lat = pd.DataFrame(lat)
    lat.to_csv(RES / "latency.csv", index=False)

    # ---- B1-E1 without the window rule
    g = tr[
        tr["ix"].isin(sets["B1_nowin"])
        & (tr["delay"] == 5)
        & (tr["exit"] == "E1")
        & (tr["side"] == 1)
    ]
    nowin = {
        s: stats_block(x) for s, x in (("IS", g[g["is_is"]]), ("HO", g[~g["is_is"]]))
    }

    # ---- descriptive: reaction paths, RTH share, ext-hours fill rate
    samp = tier2_sample(filings).set_index("accession")
    ev = ev.join(samp[["s502", "s801", "p_incl"]], on="accession")
    for c in ("s502", "s801"):
        ev[c] = ev[c].fillna(False).astype(bool)
    ev["in_sample"] = ev["s502"] | ev["s801"]
    bm = base_mask(ev) & ev["cls"].notna()
    path_ids = ev.index[bm & ((ev["session"] == "rth") | ev["in_sample"])]
    if smoke:
        path_ids = path_ids[:smoke]
    pa = paths(ev, path_ids, panel, last_idx)
    pa = pa.join(ev[["cls", "session", "acceptance_dt"]])
    pa["is_is"] = pa["acceptance_dt"] < S.IS_END
    pa.to_parquet(OUT_DIR / "paths.parquet")
    hcols = (
        [f"m{m}" for m in S.PATH_MIN]
        + ["close", "next_open"]
        + [f"day{k}" for k in range(1, 6)]
    )
    prow = []
    for (c, s), g in pa.groupby(["cls", "session"]):
        prow.append(
            {
                "cls": c,
                "session": s,
                "n": len(g),
                "share_last_trade": float((g["base"] == "last_trade").mean()),
                **{k: g[k].mean() for k in hcols},
                "t_close": (
                    g["close"].mean() / (g["close"].std(ddof=1) / math.sqrt(len(g)))
                    if len(g) > 2
                    else np.nan
                ),
                "t_day5": (
                    g["day5"].mean() / (g["day5"].std(ddof=1) / math.sqrt(len(g)))
                    if len(g) > 2
                    else np.nan
                ),
            }
        )
    pt = pd.DataFrame(prow)
    pt.to_csv(RES / "paths.csv", index=False)

    # RTH share per class: RTH filings weighted by 1/coverage, non-RTH sample by HT
    pop = filings[
        (filings["form"] == "8-K") & filings["liquid_strict"] & ~filings["excluded"]
    ].copy()
    d_ = pop["acceptance_dt"].dt.date
    pop = pop[(d_ >= STUDY_START) & (d_ <= STUDY_END)]
    rth_pop = pop[pop["session"] == "rth"].drop_duplicates("accession")
    e_strict = ev[ev["liquid_strict"] & ~ev["excluded"] & (ev["form"] == "8-K")]
    cov_rows = []
    m502 = rth_pop["is_502"]
    mbb = rth_pop["is_bb_candidate"]
    have = set(e_strict.loc[e_strict["has_body"], "accession"])
    for nm, m in (
        ("5.02", m502),
        ("buyback cand.", mbb),
        ("all RTH cand.", m502 | mbb),
    ):
        a = rth_pop.loc[m, "accession"]
        cov_rows.append(
            {"stratum": nm, "n": len(a), "with_body": int(a.isin(have).sum())}
        )
    cov = pd.DataFrame(cov_rows)
    cov["coverage"] = cov["with_body"] / cov["n"]
    e8 = e_strict.copy()
    it = e8["items"].fillna("").str.split(",")
    e8["s8_no202"] = it.map(
        lambda s: bool({"8.01", "7.01"} & set(s)) and "2.02" not in s
    )
    rth_cov502 = cov.loc[0, "coverage"]
    rth_covbb = cov.loc[1, "coverage"]
    share_rows = []
    for c in sorted(ev["cls"].dropna().unique()):
        is_b = c.startswith("B_")
        k = e8[(e8["cls"] == c) & e8["has_body"]]
        if is_b:  # buyback share only in 8.01/7.01 filings without 2.02 (sampled frame)
            k = k[k["s8_no202"] & k["is_bb_candidate"]]
            w_rth = (k["session"] == "rth").sum() / rth_covbb
        else:
            k = k[k["is_502"]]
            w_rth = (k["session"] == "rth").sum() / rth_cov502
        kn = k[(k["session"] != "rth") & k["in_sample"]]
        # within-sample body coverage
        w_non = float((1 / kn["p_incl"]).sum())
        share_rows.append(
            {
                "cls": c,
                "n_rth": int((k["session"] == "rth").sum()),
                "n_nonrth_sample": len(kn),
                "w_rth": w_rth,
                "w_nonrth": w_non,
                "rth_share": w_rth / (w_rth + w_non) if (w_rth + w_non) > 0 else np.nan,
            }
        )
    sh = pd.DataFrame(share_rows)
    # tier-2 coverage
    t2 = ev[ev["in_sample"]]
    t2_cov = float(t2["has_body"].mean()) if len(t2) else np.nan
    sh["note"] = f"tier-2 sample body coverage {t2_cov:.1%} (weights not corrected)"
    sh.to_csv(RES / "rth_share.csv", index=False)

    # extended-hours fill rate (non-RTH sample, hypothesis classes, descriptive)
    ext_rows = []
    nb = ev[base_mask(ev) & ev["in_sample"] & (ev["session"] != "rth")]
    for c in ("B_standalone", "D_abrupt", "D_planned"):
        ids = nb.index[nb["cls"] == c]
        ok = n = 0
        for day, g in (
            nb.loc[ids]
            .assign(day=[S.event_day(t, cal) for t in nb.loc[ids, "acceptance_dt"]])
            .groupby("day")
        ):
            mb = load_minute_8k(day)
            by = (
                {
                    s: x.sort_values("t").reset_index(drop=True)
                    for s, x in mb.groupby("sym")
                }
                if mb is not None
                else {}
            )
            for _, r in g.iterrows():
                n += 1
                f = (
                    vwap_entry(
                        by.get(r["ticker"]),
                        r["acceptance_dt"],
                        5,
                        panel.pos,
                        gate="prior",
                    )
                    if r["ticker"] in by
                    else None
                )
                ok += f is not None
        ext_rows.append({"cls": c, "n": n, "fill_d5_pskip": ok / n if n else np.nan})
    ext = pd.DataFrame(ext_rows)

    # EX-99 in the same accession (positives, RTH base)
    man = {}
    mf = data_dir() / "bodies" / "manifest.jsonl"
    for line in mf.read_text().splitlines():
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if rec.get("status") == "ok":
            man[rec["accession"]] = any(
                str(d.get("type") or "").upper().startswith("EX-99")
                for d in rec.get("docs") or []
            )
    pos_rth = ev[
        base_mask(ev)
        & (ev["session"] == "rth")
        & (ev["dep_is_departure"] | ev["bb_positive"])
    ]
    ex99 = []
    for nm, m in (
        ("departures", pos_rth["dep_is_departure"]),
        ("buybacks", pos_rth["bb_positive"]),
    ):
        k = pos_rth[m]
        ex99.append(
            {
                "class": nm,
                "n": len(k),
                "has_ex99": float(k["accession"].map(man).fillna(False).mean()),
                "evidence_only_in_ex99": float(
                    (k["dep_ex99_only"] if nm == "departures" else k["bb_ex99_only"])
                    .fillna(False)
                    .astype(bool)
                    .mean()
                ),
            }
        )
    ex99 = pd.DataFrame(ex99)

    tiers = ev.loc[union, "ticker_tier"].value_counts(normalize=True)
    minute_cov = float(fl["has_minute"].mean())
    write_md(
        cf,
        ver,
        lat,
        nowin,
        pt,
        sh,
        ext,
        ex99,
        cov,
        sets,
        tiers,
        minute_cov,
        int(guard.sum()),
        n_guard_ev,
        cal[-1],
        t2_cov,
    )
    print(f"done in {time.time() - t0:.0f}s", flush=True)


def write_md(
    cf,
    ver,
    lat,
    nowin,
    pt,
    sh,
    ext,
    ex99,
    cov,
    sets,
    tiers,
    minute_cov,
    n_guard,
    n_guard_ev,
    cal_end,
    t2_cov,
):
    L = []
    L.append("# 8-K study: buyback authorisations and CEO/CFO departures (results)\n")
    L.append(
        "Generated by `scripts/research/8k/run_study.py` (single run over the fixed "
        "35-config list of `docs/PREREG_8K.md` Ã‚Â§5). Metric per trade: net excess "
        "return vs SPY (SPY at its own VWAP in the same minute window), bps. "
        f"Bars end {cal_end:%Y-%m-%d}. IS = 2016-2022, HO = 2023-01-01..2026-11-24.\n"
    )
    L.append("## Verdicts (PREREG Ã‚Â§7, mechanical)\n")
    for k, v in ver.items():
        L.append(f"- **{k}: {v['verdict']}** - {v['why']}")
    L.append("")
    L.append("## Event counts\n")
    L.append(
        md_table(
            pd.DataFrame(
                [
                    {
                        "set": k,
                        "before cooldown": len(sets[k + "_precool"]),
                        "after cooldown": len(sets[k]),
                    }
                    for k in ("B1", "B2", "B3", "ABR", "PLN")
                ]
            )
        )
    )
    L.append(
        f"\nB1 without the Ã‚Â§3.3 window rule: {len(sets['B1_nowin'])} events. Minute-bar "
        f"coverage of eligible events: {minute_cov:.1%}. Factor-jump guard (v2 rule, "
        f"|log factor change| > 10 % inside the hold) dropped {n_guard} trade rows "
        f"({n_guard_ev} events). Ticker tier shares (hypothesis events): "
        + ", ".join(f"{k} {v:.1%}" for k, v in tiers.items())
        + ".\n"
    )
    L.append("## All 35 configs (IS unless stated)\n")
    t = cf.copy()
    view = pd.DataFrame(
        {
            "cfg": t["hyp"] + "-" + t["exit"],
            "side": t["side"],
            "N IS/HO": t["n_is"].astype(str) + "/" + t["n_ho"].astype(str),
            "gross": t["gross_mean_is"].map(fmt),
            "net": t["net_mean_is"].map(fmt),
            "net ex": t["ex_mean_is"].map(fmt),
            "median": t["ex_median_is"].map(fmt),
            "SD": t["ex_sd_is"].map(fmt),
            "hit": t["hit_is"].map(lambda x: fmt(x, "pct")),
            "t_cl": t["t_cl_is"].map(lambda x: fmt(x, "f2")),
            "p": t["p_is"].map(lambda x: fmt(x, "p")),
            "p Holm": t["p_holm_is"].map(lambda x: fmt(x, "p")),
            "95% CI": t["ci_lo_is"].map(fmt) + ".." + t["ci_hi_is"].map(fmt),
            "x2 cost": t["ex2_mean_is"].map(fmt),
            "HO ex": t["ex_mean_ho"].map(fmt),
            "HO t": t["t_cl_ho"].map(lambda x: fmt(x, "f2")),
            "fill": t["fill_rate"].map(lambda x: fmt(x, "pct")),
            "pass": t["passes"].map({True: "**yes**", False: "no"}),
        }
    )
    L.append(md_table(view))
    L.append("\n### Sub-periods, bracket sides, gates\n")
    view2 = pd.DataFrame(
        {
            "cfg": t["hyp"] + "-" + t["exit"],
            "16-18 (N)": t["ex_mean_2016-2018"].map(fmt)
            + " ("
            + t["n_2016-2018"].astype(str)
            + ")",
            "19-20 (N)": t["ex_mean_2019-2020"].map(fmt)
            + " ("
            + t["n_2019-2020"].astype(str)
            + ")",
            "21-22 (N)": t["ex_mean_2021-2022"].map(fmt)
            + " ("
            + t["n_2021-2022"].astype(str)
            + ")",
            "TP/SL/time": t["share_tp"].map(lambda x: fmt(x, "pct"))
            + "/"
            + t["share_sl"].map(lambda x: fmt(x, "pct"))
            + "/"
            + t["share_time"].map(lambda x: fmt(x, "pct")),
            "SSR": t["ssr_share"].map(lambda x: fmt(x, "pct")),
            "fill IS/HO/win": t["fill_rate_is"].map(lambda x: fmt(x, "pct"))
            + "/"
            + t["fill_rate_ho"].map(lambda x: fmt(x, "pct"))
            + "/"
            + t["fill_rate_window100k"].map(lambda x: fmt(x, "pct")),
            "gates 1-8": t[
                [c for c in t.columns if c.startswith("g") and c[1].isdigit()]
            ].apply(lambda r: "".join("Y" if v else "." for v in r), axis=1),
        }
    )
    L.append(md_table(view2))
    L.append(
        "\n### Portfolio (10 % slot, gross <= 100 %, sided; net Sharpe / hedged Sharpe / MaxDD / avg positions)\n"
    )
    view3 = pd.DataFrame(
        {
            "cfg": t["hyp"] + "-" + t["exit"],
            "IS Sharpe": t["port_sharpe_is"].map(lambda x: fmt(x, "f2")),
            "IS hedged": t["port_sharpe_hedged_is"].map(lambda x: fmt(x, "f2")),
            "IS MaxDD": t["port_maxdd_is"].map(lambda x: fmt(x, "pct")),
            "IS avg pos": t["port_avg_pos_is"].map(lambda x: fmt(x, "f2")),
            "HO Sharpe": t["port_sharpe_ho"].map(lambda x: fmt(x, "f2")),
            "HO hedged": t["port_sharpe_hedged_ho"].map(lambda x: fmt(x, "f2")),
            "HO MaxDD": t["port_maxdd_ho"].map(lambda x: fmt(x, "pct")),
            "DSR": t["dsr"].map(lambda x: fmt(x, "f2")),
        }
    )
    L.append(md_table(view3))
    L.append("\n## Latency sensitivity (E1, hypothesis side; descriptive)\n")
    lv = lat[lat["split"] == "all"].copy()
    piv = lv.pivot(index="hyp", columns="delay", values="ex_mean").map(fmt)
    pivn = lv.pivot(index="hyp", columns="delay", values="n")
    pivf = lv.pivot(index="hyp", columns="delay", values="fill_rate").map(
        lambda x: fmt(x, "pct")
    )
    rows = []
    for h in piv.index:
        rows.append(
            {
                "hyp": h,
                **{
                    f"d{dl}": f"{piv.loc[h, dl]} (N {pivn.loc[h, dl]}, fill {pivf.loc[h, dl]})"
                    for dl in DELAYS
                },
            }
        )
    L.append(md_table(pd.DataFrame(rows)))
    L.append(
        "\nAll years pooled (IS + HO); d30 fills of late acceptances fall after the close (ext cost 25 bps; `latency.csv` has IS/HO and the ext share).\n"
    )
    L.append("## B1-E1 without the Ã‚Â§3.3 window rule (sensitivity, not a gate)\n")
    L.append(
        md_table(
            pd.DataFrame(
                [
                    {
                        "split": s,
                        "N": v["n"],
                        "net ex": fmt(v.get("mean", np.nan)),
                        "t_cl": fmt(v.get("t_cl", np.nan), "f2"),
                        "hit": fmt(v.get("hit", np.nan), "pct"),
                    }
                    for s, v in nowin.items()
                ]
            )
        )
    )
    L.append("\n## Secondary `liquid` universe\n")
    L.append(
        "Not computable: filing bodies were fetched for liquid_strict filings only "
        "(0 liquid-but-not-strict filings have a body), so no classifier labels exist "
        "outside liquid_strict. It could not rescue a primary FAIL in any case (Ã‚Â§2).\n"
    )
    L.append(
        "## Abnormal reaction path (stock - SPY from the last trade before acceptance, bps; descriptive)\n"
    )
    L.append(
        "RTH rows: every RTH event of the class. Non-RTH rows: the seed-8 random tier-2 "
        "sample only (2,000 non-RTH 5.02 + 2,000 non-RTH buyback 8.01/7.01 candidates), "
        "not the full population. Base = last minute-bar close before acceptance "
        "(same day from 04:00), else the prior close. close = first close after "
        "acceptance; dayK = K trading-day closes after that.\n"
    )
    pv = pt.copy()
    keep = (
        ["cls", "session", "n"]
        + [f"m{m}" for m in S.PATH_MIN]
        + ["close", "next_open", "day1", "day5", "t_close", "t_day5"]
    )
    pv = pv[keep]
    for c in keep[3:-2]:
        pv[c] = pv[c].map(fmt)
    pv["t_close"] = pv["t_close"].map(lambda x: fmt(x, "f2"))
    pv["t_day5"] = pv["t_day5"].map(lambda x: fmt(x, "f2"))
    L.append(md_table(pv))
    L.append(
        "\n## RTH share per class (non-RTH sample weighted back to its population)\n"
    )
    s2 = sh.copy()
    s2["rth_share"] = s2["rth_share"].map(lambda x: fmt(x, "pct"))
    s2["w_rth"] = s2["w_rth"].map(lambda x: f"{x:.0f}")
    s2["w_nonrth"] = s2["w_nonrth"].map(lambda x: f"{x:.0f}")
    L.append(md_table(s2.drop(columns="note")))
    L.append(
        f"\nDepartures/appointments: 5.02 filings. Buybacks: 8.01/7.01 buyback candidates "
        f"without Item 2.02 only (non-RTH 2.02 filings were not sampled). Weights: RTH "
        f"1/coverage, non-RTH 1/inclusion probability; tier-2 sample body coverage "
        f"{t2_cov:.1%}.\n"
    )
    L.append("## Extended-hours fill rate (non-RTH sample, d5 pskip; descriptive)\n")
    e2 = ext.copy()
    e2["fill_d5_pskip"] = e2["fill_d5_pskip"].map(lambda x: fmt(x, "pct"))
    L.append(md_table(e2))
    L.append("\n## EX-99 in the same accession (RTH positives)\n")
    x2 = ex99.copy()
    for c in ("has_ex99", "evidence_only_in_ex99"):
        x2[c] = x2[c].map(lambda x: fmt(x, "pct"))
    L.append(md_table(x2))
    L.append(
        "\n## RTH body coverage (liquid_strict, not excluded, 2016-01-04..2026-11-24)\n"
    )
    c2 = cov.copy()
    c2["coverage"] = c2["coverage"].map(lambda x: f"{x:.1%}")
    L.append(md_table(c2))
    L.append("")
    (RES / "study.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    main()

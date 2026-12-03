"""R4/R5: latency study.

  python scripts/research/run_latency_study.py trades   # stage A: per-event fills/exits
  python scripts/research/run_latency_study.py analyze  # stage B: tables + report data

Pre-registered (fixed before looking at any result):
  * primary rule  = liquid & CEO/CFO filing & cluster>=2, event per filing, issuer
    dedupe 5 trading days;
  * headline entry = d5_fall (VWAP 5-10 min after acceptance, fallthrough next open);
  * headline exit  = fixed 5-trading-day hold at close; base costs (x1);
  * headline metric = net excess return vs SPY TR; portfolio Sharpe (unhedged);
  * hold-out = acceptance >= 2026-05-23 (reported only).
"""

import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
from src.research.backtest_v2 import (  # noqa: E402
    RTH_COST,
    compute_entry,
    deflated_sharpe,
    entry_modes,
    event_stats,
    fixed_exit,
    perf_stats,
    rth_remainder,
    simulate_portfolio,
    tpsl_exit,
    vwap_entry,
)
from src.research.bars import load_minute  # noqa: E402
from src.research.events import dedupe_trading_days  # noqa: E402
from src.research.market import DailyPanel  # noqa: E402

ET = "America/New_York"
RD = os.path.join("data", "research")
RES = "results"
DATA_END = pd.Timestamp("2026-12-02")
HOLDOUT = pd.Timestamp("2026-05-23", tz=ET)
EXITS = ["h5", "h10", "h21", "tpsl"]
COST_MULTS = [1, 2, 3]
RULES = ["r_primary", "r_liquid_all", "r_liquid_ceocfo", "r_liquid_cluster2"]
HEAD_ENTRY, HEAD_EXIT = "d5_fall", "h5"
PERIODS = [
    ("2016-2020", "2016-01-01", "2021-01-01"),
    ("2021-2023", "2021-01-01", "2024-01-01"),
    ("2024-2026", "2024-01-01", "2026-05-23"),
]
SESSIONS = ["pre", "rth", "ah", "late"]


# ============================================================== stage A
def stage_trades() -> None:
    ev = pd.read_parquet(os.path.join(RD, "events.parquet"))
    ev = ev[ev["liquid"]].copy()
    panel = DailyPanel()
    cal = panel.cal
    cal_pos = panel.pos
    last_idx = int(cal.searchsorted(DATA_END, "right")) - 1
    spy = panel.get("SPY")
    modes = entry_modes()
    rows, cov = [], []
    t0 = time.time()
    for n_day, (day, g) in enumerate(ev.groupby("acc_date")):
        mb = load_minute(day)
        by_sym = {}
        if mb is not None and len(mb):
            mb = mb.sort_values(["sym", "t"])
            by_sym = {s: x.reset_index(drop=True) for s, x in mb.groupby("sym")}
        spy_b = by_sym.get("SPY")
        for r in g.itertuples(index=False):
            d = panel.get(r.ticker)
            if d is None:
                continue
            bars = by_sym.get(r.ticker)
            cov.append(
                (
                    r.event_id,
                    bars is not None and len(bars) > 0,
                    0 if bars is None else len(bars),
                )
            )
            beta = panel.beta_before(r.ticker, day, spy)
            t_acc = r.acceptance_dt
            for mode in modes:
                f = compute_entry(mode, t_acc, bars, d, cal, cal_pos)
                if f is None or not np.isfinite(d["factor"][f.day_idx]):
                    continue
                if f.kind in ("rth", "ext"):
                    sf = vwap_entry(spy_b, f.ts, 0, cal_pos, min_dollars=0.0)
                    spy_px = sf.price if sf is not None else np.nan
                elif f.kind == "open":
                    spy_px = spy["ro"][f.day_idx]
                else:
                    spy_px = spy["rc"][f.day_idx]
                if not np.isfinite(spy_px) and f.day_idx > 0:  # fallback: prior close
                    spy_px = (
                        spy["rc"][f.day_idx - 1]
                        * spy["factor"][f.day_idx - 1]
                        / spy["factor"][f.day_idx]
                    )
                spy_e = spy_px * spy["factor"][f.day_idx]
                e_adj = f.price * d["factor"][f.day_idx]
                rem = rth_remainder(bars, f) if f.kind == "rth" else (None, None)
                for ex in EXITS:
                    if ex == "tpsl":
                        res = tpsl_exit(f, d, last_idx, rem_hi=rem[0], rem_lo=rem[1])
                        if res is None:
                            continue
                        x_idx, x_adj, why = res
                    else:
                        res = fixed_exit(f, d, int(ex[1:]), last_idx)
                        if res is None:
                            continue
                        (x_idx, x_adj), why = res, "time"
                    rows.append(
                        (
                            r.event_id,
                            mode,
                            ex,
                            f.day_idx,
                            f.ts,
                            x_idx,
                            e_adj,
                            x_adj,
                            x_adj / e_adj - 1,
                            spy["ac"][x_idx] / spy_e - 1,
                            beta,
                            f.cost,
                            RTH_COST,
                            f.kind,
                            f.after_close,
                            why,
                        )
                    )
        if n_day % 250 == 0:
            print(f"day {n_day}  rows={len(rows)}  {time.time()-t0:.0f}s", flush=True)
    cols = [
        "event_id",
        "mode",
        "exit",
        "entry_idx",
        "entry_ts",
        "exit_idx",
        "e_adj",
        "x_adj",
        "gross",
        "spy_ret",
        "beta",
        "c_in",
        "c_out",
        "kind",
        "after_close",
        "exit_reason",
    ]
    tr = pd.DataFrame(rows, columns=cols)
    tr.to_parquet(os.path.join(RD, "trades_long.parquet"), index=False)
    pd.DataFrame(cov, columns=["event_id", "has_minute", "n_minute_bars"]).to_parquet(
        os.path.join(RD, "minute_coverage.parquet"), index=False
    )
    print(f"trades rows {len(tr)}")


# ============================================================== stage B helpers
class Registry:
    """Every portfolio configuration evaluated (for the deflated Sharpe)."""

    def __init__(self):
        self.rows = []

    def add(self, **kw):
        self.rows.append(kw)


def rule_events(ev: pd.DataFrame, rule: str) -> pd.DataFrame:
    if rule == "r_primary_issuerday":
        e = ev[ev["r_primary"]].sort_values("acceptance_dt")
        return e.drop_duplicates(["ticker", "acc_date"])
    e = ev[ev[rule]]
    return dedupe_trading_days(e, e["td_idx"])


def portfolio(tr: pd.DataFrame, panel: DailyPanel, spy_ac, cm: float, end_date):
    t = tr.copy()
    t["c_in"] = t["c_in"] * cm
    t["c_out"] = t["c_out"] * cm
    res = simulate_portfolio(
        t, len(panel.cal), spy_ac, ac_lookup=lambda s: panel.get(s)["ac"]
    )
    res.index = panel.cal
    return res[res.index < end_date]


def pnl_top10_weeks(ret: pd.Series) -> float:
    r = ret.dropna()
    eq = (1 + r).cumprod()
    pnl = eq.diff().fillna(eq.iloc[0] - 1)
    wk = pnl.groupby(pnl.index.to_period("W")).sum()
    tot = wk.sum()
    return float(wk.nlargest(10).sum() / tot) if tot > 0 else np.nan


def port_summary(res: pd.DataFrame) -> dict:
    s = perf_stats(res["ret"])
    if not s:
        return {}
    sh = perf_stats(res["ret_hedged"])
    act = res.dropna(subset=["ret"])
    s.update(
        {
            "sharpe_hedged": sh.get("sharpe"),
            "cagr_hedged": sh.get("cagr"),
            "turnover_ann": float(act["turnover"].mean() * 252),
            "avg_pos": float(act["n_pos"].mean()),
            "avg_gross": float(act["gross"].mean()),
            "top10w_pnl_share": pnl_top10_weeks(act["ret"]),
        }
    )
    return s


# ============================================================== stage B
def stage_analyze() -> None:
    os.makedirs(RES, exist_ok=True)
    ev = pd.read_parquet(os.path.join(RD, "events.parquet"))
    tr = pd.read_parquet(os.path.join(RD, "trades_long.parquet"))
    cov = pd.read_parquet(os.path.join(RD, "minute_coverage.parquet"))
    ok_ids = set(cov.loc[cov["has_minute"], "event_id"])
    panel = DailyPanel()
    spy = panel.get("SPY")
    spy_ac = spy["ac"]
    ev = ev[ev["liquid"]]
    meta = ev.set_index("event_id")[["ticker", "acceptance_dt", "session", "acc_date"]]
    tr = tr[tr["event_id"].isin(ok_ids)].join(meta, on="event_id")
    # Data-quality guard (fixed rule, applied to every config alike): drop trades whose
    # adjustment factor (adj/raw close) moves > 10% between entry and exit day, i.e.
    # a split/large special dividend or an Alpaca adjustment artifact inside the hold
    # (seen e.g. DDR 2018-06, RHP 2020-03: factor jumps without matching raw moves).
    fr = np.ones(len(tr))
    for sym, ix in tr.groupby("ticker").indices.items():
        d = panel.get(sym)
        ff = pd.Series(d["factor"]).ffill().to_numpy()  # delisted: last factor
        fe = ff[tr["entry_idx"].values[ix]]
        fx = ff[tr["exit_idx"].values[ix]]
        fr[ix] = fx / fe
    bad = ~(np.abs(np.log(fr)) <= 0.10)
    print(
        f"dropped {bad.sum()} trade rows ({bad.mean():.2%}) on factor-jump guard; "
        f"events affected {tr.loc[bad, 'event_id'].nunique()}",
        flush=True,
    )
    with open(os.path.join(RES, "latency_dq.json"), "w") as fh:
        json.dump(
            {
                "factor_guard_rows": int(bad.sum()),
                "factor_guard_events": int(tr.loc[bad, "event_id"].nunique()),
                "rows_total": int(len(tr)),
            },
            fh,
        )
    tr = tr[~bad]
    tr["sym"] = tr["ticker"]
    # cluster key for t-stats: block of trading days as long as the hold
    hold = tr["exit"].map({"h5": 5, "h10": 10, "h21": 21, "tpsl": 5})
    tr["week"] = tr["entry_idx"] // hold
    reg = Registry()
    ev_rows, port_rows, year_rows, cov_rows = [], [], [], []
    rules = RULES + ["r_primary_issuerday"]
    for rule in rules:
        er = rule_events(ev, rule)
        n_rule = len(er)
        er = er[er["event_id"].isin(ok_ids)]
        ids = set(er["event_id"])
        trr = tr[tr["event_id"].isin(ids)]
        print(rule, "events", n_rule, "with minute data", len(er), flush=True)
        cov_rows.append({"rule": rule, "events": n_rule, "with_minute": len(er)})
        for (mode, ex), g in trr.groupby(["mode", "exit"]):
            is_ = g[g["acceptance_dt"] < HOLDOUT]
            ho = g[g["acceptance_dt"] >= HOLDOUT]
            for cm in COST_MULTS:
                for split, sub in [("IS", is_), ("HO", ho)]:
                    net = sub["gross"] - cm * (sub["c_in"] + sub["c_out"])
                    groups = [("all", "all", sub.index)]
                    if split == "IS":
                        groups += [
                            ("session", s, sub.index[sub["session"] == s])
                            for s in SESSIONS
                        ]
                        for p, a, b in PERIODS:
                            m = (sub["acceptance_dt"] >= pd.Timestamp(a, tz=ET)) & (
                                sub["acceptance_dt"] < pd.Timestamp(b, tz=ET)
                            )
                            groups.append(("period", p, sub.index[m]))
                    for dim, lab, ix in groups:
                        n_ = net.loc[ix]
                        x = sub.loc[ix]
                        row = {
                            "rule": rule,
                            "mode": mode,
                            "exit": ex,
                            "cost_mult": cm,
                            "split": split,
                            "dim": dim,
                            "group": lab,
                            "fallthrough_share": (
                                float((x["kind"] == "open").mean())
                                if mode.endswith("fall") and len(x)
                                else np.nan
                            ),
                        }
                        for nm, ser in [
                            ("raw", n_),
                            ("ex", n_ - x["spy_ret"]),
                            ("bh", n_ - x["beta"] * x["spy_ret"]),
                        ]:
                            st = event_stats(ser, x["week"] if nm == "ex" else None)
                            row.update({f"{nm}_{k}": v for k, v in st.items()})
                        ev_rows.append(row)
                # ---- portfolio (IS), full + session splits at base cost/h5
                if len(is_) < 5:
                    continue
                res = portfolio(is_, panel, spy_ac, cm, HOLDOUT.tz_localize(None))
                s = port_summary(res)
                if not s:
                    continue
                reg.add(
                    rule=rule,
                    mode=mode,
                    exit=ex,
                    cost_mult=cm,
                    subset="all",
                    sharpe_d=s["sharpe"] / np.sqrt(252),
                    n_obs=s["n_days"],
                )
                row = {
                    "rule": rule,
                    "mode": mode,
                    "exit": ex,
                    "cost_mult": cm,
                    "split": "IS",
                    "subset": "all",
                    **s,
                }
                for p, a, b in PERIODS:
                    rp = res[(res.index >= a) & (res.index < b)]
                    sp = perf_stats(rp["ret"])
                    row[f"sharpe_{p}"] = sp.get("sharpe")
                    row[f"cagr_{p}"] = sp.get("cagr")
                port_rows.append(row)
                if cm == 1:
                    yr = res.dropna(subset=["ret"]).groupby(
                        res.dropna(subset=["ret"]).index.year
                    )
                    for y, gy in yr:
                        ps = perf_stats(gy["ret"])
                        year_rows.append(
                            {
                                "rule": rule,
                                "mode": mode,
                                "exit": ex,
                                "year": y,
                                "ret": float((1 + gy["ret"]).prod() - 1),
                                "ret_hedged": float((1 + gy["ret_hedged"]).prod() - 1),
                                "sharpe": ps.get("sharpe"),
                                "avg_pos": float(gy["n_pos"].mean()),
                            }
                        )
                if cm == 1 and ex == HEAD_EXIT:
                    for sess in SESSIONS:
                        si = is_[is_["session"] == sess]
                        if len(si) < 5:
                            continue
                        rs = portfolio(si, panel, spy_ac, 1, HOLDOUT.tz_localize(None))
                        ss = port_summary(rs)
                        if not ss:
                            continue
                        reg.add(
                            rule=rule,
                            mode=mode,
                            exit=ex,
                            cost_mult=1,
                            subset=sess,
                            sharpe_d=ss["sharpe"] / np.sqrt(252),
                            n_obs=ss["n_days"],
                        )
                        port_rows.append(
                            {
                                "rule": rule,
                                "mode": mode,
                                "exit": ex,
                                "cost_mult": 1,
                                "split": "IS",
                                "subset": sess,
                                **ss,
                            }
                        )
                # ---- hold-out portfolio (reported only, not a trial)
                if cm == 1 and len(ho) >= 3:
                    rh = portfolio(ho, panel, spy_ac, 1, pd.Timestamp("2026-12-03"))
                    rh = rh[rh.index >= HOLDOUT.tz_localize(None)]
                    sh = port_summary(rh) if rh["ret"].notna().sum() >= 20 else {}
                    if sh:
                        port_rows.append(
                            {
                                "rule": rule,
                                "mode": mode,
                                "exit": ex,
                                "cost_mult": 1,
                                "split": "HO",
                                "subset": "all",
                                **sh,
                            }
                        )
    evt = pd.DataFrame(ev_rows)
    prt = pd.DataFrame(port_rows)
    yrs = pd.DataFrame(year_rows)
    regd = pd.DataFrame(reg.rows)
    for nm, df in [
        ("event_stats", evt),
        ("portfolio_stats", prt),
        ("portfolio_by_year", yrs),
        ("config_registry", regd),
    ]:
        df.to_parquet(os.path.join(RES, f"latency_{nm}.parquet"), index=False)
        df.to_csv(os.path.join(RES, f"latency_{nm}.csv"), index=False)
    # ---- deflated Sharpe for the pre-registered headline config
    head = prt[
        (prt["rule"] == "r_primary")
        & (prt["mode"] == HEAD_ENTRY)
        & (prt["exit"] == HEAD_EXIT)
        & (prt["cost_mult"] == 1)
        & (prt["split"] == "IS")
        & (prt["subset"] == "all")
    ]
    dsr = {}
    if len(head):
        h = head.iloc[0]
        p, sr0 = deflated_sharpe(
            h["sharpe"] / np.sqrt(252),
            regd["sharpe_d"].values,
            int(h["n_days"]),
            h["skew"],
            h["kurt"],
        )
        best = regd.loc[regd["sharpe_d"].idxmax()]
        bp, _ = deflated_sharpe(
            best["sharpe_d"], regd["sharpe_d"].values, int(best["n_obs"]), 0.0, 3.0
        )
        dsr = {
            "n_trials": int(len(regd)),
            "headline_sharpe_ann": float(h["sharpe"]),
            "sr0_ann": sr0 * np.sqrt(252),
            "dsr_headline": p,
            "best_trial": best.drop("sharpe_d").to_dict(),
            "best_sharpe_ann": float(best["sharpe_d"] * np.sqrt(252)),
            "dsr_best_normal": bp,
            "trial_sharpe_ann_std": float(regd["sharpe_d"].std() * np.sqrt(252)),
        }
        cm1 = regd[regd["cost_mult"] == 1]["sharpe_d"].values
        p1, s1 = deflated_sharpe(
            h["sharpe"] / np.sqrt(252), cm1, int(h["n_days"]), h["skew"], h["kurt"]
        )
        dsr.update(
            {
                "n_trials_cost1": int(len(cm1)),
                "sr0_ann_cost1": s1 * np.sqrt(252),
                "dsr_headline_cost1": p1,
            }
        )
    with open(os.path.join(RES, "latency_dsr.json"), "w") as fh:
        json.dump(dsr, fh, indent=2, default=str)
    print(json.dumps(dsr, indent=2, default=str))
    pd.DataFrame(cov_rows).to_csv(
        os.path.join(RES, "latency_rule_counts.csv"), index=False
    )
    car_path(ev, panel, ok_ids)


# ============================================================== CAR path
CAR_MIN = [0, 1, 2, 5, 10, 15, 30, 45, 60, 90, 120, 180, 240, 300, 390]


def _px_at(b: pd.DataFrame | None, t: pd.Timestamp) -> float:
    """Last close of bars that END at or before t (start <= t - 1min)."""
    if b is None or not len(b):
        return np.nan
    i = b["t"].searchsorted(t - pd.Timedelta(minutes=1), "right") - 1
    return float(b["c"].iloc[i]) if i >= 0 else np.nan


def _adj_px_at(b, t, d: dict, pos: dict) -> float:
    """Adjusted-units price (raw close x factor of the bar's trading day)."""
    if b is None or not len(b):
        return np.nan
    i = b["t"].searchsorted(t - pd.Timedelta(minutes=1), "right") - 1
    if i < 0:
        return np.nan
    k = pos.get(b["t"].iloc[i].tz_localize(None).normalize())
    return float(b["c"].iloc[i]) * d["factor"][k] if k is not None else np.nan


def car_path(ev: pd.DataFrame, panel: DailyPanel, ok_ids: set) -> None:
    from src.research.backtest_v2 import close_min, next_rth_open_idx

    er = rule_events(ev, "r_primary")
    er = er[er["event_id"].isin(ok_ids)]
    spy = panel.get("SPY")
    cal = panel.cal
    last_idx = int(cal.searchsorted(DATA_END, "right")) - 1
    out = []
    for day, g in er.groupby("acc_date"):
        mb = load_minute(day)
        if mb is None:
            continue
        mb = mb.sort_values(["sym", "t"])
        by = {s: x.reset_index(drop=True) for s, x in mb.groupby("sym")}
        sb = by.get("SPY")
        for r in g.itertuples(index=False):
            d = panel.get(r.ticker)
            b = by.get(r.ticker)
            if d is None or b is None:
                continue
            t0 = r.acceptance_dt
            j_prev = panel.td_before(day)
            day_start = t0.normalize() + pd.Timedelta(hours=4)
            bd = b[b["t"] >= day_start]
            sbd = sb[sb["t"] >= day_start] if sb is not None else None
            p0 = _px_at(bd, t0)
            s0 = _px_at(sbd, t0)
            f0_day = panel.pos.get(day, None)
            if not np.isfinite(p0) or not np.isfinite(s0) or f0_day is None:
                # consistent baseline for both legs: prior regular close
                p0, f0 = d["rc"][j_prev], d["factor"][j_prev]
                s0, sf0 = spy["rc"][j_prev], spy["factor"][j_prev]
            else:
                f0, sf0 = d["factor"][f0_day], spy["factor"][f0_day]
            if not (np.isfinite(p0) and np.isfinite(s0)):
                continue
            rec = {
                "event_id": r.event_id,
                "session": r.session,
                "is_holdout": t0 >= HOLDOUT,
            }
            e, se = p0 * f0, s0 * sf0
            for m in CAR_MIN:
                tm = t0 + pd.Timedelta(minutes=m)
                p = _adj_px_at(bd, tm, d, panel.pos)
                s = _adj_px_at(sbd, tm, spy, panel.pos)
                p = e if not np.isfinite(p) else p
                s = se if not np.isfinite(s) else s
                rec[f"m{m}"] = (p / e - 1) - (s / se - 1)
            j1 = next_rth_open_idx(t0, cal)
            # first close strictly after acceptance (early closes respected)
            jc = (
                panel.pos[day]
                if (day in panel.pos and t0.hour * 60 + t0.minute < close_min(day))
                else j1
            )
            if jc + 21 > last_idx or j1 > last_idx:
                continue
            rec["next_open"] = (d["ao"][j1] / e - 1) - (spy["ao"][j1] / se - 1)
            for k in range(1, 22):
                j = jc + k - 1
                rec[f"day{k}"] = (d["ac"][j] / e - 1) - (spy["ac"][j] / se - 1)
            out.append(rec)
    car = pd.DataFrame(out)
    car.to_parquet(os.path.join(RES, "latency_car_events.parquet"), index=False)
    cols = [
        c
        for c in car.columns
        if c.startswith("m") or c == "next_open" or c.startswith("day")
    ]
    rows = []
    for (ho, sess), g in car.groupby(["is_holdout", "session"]):
        rows.append(
            {
                "split": "HO" if ho else "IS",
                "session": sess,
                "n": len(g),
                **{c: g[c].mean() * 1e4 for c in cols},
            }
        )
    for ho, g in car.groupby("is_holdout"):
        rows.append(
            {
                "split": "HO" if ho else "IS",
                "session": "all",
                "n": len(g),
                **{c: g[c].mean() * 1e4 for c in cols},
            }
        )
    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(RES, "latency_car_path.csv"), index=False)
    tab.to_parquet(os.path.join(RES, "latency_car_path.parquet"), index=False)
    print(
        tab[
            [
                "split",
                "session",
                "n",
                "m0",
                "m5",
                "m60",
                "m390",
                "next_open",
                "day1",
                "day5",
                "day21",
            ]
        ]
        .round(1)
        .to_string()
    )


if __name__ == "__main__":
    {"trades": stage_trades, "analyze": stage_analyze}[sys.argv[1]]()

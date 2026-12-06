"""Schedule 13D intraday study (``docs/PREREG_13D.md``): trades, placebo, analysis.

    python scripts/research/13d/run_13d_study.py trades    # stage A (D13 parquet)
    python scripts/research/13d/run_13d_study.py analyze   # stage B (results/13d)
    python scripts/research/13d/run_13d_study.py all

Stage A (per F0/F4 event, minute bars from the 13D store, no network):
  every grid entry x exit (4 x 6) -> ``D13/trades_13d.parquet``; entry fills ->
  ``D13/fills_13d.parquet``; reaction path -> ``D13/reaction_13d.parquet``;
  placebo trades (primary config) -> ``D13/placebo_trades_13d.parquet``.
Stage B: primary (6), placebo, grid (144), reaction path, portfolio, bootstrap,
  Holm, DSR, capacity, by year / session / RTH-only, costs x2/x3 ->
  ``results/13d/{primary,grid,reaction_path,placebo,by_year}.csv`` and
  ``results/13d/tables.md`` (evidence tables, gate table, mechanical verdict).

Conventions mirror ``scripts/research/run_latency_study.py``: net = gross -
cost_mult * (c_in + c_out), c_out = RTH 7 bps (exits are daily-bar / RTH), excess =
net - SPY total return entry->exit (SPY minute VWAP over the fill window), t_cl
clusters = entry_idx // 5, factor-jump guard |log(f_exit / f_entry)| <= 10 %.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.research import bars13d  # noqa: E402
from src.research import study_13d as S  # noqa: E402
from src.research.backtest_v2 import (  # noqa: E402
    RTH_COST,
    perf_stats,
    rth_remainder,
    simulate_portfolio,
)
from src.research.bars import load_minute  # noqa: E402
from src.research.hyp_engine import dsr_prob  # noqa: E402

ET = "America/New_York"
D13 = Path(bars13d.D13_DIR)
RES = ROOT / "results" / "13d"
EVENTS = D13 / "events_13d.parquet"
PLACEBO = D13 / "placebo_dates_13d.parquet"
TRADES = D13 / "trades_13d.parquet"
FILLS = D13 / "fills_13d.parquet"
REACT = D13 / "reaction_13d.parquet"
PTRADES = D13 / "placebo_trades_13d.parquet"
DATA_END = pd.Timestamp("2026-12-03")
HOLDOUT = pd.Timestamp("2022-01-01")
COST_MULTS = (1, 2, 3)
SESSIONS = ("pre", "rth", "ah", "night")
N_PRIOR = 1652
N_DSR = N_PRIOR + 144 + 6
SIGMA_TRIAL = 0.28
BOOK = 100_000.0


# ============================================================== stage A
def _by_sym(day) -> dict:
    mb = load_minute(day)
    if mb is None or not len(mb):
        return {}
    mb = mb.sort_values(["sym", "t"])
    return {s: x.reset_index(drop=True) for s, x in mb.groupby("sym")}


class Ctx:
    def __init__(self):
        self.panel = bars13d.panel()
        self.cal = self.panel.cal
        self.pos = self.panel.pos
        self.last_idx = int(self.cal.searchsorted(DATA_END, "right")) - 1
        self.spy = self.panel.get("SPY")
        self._ff: dict[str, np.ndarray] = {}

    def ff(self, sym: str) -> np.ndarray:
        if sym not in self._ff:
            self._ff[sym] = pd.Series(self.panel.get(sym)["factor"]).ffill().to_numpy()
        return self._ff[sym]


def trade_rows(c: Ctx, key: dict, t_acc, sym, bars, spy_b, entries, exits):
    """Fill + trade rows for one (event or placebo) time."""
    d = c.panel.get(sym)
    fills, rows = [], []
    if d is None:
        for mode in entries:
            fills.append({**key, "entry": mode, "filled": False, "kind": "no_daily"})
        return fills, rows
    beta = c.panel.beta_before(sym, t_acc.tz_localize(None).normalize(), c.spy)
    for mode in entries:
        f = S.entry(mode, t_acc, bars, d, c.cal, c.pos)
        ok = f is not None and np.isfinite(d["factor"][f.day_idx])
        fills.append(
            {**key, "entry": mode, "filled": ok, "kind": f.kind if ok else None}
        )
        if not ok:
            continue
        spy_e = S.spy_entry_adj(f, spy_b, c.spy, c.pos)
        e_adj = f.price * d["factor"][f.day_idx]
        rem = rth_remainder(bars, f) if f.kind == "rth" else (None, None)
        wd = S.window_dollars(bars, f)
        for ex in exits:
            res = S.exit_trade(ex, f, d, c.last_idx, rem)
            if res is None:
                continue
            x_idx, x_adj, why = res
            rows.append(
                {
                    **key,
                    "ticker": sym,
                    "entry": mode,
                    "exit": ex,
                    "entry_idx": f.day_idx,
                    "entry_ts": f.ts,
                    "exit_idx": x_idx,
                    "e_adj": e_adj,
                    "x_adj": x_adj,
                    "gross": x_adj / e_adj - 1,
                    "spy_ret": c.spy["ac"][x_idx] / spy_e - 1,
                    "beta": beta,
                    "c_in": f.cost,
                    "c_out": RTH_COST,
                    "kind": f.kind,
                    "after_close": f.after_close,
                    "exit_reason": why,
                    "guard_ok": S.factor_guard_ok(c.ff(sym), f.day_idx, x_idx),
                    "win_dollars": wd,
                }
            )
    return fills, rows


def stage_trades() -> None:
    c = Ctx()
    ev = pd.read_parquet(EVENTS)
    ev = ev[ev["F0"] | ev["F4"]].sort_values("acceptance_dt")
    fills, rows, react = [], [], []
    t0 = time.time()
    days = ev["acceptance_dt"].dt.tz_localize(None).dt.normalize()
    for n, (day, g) in enumerate(ev.groupby(days)):
        by = _by_sym(day) if day in c.pos else {}
        spy_b = by.get("SPY")
        for r in g.itertuples(index=False):
            bars = by.get(r.ticker)
            key = {"accession": r.accession}
            f, t = trade_rows(
                c, key, r.acceptance_dt, r.ticker, bars, spy_b, S.ENTRIES, S.EXITS
            )
            for x in f:
                x["has_minute"] = bars is not None and len(bars) > 0
            fills += f
            rows += t
            d = c.panel.get(r.ticker)
            rp = (
                None
                if d is None
                else S.reaction_path(
                    r.acceptance_dt, bars, spy_b, d, c.spy, c.cal, c.pos, c.last_idx
                )
            )
            if rp is not None:
                react.append({"accession": r.accession, **rp})
        if n % 200 == 0:
            print(f"event day {n} rows={len(rows)} {time.time() - t0:.0f}s", flush=True)
    pd.DataFrame(rows).to_parquet(TRADES, index=False)
    pd.DataFrame(fills).to_parquet(FILLS, index=False)
    pd.DataFrame(react).to_parquet(REACT, index=False)
    print(f"trades {len(rows)}  fills {len(fills)}  reaction {len(react)}", flush=True)

    pl = pd.read_parquet(PLACEBO)
    prow, pfill = [], []
    for n, (day, g) in enumerate(pl.groupby("placebo_day")):
        by = _by_sym(day)
        spy_b = by.get("SPY")
        for r in g.itertuples(index=False):
            key = {"accession": r.accession, "draw": r.draw}
            f, t = trade_rows(
                c,
                key,
                r.placebo_ts,
                r.ticker,
                by.get(r.ticker),
                spy_b,
                (S.PRIMARY_ENTRY,),
                (S.PRIMARY_EXIT,),
            )
            pfill += f
            prow += t
        if n % 500 == 0:
            print(
                f"placebo day {n} rows={len(prow)} {time.time() - t0:.0f}s", flush=True
            )
    pt = pd.DataFrame(prow)
    pt.to_parquet(PTRADES, index=False)
    pd.DataFrame(pfill).to_parquet(D13 / "placebo_fills_13d.parquet", index=False)
    print(f"placebo trades {len(pt)} of {len(pl)} draws", flush=True)


# ============================================================== stage B helpers
def with_net(t: pd.DataFrame, cm: float = 1.0) -> pd.DataFrame:
    t = t.copy()
    t["net"] = t["gross"] - cm * (t["c_in"] + t["c_out"])
    t["net_ex"] = t["net"] - t["spy_ret"]
    t["gross_ex"] = t["gross"] - t["spy_ret"]
    t["block"] = S.blocks_of(t["entry_idx"])
    return t


def ev_block(t: pd.DataFrame, n_events: int, n_filled: int) -> dict:
    """Event-level stats of net excess (t already has net columns)."""
    m, tcl, g = S.cluster_t(t["net_ex"], t["block"])
    n = len(t)
    return {
        "n_events": n_events,
        "n_filled": n_filled,
        "fill_rate": n_filled / n_events if n_events else np.nan,
        "n_trades": n,
        "gross_bps": t["gross"].mean() * 1e4 if n else np.nan,
        "gross_ex_bps": t["gross_ex"].mean() * 1e4 if n else np.nan,
        "net_bps": t["net"].mean() * 1e4 if n else np.nan,
        "net_ex_bps": m * 1e4 if n else np.nan,
        "net_ex_median_bps": t["net_ex"].median() * 1e4 if n else np.nan,
        "net_ex_sd_bps": t["net_ex"].std(ddof=1) * 1e4 if n > 1 else np.nan,
        "hit": float((t["net_ex"] > 0).mean()) if n else np.nan,
        "t_cl": tcl,
        "n_clusters": g,
        "p_one": S.p_one_sided(tcl, g),
    }


def portfolio(c: Ctx, t: pd.DataFrame, cm: float, lo=None, hi=DATA_END) -> pd.DataFrame:
    if not len(t):
        return pd.DataFrame()
    t = t.assign(sym=t["ticker"], c_in=t["c_in"] * cm, c_out=t["c_out"] * cm)
    res = simulate_portfolio(
        t,
        len(c.cal),
        c.spy["ac"],
        slot=0.10,
        gross_cap=1.0,
        ac_lookup=lambda s: c.panel.get(s)["ac"],
    )
    res.index = c.cal
    m = res.index <= hi
    if lo is not None:
        m &= res.index >= lo
    return res[m]


def port_summary(res: pd.DataFrame, n_trades: int) -> dict:
    if not len(res):
        return {}
    s = perf_stats(res["ret"])
    if not s:
        return {}
    sh = perf_stats(res["ret_hedged"])
    act = res.dropna(subset=["ret"])
    return {
        "cagr": s["cagr"],
        "vol": s["vol"],
        "sharpe": s["sharpe"],
        "sharpe_hedged": sh.get("sharpe"),
        "maxdd": s["maxdd"],
        "avg_pos": float(act["n_pos"].mean()),
        "trades_per_month": n_trades / (len(act) / 21.0) if len(act) else np.nan,
        "n_days": s["n_days"],
    }


def fmt(x, nd=1, pct=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "–"
    if isinstance(x, (bool, np.bool_)):
        return "PASS" if x else "fail"
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    return f"{x * 100:.{nd}f}%" if pct else f"{x:.{nd}f}"


def md(df: pd.DataFrame, cols: list[str], fmts: dict | None = None) -> str:
    fmts = fmts or {}
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for col in cols:
            v = r[col]
            f = fmts.get(col)
            cells.append(f(v) if f else (fmt(v) if not isinstance(v, str) else v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


# ============================================================== stage B
def stage_analyze() -> None:
    RES.mkdir(parents=True, exist_ok=True)
    c = Ctx()
    ev = pd.read_parquet(EVENTS)
    ev = ev[ev["F0"] | ev["F4"]].copy()
    ev["acc_naive"] = ev["acceptance_dt"].dt.tz_localize(None)
    ev["is_ho"] = ev["acc_naive"] >= HOLDOUT
    ev["year"] = ev["acc_naive"].dt.year
    meta = ev.set_index("accession")[["session", "is_ho", "year", "acc_naive"]]
    tr_all = pd.read_parquet(TRADES).join(meta, on="accession")
    fills = pd.read_parquet(FILLS).join(meta, on="accession")
    react = pd.read_parquet(REACT).join(meta, on="accession")
    ptr = pd.read_parquet(PTRADES)
    n_guard = int((~tr_all["guard_ok"]).sum())
    guard_ev = tr_all.loc[~tr_all["guard_ok"], "accession"].nunique()
    tr = tr_all[tr_all["guard_ok"]].copy()
    ptr_ok = ptr[ptr["guard_ok"]] if len(ptr) else ptr
    hyp_ids = {h: set(ev.loc[ev[h], "accession"]) for h in S.HYPS}
    notes: list[str] = []

    # ---------------- primary
    prim_rows, gates, ports, caps, boots = [], {}, [], [], {}
    fl_p = fills[fills["entry"] == S.PRIMARY_ENTRY]
    tp = tr[(tr["entry"] == S.PRIMARY_ENTRY) & (tr["exit"] == S.PRIMARY_EXIT)]
    tr_p_all = tr_all[
        (tr_all["entry"] == S.PRIMARY_ENTRY) & (tr_all["exit"] == S.PRIMARY_EXIT)
    ]
    for h in S.HYPS:
        ids = hyp_ids[h]
        e_h = ev[ev["accession"].isin(ids)]
        f_h = fl_p[fl_p["accession"].isin(ids)]
        t_h = tp[tp["accession"].isin(ids)]
        subsets = [
            ("train", ~e_h["is_ho"], ~f_h["is_ho"], ~t_h["is_ho"]),
            ("holdout", e_h["is_ho"], f_h["is_ho"], t_h["is_ho"]),
            ("full", e_h["is_ho"] | True, f_h["is_ho"] | True, t_h["is_ho"] | True),
        ]
        for cm in COST_MULTS:
            tn = with_net(t_h, cm)
            for lab, me, mf, mt in subsets:
                row = {"hyp": h, "subset": lab, "cost_mult": cm}
                row.update(
                    ev_block(tn[mt.values], int(me.sum()), int(f_h[mf]["filled"].sum()))
                )
                prim_rows.append(row)
        tn = with_net(t_h, 1)
        for s in SESSIONS:
            row = {"hyp": h, "subset": f"session_{s}", "cost_mult": 1}
            row.update(
                ev_block(
                    tn[t_h["session"].values == s],
                    int((e_h["session"] == s).sum()),
                    int(f_h[f_h["session"] == s]["filled"].sum()),
                )
            )
            prim_rows.append(row)
        rth = tn[tn["kind"] == "rth"]
        row = {"hyp": h, "subset": "rth_fills_only", "cost_mult": 1}
        row.update(
            ev_block(
                rth,
                len(e_h),
                int((f_h["filled"] & (f_h["kind"] == "rth")).sum()),
            )
        )
        prim_rows.append(row)
        # bootstrap
        b_full = S.block_bootstrap_ci(tn["net_ex"], tn["block"])
        ho = tn[tn["is_ho"]]
        b_ho = S.block_bootstrap_ci(ho["net_ex"], ho["block"])
        boots[h] = (b_full, b_ho)
        # portfolio (primary, cost x1): full, train, holdout
        for lab, sub, lo, hi in [
            ("full", t_h, None, DATA_END),
            ("train", t_h[~t_h["is_ho"]], None, HOLDOUT - pd.Timedelta(days=1)),
            ("holdout", t_h[t_h["is_ho"]], HOLDOUT, DATA_END),
        ]:
            ps = port_summary(portfolio(c, sub, 1, lo, hi), len(sub))
            ports.append({"hyp": h, "subset": lab, "n_trades": len(sub), **ps})
        # capacity
        wd = t_h["win_dollars"].dropna()
        wd = wd[wd > 0]
        caps.append(
            {
                "hyp": h,
                "n": len(wd),
                "median_win_dollars": float(wd.median()) if len(wd) else np.nan,
                "p25_win_dollars": float(wd.quantile(0.25)) if len(wd) else np.nan,
                "part_10k_at_median": 0.10 * BOOK / wd.median() if len(wd) else np.nan,
                "part_100k_at_median": BOOK / wd.median() if len(wd) else np.nan,
                "share_10k_le_10pct": (
                    float((0.10 * BOOK <= 0.10 * wd).mean()) if len(wd) else np.nan
                ),
                "share_100k_le_10pct": (
                    float((BOOK <= 0.10 * wd).mean()) if len(wd) else np.nan
                ),
            }
        )
        # factor-guard drops of the primary
        dropped = tr_p_all[tr_p_all["accession"].isin(ids) & ~tr_p_all["guard_ok"]]
        gates[h] = {"guard_dropped": len(dropped)}
    prim = pd.DataFrame(prim_rows)
    ho1 = prim[(prim["subset"] == "holdout") & (prim["cost_mult"] == 1)]
    holm6 = dict(zip(ho1["hyp"], S.holm(ho1["p_one"].values)))
    prim["holm_p"] = [
        holm6[h] if (s == "holdout" and cm == 1) else np.nan
        for h, s, cm in zip(prim["hyp"], prim["subset"], prim["cost_mult"])
    ]
    prim["boot_lo_bps"] = np.nan
    prim["boot_hi_bps"] = np.nan
    for h, (bf, bh) in boots.items():
        for lab, b in (("full", bf), ("holdout", bh)):
            m = (prim["hyp"] == h) & (prim["subset"] == lab) & (prim["cost_mult"] == 1)
            prim.loc[m, "boot_lo_bps"] = b[0] * 1e4
            prim.loc[m, "boot_hi_bps"] = b[1] * 1e4
    prim.to_csv(RES / "primary.csv", index=False, float_format="%.6g")
    ports = pd.DataFrame(ports)
    caps = pd.DataFrame(caps)

    # ---------------- placebo (primary config, cost x1)
    pl_dates = pd.read_parquet(PLACEBO)
    pl_rows, p95 = [], {}
    pn = with_net(ptr_ok, 1) if len(ptr_ok) else ptr_ok
    for h in S.HYPS:
        ids = hyp_ids[h]
        means = []
        for k in range(1, S.N_PLACEBO + 1):
            dk = pl_dates[(pl_dates["draw"] == k) & pl_dates["accession"].isin(ids)]
            tk = pn[(pn["draw"] == k) & pn["accession"].isin(ids)] if len(pn) else pn
            mk = tk["net_ex"].mean() if len(tk) else np.nan
            means.append(mk)
            pl_rows.append(
                {
                    "hyp": h,
                    "draw": k,
                    "n_placebo_events": len(dk),
                    "n_trades": len(tk),
                    "fill_rate": len(tk) / len(dk) if len(dk) else np.nan,
                    "net_ex_bps": mk * 1e4,
                }
            )
        arr = np.array(means, float)
        p95[h] = float(np.nanpercentile(arr, 95)) if np.isfinite(arr).any() else np.nan
    plc = pd.DataFrame(pl_rows)
    plc["p95_bps"] = plc["hyp"].map(p95) * 1e4
    plc.to_csv(RES / "placebo.csv", index=False, float_format="%.6g")

    # ---------------- grid (144)
    grid_rows, grid_ports = [], {}
    for h in S.HYPS:
        ids = hyp_ids[h]
        n_ev = len(ids)
        for en in S.ENTRIES:
            f_he = fills[(fills["entry"] == en) & fills["accession"].isin(ids)]
            n_f = int(f_he["filled"].sum())
            for ex in S.EXITS:
                t = tr[
                    (tr["entry"] == en) & (tr["exit"] == ex) & tr["accession"].isin(ids)
                ]
                tn = with_net(t, 1)
                row = {"hyp": h, "entry": en, "exit": ex, "n_events": n_ev}
                row["fill_rate"] = n_f / n_ev if n_ev else np.nan
                for lab, sub in (
                    ("train", tn[~tn["is_ho"]]),
                    ("holdout", tn[tn["is_ho"]]),
                    ("full", tn),
                ):
                    m, tcl, g = S.cluster_t(sub["net_ex"], sub["block"])
                    row[f"{lab}_n"] = len(sub)
                    row[f"{lab}_net_ex_bps"] = m * 1e4
                    row[f"{lab}_t_cl"] = tcl
                    if lab == "holdout":
                        row["holdout_p_one"] = S.p_one_sided(tcl, g)
                res = portfolio(c, t, 1)
                ps = port_summary(res, len(t))
                row.update({f"port_{k}": v for k, v in ps.items()})
                grid_ports[(h, en, ex)] = (
                    res["ret"] if len(res) else pd.Series(dtype=float)
                )
                grid_rows.append(row)
    grid = pd.DataFrame(grid_rows)
    grid["holm_p_144"] = S.holm(grid["holdout_p_one"].values)
    grid["primary"] = (grid["entry"] == S.PRIMARY_ENTRY) & (
        grid["exit"] == S.PRIMARY_EXIT
    )
    best = (
        grid.loc[grid["port_sharpe"].idxmax()]
        if grid["port_sharpe"].notna().any()
        else None
    )
    dsr_best = np.nan
    if best is not None:
        dsr_best = dsr_prob(
            grid_ports[(best["hyp"], best["entry"], best["exit"])], N_DSR, SIGMA_TRIAL
        )
    grid.to_csv(RES / "grid.csv", index=False, float_format="%.6g")

    # ---------------- reaction path
    hz = (
        [f"m{m}" for m in S.REACTION_MIN]
        + ["same_close", "next_open"]
        + [f"day{k}" for k in range(1, 6)]
    )
    rp_rows = []
    for h in S.HYPS:
        rh = react[react["accession"].isin(hyp_ids[h])]
        for s in ("all",) + SESSIONS:
            g = rh if s == "all" else rh[rh["session"] == s]
            for z in hz:
                rr, ee = g[f"raw_{z}"].dropna(), g[f"ex_{z}"].dropna()
                rp_rows.append(
                    {
                        "hyp": h,
                        "session": s,
                        "horizon": z,
                        "n": len(ee),
                        "raw_mean_bps": rr.mean() * 1e4,
                        "raw_median_bps": rr.median() * 1e4,
                        "ex_mean_bps": ee.mean() * 1e4,
                        "ex_median_bps": ee.median() * 1e4,
                    }
                )
    rpt = pd.DataFrame(rp_rows)
    rpt.to_csv(RES / "reaction_path.csv", index=False, float_format="%.6g")

    # ---------------- by year (primary, cost x1)
    yr_rows = []
    for h in S.HYPS:
        ids = hyp_ids[h]
        tn = with_net(tp[tp["accession"].isin(ids)], 1)
        res = portfolio(c, tp[tp["accession"].isin(ids)], 1)
        pr = res["ret"].dropna() if len(res) else pd.Series(dtype=float)
        e_h = ev[ev["accession"].isin(ids)]
        f_h = fl_p[fl_p["accession"].isin(ids)]
        for y in sorted(e_h["year"].unique()):
            sub = tn[tn["year"] == y]
            m, tcl, g = S.cluster_t(sub["net_ex"], sub["block"])
            py = pr[pr.index.year == y]
            yr_rows.append(
                {
                    "hyp": h,
                    "year": int(y),
                    "n_events": int((e_h["year"] == y).sum()),
                    "n_filled": int(f_h[f_h["year"] == y]["filled"].sum()),
                    "n_trades": len(sub),
                    "net_ex_bps": m * 1e4,
                    "t_cl": tcl,
                    "hit": float((sub["net_ex"] > 0).mean()) if len(sub) else np.nan,
                    "port_ret": float((1 + py).prod() - 1) if len(py) else np.nan,
                }
            )
    yrs = pd.DataFrame(yr_rows)
    yrs.to_csv(RES / "by_year.csv", index=False, float_format="%.6g")

    # ---------------- gates + verdict
    def P(h, subset, cm=1):
        r = prim[
            (prim["hyp"] == h) & (prim["subset"] == subset) & (prim["cost_mult"] == cm)
        ]
        return r.iloc[0]

    gate_rows = []
    for h in S.HYPS:
        tr_, ho_, fu_, fu2 = (
            P(h, "train"),
            P(h, "holdout"),
            P(h, "full"),
            P(h, "full", 2),
        )
        g1 = bool(tr_["net_ex_bps"] > 0 and tr_["t_cl"] >= 2.0)
        g2 = bool(ho_["net_ex_bps"] > 0 and holm6[h] < 0.05)
        g3 = bool(ho_["n_trades"] >= 40)
        g4 = bool(fu_["boot_lo_bps"] > 0 and fu2["net_ex_bps"] > 0)
        g5 = bool(np.isfinite(p95[h]) and fu_["net_ex_bps"] > p95[h] * 1e4)
        g6 = bool(fu_["fill_rate"] >= 0.40)
        gs = {"G1": g1, "G2": g2, "G3": g3, "G4": g4, "G5": g5, "G6": g6}
        failed = {k for k, v in gs.items() if not v}
        go = not failed
        inconcl = (
            g1
            and ho_["net_ex_bps"] > 0
            and bool(failed)
            and (failed <= {"G2", "G3"} or failed == {"G6"})
        )
        gate_rows.append(
            {
                "hyp": h,
                "n_events": int(fu_["n_events"]),
                "n_filled": int(fu_["n_filled"]),
                "fill_rate": fu_["fill_rate"],
                "n_trades": int(fu_["n_trades"]),
                "train_n": int(tr_["n_trades"]),
                "train_bps": tr_["net_ex_bps"],
                "train_t_cl": tr_["t_cl"],
                "ho_n": int(ho_["n_trades"]),
                "ho_bps": ho_["net_ex_bps"],
                "ho_p": ho_["p_one"],
                "ho_holm_p": holm6[h],
                "full_bps": fu_["net_ex_bps"],
                "boot_lo": fu_["boot_lo_bps"],
                "boot_hi": fu_["boot_hi_bps"],
                "full_x2_bps": fu2["net_ex_bps"],
                "placebo_p95": p95[h] * 1e4,
                **gs,
                "status": "GO" if go else ("INCONCLUSIVE" if inconcl else "NO-GO"),
                "failed": ",".join(sorted(failed)) or "none",
            }
        )
    gt = pd.DataFrame(gate_rows)
    if (gt["status"] == "GO").any():
        verdict = "GO"
    elif (gt["status"] == "INCONCLUSIVE").any():
        verdict = "INCONCLUSIVE"
    else:
        verdict = "NO-GO"

    # ---------------- tables.md
    write_tables(
        ev, prim, gt, verdict, plc, p95, grid, best, dsr_best, rpt, ports, caps, yrs,
        fills, n_guard, guard_ev, tr_all, ptr, pl_dates, notes,
    )  # fmt: skip
    print(gt.to_string())
    print("VERDICT", verdict)


def write_tables(
    ev, prim, gt, verdict, plc, p95, grid, best, dsr_best, rpt, ports, caps, yrs,
    fills, n_guard, guard_ev, tr_all, ptr, pl_dates, notes,
) -> None:  # fmt: skip
    b1 = lambda x: fmt(x, 1)  # noqa: E731
    b2 = lambda x: fmt(x, 2)  # noqa: E731
    b3 = lambda x: fmt(x, 3)  # noqa: E731
    pc = lambda x: fmt(x, 0, pct=True)  # noqa: E731
    L = [
        "# Schedule 13D intraday study: evidence tables",
        "",
        "Generated by `scripts/research/13d/run_13d_study.py analyze` per",
        "`docs/PREREG_13D.md`. Primary config: entry `d5_pskip`, exit OCO +/-5 % / 5d,",
        "costs 7 bps RTH / 25 bps extended hours per side (exit RTH). Metric: net",
        "excess return vs SPY TR, event level; `t_cl` clusters = 5-trading-day blocks",
        "of entry days; one-sided p from t(G-1). bps throughout.",
        "",
        f"Events (F0 or F4): {len(ev)}; train < 2022-01-01 <= holdout. Factor-jump",
        f"guard dropped {n_guard} of {len(tr_all)} grid trade rows ({guard_ev} events).",
        "",
        f"## Mechanical verdict: **{verdict}**",
        "",
        "## Gate table (primary config)",
        "",
    ]
    gcols = [
        "hyp", "n_events", "n_filled", "fill_rate", "train_n", "train_bps",
        "train_t_cl", "ho_n", "ho_bps", "ho_p", "ho_holm_p", "boot_lo", "boot_hi",
        "full_bps", "full_x2_bps", "placebo_p95",
        "G1", "G2", "G3", "G4", "G5", "G6", "status",
    ]  # fmt: skip
    L.append(
        md(
            gt,
            gcols,
            {
                "fill_rate": pc,
                "train_bps": b1,
                "train_t_cl": b2,
                "ho_bps": b1,
                "ho_p": b3,
                "ho_holm_p": b3,
                "boot_lo": b1,
                "boot_hi": b1,
                "full_bps": b1,
                "full_x2_bps": b1,
                "placebo_p95": b1,
            },
        )
    )
    L += [
        "",
        "G1 train mean > 0 & t_cl >= 2; G2 holdout mean > 0 & Holm(6) p < 0.05; "
        "G3 >= 40 holdout trades; G4 full bootstrap 95 % CI > 0 & full mean at x2 "
        "costs > 0; G5 full mean > 95th pct of 20 placebo draw means; G6 fill rate "
        ">= 40 %. `boot_*` = full-sample CI (weekly blocks, 10k, seed 13).",
        "",
        "## Primary: train / holdout / full, gross vs net, costs x1/x2/x3",
        "",
    ]
    p = prim[prim["subset"].isin(["train", "holdout", "full"])]
    L.append(
        md(
            p,
            [
                "hyp",
                "subset",
                "cost_mult",
                "n_events",
                "n_filled",
                "fill_rate",
                "n_trades",
                "gross_bps",
                "gross_ex_bps",
                "net_bps",
                "net_ex_bps",
                "net_ex_median_bps",
                "net_ex_sd_bps",
                "hit",
                "t_cl",
                "p_one",
                "boot_lo_bps",
                "boot_hi_bps",
            ],  # fmt: skip
            {
                "fill_rate": pc,
                "hit": pc,
                "t_cl": b2,
                "p_one": b3,
                "cost_mult": lambda x: str(int(x)),
            },
        )
    )
    L += ["", "## Primary by session and RTH-only fills (full sample, x1)", ""]
    p = prim[
        prim["subset"].str.startswith("session_") | (prim["subset"] == "rth_fills_only")
    ]
    L.append(
        md(
            p,
            [
                "hyp",
                "subset",
                "n_events",
                "n_filled",
                "fill_rate",
                "n_trades",
                "gross_ex_bps",
                "net_ex_bps",
                "net_ex_median_bps",
                "hit",
                "t_cl",
            ],  # fmt: skip
            {"fill_rate": pc, "hit": pc, "t_cl": b2},
        )
    )
    L += [
        "",
        "`rth_fills_only`: trades whose d5 window lies fully inside RTH (the only part "
        "tradeable on Alpaca's IEX feed live); fill rate relative to all events.",
        "",
        "## Holdout bootstrap CI (primary, x1)",
        "",
    ]
    p = prim[(prim["subset"] == "holdout") & (prim["cost_mult"] == 1)]
    L.append(
        md(
            p,
            ["hyp", "n_trades", "net_ex_bps", "boot_lo_bps", "boot_hi_bps", "holm_p"],
            {"holm_p": b3},
        )
    )
    L += ["", "## Placebo (G5; primary config, x1)", ""]
    ps = (
        plc.groupby("hyp")
        .agg(
            placebo_events=("n_placebo_events", "mean"),
            placebo_trades=("n_trades", "mean"),
            fill_rate=("fill_rate", "mean"),
            mean_bps=("net_ex_bps", "mean"),
            min_bps=("net_ex_bps", "min"),
            max_bps=("net_ex_bps", "max"),
        )
        .reset_index()
    )
    ps["p95_bps"] = ps["hyp"].map(p95) * 1e4
    ps["actual_full_bps"] = ps["hyp"].map(gt.set_index("hyp")["full_bps"])
    L.append(md(ps, list(ps.columns), {"fill_rate": pc}))
    short = ev["accession"].map(pl_dates.groupby("accession").size()).fillna(0)
    L += [
        "",
        f"Placebo dates: {len(pl_dates)} draws for {len(ev)} events; "
        f"{int((short < 20).sum())} events have < 20 eligible dates "
        f"({int((short == 0).sum())} none: delisted / no liquid session outside the "
        "+/-21-session exclusion zones). Per-draw columns are means over the 20 draws.",
        "",
        "## Reaction path (descriptive; mean SPY-excess, bps; N)",
        "",
    ]
    hz = ["m1", "m5", "m10", "m30", "m60", "same_close", "next_open", "day1", "day5"]
    for h in ("F0", "F1"):
        sub = rpt[rpt["hyp"] == h]
        pv = sub.pivot_table(index="session", columns="horizon", values="ex_mean_bps")
        nn = sub.pivot_table(index="session", columns="horizon", values="n")
        pv = pv.reindex(["all", "pre", "rth", "ah", "night"])[hz].reset_index()
        pv["N(m60)"] = pv["session"].map(nn["m60"]).astype("Int64").astype(str)
        L += [f"**{h}**", "", md(pv, list(pv.columns)), ""]
    L += [
        "p0 = close of the last 1-min bar of the acceptance day (04:00-20:00) ending at "
        "or before acceptance, else the prior regular close (both legs). Medians and "
        "raw returns for every F / session / horizon in `reaction_path.csv`.",
        "",
        "## Portfolio (primary, 10 % slot, gross <= 100 %, x1)",
        "",
    ]
    L.append(
        md(
            ports,
            [
                "hyp",
                "subset",
                "n_trades",
                "cagr",
                "vol",
                "sharpe",
                "sharpe_hedged",
                "maxdd",
                "avg_pos",
                "trades_per_month",
            ],  # fmt: skip
            {
                "cagr": lambda x: fmt(x, 1, True),
                "vol": lambda x: fmt(x, 1, True),
                "maxdd": lambda x: fmt(x, 1, True),
                "sharpe": b2,
                "sharpe_hedged": b2,
                "avg_pos": b2,
                "trades_per_month": b2,
            },
        )
    )
    L += ["", "## Capacity (primary fills; d5 window $-volume)", ""]
    L.append(
        md(
            caps,
            list(caps.columns),
            {
                "median_win_dollars": lambda x: fmt(x, 0),
                "p25_win_dollars": lambda x: fmt(x, 0),
                "part_10k_at_median": lambda x: fmt(x, 1, True),
                "part_100k_at_median": lambda x: fmt(x, 1, True),
                "share_10k_le_10pct": pc,
                "share_100k_le_10pct": pc,
            },
        )
    )
    L += [
        "",
        "Position $10k (10 % slot of a $100k book) and $100k vs the dollar volume "
        "traded in the 5-minute fill window.",
        "",
        "## Exploratory grid (144 configs; never gated)",
        "",
        f"{len(grid)} configs = 4 entries x 6 exits x 6 F. Holm over all 144 on holdout "
        f"one-sided p: min Holm p = {grid['holm_p_144'].min():.3f}; configs with Holm "
        f"p < 0.05: {int((grid['holm_p_144'] < 0.05).sum())}. Top 10 by full-sample "
        "portfolio Sharpe:",
        "",
    ]
    top = grid.sort_values("port_sharpe", ascending=False).head(10)
    L.append(
        md(
            top,
            [
                "hyp",
                "entry",
                "exit",
                "fill_rate",
                "full_n",
                "full_net_ex_bps",
                "full_t_cl",
                "holdout_n",
                "holdout_net_ex_bps",
                "holdout_p_one",
                "holm_p_144",
                "port_sharpe",
                "port_cagr",
            ],  # fmt: skip
            {
                "fill_rate": pc,
                "full_t_cl": b2,
                "holdout_p_one": b3,
                "holm_p_144": b3,
                "port_sharpe": b2,
                "port_cagr": lambda x: fmt(x, 1, True),
            },
        )
    )
    if best is not None:
        L += [
            "",
            f"Best grid portfolio: {best['hyp']} {best['entry']} {best['exit']}, "
            f"Sharpe {best['port_sharpe']:.2f} over {int(best['port_n_days'])} days; "
            f"Deflated Sharpe probability (N = {N_DSR} trials = {N_PRIOR} prior + 144 + "
            f"6, sigma_trial = {SIGMA_TRIAL}) = **{dsr_best:.3f}**.",
        ]
    L += ["", "## By year (primary, x1)", ""]
    L.append(
        md(
            yrs,
            list(yrs.columns),
            {
                "year": lambda x: str(int(x)),
                "t_cl": b2,
                "hit": pc,
                "port_ret": lambda x: fmt(x, 1, True),
            },
        )
    )
    fp = fills[fills["entry"] == S.PRIMARY_ENTRY]
    L += [
        "",
        "## Data notes",
        "",
        f"- Primary entry: {int(fp['filled'].sum())} of {len(fp)} F0/F4 events filled; "
        f"events without daily bars: {int((fp['kind'] == 'no_daily').sum())}; "
        f"events without any minute bar on the acceptance day: "
        f"{int((~fp['has_minute'].astype(bool)).sum())}.",
        f"- Placebo trades (primary): {len(ptr)} of {len(pl_dates)} draws filled with an "
        "exit inside the data.",
    ]
    L += [f"- {n}" for n in notes]
    L.append("")
    (RES / "tables.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "all"
    if cmd in ("trades", "all"):
        stage_trades()
    if cmd in ("analyze", "all"):
        stage_analyze()

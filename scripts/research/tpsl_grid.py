"""Take-profit x stop-loss grid study for the frozen trade set (RESEARCH ONLY).

Trade set = the frozen forward-test construction (docs/PREREGISTRATION.md): RTH-
accepted, liquid, CEO/CFO, cooldown-deduped filings; entry = VWAP of minute bars in
[ceil(acceptance + 5 min), +5 min); 7 bps per side; conservative daily-bar exits
(stop wins ties inside a bar, gaps through a level fill at the open); time exit at
the close of entry day + hold; net excess vs total-return SPY; factor guard. The
trade construction is copied from scripts/research/variant_b_expectations.py
(feat/variant-b) and reproduces variant A (895 trades, +64.0 bps, Sharpe 1.23) and
B (Sharpe 1.51) exactly.

Grid: TP in {2,3,4,5,7,10,none} x SL in {2,3,4,5,7,10,none} x hold {3,5,10} days
(5d primary). Stop-fill sensitivity for 5d finite stops: 'slip10' (stop fills
10 bps worse than the level / gap open) and 'low' (stop fills at the bar low).
In-sample (IS) = acceptance < 2026-05-23; 2026-05-23..2026-12-02 is the already-
burned hold-out (HO), reported separately and never used for selection.

    python scripts/research/tpsl_grid.py            # uses the trade cache if present
    python scripts/research/tpsl_grid.py --rebuild  # rebuild the trade cache

Writes results/tpsl_grid.md (the hand-written verdict block between the
'verdict' markers is preserved across reruns) and results/tpsl_grid_*.csv.
"""

from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
from src.research.backtest_v2 import (  # noqa: E402
    RTH_COST,
    WIN_MIN,
    close_min,
    deflated_sharpe,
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
CACHE = os.path.join(RD, "tpsl_grid_trades.parquet")
OUT_MD = os.path.join("results", "tpsl_grid.md")
OUT_CSV = os.path.join("results", "tpsl_grid_{}.csv")
HOLDOUT = pd.Timestamp("2026-05-23", tz=ET)
DATA_END = pd.Timestamp("2026-12-02")
PERIODS = [
    ("2016-2020", "2016-01-01", "2021-01-01"),
    ("2021-2023", "2021-01-01", "2024-01-01"),
    ("2024-2026", "2024-01-01", "2026-05-23"),
]
INF = math.inf
LEVELS = [0.02, 0.03, 0.04, 0.05, 0.07, 0.10, INF]
HOLDS = [3, 5, 10]
PRIMARY_HOLD = 5
SLIP = 0.0010
STOP_MODES = ("slip10", "minute", "low")
A_CFG = (0.05, 0.05, 5, "base")
B_CFG = (0.04, 0.04, 5, "base")
PLAIN = (INF, INF, 5, "base")
CAND = (0.04, 0.03)  # robustness-preferred candidate named in the verdict
N_PRIOR_TRIALS = 1470  # results/latency_config_registry.parquet
BOOT_B = 2000
BLOCK = 20  # mean block length (trading days) of the stationary bootstrap
SEED = 7
MARK_START, MARK_END = "<!-- verdict:start -->", "<!-- verdict:end -->"


# ------------------------------------------------------------------ helpers
def fmt_lv(x: float) -> str:
    return "none" if not np.isfinite(x) else f"{x * 100:g}"


def label(tp: float, sl: float, hold: int | None = None, mode: str = "base") -> str:
    s = f"+{fmt_lv(tp)}/-{fmt_lv(sl)}"
    if hold is not None and hold != PRIMARY_HOLD:
        s += f" {hold}d"
    if mode != "base":
        s += f" [{mode}]"
    return s


def configs() -> list[tuple[float, float, int, str]]:
    out = [(tp, sl, h, "base") for h in HOLDS for tp in LEVELS for sl in LEVELS]
    for mode in STOP_MODES:
        out += [
            (tp, sl, PRIMARY_HOLD, mode)
            for tp in LEVELS
            for sl in LEVELS
            if np.isfinite(sl)
        ]
    return out


def exit_path(f, d, last_idx, tp, sl, hold, rem_hi, rem_lo, stop="base", rem=None):
    """backtest_v2.tpsl_exit for intraday-RTH fills, with a stop-fill model.

    stop='base': stop fills at the level (gap through it: at the open) -- identical
    to tpsl_exit. 'slip10': 10 bps worse than that. 'minute': the entry-day
    remainder is walked minute by minute (`rem` = raw (high, low) arrays; first
    touch wins, same minute -> stop) and a stop fills at the LOW of the trigger
    minute; later days as 'slip10'. 'low': stop fills at the bar low (session-
    remainder low / daily low) -- an extreme bound. tp/sl are magnitudes.
    """
    j_end = f.day_idx + hold
    if j_end > last_idx:
        return None
    f0 = d["factor"][f.day_idx]
    if not np.isfinite(f0):
        return None
    e = f.price * f0
    up = e * (1 + tp) if np.isfinite(tp) else INF
    dn = e * (1 - sl) if np.isfinite(sl) else -INF
    slip = SLIP if stop in ("slip10", "minute") else 0.0

    def stop_px(level: float, low: float) -> float:
        return low if stop == "low" else level * (1 - slip)

    if stop == "minute" and rem is not None and len(rem[0]):
        hi_m, lo_m = rem[0] * f0, rem[1] * f0
        i_dn = int(np.argmax(lo_m <= dn)) if (lo_m <= dn).any() else len(lo_m)
        i_up = int(np.argmax(hi_m >= up)) if (hi_m >= up).any() else len(hi_m)
        if i_dn < len(lo_m) and i_dn <= i_up:
            return f.day_idx, float(lo_m[i_dn]), "sl"
        if i_up < len(hi_m):
            return f.day_idx, up, "tp"
    elif rem_hi is not None and np.isfinite(rem_hi):
        hi, lo = rem_hi * f0, rem_lo * f0
        if lo <= dn:
            return f.day_idx, stop_px(dn, lo), "sl"
        if hi >= up:
            return f.day_idx, up, "tp"
    for k in range(f.day_idx + 1, j_end + 1):
        o, h, lw = d["ao"][k], d["ah"][k], d["al"][k]
        if not (np.isfinite(o) and np.isfinite(h) and np.isfinite(lw)):
            continue
        if o <= dn:
            return k, stop_px(float(o), float(lw)), "sl_gap"
        if o >= up:
            return k, float(o), "tp_gap"
        if lw <= dn:
            return k, stop_px(dn, float(lw)), "sl"
        if h >= up:
            return k, up, "tp"
    ac = d["ac"]
    for k in range(j_end, f.day_idx - 1, -1):
        if np.isfinite(ac[k]):
            return j_end, float(ac[k]), "time"
    return None


def remainder_path(bars: pd.DataFrame, f) -> tuple[np.ndarray, np.ndarray]:
    """Raw (high, low) minute arrays of the RTH session after the fill window --
    the same bars backtest_v2.rth_remainder takes the max/min of."""
    start = f.ts + pd.Timedelta(minutes=WIN_MIN)
    close = f.ts.normalize() + pd.Timedelta(minutes=close_min(f.ts))
    lo = bars["t"].searchsorted(start, "left")
    hi = bars["t"].searchsorted(close, "left")
    w = bars.iloc[lo:hi]
    return w["h"].to_numpy(float), w["l"].to_numpy(float)


# ------------------------------------------------------------------ build
def build_trades(p: DailyPanel) -> pd.DataFrame:
    last_idx = int(p.cal.searchsorted(DATA_END, "right")) - 1
    spy = p.get("SPY")
    ev = pd.read_parquet(os.path.join(RD, "events.parquet"))
    ev = ev[ev["liquid"]]
    e = ev[ev["r_liquid_ceocfo"]]
    er = dedupe_trading_days(e, e["td_idx"])
    er = er[er["session"] == "rth"]
    cfgs = configs()
    rows = []
    for day, g in er.groupby("acc_date"):
        mb = load_minute(day)
        if mb is None:
            continue
        mb = mb.sort_values(["sym", "t"])
        by = {s: x.reset_index(drop=True) for s, x in mb.groupby("sym")}
        for r in g.itertuples(index=False):
            d, b = p.get(r.ticker), by.get(r.ticker)
            if d is None or b is None:
                continue
            f = vwap_entry(b, r.acceptance_dt, 5, p.pos, min_dollars=0.0)
            if f is None or f.kind != "rth" or not np.isfinite(d["factor"][f.day_idx]):
                continue
            sf = vwap_entry(by.get("SPY"), f.ts, 0, p.pos, min_dollars=0.0)
            if sf is None:
                continue
            hi, lo = rth_remainder(b, f)
            rem = remainder_path(b, f)
            e_adj = f.price * d["factor"][f.day_idx]
            spy_e = sf.price * spy["factor"][f.day_idx]
            for tp, sl, hold, mode in cfgs:
                res = exit_path(f, d, last_idx, tp, sl, hold, hi, lo, mode, rem)
                if mode == "base":  # must equal the library implementation
                    ref = tpsl_exit(
                        f, d, last_idx, tp=tp, sl=-sl, max_days=hold, rem_hi=hi,
                        rem_lo=lo,
                    )  # fmt: skip
                    assert (res is None) == (ref is None)
                    if res is not None:
                        assert res[0] == ref[0] and res[2] == ref[2]
                        assert math.isclose(res[1], ref[1], rel_tol=1e-12)
                if res is None:
                    continue
                x_idx, x_adj, why = res
                rows.append(
                    (tp, sl, hold, mode, r.event_id, r.ticker, r.acceptance_dt)
                    + (f.day_idx, f.ts, x_idx, e_adj, x_adj, x_adj / e_adj - 1)
                    + (spy["ac"][x_idx] / spy_e - 1, f.cost, why)
                )
    cols = "tp sl hold mode event_id ticker acceptance_dt entry_idx entry_ts"
    cols += " exit_idx e_adj x_adj gross spy_ret c_in exit_reason"
    tr = pd.DataFrame(rows, columns=cols.split())
    # data-quality guard (as variant A/B): |log factor ratio| > 10% over the hold
    fr = np.ones(len(tr))
    for sym, ix in tr.groupby("ticker").indices.items():
        ff = pd.Series(p.get(sym)["factor"]).ffill().to_numpy()
        fr[ix] = ff[tr["exit_idx"].values[ix]] / ff[tr["entry_idx"].values[ix]]
    tr = tr[np.abs(np.log(fr)) <= 0.10].reset_index(drop=True)
    tr["is_ho"] = tr["acceptance_dt"] >= HOLDOUT
    return tr


# ------------------------------------------------------------------ analysis
def net_excess(t: pd.DataFrame) -> pd.Series:
    return t["gross"] - (t["c_in"] + RTH_COST) - t["spy_ret"]


def portfolio(p: DailyPanel, t: pd.DataFrame, ho: bool) -> pd.Series:
    t = t.assign(c_out=RTH_COST, beta=1.0, after_close=False, sym=t["ticker"])
    res = simulate_portfolio(
        t,
        len(p.cal),
        p.get("SPY")["ac"],
        slot=0.10,
        gross_cap=1.0,
        ac_lookup=lambda s: p.get(s)["ac"],
    )
    res.index = p.cal
    h = HOLDOUT.tz_localize(None)
    m = (res.index >= h) & (res.index <= DATA_END) if ho else res.index < h
    return res.loc[m, "ret"]


def config_stats(t: pd.DataFrame, ret: pd.Series) -> dict:
    ne = net_excess(t)
    ps = perf_stats(ret)
    out = {
        "n": len(t),
        "mean_bps": ne.mean() * 1e4,
        "sd_bps": ne.std(ddof=1) * 1e4,
        "median_bps": ne.median() * 1e4,
        "t": ne.mean() / (ne.std(ddof=1) / math.sqrt(len(ne))),
        "hit": (ne > 0).mean(),
        "gross_bps": t["gross"].mean() * 1e4,
        "sharpe": ps.get("sharpe", np.nan),
        "cagr": ps.get("cagr", np.nan),
        "maxdd": ps.get("maxdd", np.nan),
        "skew_d": ps.get("skew", np.nan),
        "kurt_d": ps.get("kurt", np.nan),
        "n_days": ps.get("n_days", 0),
        "avg_hold_td": (t["exit_idx"] - t["entry_idx"]).mean(),
        "f_tp": t["exit_reason"].str.startswith("tp").mean(),
        "f_sl": t["exit_reason"].str.startswith("sl").mean(),
        "f_sl_gap": (t["exit_reason"] == "sl_gap").mean(),
        "f_sl_d0": (
            (t["exit_reason"] == "sl") & (t["exit_idx"] == t["entry_idx"])
        ).mean(),
        "f_time": (t["exit_reason"] == "time").mean(),
    }
    for lab, a, b in PERIODS:
        rp = ret[(ret.index >= a) & (ret.index < b)]
        out[f"sharpe_{lab}"] = perf_stats(rp).get("sharpe", np.nan)
    return out


def stationary_idx(n: int, b: int, block: int, rng) -> np.ndarray:
    """Politis-Romano stationary bootstrap indices, shape (b, n)."""
    idx = np.empty((b, n), dtype=np.int64)
    idx[:, 0] = rng.integers(0, n, b)
    new = rng.random((b, n)) < 1.0 / block
    jump = rng.integers(0, n, (b, n))
    for t in range(1, n):
        idx[:, t] = np.where(new[:, t], jump[:, t], (idx[:, t - 1] + 1) % n)
    return idx


def boot_sharpes(r: np.ndarray, idx: np.ndarray) -> np.ndarray:
    x = r[idx]
    return x.mean(1) / x.std(1, ddof=1) * math.sqrt(252)


def heat(df: pd.DataFrame, col: str, hold: int, mode: str = "base") -> pd.DataFrame:
    g = df[(df["hold"] == hold) & (df["mode"] == mode)]
    h = g.pivot(index="tp", columns="sl", values=col)
    h.index = [f"TP {fmt_lv(x)}" for x in h.index]
    h.columns = [f"SL {fmt_lv(x)}" for x in h.columns]
    return h


def text_heat(h: pd.DataFrame, best: float | None = None, nd: int = 2) -> str:
    lines = ["| TP \\ SL | " + " | ".join(c[3:] for c in h.columns) + " |"]
    lines.append("|---" * (len(h.columns) + 1) + "|")
    for i, row in h.iterrows():
        cells = []
        for v in row.values:
            s = "" if not np.isfinite(v) else f"{v:.{nd}f}"
            if best is not None and np.isfinite(v) and v == best:
                s = f"**{s}**"
            cells.append(s)
        lines.append(f"| {i[3:]} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def md_table(df: pd.DataFrame, cols: list[str], fmts: dict) -> str:
    out = ["| " + " | ".join(cols) + " |", "|---" * len(cols) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            f = fmts.get(c)
            cells.append(f.format(v) if f and pd.notna(v) else str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def neighbours(df5: pd.DataFrame, tp: float, sl: float) -> pd.DataFrame:
    i, j = LEVELS.index(tp), LEVELS.index(sl)
    keep = []
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            a, b = i + di, j + dj
            if (di or dj) and 0 <= a < len(LEVELS) and 0 <= b < len(LEVELS):
                keep.append((LEVELS[a], LEVELS[b]))
    m = df5.apply(lambda r: (r["tp"], r["sl"]) in keep, axis=1)
    return df5[m]


def paired(tr: pd.DataFrame, c1: tuple, c2: tuple, ho: bool = False) -> dict:
    def sel(c):
        tp, sl, h, mode = c
        m = (tr["tp"] == tp) & (tr["sl"] == sl) & (tr["hold"] == h)
        m &= (tr["mode"] == mode) & (tr["is_ho"] == ho)
        g = tr[m].set_index("event_id")
        return net_excess(g), g["gross"]

    n1, g1 = sel(c1)
    n2, g2 = sel(c2)
    ids = n1.index.intersection(n2.index)
    d = (n1 - n2).loc[ids]
    sd = d.std(ddof=1)
    return {
        "n": len(ids),
        "d_mean_bps": d.mean() * 1e4,
        "d_t": d.mean() / (sd / math.sqrt(len(d))) if sd > 0 else np.nan,
        "mean1_bps": n1.loc[ids].mean() * 1e4,
        "mean2_bps": n2.loc[ids].mean() * 1e4,
        "sd1_bps": n1.loc[ids].std(ddof=1) * 1e4,
        "sd2_bps": n2.loc[ids].std(ddof=1) * 1e4,
        "gross1_bps": g1.loc[ids].mean() * 1e4,
        "gross2_bps": g2.loc[ids].mean() * 1e4,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()
    p = DailyPanel()
    if args.rebuild or not os.path.exists(CACHE):
        tr = build_trades(p)
        tr.to_parquet(CACHE)
    tr = pd.read_parquet(CACHE)
    key = ["tp", "sl", "hold", "mode"]

    rows, rets = [], {}
    for cfg, g in tr.groupby(key, sort=False):
        rec = dict(zip(key, cfg))
        rec["config"] = label(*cfg)
        gi, gh = g[~g["is_ho"]], g[g["is_ho"]]
        ri = portfolio(p, gi, ho=False)
        rets[cfg] = ri
        rec.update(config_stats(gi, ri))
        if len(gh) > 2:
            hs = config_stats(gh, portfolio(p, gh, ho=True))
            rec.update({f"HO_{k}": hs[k] for k in ("n", "mean_bps", "sharpe", "hit")})
        rows.append(rec)
    df = pd.DataFrame(rows)
    df["sharpe_d"] = df["sharpe"] / math.sqrt(252)

    base = df[df["mode"] == "base"]
    df5 = base[base["hold"] == PRIMARY_HOLD].sort_values("sharpe", ascending=False)

    def row(c):
        tp, sl, h, mode = c
        m = (df["tp"] == tp) & (df["sl"] == sl) & (df["hold"] == h)
        return df[m & (df["mode"] == mode)].iloc[0]

    a, b = row(A_CFG), row(B_CFG)
    assert a["n"] == 895 and abs(a["mean_bps"] - 64.0) < 0.05, "A not reproduced"
    assert abs(a["sharpe"] - 1.23) < 0.005 and abs(b["sharpe"] - 1.51) < 0.005
    best = df5.iloc[0]
    best_cfg = (best["tp"], best["sl"], PRIMARY_HOLD, "base")
    best_all = base.sort_values("sharpe", ascending=False).iloc[0]
    cand = row(CAND + (PRIMARY_HOLD, "base"))

    # ---- deflated Sharpe
    prior = pd.read_parquet(os.path.join("results", "latency_config_registry.parquet"))
    assert len(prior) == N_PRIOR_TRIALS
    grid_d = base["sharpe_d"].to_numpy()
    dsr = {}
    for lab, trials in (
        ("grid only (147)", grid_d),
        ("latency 1470 + grid 147", np.r_[prior["sharpe_d"].to_numpy(), grid_d]),
    ):
        for rr in (best, cand, b, a):
            pr, sr0 = deflated_sharpe(
                rr["sharpe_d"], trials, int(rr["n_days"]), rr["skew_d"], rr["kurt_d"]
            )
            dsr[(lab, rr["config"])] = (pr, sr0 * math.sqrt(252), len(trials), rr)

    # ---- stationary block bootstrap on the common IS daily window
    cfg_base = [tuple(r) for r in base[key].itertuples(index=False)]
    R = pd.DataFrame({c: rets[c] for c in cfg_base}).dropna(how="any")
    rng = np.random.default_rng(SEED)
    idx = stationary_idx(len(R), BOOT_B, BLOCK, rng)
    full = {c: R[c].mean() / R[c].std(ddof=1) * math.sqrt(252) for c in cfg_base}
    bs = {c: boot_sharpes(R[c].to_numpy(), idx) for c in cfg_base}

    def ci(x):
        return np.percentile(x, [2.5, 97.5])

    boot = {
        "best": (full[best_cfg], ci(bs[best_cfg]), np.nan),
        "B": (full[B_CFG], ci(bs[B_CFG]), np.nan),
        "A": (full[A_CFG], ci(bs[A_CFG]), np.nan),
        "B - A": (
            full[B_CFG] - full[A_CFG],
            ci(bs[B_CFG] - bs[A_CFG]),
            (bs[B_CFG] - bs[A_CFG] <= 0).mean(),
        ),
    }
    # best and the candidate vs A and B; stop-fill modes applied to ALL legs
    for tag, (tp_c, sl_c) in (("best", best_cfg[:2]), (label(*CAND), CAND)):
        for mode in ("base", "slip10", "minute"):
            cc = [(tp_c, sl_c, 5, mode), (0.04, 0.04, 5, mode), (0.05, 0.05, 5, mode)]
            Rm = pd.DataFrame({c: rets[c] for c in cc}).reindex(R.index).fillna(0.0)
            fm_ = {c: Rm[c].mean() / Rm[c].std(ddof=1) * math.sqrt(252) for c in cc}
            bm = {c: boot_sharpes(Rm[c].to_numpy(), idx) for c in cc}
            sfx = "" if mode == "base" else f" [{mode}]"
            for nm, c2 in (("A", cc[2]), ("B", cc[1])):
                dd = bm[cc[0]] - bm[c2]
                boot[f"{tag} - {nm}{sfx}"] = (
                    fm_[cc[0]] - fm_[c2],
                    ci(dd),
                    (dd <= 0).mean(),
                )
    # White reality check: is max_k (SR_k - SR_bench) beyond selection noise?
    rc = {}
    for bench_lab, bench in (("B +4/-4", B_CFG), ("A +5/-5", A_CFG)):
        for uni_lab, uni in (
            ("5d grid (49)", [c for c in cfg_base if c[2] == PRIMARY_HOLD]),
            ("full grid (147)", cfg_base),
        ):
            uni = [c for c in uni if c != bench]
            d = np.array([full[c] - full[bench] for c in uni])
            dstar = np.array([bs[c] - bs[bench] for c in uni])  # (K, B)
            obs = d.max()
            tstar = (dstar - d[:, None]).max(0)
            p_rc = (tstar >= obs).mean()
            # Hansen (2005) SPA, studentized, consistent recentring: alternatives
            # far below the benchmark keep their negative mean and drop out.
            s = dstar.std(1, ddof=1)
            thr = -s * math.sqrt(2 * math.log(math.log(len(R))))
            g = np.where(d >= thr, d, 0.0)
            t_obs = max(0.0, (d / s).max())
            t_spa = np.maximum(0.0, ((dstar - g[:, None]) / s[:, None]).max(0))
            k = int(np.argmax(d / s))
            rc[(bench_lab, uni_lab)] = (
                obs,
                p_rc,
                t_obs,
                (t_spa >= t_obs).mean(),
                label(*uni[k]),
            )

    # ---- mechanism: each 5d config vs the plain 5d hold, same events
    mech = []
    for c in [tuple(r) for r in df5[key].itertuples(index=False)]:
        pr = paired(tr, c, PLAIN)
        sr1 = pr["mean1_bps"] / pr["sd1_bps"]
        sr2 = pr["mean2_bps"] / pr["sd2_bps"]
        mech.append(
            {
                "config": label(*c),
                "n": pr["n"],
                "gross_bps": pr["gross1_bps"],
                "hold_gross_bps": pr["gross2_bps"],
                "mean_bps": pr["mean1_bps"],
                "hold_mean_bps": pr["mean2_bps"],
                "d_mean_bps": pr["d_mean_bps"],
                "d_t": pr["d_t"],
                "sd_bps": pr["sd1_bps"],
                "hold_sd_bps": pr["sd2_bps"],
                "ev_sr_ratio": sr1 / sr2 if sr2 else np.nan,
                "log_gain_from_mean": (
                    math.log(pr["mean1_bps"] / pr["mean2_bps"])
                    if pr["mean1_bps"] > 0
                    else np.nan
                ),
                "log_gain_from_sd": math.log(pr["sd2_bps"] / pr["sd1_bps"]),
            }
        )
    mech = pd.DataFrame(mech)

    # ---- stop-fill sensitivity (5d, finite stops)
    sens = []
    for tp in LEVELS:
        for sl in LEVELS[:-1]:
            rec = {"config": label(tp, sl), "tp": tp, "sl": sl}
            for mode in ("base",) + STOP_MODES:
                r = row((tp, sl, 5, mode))
                rec[f"sharpe_{mode}"] = r["sharpe"]
                rec[f"mean_{mode}"] = r["mean_bps"]
            r0 = row((tp, sl, 5, "base"))
            rec.update({k: r0[k] for k in ("f_sl", "f_sl_d0", "f_sl_gap")})
            sens.append(rec)
    sens = pd.DataFrame(sens)

    # ---- write CSVs
    out_cols = ["config"] + [c for c in df.columns if c != "config"]
    order = df[out_cols].sort_values(
        ["mode", "hold", "sharpe"], ascending=[True, True, False]
    )
    order.to_csv(OUT_CSV.format("configs"), index=False)
    heats = []
    for hold in HOLDS:
        for col in ("sharpe", "mean_bps", "sd_bps", "HO_sharpe"):
            h = heat(df, col, hold).reset_index(names="tp")
            h.insert(0, "metric", col)
            h.insert(0, "hold", hold)
            heats.append(h)
    for mode in STOP_MODES:
        h = heat(df, "sharpe", 5, mode).reset_index(names="tp")
        h.insert(0, "metric", f"sharpe_{mode}")
        h.insert(0, "hold", 5)
        heats.append(h)
    for lab, _, _ in PERIODS:
        h = heat(df, f"sharpe_{lab}", 5).reset_index(names="tp")
        h.insert(0, "metric", f"sharpe_{lab}")
        h.insert(0, "hold", 5)
        heats.append(h)
    pd.concat(heats).to_csv(OUT_CSV.format("heatmap"), index=False)
    mech.to_csv(OUT_CSV.format("mechanism"), index=False)
    sens.to_csv(OUT_CSV.format("stop_sensitivity"), index=False)

    # ---- markdown
    f2, f1, f0 = "{:.2f}", "{:.1f}", "{:.0f}"
    pct = "{:.0%}"
    top_cols = [
        "config", "n", "mean_bps", "sd_bps", "median_bps", "hit", "sharpe", "maxdd",
        "sharpe_2016-2020", "sharpe_2021-2023", "sharpe_2024-2026", "avg_hold_td",
        "f_tp", "f_sl", "f_time",
    ]  # fmt: skip
    fm = {
        "n": f0, "mean_bps": f1, "sd_bps": f0, "median_bps": f1, "hit": pct,
        "sharpe": f2, "maxdd": pct, "sharpe_2016-2020": f2, "sharpe_2021-2023": f2,
        "sharpe_2024-2026": f2, "avg_hold_td": f1, "f_tp": pct, "f_sl": pct,
        "f_time": pct, "HO_n": f0, "HO_mean_bps": f1, "HO_sharpe": f2, "HO_hit": pct,
    }  # fmt: skip
    nb = neighbours(df5, best["tp"], best["sl"])
    se_best = float(np.std(bs[best_cfg], ddof=1))
    within = df5[df5["sharpe"] >= best["sharpe"] - se_best]
    sub_best = {
        lab: df5.sort_values(f"sharpe_{lab}", ascending=False).iloc[0]["config"]
        for lab, _, _ in PERIODS
    }
    L = []
    L.append("# TP x SL grid study (frozen trade set) - research only\n")
    L.append(
        "Generated by `scripts/research/tpsl_grid.py`. Trade set = frozen forward-"
        "test construction (RTH-accepted, liquid, CEO/CFO, >= $10k P, entry = VWAP of "
        "minute bars [acc+5, +10) min, 7 bps/side, stop wins ties, gaps fill at the "
        "open, net excess vs total-return SPY). Portfolio Sharpe = annualised daily "
        "returns of the 10%-per-name slot portfolio (gross <= 100%), unhedged, same as "
        "`variant_b_expectations.py`. IS = acceptance 2016-01-04 .. 2026-05-22. "
        f"A +5/-5 reproduced: n={a['n']:.0f}, {a['mean_bps']:.1f} bps, SD "
        f"{a['sd_bps']:.0f}, Sharpe {a['sharpe']:.2f}; B +4/-4: Sharpe "
        f"{b['sharpe']:.2f}.\n"
    )
    L.append(f"{MARK_START}\n(verdict to be written)\n{MARK_END}\n")
    L.append("## 1. Top 10 configs, 5-day hold (IS, ranked by portfolio Sharpe)\n")
    ref = pd.concat(
        [df5.head(10), df5[df5["config"].isin(["+5/-5", "+4/-4", "+none/-none"])]]
    )
    ref = ref.drop_duplicates("config")
    L.append(md_table(ref, top_cols, fm) + "\n")
    L.append(
        f"Best 5d: **{best['config']}**. Best over all holds: {best_all['config']} "
        f"(Sharpe {best_all['sharpe']:.2f}). Full table (all 147 base configs + stop-"
        "fill variants, incl. HO columns): `results/tpsl_grid_configs.csv`.\n"
    )
    for hold in (3, 10):
        dh = base[base["hold"] == hold].sort_values("sharpe", ascending=False).head(5)
        L.append(f"Top 5 at {hold}d hold:\n")
        L.append(md_table(dh, top_cols, fm) + "\n")

    L.append("## 2. Multiple testing\n")
    L.append("### Deflated Sharpe (Bailey & Lopez de Prado; own skew/kurtosis)\n")
    L.append(
        "| trial set | N | config | IS Sharpe | E[max null SR] (ann.) | DSR prob |"
    )
    L.append("|---|---|---|---|---|---|")
    for (lab, who), (pr, sr0, n, rr) in dsr.items():
        L.append(f"| {lab} | {n} | {who} | {rr['sharpe']:.2f} | {sr0:.2f} | {pr:.3f} |")
    L.append(
        "\nAssumption: the 1,470 latency-study trials (different rules/entries/exits/"
        "cost multipliers, many on other universes) and the 147 base grid configs are "
        "pooled as independent trials; the null-SR spread is the cross-trial SD of "
        "their daily Sharpes. The grid configs are highly correlated, so N=147 "
        "overstates the effective number of grid trials, while the pooled set inflates "
        "the null spread with the (dispersed) latency trials: the pooled row is the "
        "conservative one. Stop-fill variants are sensitivity runs, not counted.\n"
    )
    L.append(
        f"### Stationary block bootstrap (mean block {BLOCK} td, {BOOT_B} draws, "
        f"common IS window {R.index[0].date()}..{R.index[-1].date()}, joint "
        "resampling of days so differences are paired)\n"
    )
    L.append("| quantity | point | 95% CI | P(<= 0) |")
    L.append("|---|---|---|---|")
    for k, (pt, (lo, hi), p0) in boot.items():
        k2 = k.replace("best", best["config"])
        p0s = "" if not np.isfinite(p0) else f"{p0:.3f}"
        L.append(f"| Sharpe {k2} | {pt:.2f} | [{lo:.2f}, {hi:.2f}] | {p0s} |")
    L.append(
        "\nThe CI for the best config ignores that it was selected; the reality check "
        "below accounts for selection.\n"
    )
    L.append(
        "### Selection-adjusted tests: White reality check and Hansen SPA "
        "(H0: no config beats the benchmark's Sharpe)\n"
    )
    L.append(
        "| benchmark | universe | max SR_k - SR_bench | RC p | max t (config) | "
        "SPA_c p |"
    )
    L.append("|---|---|---|---|---|---|")
    for (bl, ul), (obs, pv, tobs, pspa, kk) in rc.items():
        L.append(
            f"| {bl} | {ul} | {obs:.2f} | {pv:.3f} | {tobs:.2f} ({kk}) | {pspa:.3f} |"
        )
    L.append(
        "\nRC uses the raw Sharpe difference and is diluted by noisy, irrelevant "
        "alternatives; SPA_c studentizes each difference by its bootstrap SD and "
        "drops alternatives clearly worse than the benchmark - the fairer test.\n"
    )
    pb = paired(tr, best_cfg, B_CFG)
    pa = paired(tr, best_cfg, A_CFG)
    pc = paired(tr, CAND + (PRIMARY_HOLD, "base"), B_CFG)
    L.append(
        f"\nEvent-level paired net-excess difference, same events: {best['config']} - "
        f"B: {pb['d_mean_bps']:+.1f} bps (t {pb['d_t']:.2f}, n {pb['n']}); "
        f"{best['config']} - A: {pa['d_mean_bps']:+.1f} bps (t {pa['d_t']:.2f}); "
        f"{cand['config']} - B: {pc['d_mean_bps']:+.1f} bps (t {pc['d_t']:.2f}). "
        "The Sharpe gains are not mean gains.\n"
    )

    L.append("## 3. Surface (5d IS portfolio Sharpe; rows TP %, cols SL %)\n")
    L.append(text_heat(heat(df, "sharpe", 5), best["sharpe"]) + "\n")
    L.append(
        f"Best {best['config']} {best['sharpe']:.2f}; its {len(nb)} grid neighbours: "
        f"mean {nb['sharpe'].mean():.2f}, min {nb['sharpe'].min():.2f}, max "
        f"{nb['sharpe'].max():.2f}. Configs within one bootstrap SE ({se_best:.2f}) "
        f"of the best: {len(within)} of 49 ({', '.join(within['config'])}). "
        "Best cell by sub-period: "
        + ", ".join(f"{k}: {v}" for k, v in sub_best.items())
        + ".\n"
    )
    L.append("Mean net excess (bps), 5d:\n")
    L.append(text_heat(heat(df, "mean_bps", 5), nd=0) + "\n")
    L.append("SD of net excess (bps), 5d:\n")
    L.append(text_heat(heat(df, "sd_bps", 5), nd=0) + "\n")
    for lab, _, _ in PERIODS:
        L.append(f"Sharpe {lab}, 5d:\n")
        L.append(text_heat(heat(df, f"sharpe_{lab}", 5)) + "\n")
    for hold in (3, 10):
        L.append(f"Sharpe, {hold}d hold:\n")
        L.append(text_heat(heat(df, "sharpe", hold)) + "\n")

    L.append("## 4. Mechanism: vs plain 5d hold on the same events\n")
    mcols = [
        "config", "n", "gross_bps", "mean_bps", "hold_mean_bps", "d_mean_bps", "d_t",
        "sd_bps", "hold_sd_bps", "ev_sr_ratio", "log_gain_from_mean",
        "log_gain_from_sd",
    ]  # fmt: skip
    mf = {
        "n": f0, "gross_bps": f1, "mean_bps": f1, "hold_mean_bps": f1,
        "d_mean_bps": f1, "d_t": f2, "sd_bps": f0, "hold_sd_bps": f0,
        "ev_sr_ratio": f2, "log_gain_from_mean": f2, "log_gain_from_sd": f2,
    }  # fmt: skip
    L.append(md_table(mech.head(12), mcols, mf) + "\n")
    L.append(
        "ev_sr_ratio = (mean/SD of the config) / (mean/SD of the plain hold), event "
        "level; log ratio = log_gain_from_mean + log_gain_from_sd.\n"
    )
    L.append("### Stop-fill sensitivity (5d, IS Sharpe / mean bps)\n")
    modes = ("base",) + STOP_MODES
    sc = ["config"] + [f"sharpe_{m}" for m in modes] + [f"mean_{m}" for m in modes]
    sc += ["f_sl", "f_sl_d0", "f_sl_gap"]
    sf = {c: (f2 if c.startswith("sharpe") else f1) for c in sc[1:-3]}
    sf.update({"f_sl": pct, "f_sl_d0": pct, "f_sl_gap": pct})
    L.append(
        "Modes: base = stop fills at the level (gap: open); slip10 = 10 bps worse; "
        "minute = entry-day remainder walked on 1-min bars (first touch, same minute "
        "-> stop) with the stop filled at the trigger minute's LOW, later days "
        "level -10 bps; low = stop fills at the bar low (daily low after day 0) - an "
        "extreme bound no real stop order would get. f_sl_d0 = share of trades "
        "stopped on the entry day (base).\n"
    )
    focus = sens[sens["sl"] <= 0.05].sort_values("sharpe_base", ascending=False)
    L.append(md_table(focus.head(16), sc, sf) + "\n")
    for mode, lab in (
        ("slip10", "stops +10 bps slippage"),
        ("minute", "minute-path entry day, trigger-minute low fills"),
        ("low", "stops fill at the bar low (extreme bound)"),
    ):
        L.append(f"Sharpe surface, {lab}:\n")
        L.append(text_heat(heat(df, "sharpe", 5, mode)) + "\n")

    L.append(
        "## 5. Already-burned hold-out 2026-05-23..2026-12-02 "
        "(NOT used for selection)\n"
    )
    hcols = ["config", "HO_n", "HO_mean_bps", "HO_hit", "HO_sharpe"]
    L.append(md_table(ref, hcols, fm) + "\n")
    L.append("HO Sharpe surface, 5d (small n; descriptive only):\n")
    L.append(text_heat(heat(df, "HO_sharpe", 5)) + "\n")
    L.append(
        "## Reconciliation with results/skeptic_report.md\n\n"
        "The skeptic bracket sweep (+-3 1.76, +-4 1.74, +-5 1.42, +-7 1.16, "
        "+7/-4 1.42) "
        "uses the same Sharpe definition (daily 10%-slot portfolio, sqrt(252), "
        "unhedged) but a different trade set: the all-session `d1_pskip` book "
        "(entry 1 min after acceptance, prior-5-min $100k volume gate, pre/AH fills "
        "included, 1,333 IS events), whose +-5 Sharpe is the 1.42 quoted there. This "
        "study uses the frozen RTH-only `d5`, no-gate book (A +-5 = 1.23), so levels "
        "differ while the ordering (+-3/+-4 > +-5 > +-7) can be compared.\n"
    )
    text = "\n".join(L)
    if os.path.exists(OUT_MD):
        old = open(OUT_MD, encoding="utf-8").read()
        if MARK_START in old and MARK_END in old:
            keep = old[old.index(MARK_START) : old.index(MARK_END) + len(MARK_END)]
            text = text.replace(
                f"{MARK_START}\n(verdict to be written)\n{MARK_END}", keep
            )
    with open(OUT_MD, "w", encoding="utf-8") as fh:
        fh.write(text)
    print(md_table(ref, top_cols, fm))
    print({k: (round(v[0], 3), round(v[1], 2)) for k, v in dsr.items()})
    print(
        cand[["config", "sharpe", "cagr", "maxdd"]].to_dict(), best["cagr"], b["cagr"]
    )
    print({k: (round(v[0], 2), np.round(v[1], 2), v[2]) for k, v in boot.items()})
    print(rc)


if __name__ == "__main__":
    main()

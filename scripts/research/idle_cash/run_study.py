"""Idle-cash study runner (RESEARCH ONLY; docs/PREREG_IDLE_CASH.md).

Variant A (fixed trade list) + a sleeve in one account, simulated daily by
src/research/idle_cash.py for S0, S1, S2a, S2b, S3a, S3b and the benchmark sleeves
SPY and B6040 (60/40), primary rule F-b with w_R = 60 %, plus the sensitivities
w_R = 75 %, costs x2, F-a (B = 40 %, 70 %), F-c and S3a with -30 % delisting returns.
Sleeve files are read from <CACHE>/sleeves/<ID>.parquet (contract in the module
docstring of the sleeve builders); a missing file is reported as 'pending'.

    python scripts/research/idle_cash/run_study.py [--draws 10000]

Reads the bar store and A's trade list from the main checkout's data/ (env
IDLE_CASH_DATA overrides). Writes results/idle_cash/tables.md (falls back to
tables.txt), combined_main.csv, combined_sensitivity.csv, by_year.csv, funding.csv,
verdicts.csv, repro_gate.csv, standalone.csv, and <CACHE>/combined/<config>.parquet.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
import src.research.bars as bars  # noqa: E402
from src.research import idle_cash as ic  # noqa: E402
from src.research.backtest_v2 import perf_stats  # noqa: E402
from src.research.market import DailyPanel  # noqa: E402

DEFAULT_DATA = "C:/Users/nekta/Documents/Python Project/CleanInsider/data"
DATA = os.environ.get("IDLE_CASH_DATA", DEFAULT_DATA)
CACHE = os.environ.get("IDLE_CASH_CACHE", os.path.join(DATA, "research_idle_cash"))
SLEEVE_DIR = os.path.join(CACHE, "sleeves")
COMBINED_DIR = os.path.join(CACHE, "combined")
OUT = os.environ.get("IDLE_CASH_OUT", os.path.join("results", "idle_cash"))
TRADES = os.path.join(DATA, "research", "tpsl_grid_trades.parquet")
REF_CSV = os.path.join("results", "tpsl_grid_configs.csv")
REF_HOLDOUT = pd.Timestamp("2026-05-23")

RISKY = ["S2a", "S2b", "S3a", "S3b"]
BENCH = ["SPY", "B6040"]
PERIODS = {"IS": ic.IS, "HO": ic.HO, "full": (ic.START, ic.END)}


# ------------------------------------------------------------------ helpers
def md_table(df: pd.DataFrame, fmts: dict | None = None, index: bool = False) -> str:
    fmts = fmts or {}
    d = df.reset_index() if index else df
    cols = list(d.columns)
    out = ["| " + " | ".join(str(c) for c in cols) + " |", "|---" * len(cols) + "|"]
    for _, r in d.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            f = fmts.get(c)
            num = isinstance(v, (int, float, np.number)) and not isinstance(
                v, (bool, np.bool_)
            )
            if v is None or (num and not np.isfinite(v)):
                cells.append("")
            elif f and num:
                cells.append(f.format(v))
            elif isinstance(v, float):
                cells.append(f"{v:.4g}")
            else:
                cells.append(str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def load_sleeves(dates: pd.DatetimeIndex) -> tuple[dict, dict]:
    ids = ["S1"] + RISKY + ["S3a_delist30"] + BENCH
    out, raw = {}, {}
    for sid in ids:
        fp = os.path.join(SLEEVE_DIR, f"{sid}.parquet")
        if not os.path.exists(fp):
            out[sid] = None
            continue
        df = pd.read_parquet(fp)
        if "date" in df.columns:
            df = df.set_index("date")
        df.index = pd.DatetimeIndex(df.index).normalize()
        raw[sid] = df
        out[sid] = ic.Sleeve.from_frame(df, dates, sid)
    return out, raw


def load_rf(dates: pd.DatetimeIndex) -> tuple[np.ndarray, pd.Series | None]:
    fp = os.path.join(SLEEVE_DIR, "rf.parquet")
    if not os.path.exists(fp):
        return np.zeros(len(dates)), None
    df = pd.read_parquet(fp)
    if "date" in df.columns:
        df = df.set_index("date")
    s = df["rf"]
    s.index = pd.DatetimeIndex(s.index).normalize()
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s.reindex(dates).ffill().fillna(0.0).to_numpy(float), s


def config_list(sl: dict) -> list[dict]:
    """[{name, group, sleeve, cfg, tbill, risky}] -- every pre-registered run."""
    out = [
        dict(name="A+S0", group="main", sleeve="S0", cfg=ic.SimConfig("A+S0", w_r=0.0)),
        dict(
            name="A+S1",
            group="main",
            sleeve="S1",
            cfg=ic.SimConfig("A+S1", w_r=0.0),
            tbill="S1",
        ),
    ]
    for x in RISKY + BENCH:
        out.append(
            dict(
                name=f"A+{x}",
                group="main",
                sleeve=x,
                cfg=ic.SimConfig(f"A+{x}"),
                tbill="S1",
                risky=x,
            )
        )
    out.append(
        dict(
            name="A+S3a_delist30",
            group="sens",
            sleeve="S3a_delist30",
            cfg=ic.SimConfig("A+S3a_delist30"),
            tbill="S1",
            risky="S3a_delist30",
        )
    )
    for x in RISKY + BENCH:
        base = dict(group="sens", sleeve=x)
        out += [
            dict(
                base,
                name=f"A+{x}__w75",
                cfg=ic.SimConfig(f"A+{x}__w75", w_r=0.75),
                tbill="S1",
                risky=x,
            ),
            dict(
                base,
                name=f"A+{x}__costx2",
                cfg=ic.SimConfig(f"A+{x}__costx2", cost_mult=2.0),
                tbill="S1",
                risky=x,
            ),
            dict(
                base,
                name=f"A+{x}__Fa_B40",
                cfg=ic.SimConfig(f"A+{x}__Fa_B40", funding="a", buffer=0.4, w_r=0.6),
                risky=x,
            ),
            dict(
                base,
                name=f"A+{x}__Fa_B70",
                cfg=ic.SimConfig(f"A+{x}__Fa_B70", funding="a", buffer=0.7, w_r=0.3),
                risky=x,
            ),
            dict(
                base,
                name=f"A+{x}__Fc",
                cfg=ic.SimConfig(f"A+{x}__Fc", funding="c", buffer=0.0, w_r=0.6),
                tbill="S1",
                risky=x,
            ),
        ]
    s1 = dict(group="sens", sleeve="S1")
    out += [
        dict(
            s1,
            name="A+S1__costx2",
            cfg=ic.SimConfig("A+S1__costx2", w_r=0.0, cost_mult=2.0),
            tbill="S1",
        ),
        dict(
            s1,
            name="A+S1__Fc",
            cfg=ic.SimConfig("A+S1__Fc", funding="c", buffer=0.0, w_r=0.0),
            tbill="S1",
        ),
        dict(
            s1,
            name="A+S1__Fa_B40",
            cfg=ic.SimConfig("A+S1__Fa_B40", funding="a", buffer=0.4, w_r=0.6),
            risky="S1",
        ),
        dict(
            s1,
            name="A+S1__Fa_B70",
            cfg=ic.SimConfig("A+S1__Fa_B70", funding="a", buffer=0.7, w_r=0.3),
            risky="S1",
        ),
    ]
    for c in out:
        need = [c.get("tbill"), c.get("risky")]
        c["missing"] = [k for k in need if k is not None and sl.get(k) is None]
    return out


def reproduction_gate(p: DailyPanel, a: pd.DataFrame) -> pd.DataFrame:
    """A-only (A + cash) on the reference trade set and window vs the published
    tpsl_grid +5/-5 row (raw daily returns, no rf, as published)."""
    ref = pd.read_csv(REF_CSV)
    ref = ref[(ref["config"] == "+5/-5") & (ref["mode"] == "base")].iloc[0]
    rows = []
    cfg = ic.SimConfig("A-only", w_r=0.0)
    ac = lambda s: p.get(s)["ac"]  # noqa: E731
    gi = a[~a["is_ho"]]
    d, tr, mk = ic.a_inputs(gi, p.cal, ac, end=REF_HOLDOUT - pd.Timedelta(days=1))
    r = ic.simulate(d, tr, mk, cfg).daily["ret"].iloc[1:]
    ps = perf_stats(r)
    rows.append(
        {
            "check": "IS trades, 2016-02-01..2026-05-22 (published IS window)",
            "cagr_ref": ref["cagr"],
            "cagr": ps["cagr"],
            "sharpe_ref": ref["sharpe"],
            "sharpe": ps["sharpe"],
            "maxdd_ref": ref["maxdd"],
            "maxdd": ps["maxdd"],
            "n_days": ps["n_days"],
        }
    )
    gh = a[a["is_ho"]]
    h0 = p.cal[int(gh["entry_idx"].min())]  # the reference starts at the 1st entry
    d, tr, mk = ic.a_inputs(gh, p.cal, ac, start=h0, end=ic.END)
    r = ic.simulate(d, tr, mk, cfg).daily["ret"].iloc[1:]
    ps = perf_stats(r)
    rows.append(
        {
            "check": "HO trades, first HO entry..2026-12-02 (published HO, Sharpe only)",
            "cagr_ref": np.nan,
            "cagr": ps["cagr"],
            "sharpe_ref": ref["HO_sharpe"],
            "sharpe": ps["sharpe"],
            "maxdd_ref": np.nan,
            "maxdd": ps["maxdd"],
            "n_days": ps["n_days"],
        }
    )
    g = pd.DataFrame(rows)
    g["cagr_rel_err"] = (g["cagr"] / g["cagr_ref"] - 1).abs()
    g["sharpe_rel_err"] = (g["sharpe"] / g["sharpe_ref"] - 1).abs()
    g["pass"] = (g["cagr_rel_err"] <= 0.10) & (g["sharpe_rel_err"] <= 0.10)
    g.loc[g["cagr_ref"].isna(), "pass"] = g["sharpe_rel_err"] <= 0.10
    return g


def read_optional(name: str) -> pd.DataFrame | None:
    fp = os.path.join(OUT, name)
    return pd.read_csv(fp) if os.path.exists(fp) else None


def long_history_dd(stress: pd.DataFrame | None, w_r: float = 0.60) -> dict:
    """{sleeve: {'2000': maxdd, '2007': maxdd}} for the section-6 combined proxy
    (w_R x sleeve + (1 - w_R) x T-bill) at the primary w_R, from W1's
    stress_long.csv (columns sleeve, w_R, dotcom_maxdd = 2000-03-24..2002-10-09,
    gfc_maxdd = 2007-10-09..2009-03-09; drawdowns as positive magnitudes).
    Unknown layout -> {} (pending)."""
    if stress is None or stress.empty:
        return {}
    need = {"sleeve", "w_R", "dotcom_maxdd", "gfc_maxdd"}
    if not need <= set(stress.columns):
        return {}
    s = stress[np.isclose(stress["w_R"].astype(float), w_r)]
    out = {}
    for _, r in s.iterrows():
        out[str(r["sleeve"])] = {
            "2000": -abs(float(r["dotcom_maxdd"])),
            "2007": -abs(float(r["gfc_maxdd"])),
        }
    return out


def s3a_feasible(feas: pd.DataFrame | None):
    """True / False from W2's s3a_feasibility.csv, None if absent/unknown."""
    if feas is None or feas.empty:
        return None
    f = feas.copy()
    f.columns = [str(c).lower() for c in f.columns]
    pc = next((c for c in ("pass", "passed", "ok") if c in f.columns), None)
    if pc is None:
        return None
    v = f[pc].astype(str).str.lower().isin(["true", "1", "yes", "pass"])
    return bool(v.all())


# ------------------------------------------------------------------ main
def main() -> None:  # noqa: C901 - linear report script
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=10_000)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(COMBINED_DIR, exist_ok=True)
    bars.BAR_DIR = os.path.join(DATA, "bars")
    p = DailyPanel()
    a = ic.load_a_trades(TRADES)
    assert len(a) == 930 and int(a["is_ho"].sum()) == 35, "A trade list changed"

    gate = reproduction_gate(p, a)
    gate.to_csv(os.path.join(OUT, "repro_gate.csv"), index=False)
    print(gate.to_string())
    if not bool(gate["pass"].iloc[0]):
        raise SystemExit("reproduction gate failed: study stops (prereg section 1)")

    ac = lambda s: p.get(s)["ac"]  # noqa: E731
    dates, tr, marks = ic.a_inputs(a, p.cal, ac)
    rf, rf_s = load_rf(dates)
    sl, raw = load_sleeves(dates)
    cfgs = config_list(sl)
    res: dict = {}
    for c in cfgs:
        if c["missing"]:
            print(f"pending {c['name']}: missing {c['missing']}")
            continue
        r = ic.simulate(
            dates,
            tr,
            marks,
            c["cfg"],
            tbill=sl.get(c.get("tbill")) if c.get("tbill") else None,
            risky=sl.get(c.get("risky")) if c.get("risky") else None,
            rf=rf,
        )
        res[c["name"]] = r
        r.daily.to_parquet(os.path.join(COMBINED_DIR, f"{c['name']}.parquet"))
        print("ran", c["name"], f"nav {r.daily['nav'].iloc[-1]:,.0f}")

    ref = res.get("A+S1")
    rows, frows, yrows = [], [], []
    for c in cfgs:
        name = c["name"]
        if name not in res:
            rows.append({"config": name, "group": c["group"], "status": "pending"})
            continue
        r = res[name]
        rec = {"config": name, "group": c["group"], "status": "ok"}
        for per, rng in PERIODS.items():
            m = ic.period_metrics(r.daily, rng)
            for k in ("cagr", "vol", "sharpe", "maxdd", "calmar", "corr_sleeve_a"):
                rec[f"{per}_{k}"] = m.get(k, np.nan)
            if per == "full":
                for k in (
                    "rk_turnover_int_ann", "rk_turnover_flow_ann", "tb_turnover_ann",
                    "cost_bps_yr", "interest_bps_yr", "avg_cash", "avg_tbill",
                    "avg_risky", "avg_a",
                ):  # fmt: skip
                    rec[k] = m[k]
            f = ic.funding_stats(r.signals, rng)
            rec[f"{per}_unfunded"] = f["n_unfunded"]
            frows.append({"config": name, "period": per, **f})
        if ref is not None:
            tm = ic.trade_list_match(r.signals, ref.signals)
            rec["trades_match_S1"] = tm["match"]
            rec["trades_only_x"] = tm["only_x"]
            rec["trades_only_S1"] = tm["only_ref"]
            rec["max_size_diff"] = tm["max_size_diff"]
        rows.append(rec)
        if c["group"] == "main":
            yb = ic.by_year(r.daily)
            yb.insert(0, "config", name)
            yrows.append(yb)
    allm = pd.DataFrame(rows)

    # ---- inference: paired bootstrap of delta-Sharpe vs A+S1 (IS), Holm on 4
    boot, holm_res = {}, {}
    if ref is not None:
        ex = {
            k: (v.daily["ret"] - v.daily["rf"]).iloc[1:]
            for k, v in res.items()
            if k in [f"A+{x}" for x in RISKY + BENCH]
        }
        base = (ref.daily["ret"] - ref.daily["rf"]).iloc[1:]
        isl = lambda s: s[(s.index >= ic.IS[0]) & (s.index <= ic.IS[1])]  # noqa: E731
        boot = ic.paired_delta_sharpe(
            isl(base), {k: isl(v) for k, v in ex.items()}, draws=args.draws
        )
        holm_res = ic.holm(
            {f"A+{x}": boot.get(f"A+{x}", (np.nan, None))[1] for x in RISKY},
            alpha=0.10,
            m=4,
        )
    s1m = allm.set_index("config")
    for k in ("IS", "HO", "full"):
        allm[f"{k}_dSharpe_vs_S1"] = (
            allm[f"{k}_sharpe"] - s1m.loc["A+S1", f"{k}_sharpe"]
            if "A+S1" in res and f"{k}_sharpe" in allm
            else np.nan
        )
    allm["IS_boot_p"] = allm["config"].map(lambda k: boot.get(k, (np.nan,) * 4)[1])
    allm["IS_boot_ci_lo"] = allm["config"].map(lambda k: boot.get(k, (np.nan,) * 4)[2])
    allm["IS_boot_ci_hi"] = allm["config"].map(lambda k: boot.get(k, (np.nan,) * 4)[3])
    allm["holm_reject"] = allm["config"].map(
        lambda k: holm_res[k][0] if k in holm_res else np.nan
    )
    allm["holm_p_adj"] = allm["config"].map(
        lambda k: holm_res[k][1] if k in holm_res else np.nan
    )
    main_t = allm[allm["group"] == "main"]
    sens_t = allm[allm["group"] == "sens"]
    main_t.to_csv(os.path.join(OUT, "combined_main.csv"), index=False)
    sens_t.to_csv(os.path.join(OUT, "combined_sensitivity.csv"), index=False)
    pd.DataFrame(frows).to_csv(os.path.join(OUT, "funding.csv"), index=False)
    byy = pd.concat(yrows) if yrows else pd.DataFrame()
    byy.to_csv(os.path.join(OUT, "by_year.csv"), index=False)

    # ---- standalone sleeves (excess of rf) + deflated Sharpe (S1 + 4 risky)
    st_rows, ex_is = [], {}
    rfs = pd.Series(rf, index=dates)
    for sid in ["S1"] + RISKY + ["S3a_delist30"] + BENCH:
        s = sl.get(sid)
        if s is None:
            st_rows.append({"sleeve": sid, "status": "pending"})
            continue
        sr = pd.Series(s.ret, index=dates).iloc[1:]
        rec = {"sleeve": sid, "status": "ok", "n_missing_days": s.n_missing}
        for per, rng in PERIODS.items():
            x = sr[(sr.index >= rng[0]) & (sr.index <= rng[1])]
            m = ic.metrics(x, rfs)
            for k in ("cagr", "vol", "sharpe", "maxdd", "calmar"):
                rec[f"{per}_{k}"] = m.get(k, np.nan)
        rec["turnover_ann"] = float(s.turnover[1:].sum() / ((len(dates) - 1) / 252))
        rec["int_cost_bps_yr"] = (
            float(s.cost[1:].sum() / ((len(dates) - 1) / 252)) * 1e4
        )
        st_rows.append(rec)
        if sid in ["S1"] + RISKY:
            x = sr[(sr.index >= ic.IS[0]) & (sr.index <= ic.IS[1])]
            ex_is[sid] = x - rfs.reindex(x.index)
    dsr = ic.dsr_table(ex_is) if len(ex_is) >= 2 else {}
    stand = pd.DataFrame(st_rows)
    stand["dsr_prob"] = stand["sleeve"].map(lambda k: dsr.get(k, (np.nan,) * 4)[0])
    stand["dsr_sr0_ann"] = stand["sleeve"].map(lambda k: dsr.get(k, (np.nan,) * 4)[1])
    stand["dsr_n_trials"] = stand["sleeve"].map(lambda k: dsr.get(k, (np.nan,) * 4)[3])
    stand.to_csv(os.path.join(OUT, "standalone.csv"), index=False)

    # ---- verdicts (prereg section 7)
    stress = read_optional("stress_long.csv")
    feas_df = read_optional("s3a_feasibility.csv")
    etf_val = read_optional("etf_validation.csv")
    lh = long_history_dd(stress)
    feas = s3a_feasible(feas_df)
    m_ = allm.set_index("config")

    def g(cfg, col):
        if cfg not in res or col not in m_.columns:
            return None
        v = m_.loc[cfg, col]
        return None if v is None or (isinstance(v, float) and not np.isfinite(v)) else v

    vrows = []
    if "A+S0" in res and "A+S1" in res:
        v, gates = ic.verdict_s1(
            {
                "unfunded_is": g("A+S1", "IS_unfunded"),
                "unfunded_ho": g("A+S1", "HO_unfunded"),
                "cagr_s1_is": g("A+S1", "IS_cagr"),
                "cagr_s0_is": g("A+S0", "IS_cagr"),
                "cagr_s1_ho": g("A+S1", "HO_cagr"),
                "cagr_s0_ho": g("A+S0", "HO_cagr"),
                "maxdd_s1": g("A+S1", "full_maxdd"),
                "maxdd_s0": g("A+S0", "full_maxdd"),
            }
        )
        vrows.append({"config": "A+S1", "verdict": v, **gates})
    else:
        vrows.append({"config": "A+S1", "verdict": "PENDING"})
    rec_in = {}
    for x in RISKY:
        cfg = f"A+{x}"
        lhx = lh.get(x, {})
        mm = {
            "unfunded_is": g(cfg, "IS_unfunded"),
            "unfunded_ho": g(cfg, "HO_unfunded"),
            "trade_list_match": g(cfg, "trades_match_S1"),
            "d_sharpe_is": g(cfg, "IS_dSharpe_vs_S1"),
            "holm_reject": g(cfg, "holm_reject"),
            "d_sharpe_ho": g(cfg, "HO_dSharpe_vs_S1"),
            "maxdd_is": g(cfg, "IS_maxdd"),
            "maxdd_spy_is": g("A+SPY", "IS_maxdd"),
            "lh_dd_2000": lhx.get("2000"),
            "lh_dd_2007": lhx.get("2007"),
            "is_s3a": x == "S3a",
            "feasible": feas,
        }
        v, gates = ic.verdict_risky(mm)
        rec_in[cfg] = (v, mm["d_sharpe_is"] or -9, mm["d_sharpe_ho"] or -9)
        vrows.append(
            {
                "config": cfg,
                "verdict": v,
                **gates,
                **{k: mm[k] for k in mm if k not in ("is_s3a",)},
                "boot_p": boot.get(cfg, (np.nan,) * 4)[1],
            }
        )
    verd = pd.DataFrame(vrows)
    verd["recommended"] = verd["config"] == ic.recommend(rec_in)
    verd.to_csv(os.path.join(OUT, "verdicts.csv"), index=False)

    # ---- tables.md
    pct = "{:.2%}"
    f2 = "{:.2f}"
    L = ["# Idle-cash sleeve study: tables (generated)\n"]
    L.append(
        "Generated by `scripts/research/idle_cash/run_study.py` from "
        "`src/research/idle_cash.py`, spec `docs/PREREG_IDLE_CASH.md`. Combined "
        "account start $100k at the close of 2016-01-29 (first return 2016-02-01), "
        "daily to 2026-12-02; IS 2016-02-01..2023-12-29, HO 2024-01-02..2026-12-02 "
        "split the one continuous run. Sharpe = annualised daily excess over DTB3 "
        "(rf.parquet); MaxDD within each period. 'pending' = sleeve file missing.\n"
    )
    L.append("## Reproduction gate (prereg section 1)\n")
    L.append(
        md_table(
            gate,
            {
                "cagr_ref": pct, "cagr": pct, "sharpe_ref": f2, "sharpe": f2,
                "maxdd_ref": pct, "maxdd": pct, "cagr_rel_err": pct,
                "sharpe_rel_err": pct,
            },
        )  # fmt: skip
        + "\n"
    )
    L.append(
        "Reference = `results/tpsl_grid_configs.csv` row +5/-5 (raw daily returns of "
        "the 10 %-slot A + cash portfolio, no rf). The A-only account is the "
        "simulator's S0 configuration on the same trade set and window.\n"
    )
    show = ["config", "status"]
    for per in ("IS", "HO"):
        show += [f"{per}_{k}" for k in ("cagr", "vol", "sharpe", "maxdd", "calmar")]
    fm = {
        c: (pct if any(x in c for x in ("cagr", "vol", "maxdd")) else f2) for c in show
    }
    L.append("## Combined account, primary rule F-b, w_R = 60 %\n")
    L.append(md_table(main_t.reindex(columns=show), fm) + "\n")
    show2 = [
        "config", "IS_dSharpe_vs_S1", "IS_boot_p", "IS_boot_ci_lo", "IS_boot_ci_hi",
        "holm_p_adj", "holm_reject", "HO_dSharpe_vs_S1", "IS_corr_sleeve_a",
        "HO_corr_sleeve_a", "full_sharpe", "full_maxdd",
    ]  # fmt: skip
    L.append(
        "### Delta Sharpe vs A + S1 (paired stationary block bootstrap, IS, mean block "
        f"21 d, {args.draws} draws, seed 7; Holm over the 4 risky configs at 0.10; "
        "missing configs count as p = 1)\n"
    )
    fm2 = {c: f2 for c in show2[1:]}
    fm2.update({"IS_boot_p": "{:.4f}", "holm_p_adj": "{:.4f}", "full_maxdd": pct})
    fm2["holm_reject"] = None
    L.append(md_table(main_t.reindex(columns=show2), fm2) + "\n")
    show3 = [
        "config", "full_unfunded", "trades_match_S1", "max_size_diff",
        "rk_turnover_int_ann", "rk_turnover_flow_ann", "tb_turnover_ann",
        "cost_bps_yr", "interest_bps_yr", "avg_cash", "avg_tbill", "avg_risky", "avg_a",
    ]  # fmt: skip
    fm3 = {c: f2 for c in show3[4:]}
    fm3.update({k: pct for k in ("avg_cash", "avg_tbill", "avg_risky", "avg_a")})
    fm3["max_size_diff"] = "{:.2e}"
    L.append("### Account mechanics (full run)\n")
    L.append(md_table(allm.reindex(columns=show3), fm3) + "\n")
    L.append(
        "Turnover = one-way traded value / prior-close equity, per year (int = the "
        "sleeve's own rebalancing, flow = monthly resets + funding sales, tb = T-bill "
        "tier). cost_bps_yr = all sleeve / T-bill trading costs incl. the 5 bps delay "
        "penalty, bps of equity per year; interest = F-c margin interest. Turnover is "
        "also the tax note: trend and factor sleeve realisations are mostly short-term "
        "(ordinary rates).\n"
    )
    fd = pd.DataFrame(frows)
    if not fd.empty:
        L.append("## Funding (A signals)\n")
        fcols = [
            "config", "period", "n_signals", "n_taken", "n_cap_limited", "n_unfunded",
            "n_partial", "n_short_capbound", "pct_unfunded", "n_tb_sale", "n_rk_sale",
            "n_unsettled_funded", "n_gfv_risk",
        ]  # fmt: skip
        L.append(
            md_table(fd[fd["period"] != "full"][fcols], {"pct_unfunded": pct}) + "\n"
        )
        L.append(
            "cap_limited = A's own caps (10 open, gross <= 100 % of prior-close "
            "equity) cut or skip the request. short_capbound = a cap-cut request whose "
            "funding fell short only because every sellable layer was already sold "
            "(account fully in A; gap = sale costs + intraday move): taken, NOT "
            "counted as unfunded (interpretation). unfunded = any other shortfall "
            "(partial = taken at a smaller size). gfv_risk = entry funded by unsettled sale proceeds (T+2 before "
            "2024-05-28, T+1 after) and the A position closed before they settled "
            "(cash-account good-faith-violation risk; margin accounts are exempt).\n"
        )
    L.append("## Sensitivities (not gates)\n")
    L.append(md_table(sens_t.reindex(columns=show + ["full_unfunded"]), fm) + "\n")
    L.append(
        "costs x2 doubles the sleeve's internal cost, every flow cost and the 5 bps "
        "delay penalty, not A's own costs or the margin spread. F-a: no T-bill tier, "
        "no intraday sales, w_R = 1 - B. F-c: B = 0, margin debit at rf + 2.5 %/yr "
        "repaid at the close from the T-bill tier then the risky sleeve.\n"
    )
    L.append("## Standalone sleeves (excess of DTB3) and deflated Sharpe\n")
    scol = ["sleeve", "status"]
    for per in ("IS", "HO", "full"):
        scol += [f"{per}_{k}" for k in ("cagr", "sharpe", "maxdd")]
    scol += ["turnover_ann", "int_cost_bps_yr", "dsr_prob", "dsr_n_trials"]
    sfm = {c: (pct if ("cagr" in c or "maxdd" in c) else f2) for c in scol[2:]}
    sfm["dsr_prob"] = "{:.3f}"
    sfm["dsr_n_trials"] = "{:.0f}"
    L.append(md_table(stand.reindex(columns=scol), sfm) + "\n")
    L.append(
        "DSR: Bailey-Lopez de Prado probability of each standalone IS excess series, "
        "N = S1 + the risky sleeves available (target 5), trial dispersion from their "
        "daily Sharpes. Not a gate.\n"
    )
    L.append("## Verdicts (prereg section 7, applied by code)\n")
    L.append(md_table(verd) + "\n")
    if not lh:
        L.append("Long-history drawdowns (G4): stress_long.csv absent -> pending.\n")
    if feas is None:
        L.append("S3a feasibility: s3a_feasibility.csv absent/unreadable -> pending.\n")
    if not byy.empty:
        L.append("## By calendar year (primary configs)\n")
        piv = byy.pivot(index="year", columns="config", values="ret")
        L.append(md_table(piv, {c: pct for c in piv.columns}, index=True) + "\n")
        piv = byy.pivot(index="year", columns="config", values="sharpe")
        L.append("Sharpe by year (excess of DTB3):\n")
        L.append(md_table(piv, {c: f2 for c in piv.columns}, index=True) + "\n")
    for nm, df in (
        ("stress_long.csv", stress),
        ("etf_validation.csv", etf_val),
        ("s3a_feasibility.csv", feas_df),
    ):
        L.append(f"## {nm}\n")
        L.append((md_table(df) if df is not None else "(not present: pending)") + "\n")
    if rf_s is None:
        L.append("WARNING: rf.parquet missing; Sharpe computed with rf = 0.\n")
    text = "\n".join(L)
    try:
        with open(os.path.join(OUT, "tables.md"), "w", encoding="utf-8") as fh:
            fh.write(text)
        print("wrote", os.path.join(OUT, "tables.md"))
    except OSError:
        with open(os.path.join(OUT, "tables.txt"), "w", encoding="utf-8") as fh:
            fh.write(text)
        print("wrote", os.path.join(OUT, "tables.txt"))
    print(verd.to_string())
    print(
        main_t.reindex(
            columns=["config", "IS_sharpe", "HO_sharpe", "IS_maxdd", "IS_dSharpe_vs_S1"]
        ).to_string()
    )


if __name__ == "__main__":
    main()

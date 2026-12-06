"""Build sleeve S3a (docs/PREREG_IDLE_CASH.md §2) and its feasibility gate.

Usage (repo root; ``CLEANINSIDER_DATA`` -> data root holding the caches):
  python scripts/research/idle_cash/build_s3a.py tickers  # PIT cik -> ticker by month
  python scripts/research/idle_cash/build_s3a.py fetch    # missing Alpaca daily bars
  python scripts/research/idle_cash/build_s3a.py build    # universe, sleeves, gate

Inputs: CACHE/sec/xbrl_facts.parquet (``python -m src.research.xbrl_pit download``
then ``extract``), ticker observations (``src.research.ticker_pit``), Alpaca SIP
daily bars (existing caches + CACHE/bars). Outputs: CACHE/sleeves/S3a.parquet,
S3a_delist30.parquet, CACHE/s3a/{holdings,universe_records}.parquet,
results/idle_cash/s3a_feasibility.csv, s3a_universe_monthly.csv,
s3a_delisted20.csv.
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
from src.research import bars, s3a  # noqa: E402
from src.research.ticker_pit import TickerPIT  # noqa: E402
from src.research.xbrl_pit import DATA_ROOT, XbrlPIT  # noqa: E402

MAP_PATH = os.path.join(s3a.S3A_DIR, "cik_ticker_monthly.parquet")
REC_PATH = os.path.join(s3a.S3A_DIR, "universe_records.parquet")
HOLD_PATH = os.path.join(s3a.S3A_DIR, "holdings.parquet")
RES = os.path.join("results", "idle_cash")
FIRST_MONTH, LAST_MONTH = "2016-01", "2026-11"
GATE_N_SIGNALS = 700
GATE_DEAD_SHARE = 0.15
GATE_DEAD_AFTER = pd.Timestamp("2026-06-30")
GATE_FOUND = 16
# prereg §2 criterion 3; last trading day from public deal records (checked
# against the bars, not used for selection)
DELISTED20 = {
    "CELG": "2019-11-20",
    "AGN": "2020-05-08",
    "MON": "2018-06-06",
    "TWX": "2018-06-14",
    "RHT": "2019-07-08",
    "TWTR": "2022-10-27",
    "XLNX": "2022-02-11",
    "ATVI": "2023-10-12",
    "TIF": "2021-01-06",
    "APC": "2019-08-07",
    "AET": "2018-11-28",
    "COL": "2018-11-26",
    "ESRX": "2018-12-20",
    "YHOO": "2017-06-16",
    "S": "2020-03-31",
    "MYL": "2020-11-16",
    "CTXS": "2022-09-29",
    "VMW": "2023-11-21",
    "SIVB": "2023-03-09",
    "FRC": "2023-04-28",
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------- tickers
def stage_tickers() -> None:
    xp = XbrlPIT.load()
    tp = TickerPIT.load()
    cal = s3a.calendar()
    mes = s3a.month_ends(cal, FIRST_MONTH, LAST_MONTH)
    tp_ciks = {int(c) for c in tp._by_cik}
    ciks = sorted(set(xp.share_ciks) & tp_ciks)
    log(
        f"ciks: xbrl shares {len(xp.share_ciks)}, ticker obs {len(tp_ciks)}, "
        f"both {len(ciks)}"
    )
    rows = []
    for j in mes:
        t = cal[j]
        for c, tk in s3a.map_tickers(tp, ciks, t).items():
            rows.append((t, c, tk))
    df = pd.DataFrame(rows, columns=["t", "cik", "ticker"])
    os.makedirs(s3a.S3A_DIR, exist_ok=True)
    df.to_parquet(MAP_PATH, index=False)
    log(f"mapped rows {len(df)}, tickers {df['ticker'].nunique()}")


# ----------------------------------------------------------------------- fetch
def stage_fetch() -> None:
    from dotenv import load_dotenv

    load_dotenv(os.path.join(os.path.dirname(os.path.abspath(DATA_ROOT)), ".env"))
    need = set(pd.read_parquet(MAP_PATH)["ticker"]) | set(DELISTED20) | {"BIL"}
    empty = s3a.empty_symbols()
    missing = sorted(s for s in need if s3a.store_paths(s) is None and s not in empty)
    log(f"need {len(need)}, in caches {len(need) - len(missing)}, fetch {len(missing)}")
    if not missing:
        return
    bars.BAR_DIR = s3a.OWN_BAR_DIR
    client = bars.AlpacaBars(per_minute=90)
    for adj in ("raw", "all"):
        bars.fetch_daily(missing, "2026-12-03T00:00:00Z", adj, client=client)
    log(f"requests {client.n_requests}")


# ----------------------------------------------------------------------- build
def build_universe(xp: XbrlPIT, panel: s3a.Panel, mp: pd.DataFrame):
    cal = panel.cal
    mes = s3a.month_ends(cal, FIRST_MONTH, LAST_MONTH)
    by_t = {t: g for t, g in mp.groupby("t")}
    recs, targets, monthly = [], {}, []
    prev: dict[int, tuple[float, float]] = {}
    for j in mes:
        t = cal[j]
        g = by_t.get(t, mp.iloc[:0])
        elig = panel.eligible(j)
        n_map = n_bars = n_liq = n_sh = 0
        rows = []
        cur: dict[int, tuple[float, float]] = {}
        for cik, tk in zip(g["cik"].to_numpy(), g["ticker"].to_numpy()):
            n_map += 1
            i = panel.idx.get(tk)
            if i is None:
                continue
            n_bars += 1
            if not elig[i]:
                continue
            n_liq += 1
            sh = xp.shares_asof(cik, t)
            if sh is None:
                continue
            n_sh += 1
            ke = int(cal.searchsorted(sh.end, "right")) - 1
            ratio = s3a.split_ratio(panel.factor_at(i, ke), panel.factor_at(i, j))
            px = float(panel.rc[i, j])
            mcap = sh.shares * ratio * px
            cur[int(cik)] = (mcap, px)
            jump = False
            if int(cik) in prev:
                m0, p0 = prev[int(cik)]
                big = mcap / m0 > s3a.MCAP_JUMP or m0 / mcap > s3a.MCAP_JUMP
                jump = bool(big and abs(px / p0 - 1) < s3a.MCAP_JUMP_PX)
            rows.append(
                dict(
                    t=t,
                    cik=int(cik),
                    ticker=tk,
                    row=i,
                    px=px,
                    shares=sh.shares,
                    shares_tag=sh.tag,
                    shares_end=sh.end,
                    split_ratio=ratio,
                    mcap=mcap,
                    jump=jump,
                )
            )
        prev = cur
        u = pd.DataFrame(rows)
        if len(u):
            u["artifact"] = panel.artifact(u["row"].to_numpy(), j)
            ok = ~(u["jump"] | u["artifact"])
            u["mcap_rank"] = np.nan
            r = u.loc[ok, "mcap"].rank(ascending=False, method="first")
            u.loc[ok, "mcap_rank"] = r
            u["in_top"] = u["mcap_rank"] <= s3a.TOP_N
            top = u[u["in_top"]].copy()
            top["mom"] = panel.momentum(top["row"].to_numpy(), j)
            gp = [xp.gp_to_assets_asof(c, t) for c in top["cik"]]
            top["gpa"] = [x.gpa if x else np.nan for x in gp]
            top["gp_method"] = [x.method if x else "" for x in gp]
            top["gp_fy_end"] = [x.fy_end if x else pd.NaT for x in gp]
            rk = top[np.isfinite(top["mom"]) & np.isfinite(top["gpa"])].copy()
            comp, held = s3a.composite_select(rk["mom"], rk["gpa"])
            rk["comp"], rk["held"] = comp, held
            top = top.join(rk[["comp", "held"]])
            top["held"] = top["held"].eq(True)
            u = u.join(top[["mom", "gpa", "gp_method", "gp_fy_end", "comp", "held"]])
            u["held"] = u["held"].eq(True)
        else:
            u = pd.DataFrame(columns=["in_top", "held", "mom", "gpa", "row"])
        held_rows = u.loc[u["held"], "row"].astype(int).tolist() if len(u) else []
        if j + 1 < len(cal):
            targets[j + 1] = {r: 1.0 / len(held_rows) for r in held_rows}
        n_top = int(u["in_top"].sum()) if len(u) else 0
        topu = u[u["in_top"]] if len(u) else u
        monthly.append(
            dict(
                month=str(t.to_period("M")),
                t=t.date(),
                n_mapped=n_map,
                n_with_bars=n_bars,
                n_liquid=n_liq,
                n_liquid_with_shares=n_sh,
                shares_coverage=n_sh / n_liq if n_liq else np.nan,
                n_guard_dropped=int((u["jump"] | u["artifact"]).sum()) if len(u) else 0,
                n_cap_universe=n_top,
                mom_coverage=(
                    float(np.isfinite(topu["mom"]).mean()) if n_top else np.nan
                ),
                gp_coverage=float(np.isfinite(topu["gpa"]).mean()) if n_top else np.nan,
                n_with_signals=(
                    int((np.isfinite(topu["mom"]) & np.isfinite(topu["gpa"])).sum())
                    if n_top
                    else 0
                ),
                n_held=len(held_rows),
            )
        )
        recs.append(u)
        if j == mes[0] or t.month == 12:
            log(
                f"{t.date()} liquid {n_liq} shares {n_sh} top {n_top} "
                f"signals {monthly[-1]['n_with_signals']} held {len(held_rows)}"
            )
    rec = pd.concat([r for r in recs if len(r)], ignore_index=True)
    return rec, targets, pd.DataFrame(monthly)


def summary_line(s: pd.DataFrame, start: str) -> dict:
    r = s.loc[start:, "ret"]
    n = len(r)
    eq = (1 + r).prod()
    yrs = n / 252
    return dict(
        start=start,
        cagr=eq ** (1 / yrs) - 1,
        vol=r.std() * np.sqrt(252),
        turnover_ann=s.loc[start:, "turnover"].sum() / yrs,
        cost_bps_yr=s.loc[start:, "cost"].sum() / yrs * 1e4,
    )


def stage_build() -> None:
    t0 = time.time()
    xp = XbrlPIT.load()
    mp = pd.read_parquet(MAP_PATH)
    cal = s3a.calendar()
    syms = sorted(set(mp["ticker"]) | set(DELISTED20))
    panel = s3a.Panel.load(syms, cal)
    log(f"panel {len(panel.syms)}/{len(syms)} symbols, {time.time() - t0:.0f}s")
    bil = s3a.Panel.load(["BIL"], cal)
    rec, targets, monthly = build_universe(xp, panel, mp)
    rec.drop(columns=["row"]).to_parquet(REC_PATH, index=False)
    log(f"universe built {time.time() - t0:.0f}s")

    # holdings
    h = rec[rec["held"]].copy()
    h["weight"] = 1.0 / h.groupby("t")["ticker"].transform("size")
    h = h.rename(columns={"t": "rebalance_date"})
    h[["rebalance_date", "ticker", "cik", "weight", "mcap", "mom", "gpa"]].to_parquet(
        HOLD_PATH, index=False
    )

    # sleeves
    rebal_days = sorted(targets)
    bil_arr = (bil.ac[0], bil.ao[0])
    os.makedirs(s3a.SLEEVE_DIR, exist_ok=True)
    out = {}
    for name, hc in (("S3a", 0.0), ("S3a_delist30", s3a.DELIST_HAIRCUT)):
        s = s3a.simulate(
            cal,
            targets,
            panel.ac,
            panel.ao,
            panel.rc,
            panel.adv_before,
            panel.last_valid,
            rebal_days,
            bil=bil_arr,
            delist_haircut=hc,
        )
        s.to_parquet(os.path.join(s3a.SLEEVE_DIR, f"{name}.parquet"))
        out[name] = s
        log(f"{name} written")
    s = out["S3a"]
    tdays = {cal[k]: k for k in rebal_days}
    turn = s.loc[s["rebal"], "turnover"]
    monthly["turnover"] = [
        float(turn.get(cal[j + 1], np.nan)) if j + 1 < len(cal) else np.nan
        for j in s3a.month_ends(cal, FIRST_MONTH, LAST_MONTH)
    ]
    del tdays
    n_del = n_low = 0
    ends = rebal_days[1:] + [len(cal) - 1]
    for k0, k1 in zip(rebal_days, ends):
        for r in targets[k0]:
            lv = panel.last_valid[r]
            if k0 <= lv < k1 and lv < len(cal) - 1:
                n_del += 1
                n_low += bool(panel.rc[r, lv] < s3a.DELIST_PX)
    log(f"held positions delisted mid-month: {n_del} (last close < $5: {n_low})")
    os.makedirs(RES, exist_ok=True)
    monthly.to_csv(os.path.join(RES, "s3a_universe_monthly.csv"), index=False)

    gate(panel, rec, monthly, mp, xp)
    for name, sl in out.items():
        for start in ("2016-02-01", "2017-02-01"):
            log(f"{name} {summary_line(sl, start)}")
    log(f"done {time.time() - t0:.0f}s")


# ------------------------------------------------------------------------ gate
def gate(panel, rec, monthly, mp, xp) -> None:
    cal = panel.cal
    rows = []
    med = float(monthly["n_with_signals"].median())
    rows.append(
        ("1_median_names_with_both_signals", med, GATE_N_SIGNALS, med >= GATE_N_SIGNALS)
    )
    t0 = cal[s3a.month_ends(cal, FIRST_MONTH, FIRST_MONTH)[0]]
    top0 = rec[(rec["t"] == t0) & rec["in_top"]]
    lv = np.array([panel.last_valid[panel.idx[tk]] for tk in top0["ticker"]])
    dead = cal[np.clip(lv, 0, None)] <= GATE_DEAD_AFTER
    share = float(dead.mean()) if len(dead) else np.nan
    rows.append(
        (
            "2_share_top1000_2016-01_no_bar_after_2026-06-30",
            share,
            GATE_DEAD_SHARE,
            share >= GATE_DEAD_SHARE,
        )
    )
    d20 = delisted20(panel, rec, mp)
    n_found = int(d20["found"].sum())
    rows.append(
        ("3_delisted_large_caps_found", n_found, GATE_FOUND, n_found >= GATE_FOUND)
    )
    g = pd.DataFrame(rows, columns=["criterion", "value", "threshold", "pass"])
    g.to_csv(os.path.join(RES, "s3a_feasibility.csv"), index=False)
    d20.to_csv(os.path.join(RES, "s3a_delisted20.csv"), index=False)
    log("\n" + g.to_string(index=False))
    log("\n" + d20.to_string(index=False))


def delisted20(panel, rec, mp) -> pd.DataFrame:
    cal = panel.cal
    out = []
    for tk, last in DELISTED20.items():
        last = pd.Timestamp(last)
        year = last.year - 1
        mes = [cal[j] for j in s3a.month_ends(cal, f"{year}-01", f"{year}-12")]
        i = panel.idx.get(tk)
        why, best_rank = "", np.nan
        bars_until = None
        if i is None:
            why = "no Alpaca bars for symbol"
        else:
            v = np.flatnonzero(
                np.isfinite(panel.ac[i]) & (cal <= last + pd.Timedelta(days=10))
            )
            bars_until = cal[v[-1]].date() if v.size else None
        m = mp[(mp["ticker"] == tk) & mp["t"].isin(mes)]
        r = rec[(rec["ticker"] == tk) & rec["t"].isin(mes)]
        prices_ok = bars_until is not None and (
            pd.Timestamp(bars_until) >= last - pd.Timedelta(days=10)
        )
        in_top = r[r["in_top"].astype(bool)] if len(r) else r
        if len(r):
            best_rank = float(r["mcap_rank"].min())
        found = bool(len(in_top) and prices_ok)
        if not why:
            if not len(m):
                why = "no PIT cik->ticker mapping in last full year"
            elif not len(r):
                why = "not liquid or no XBRL shares fact"
            elif not len(in_top):
                why = "outside top 1000 or data guard"
            elif not prices_ok:
                why = "bars end before delisting"
            else:
                why = "found"
        out.append(
            dict(
                ticker=tk,
                expected_last_day=last.date(),
                last_full_year=year,
                bars_until=bars_until,
                ciks=",".join(sorted({str(c) for c in m["cik"]})),
                months_mapped=len(m),
                months_in_top1000=len(in_top),
                best_mcap_rank=best_rank,
                found=found,
                why=why,
            )
        )
    return pd.DataFrame(out)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    {"tickers": stage_tickers, "fetch": stage_fetch, "build": stage_build}.get(
        cmd, lambda: print(__doc__)
    )()

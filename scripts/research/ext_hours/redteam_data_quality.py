"""Red-team data checks for the extended-hours study (no returns are computed).

Quantifies, for the out-of-RTH liquid CEO/CFO events of docs/PREREG_EXT_HOURS.md:
timestamp granularity, SIP extended-hours bar quality in the fill window,
reference-price staleness, minute/daily coverage, guard drop counts and fill
mechanics (trigger-bar composition). Prices AFTER the fill window are never read.

Run from the worktree root:
    python scripts/research/ext_hours/redteam_data_quality.py --data <main>/data
Writes per-event / per-bar tables to <data>/research_ext_hours/ (git-ignored) and
prints the summary used in results/ext_hours/redteam_data.md.
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
from src.research.backtest_v2 import EARLY_CLOSES  # noqa: E402

ET = "America/New_York"
L_MIN = 2
NOTIONAL = 10_000.0
CAP = 0.10
KS = (0, 50)
NS = (10, 60, None)  # None = session end


def classify(ts: pd.Timestamp, tdays: pd.DatetimeIndex, tset: set):
    """Return (group, decision, session_end, order_day) per the prereg."""
    day = ts.tz_localize(None).normalize()
    m = ts.hour * 60 + ts.minute + ts.second / 60
    is_td = day in tset
    early = day in EARLY_CLOSES
    close = 780 if early else 960
    ah_end = 1020 if early else 1200
    if is_td and 240 <= m < 560:
        dec = ts + pd.Timedelta(minutes=L_MIN)
        return "PRE", dec, day.tz_localize(ET) + pd.Timedelta(minutes=570), day
    if is_td and close <= m < ah_end - 10:
        dec = ts + pd.Timedelta(minutes=L_MIN)
        return "AH", dec, day.tz_localize(ET) + pd.Timedelta(minutes=ah_end), day
    if (is_td and m >= ah_end - 10) or (not is_td) or m < 240:
        if is_td and m < 240:
            s = day
        else:
            s = tdays[tdays.searchsorted(day, "right")]
        dec = s.tz_localize(ET) + pd.Timedelta(hours=4)
        return "OVN", dec, s.tz_localize(ET) + pd.Timedelta(minutes=570), s
    if is_td and 560 <= m < 570:
        return "EXCL_0920", pd.NaT, pd.NaT, day
    if is_td and close - 10 <= m < close:
        return "EXCL_1550", pd.NaT, pd.NaT, day
    return "RTH", pd.NaT, pd.NaT, day


def load_day(data: str, d: pd.Timestamp, cache: dict) -> pd.DataFrame | None:
    key = d.strftime("%Y-%m-%d")
    if key not in cache:
        fp = os.path.join(data, "bars", "minute", f"{key}.parquet")
        if os.path.exists(fp):
            b = pd.read_parquet(fp)
            b["ts"] = b["t"].dt.tz_convert(ET)
            syms = set(open(fp + ".syms").read().split())
            cache[key] = (b, syms)
        else:
            cache[key] = (None, set())
        if len(cache) > 6:
            cache.pop(next(iter(cache)))
    return cache[key]


def event_bars(data, sym, files, cache):
    parts, in_syms = [], []
    for d in files:
        b, syms = load_day(data, d, cache)
        in_syms.append(sym in syms)
        if b is not None:
            parts.append(b[b["sym"] == sym])
    if not parts:
        return None, in_syms
    g = pd.concat(parts).drop_duplicates("t").sort_values("t")
    return g.reset_index(drop=True), in_syms


def analyse(data: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    ev = pd.read_parquet(os.path.join(data, "research", "events.parquet"))
    ev = ev[ev["r_liquid_ceocfo"]].copy()
    spy = pd.read_parquet(os.path.join(data, "bars", "daily_raw", "SPY.parquet"))
    tdays = pd.DatetimeIndex(pd.to_datetime(spy["date"]).dt.normalize())
    tset = set(tdays)
    cl = [classify(t, tdays, tset) for t in ev["acceptance_dt"]]
    ev["group"] = [c[0] for c in cl]
    ev["decision"] = [c[1] for c in cl]
    ev["sess_end"] = [c[2] for c in cl]
    ev["order_day"] = [c[3] for c in cl]
    rows, bar_rows = [], []
    cache: dict = {}
    oo = ev[ev["group"].isin(["AH", "PRE", "OVN"])].sort_values("acceptance_dt")
    for r in oo.itertuples():
        acc_day = r.acceptance_dt.tz_localize(None).normalize()
        files = [acc_day]
        prev_td = tdays[tdays.searchsorted(r.order_day, "left") - 1]
        if r.group == "PRE":
            files = [prev_td, acc_day]
        b, in_syms = event_bars(data, r.ticker, files, cache)
        dec = r.decision
        dec_floor = dec.floor("min")
        dec_ceil = dec_floor if dec_floor == dec else dec_floor + pd.Timedelta("1min")
        # last RTH session before the order (for PRE/OVN: previous trading day;
        # AH: the same day)
        last_rth_day = r.order_day if r.group == "AH" else prev_td
        cmin = 780 if last_rth_day in EARLY_CLOSES else 960
        rth_open = last_rth_day.tz_localize(ET) + pd.Timedelta(minutes=570)
        rth_close = last_rth_day.tz_localize(ET) + pd.Timedelta(minutes=cmin)
        out = dict(
            event_id=r.event_id,
            ticker=r.ticker,
            group=r.group,
            acceptance_dt=r.acceptance_dt,
            decision=dec,
            order_day=r.order_day,
            in_syms=all(in_syms),
            has_bars=b is not None and len(b) > 0,
            px_ratio=r.px_prev / r.price if r.price else np.nan,
        )
        if b is None or len(b) == 0:
            rows.append(out)
            continue
        hist = b[(b["ts"] < dec_floor) & (b["ts"] >= rth_open)]
        if len(hist):
            last = hist.iloc[-1]
            ref = float(last["c"])
            out["ref"] = ref
            out["ref_age_min"] = (dec - (last["ts"] + pd.Timedelta("1min"))) / (
                pd.Timedelta("1min")
            )
            out["ref_kind"] = "ext" if last["ts"] >= rth_close else "rth"
            out["ref_is_close_bar"] = bool(
                last["ts"] == rth_close - pd.Timedelta("1min")
            )
            h15 = hist[hist["ts"] + pd.Timedelta("1min") <= dec - pd.Timedelta("15min")]
            if len(h15):
                out["ref15_dev"] = float(h15.iloc[-1]["c"]) / ref - 1
            # print count in the 30 min before decision
            out["n_bars_prev30"] = int(
                (hist["ts"] >= dec_floor - pd.Timedelta("30min")).sum()
            )
        else:
            out["ref_kind"] = "fallback_daily"
            ref = np.nan
        for n in NS:
            end = r.sess_end - pd.Timedelta("1min")
            if n is not None:
                end = min(dec + pd.Timedelta(minutes=n), end)
            w = b[(b["ts"] >= dec_ceil) & (b["ts"] < end)]
            tag = "end" if n is None else str(n)
            out[f"nbars_{tag}"] = len(w)
            cap = (np.floor(CAP * w["v"]) * w["vw"]).sum()
            out[f"cap10_{tag}"] = float(cap)
            out[f"dvol_{tag}"] = float((w["v"] * w["vw"]).sum())
            if n is None:
                ww = w.copy()
            if np.isfinite(ref):
                for k in KS:
                    lim = ref * (1 + k / 1e4)
                    trig = w[w["l"] < lim]
                    out[f"trig_k{k}_{tag}"] = len(trig) > 0
                    if n == 60 and len(trig):
                        t0 = trig.iloc[0]
                        out[f"trig_k{k}_n"] = int(t0["n"])
                        out[f"trig_k{k}_wick_only"] = bool(
                            min(t0["o"], t0["c"]) >= lim and t0["vw"] >= lim
                        )
                        out[f"trig_k{k}_deep2"] = bool(t0["l"] < ref * 0.98)
                        out[f"trig_k{k}_vw_gap"] = lim / float(t0["vw"]) - 1
                        out[f"trig_k{k}_delay"] = (t0["ts"] - dec) / pd.Timedelta(
                            "1min"
                        )
                        sh = np.floor(NOTIONAL / lim)
                        fillable = np.minimum(np.floor(CAP * trig["v"]), sh).cumsum()
                        out[f"trig_k{k}_frac60"] = float(
                            min(fillable.iloc[-1], sh) / sh
                        )
        rows.append(out)
        # bar-level stats in the session-end window, with the previous close
        if len(ww):
            prev_c = np.r_[ref, ww["c"].to_numpy()[:-1]]
            mins_after = (ww["ts"] - dec) / pd.Timedelta("1min")
            bar_rows.append(
                pd.DataFrame(
                    dict(
                        event_id=r.event_id,
                        group=r.group,
                        hour=ww["ts"].dt.hour.to_numpy(),
                        mins_after=mins_after.to_numpy(),
                        n=ww["n"].to_numpy(),
                        v=ww["v"].to_numpy(),
                        dvol=(ww["v"] * ww["vw"]).to_numpy(),
                        low_vs_prev=ww["l"].to_numpy() / prev_c - 1,
                        wick=ww["l"].to_numpy()
                        / np.minimum(ww["o"].to_numpy(), ww["c"].to_numpy())
                        - 1,
                        hl=ww["h"].to_numpy() / ww["l"].to_numpy() - 1,
                    )
                )
            )
    return pd.DataFrame(rows), pd.concat(bar_rows, ignore_index=True), ev


def pct(x) -> str:
    return f"{100 * float(np.mean(x)):.1f}%"


def summarise(evs: pd.DataFrame, bars: pd.DataFrame, ev_all: pd.DataFrame, data):
    print("== group counts (r_liquid_ceocfo, all years)")
    print(ev_all["group"].value_counts().to_string())
    print("\n== timestamp granularity (out-of-RTH)")
    oo = ev_all[ev_all["group"].isin(["AH", "PRE", "OVN"])]
    a = oo["acceptance_dt"]
    print(
        f"n={len(a)} sec==0 {pct(a.dt.second == 0)} (uniform 1.7%), "
        f"min%5==0&sec==0 {pct((a.dt.second == 0) & (a.dt.minute % 5 == 0))}, "
        f"min==0&sec==0 {pct((a.dt.second == 0) & (a.dt.minute == 0))}"
    )
    cnt = np.bincount(a.dt.second, minlength=60)
    chi = ((cnt - cnt.mean()) ** 2 / cnt.mean()).sum()
    print(f"seconds chi2(59)={chi:.1f}  max/min bin {cnt.max()}/{cnt.min()}")
    mcnt = np.bincount(a.dt.minute, minlength=60)
    print(
        f"minute-of-hour chi2(59)={((mcnt - mcnt.mean()) ** 2 / mcnt.mean()).sum():.1f}"
    )
    hm = a.dt.hour * 60 + a.dt.minute
    print("hour histogram:", a.dt.hour.value_counts().sort_index().to_dict())
    print(
        f"before 06:00 {int((hm < 360).sum())}, >= 22:00 {int((hm >= 1320).sum())}, "
        f"17:30-17:35 {int(((hm >= 1050) & (hm < 1055)).sum())}"
    )
    by_year = oo.groupby(oo["acceptance_dt"].dt.year)["acceptance_dt"].apply(
        lambda s: round(100 * (s.dt.second == 0).mean(), 1)
    )
    print("sec==0 % by year:", by_year.to_dict())
    early = oo[
        oo["acceptance_dt"].dt.tz_localize(None).dt.normalize().isin(EARLY_CLOSES)
    ]
    print("early-close-day out-of-RTH events:", early["group"].value_counts().to_dict())
    print(
        "events.session vs group:\n",
        pd.crosstab(oo["session"], oo["group"]).to_string(),
    )
    dup = oo.duplicated(["ticker", "acceptance_dt"], keep=False)
    print(f"same ticker+second duplicates: {int(dup.sum())}")

    print("\n== coverage / guards (out-of-RTH events)")
    for g, e in evs.groupby("group"):
        print(
            f"{g}: n={len(e)} sym in .syms {pct(e.in_syms)} has any bars "
            f"{pct(e.has_bars)} px_ratio outside [0.5,2] "
            f"{int(((e.px_ratio < 0.5) | (e.px_ratio > 2)).sum())} "
            f"px_ratio nan {int(e.px_ratio.isna().sum())}"
        )
    # cooldown drop count (5 trading days within the out-of-RTH set)
    spy = pd.read_parquet(os.path.join(data, "bars", "daily_raw", "SPY.parquet"))
    tdays = pd.DatetimeIndex(pd.to_datetime(spy["date"]).dt.normalize())
    e = evs.sort_values("acceptance_dt").copy()
    e["tdi"] = tdays.searchsorted(pd.DatetimeIndex(e["order_day"]))
    last: dict = {}
    keep = []
    for tk, ti in zip(e["ticker"], e["tdi"]):
        if tk in last and ti - last[tk] < 5:
            keep.append(False)
        else:
            keep.append(True)
            last[tk] = ti
    e["keep"] = keep
    print("cooldown drops by group:", e[~e["keep"]]["group"].value_counts().to_dict())
    # delistings: daily_raw ends before S1+5
    short, missing = 0, 0
    s1 = []
    for r in e[e["keep"]].itertuples():
        i = int(r.tdi) + (1 if r.group == "AH" else 0)
        s1.append(i)
        fp = os.path.join(data, "bars", "daily_raw", f"{r.ticker}.parquet")
        if not os.path.exists(fp):
            missing += 1
            continue
        if i + 5 >= len(tdays):
            continue
        dmax = pd.read_parquet(fp, columns=["date"])["date"].max()
        if pd.Timestamp(dmax).normalize() < tdays[i + 5]:
            short += 1
    print(
        f"kept events {int(e['keep'].sum())}: daily_raw missing {missing}, "
        f"daily ends before S1+5 {short}"
    )

    print("\n== window bars after decision (kept events with bars)")
    k = e[e["keep"] & e["has_bars"]]
    for g, x in k.groupby("group"):
        print(
            f"{g} n={len(x)}: zero bars 10m {pct(x.nbars_10 == 0)} 60m "
            f"{pct(x.nbars_60 == 0)} to-end {pct(x.nbars_end == 0)}; median bars "
            f"10/60/end {x.nbars_10.median():.0f}/{x.nbars_60.median():.0f}/"
            f"{x.nbars_end.median():.0f}"
        )
        for tag in ("10", "60", "end"):
            c = x[f"cap10_{tag}"]
            print(
                f"   cap10%%vol {tag}: >= $10k {pct(c >= NOTIONAL)}, >= $5k "
                f"{pct(c >= 5000)}, median ${c.median():,.0f}; window $vol median "
                f"${x[f'dvol_{tag}'].median():,.0f}"
            )
    print("\n== bar quality in the session-end window")
    b = bars[bars["event_id"].isin(k["event_id"])]
    for g, x in b.groupby("group"):
        print(
            f"{g}: bars={len(x)} n==1 {pct(x.n == 1)} n<=3 {pct(x.n <= 3)} median n "
            f"{x.n.median():.0f} median v {x.v.median():.0f} median $vol "
            f"${x.dvol.median():,.0f} p10 $vol ${x.dvol.quantile(0.1):,.0f}; "
            f"10%-cap $ median ${0.1 * x.dvol.median():,.0f}"
        )
        print(
            f"   low<prev close by >2% {pct(x.low_vs_prev < -0.02)}, >5% "
            f"{pct(x.low_vs_prev < -0.05)}; intrabar wick >1% "
            f"{pct(x.wick < -0.01)} >2% {pct(x.wick < -0.02)}; median h/l "
            f"{1e4 * x.hl.median():.0f} bps"
        )
    ah = b[b["group"] == "AH"]
    bucket = pd.cut(ah["hour"], [15, 16, 17, 18, 19, 20], right=False)
    print(
        "AH by hour: ",
        ah.groupby(bucket, observed=True)
        .agg(
            bars=("n", "size"),
            med_dvol=("dvol", "median"),
            n1=("n", lambda s: round(100 * (s == 1).mean(), 1)),
            drop2=("low_vs_prev", lambda s: round(100 * (s < -0.02).mean(), 2)),
        )
        .to_string(),
    )
    ov = b[b["group"] == "OVN"]
    first = ov[ov["mins_after"] < 10]
    print(
        f"OVN 04:00-04:10 bars: n==1 {pct(first.n == 1)} drop>2% "
        f"{pct(first.low_vs_prev < -0.02)} median $vol ${first.dvol.median():,.0f}"
    )

    print("\n== reference staleness")
    for g, x in k.groupby("group"):
        a = x["ref_age_min"]
        print(
            f"{g}: kind {x.ref_kind.value_counts(normalize=True).round(3).to_dict()} "
            f"age median {a.median():.1f} p75 {a.quantile(0.75):.1f} p90 "
            f"{a.quantile(0.9):.1f} min; >30m {pct(a > 30)} >120m {pct(a > 120)}; "
            f"ref = RTH close bar {pct(x.ref_is_close_bar.eq(True))}"
        )
        d = x["ref15_dev"].dropna().abs()
        print(
            f"   15-min-delayed SIP ref vs ref |dev|: median {1e4 * d.median():.0f} "
            f"bps, >50 bps {pct(d > 0.005)}, >100 bps {pct(d > 0.01)}"
        )

    print("\n== trigger mechanics (N=60, informational, no returns)")
    for g, x in k.groupby("group"):
        for kk in KS:
            t = x[x[f"trig_k{kk}_60"].eq(True)]
            if not len(t):
                continue
            print(
                f"{g} k={kk}: trigger {pct(x[f'trig_k{kk}_60'].eq(True))}; "
                f"first trigger bar n==1 {pct(t[f'trig_k{kk}_n'] == 1)} n<=3 "
                f"{pct(t[f'trig_k{kk}_n'] <= 3)}; wick-only (o,c,vw >= limit) "
                f"{pct(t[f'trig_k{kk}_wick_only'])}; low < ref-2% "
                f"{pct(t[f'trig_k{kk}_deep2'])}; median delay "
                f"{t[f'trig_k{kk}_delay'].median():.1f} min; 10%-cap full fill "
                f"{pct(t[f'trig_k{kk}_frac60'] >= 0.999)} mean frac "
                f"{t[f'trig_k{kk}_frac60'].mean():.2f}"
            )
            gap = t[f"trig_k{kk}_vw_gap"]
            print(
                f"   limit vs trigger-bar vwap: median {1e4 * gap.median():.0f} bps, "
                f"p10 {1e4 * gap.quantile(0.1):.0f}, p90 {1e4 * gap.quantile(0.9):.0f}; "
                f"trigger in first decision minute {pct(t[f'trig_k{kk}_delay'] < 1)}"
            )
    return e


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--data",
        default=os.path.join("..", "CleanInsider", "data"),
        help="main checkout data dir (read-only)",
    )
    a = ap.parse_args()
    evs, bars, ev_all = analyse(a.data)
    out = os.path.join(a.data, "research_ext_hours")
    os.makedirs(out, exist_ok=True)
    evs.to_parquet(os.path.join(out, "redteam_events.parquet"), index=False)
    bars.to_parquet(os.path.join(out, "redteam_bars.parquet"), index=False)
    summarise(evs, bars, ev_all, a.data)


if __name__ == "__main__":
    main()

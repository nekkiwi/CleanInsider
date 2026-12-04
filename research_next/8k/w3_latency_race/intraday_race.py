"""Intraday price race around EDGAR acceptance (Yahoo 1-minute bars incl. pre/post).

Minute grid (k = -60 .. +60) anchored on the acceptance minute A0 = floor(accepted, 1min):
  p(k)  = last trade of the 1m bar that ENDS at A0 + k min  (last trade carried forward)
          -> p(0) is the price at the start of the acceptance minute (strictly before
             acceptance); p(1) is the price by the end of the acceptance minute
             (0-60 s after acceptance; the earliest a fast reader could act on).
  v(k)  = volume of that bar (0 when no trade).
  CAR(k) = [ln p(k) - ln p(-60)] - [ln SPY(k) - ln SPY(-60)]   (beta 1)
Baseline (per event): same clock window on up to 5 prior trading days in the fetched
bars -> sigma of 1-min abnormal returns, mean volume per minute.

Outputs: minute_paths.parquet (event x k: car, v, relvol), out/event_race.parquet
(per event: CAR pieces, liquidity, jump times under every threshold), thresholds_tried.csv.

Run from repo root:
  python research_next/8k/w3_latency_race/intraday_race.py fetch     # Yahoo bars (<=1/s)
  python research_next/8k/w3_latency_race/intraday_race.py compute
"""

from __future__ import annotations

import sys
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2]))
import yahoo1m as y1  # noqa: E402
from dissemination_signals import session_of  # noqa: E402

ET = ZoneInfo("America/New_York")
OUT = HERE / "out"
K = np.arange(-60, 61)
MIN = pd.Timedelta(minutes=1)

# threshold grid (every config is logged in thresholds_tried.csv)
PRICE_ABS_BPS = [50, 100, 200]  # |CAR(-60 -> k)| first crossing, also requires |CAR(+60)|>=thr
PRICE_Z = [4, 6, 8]  # single-minute |abnormal return| >= z * sigma_baseline
VOL_X = [5, 10, 20]  # v(k) / baseline >= X and v(k)*p >= $25k
HALF_MOVE_MIN_BPS = [100, 200]  # time CAR first reaches half of CAR(+60), if |CAR(+60)|>=thr


def yahoo_symbol(t: str) -> str:
    return t.replace(".", "-").replace("/", "-")


def events() -> pd.DataFrame:
    ev = pd.read_parquet(HERE / "events_recent.parquet")
    ev["accepted_et"] = pd.to_datetime(ev.accepted_et.astype(str), utc=True).dt.tz_convert(ET)
    ev["session"] = [session_of(t) for t in ev.accepted_et]
    a = ev.accepted_et.dt.tz_convert("UTC")
    ev["in_bar_window"] = (a >= pd.Timestamp("2026-11-05 02:00", tz="UTC")) & (
        a <= pd.Timestamp("2026-12-04 14:00", tz="UTC")
    )
    return ev


def stage_fetch() -> None:
    ev = events()
    ev = ev[ev.in_bar_window & ev.session.isin(["PRE", "RTH", "AH"])]
    ev = ev.sort_values("accepted_et")  # earliest first: the 30-day window is rolling
    need: dict[str, set] = {}
    for r in ev.itertuples():
        for ch in y1.chunks_for(r.accepted_et.tz_convert("UTC").strftime("%Y-%m-%d")):
            need.setdefault(yahoo_symbol(r.ticker), set()).add(ch)
    # order requests by chunk start (oldest first)
    jobs = sorted((ch, s) for s, chs in need.items() for ch in chs)
    print("symbols", len(need), "requests", len(jobs), flush=True)
    for i, (ch, s) in enumerate(jobs):
        y1.load(s, [ch])
        if i % 50 == 0:
            print(i, ch, s, y1.hc.STATS, flush=True)
    print("done", y1.hc.STATS)


def stage_prefetch_cands(groups: str = "c") -> None:
    """Warm the cache before acceptance times are known (file_date based)."""
    import build_recent as br
    import wire_news as wn

    c = br.candidates()
    m = np.zeros(len(c), bool)
    for g in groups:
        m |= c[f"cand_{g}"].values
    c = c[m]
    jobs = set()
    for r in c.itertuples():
        for ch in y1.chunks_for(r.file_date):
            jobs.add((ch, yahoo_symbol(r.ticker)))
    jobs = sorted(jobs)
    print("prefetch", len(jobs), flush=True)
    for i, (ch, s_) in enumerate(jobs):
        y1.load(s_, [ch])
        if i % 100 == 0:
            print(i, ch, s_, y1.hc.STATS, flush=True)
    for t in sorted(set(c.ticker)):
        wn.news(t.replace(".", "-"))
    print("done", y1.hc.STATS)


def price_at(bars: pd.DataFrame, ends: pd.DatetimeIndex) -> np.ndarray:
    """Last close of bars whose END (start+1min) <= each time in `ends`."""
    s = bars.set_index("t").c
    idx = s.index.searchsorted(ends - MIN, side="right") - 1
    out = np.where(idx >= 0, s.values[np.clip(idx, 0, None)], np.nan)
    return out.astype(float)


def vol_at(bars: pd.DataFrame, ends: pd.DatetimeIndex) -> np.ndarray:
    v = bars.set_index("t").v.fillna(0)
    return v.reindex(ends - MIN).fillna(0).values.astype(float)


def window(bars, spy, a0: pd.Timestamp):
    ends = pd.DatetimeIndex([a0 + int(k) * MIN for k in K])
    ps, pm = price_at(bars, ends), price_at(spy, ends)
    v = vol_at(bars, ends)
    with np.errstate(divide="ignore", invalid="ignore"):
        car = (np.log(ps) - np.log(ps[0])) - (np.log(pm) - np.log(pm[0]))
    return car, v, ps


def first_k(mask: np.ndarray) -> float:
    w = np.flatnonzero(mask)
    return float(K[w[0]]) if len(w) else np.nan


def stage_compute() -> None:
    ev = events()
    ev = ev[ev.in_bar_window & ev.session.isin(["PRE", "RTH", "AH"])].copy()
    spy_all = y1.load("SPY", y1.CHUNKS, fetch=False)
    rows, paths = [], []
    for r in ev.itertuples():
        day = r.accepted_et.tz_convert("UTC").strftime("%Y-%m-%d")
        bars = y1.load(yahoo_symbol(r.ticker), y1.chunks_for(day), fetch=False)
        base = dict(adsh=r.adsh, ticker=r.ticker, group=r.group, session=r.session,
                    accepted_et=r.accepted_et, with_202=r.with_202)
        if len(bars) < 50:
            rows.append({**base, "has_bars": False})
            continue
        a0 = r.accepted_et.tz_convert("UTC").floor("min")
        car, v, ps = window(bars, spy_all, a0)
        if np.isnan(ps[0]) or np.isnan(ps[-1]):
            rows.append({**base, "has_bars": False})
            continue
        # liquidity: median RTH $-volume per day over fetched days before the event day
        b = bars.copy()
        b["et"] = b.t.dt.tz_convert(ET)
        b["d"] = b.et.dt.date
        hhmm = b.et.dt.hour * 100 + b.et.dt.minute
        rth = b[(hhmm >= 930) & (hhmm < 1600)]
        dv = (rth.c * rth.v).groupby(rth.d).sum()
        dv_prior = dv[dv.index < r.accepted_et.date()]
        med_dvol = float(dv_prior.median()) if len(dv_prior) else float(dv.median())
        last_px = float(ps[0])
        # baseline: same clock window on prior trading days (up to 5)
        days = sorted({d for d in b.d if d < r.accepted_et.date()})[-5:]
        sig, vb = [], []
        for d in days:
            a0b = a0 - pd.Timedelta(days=(r.accepted_et.date() - d).days)
            cb, vbk, _ = window(bars, spy_all, a0b)
            dr = np.diff(cb)
            dr = dr[np.isfinite(dr)]
            if len(dr) > 10:
                sig.append(np.std(dr))
            vb.append(vbk.mean())
        sigma = float(np.median(sig)) if sig else np.nan
        vbase = float(np.mean(vb)) if vb else np.nan
        relv = v / vbase if vbase and vbase > 0 else np.full_like(v, np.nan)
        dvol_min = v * np.where(np.isfinite(ps), ps, last_px)
        ar1 = np.r_[np.nan, np.diff(car)]
        tot = car[-1]
        i0, i1, i5 = 60, 61, 65  # index of k=0, +1, +5
        row = {
            **base, "has_bars": True, "sigma_1m": sigma, "vbase": vbase,
            "med_dvol_rth": med_dvol, "px": last_px,
            "liquid": (last_px >= 10) and (med_dvol >= 5e6),
            "car_pre": car[i0], "car_m60_p1": car[i1], "car_m60_p5": car[i5], "car_tot": tot,
            "car_0_1": car[i1] - car[i0], "car_1_5": car[i5] - car[i1],
            "car_5_60": tot - car[i5], "car_0_60": tot - car[i0],
            "vol_pre60": v[:i0 + 1].sum(), "vol_post60": v[i1:].sum(),
            "dvol_p1_p5": dvol_min[i1 + 1:i5 + 1].sum(),
            "n_trade_min_post": int((v[i1:] > 0).sum()),
        }
        for thr in PRICE_ABS_BPS:
            ok = abs(tot) >= thr / 1e4
            row[f"jump_abs{thr}"] = first_k(np.abs(car) >= thr / 1e4) if ok else np.nan
        for z in PRICE_Z:
            row[f"jump_z{z}"] = first_k(np.abs(ar1) >= z * sigma) if sigma == sigma else np.nan
        for x in VOL_X:
            row[f"jump_vol{x}"] = first_k((relv >= x) & (dvol_min >= 25_000))
        for thr in HALF_MOVE_MIN_BPS:
            ok = abs(tot) >= thr / 1e4
            row[f"half_move{thr}"] = (
                first_k(np.sign(tot) * car >= 0.5 * abs(tot)) if ok else np.nan
            )
        rows.append(row)
        paths.append(pd.DataFrame({"adsh": r.adsh, "k": K, "car": car, "v": v, "relvol": relv}))
    res = pd.DataFrame(rows)
    res.to_parquet(OUT / "event_race.parquet")
    pd.concat(paths).to_parquet(HERE / "minute_paths.parquet")
    thr = (
        [dict(family="price_abs_cross", value=t, unit="bps", note="first k with |CAR(-60->k)|>=t; event needs |CAR(-60->+60)|>=t") for t in PRICE_ABS_BPS]
        + [dict(family="price_z_1min", value=z, unit="sigma", note="first k with |1-min abnormal return| >= z*sigma(prior-day same window)") for z in PRICE_Z]
        + [dict(family="volume_rel", value=x, unit="x baseline", note="first k with v(k)/mean v(prior days same window)>=x and $vol(k)>=25k") for x in VOL_X]
        + [dict(family="half_move", value=t, unit="bps", note="first k with signed CAR >= 50% of CAR(+60); event needs |CAR(+60)|>=t") for t in HALF_MOVE_MIN_BPS]
    )
    pd.DataFrame(thr).to_csv(HERE / "thresholds_tried.csv", index=False)
    print(res.groupby(["group", "session"]).size())
    print("has_bars", res.has_bars.mean(), "liquid", res.get("liquid", pd.Series()).mean())


if __name__ == "__main__":
    st = sys.argv[1] if len(sys.argv) > 1 else "compute"
    if st == "fetch":
        stage_fetch()
    elif st == "prefetch":
        stage_prefetch_cands(sys.argv[2] if len(sys.argv) > 2 else "c")
    else:
        stage_compute()

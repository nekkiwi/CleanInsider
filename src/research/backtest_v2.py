"""R4: honest event backtester v2.

Conventions
-----------
* All timestamps are tz-aware America/New_York. Minute bars are labelled by bar
  START (Alpaca convention); a bar starting at 10:05 covers [10:05, 10:06).
* Prices: raw (as traded) for entry fills; converted to adjusted units with the
  panel factor of the entry day, so exits measured on the split+dividend adjusted
  series give total returns.
* Costs are one-way, in return units: RTH 7 bps, extended hours 25 bps; scaled by
  `cost_mult`. Net return = gross - c_entry - c_exit.
* No look-ahead: an entry may only use bars that start at/after the decision time;
  the fallthrough open is the first RTH open AFTER the failed window ended; the
  same-day close entry requires acceptance before 15:55.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

ET = "America/New_York"
RTH_COST = 0.0007
EXT_COST = 0.0025
DELAYS = (1, 5, 15, 30, 60)
WIN_MIN = 5
MIN_WINDOW_DOLLARS = 100_000.0


# NYSE scheduled 13:00 early closes 2016-2026 (day after Thanksgiving, Jul 3,
# Christmas Eve when they are trading days).
EARLY_CLOSES = frozenset(
    pd.to_datetime(
        [
            "2016-11-25",
            "2017-07-03",
            "2017-11-24",
            "2018-07-03",
            "2018-11-23",
            "2018-12-24",
            "2019-07-03",
            "2019-11-29",
            "2019-12-24",
            "2020-11-27",
            "2020-12-24",
            "2021-11-26",
            "2022-11-25",
            "2023-07-03",
            "2023-11-24",
            "2024-07-03",
            "2024-11-29",
            "2024-12-24",
            "2025-07-03",
            "2025-11-28",
            "2025-12-24",
            "2026-11-27",
            "2026-12-24",
        ]
    )
)


def close_min(day) -> int:
    """RTH close in minutes after midnight ET for a (naive or aware) date."""
    d = pd.Timestamp(day)
    d = (d.tz_localize(None) if d.tzinfo else d).normalize()
    return 780 if d in EARLY_CLOSES else 960


# ---------------------------------------------------------------- time helpers
def _mins(ts: pd.Timestamp) -> int:
    return ts.hour * 60 + ts.minute


def ceil_minute(ts: pd.Timestamp) -> pd.Timestamp:
    f = ts.floor("min")
    return f if f == ts else f + pd.Timedelta(minutes=1)


def next_rth_open_idx(ts: pd.Timestamp, cal: pd.DatetimeIndex) -> int:
    """Index of the first trading day whose 09:30 open is strictly after `ts`."""
    day = ts.tz_localize(None).normalize()
    i = int(cal.searchsorted(day, "left"))
    if i < len(cal) and cal[i] == day and _mins(ts) < 570:
        return i
    return int(cal.searchsorted(day, "right"))


# ---------------------------------------------------------------- entry rules
@dataclass
class Fill:
    price: float  # raw price
    day_idx: int  # trading-day index of the fill date
    ts: pd.Timestamp  # fill decision/representative time
    cost: float  # one-way cost (before multiplier)
    kind: str  # 'rth' | 'ext' | 'open' | 'close'
    pre_rth: bool  # fill strictly before that day's 09:30 open
    after_close: bool  # fill at/after that day's 16:00 close


def vwap_entry(
    bars: pd.DataFrame,
    t_acc: pd.Timestamp,
    delay_min: int,
    cal_pos: dict,
    min_dollars: float = MIN_WINDOW_DOLLARS,
    win: int = WIN_MIN,
    gate: str = "window",
) -> Fill | None:
    """VWAP of 1-min bars starting in [ceil(t+d), ceil(t+d)+win).

    `bars`: one symbol, columns t (ET), v, vw, sorted by t. Returns None if the
    window is not inside an eligible session (trading day, 04:00-20:00) or the
    liquidity gate fails. gate='window' (spec): dollar volume INSIDE the fill window
    >= min_dollars (known only at window end). gate='prior' (decision-time clean):
    dollar volume in the `win` minutes BEFORE the window start >= min_dollars, and
    the fill window merely needs some volume.
    """
    start = ceil_minute(t_acc + pd.Timedelta(minutes=delay_min))
    end = start + pd.Timedelta(minutes=win)
    day = start.tz_localize(None).normalize()
    if day not in cal_pos:
        return None
    if _mins(start) < 240 or (
        _mins(end) > 1200 or end.normalize() != start.normalize()
    ):
        return None
    if bars is None or len(bars) == 0:
        return None
    lo = bars["t"].searchsorted(start, "left")
    hi = bars["t"].searchsorted(end, "left")
    if hi <= lo:
        return None
    w = bars.iloc[lo:hi]
    v = w["v"].to_numpy(float)
    px = w["vw"].to_numpy(float)
    ok = np.isfinite(px) & (v > 0)
    dollars = float((px[ok] * v[ok]).sum())
    if gate == "prior":
        plo = bars["t"].searchsorted(start - pd.Timedelta(minutes=win), "left")
        pw = bars.iloc[plo:lo]
        pd_ = float(
            (pw["vw"].to_numpy(float) * pw["v"].to_numpy(float))[
                np.isfinite(pw["vw"].to_numpy(float))
            ].sum()
        )
        if pd_ < min_dollars or dollars <= 0:
            return None
    elif dollars < min_dollars:
        return None
    price = dollars / float(v[ok].sum())
    cm = close_min(day)
    rth = _mins(start) >= 570 and _mins(end) <= cm
    return Fill(
        price,
        cal_pos[day],
        start,
        RTH_COST if rth else EXT_COST,
        "rth" if rth else "ext",
        _mins(start) < 570,
        _mins(start) >= cm,
    )


def open_entry(idx: int, d: dict, cal: pd.DatetimeIndex) -> Fill | None:
    if idx >= len(cal) or not np.isfinite(d["ro"][idx]):
        return None
    ts = pd.Timestamp(cal[idx]).tz_localize(ET) + pd.Timedelta(hours=9, minutes=30)
    return Fill(float(d["ro"][idx]), idx, ts, RTH_COST, "open", False, False)


def close_entry(idx: int, d: dict, cal: pd.DatetimeIndex) -> Fill | None:
    if idx >= len(cal) or not np.isfinite(d["rc"][idx]):
        return None
    ts = pd.Timestamp(cal[idx]).tz_localize(ET) + pd.Timedelta(
        minutes=close_min(cal[idx])
    )
    return Fill(float(d["rc"][idx]), idx, ts, RTH_COST, "close", False, True)


def entry_modes() -> list[str]:
    m = []
    for dl in DELAYS:
        m += [f"d{dl}_fall", f"d{dl}_skip"]
    # robustness (added after review): liquidity gate known at decision time
    for dl in (1, 5, 15):
        m += [f"d{dl}_pfall", f"d{dl}_pskip"]
    return m + ["same_close", "next_open", "next_close"]


def compute_entry(
    mode: str,
    t_acc: pd.Timestamp,
    bars: pd.DataFrame | None,
    d: dict,
    cal: pd.DatetimeIndex,
    cal_pos: dict,
) -> Fill | None:
    if mode == "same_close":
        day = t_acc.tz_localize(None).normalize()
        if day not in cal_pos or _mins(t_acc) >= close_min(day) - 5:
            return None
        return close_entry(cal_pos[day], d, cal)
    if mode == "next_open":
        return open_entry(next_rth_open_idx(t_acc, cal), d, cal)
    if mode == "next_close":
        return close_entry(next_rth_open_idx(t_acc, cal), d, cal)
    dl, var = mode[1:].split("_")
    dl = int(dl)
    f = vwap_entry(
        bars, t_acc, dl, cal_pos, gate="prior" if var.startswith("p") else "window"
    )
    if f is not None or var.endswith("skip"):
        return f
    window_end = ceil_minute(t_acc + pd.Timedelta(minutes=dl)) + pd.Timedelta(
        minutes=WIN_MIN
    )
    return open_entry(next_rth_open_idx(window_end, cal), d, cal)


# ---------------------------------------------------------------- exit rules
def _last_valid(arr: np.ndarray, j: int, lo: int) -> tuple[int, float]:
    """Last finite arr value at index <= j and >= lo (delisting => last trade)."""
    for k in range(j, lo - 1, -1):
        if np.isfinite(arr[k]):
            return k, float(arr[k])
    return -1, float("nan")


def fixed_exit(fill: Fill, d: dict, hold: int, last_idx: int):
    """Exit at close of entry day + hold. Returns (exit_idx, exit_adj_px) or None
    if the exit day lies beyond the data end."""
    j = fill.day_idx + hold
    if j > last_idx:
        return None
    k, px = _last_valid(d["ac"], j, fill.day_idx)
    if k < 0:
        return None
    return j, px


def tpsl_exit(
    fill: Fill,
    d: dict,
    last_idx: int,
    tp: float = 0.05,
    sl: float = -0.05,
    max_days: int = 5,
    rem_hi: float | None = None,
    rem_lo: float | None = None,
):
    """Conservative TP/SL on daily bars (adjusted units).

    * day order: entry day (if entered pre-open: full bar incl. open gap; if entered at
      the open: full bar; if entered intraday RTH: rem_hi/rem_lo of the remainder in
      raw units, else skipped), then days +1..+max_days.
    * open beyond a level -> fill at the open; both levels inside one bar -> SL.
    * not hit -> close of entry day + max_days.
    Returns (exit_idx, exit_adj_px, reason) or None.
    """
    j_end = fill.day_idx + max_days
    if j_end > last_idx:
        return None
    f0 = d["factor"][fill.day_idx]
    if not np.isfinite(f0):
        return None
    e = fill.price * f0
    up, dn = e * (1 + tp), e * (1 + sl)
    days = []
    if fill.kind == "open" or fill.pre_rth:
        days.append((fill.day_idx, fill.kind != "open"))
    elif not fill.after_close and rem_hi is not None and np.isfinite(rem_hi):
        hi, lo = rem_hi * f0, rem_lo * f0
        if lo <= dn:
            return fill.day_idx, dn, "sl"
        if hi >= up:
            return fill.day_idx, up, "tp"
    days += [(k, True) for k in range(fill.day_idx + 1, j_end + 1)]
    for k, gap_ok in days:
        o, h, lw = d["ao"][k], d["ah"][k], d["al"][k]
        if not (np.isfinite(o) and np.isfinite(h) and np.isfinite(lw)):
            continue
        if gap_ok and o <= dn:
            return k, float(o), "sl_gap"
        if gap_ok and o >= up:
            return k, float(o), "tp_gap"
        if lw <= dn:
            return k, dn, "sl"
        if h >= up:
            return k, up, "tp"
    k, px = _last_valid(d["ac"], j_end, fill.day_idx)
    if k < 0:
        return None
    return j_end, px, "time"


def rth_remainder(bars: pd.DataFrame | None, fill: Fill):
    """High/low (raw) of RTH minute bars after an intraday RTH fill window."""
    if bars is None or fill.kind != "rth":
        return None, None
    start = fill.ts + pd.Timedelta(minutes=WIN_MIN)
    close = fill.ts.normalize() + pd.Timedelta(minutes=close_min(fill.ts))
    lo = bars["t"].searchsorted(start, "left")
    hi = bars["t"].searchsorted(close, "left")
    if hi <= lo:
        return float("nan"), float("nan")
    w = bars.iloc[lo:hi]
    return float(w["h"].max()), float(w["l"].min())


# ---------------------------------------------------------------- portfolio sim
def simulate_portfolio(
    trades: pd.DataFrame,
    n_days: int,
    spy_ac: np.ndarray,
    slot: float = 0.10,
    gross_cap: float = 1.0,
    ac_lookup=None,
) -> pd.DataFrame:
    """Daily MTM slot portfolio.

    trades columns: entry_idx, entry_ts, exit_idx, e_adj (adjusted entry px),
      x_adj (adjusted exit px), c_in, c_out, after_close (entry after that day's
      close), sym, beta.
    ac_lookup(sym) -> adjusted close array aligned with the calendar.
    Each new position gets min(slot * equity_prev_close, cash); skipped when the
    gross cap leaves < 1% of equity. Entries processed before same-day exits.
    Returns DataFrame [ret, ret_hedged, gross, n_pos, turnover] per day.
    """
    tr = trades.sort_values(["entry_idx", "entry_ts"]).reset_index(drop=True)
    by_day: dict[int, list] = {}
    for r in tr.itertuples(index=False):
        by_day.setdefault(int(r.entry_idx), []).append(r)
    first = int(tr["entry_idx"].min()) if len(tr) else 0
    cash, eq_prev = 1.0, 1.0
    pos: list[dict] = []
    out = np.full((n_days, 5), np.nan)
    spy_r = np.r_[np.nan, spy_ac[1:] / spy_ac[:-1] - 1]
    for t in range(first, n_days):
        traded = 0.0
        hedge_w = sum(p["val"] * p["beta"] for p in pos) / eq_prev if eq_prev > 0 else 0
        for r in by_day.get(t, []):
            gross = sum(p["val"] for p in pos)
            room = gross_cap * eq_prev - gross
            alloc = min(slot * eq_prev, cash, room)
            if alloc < 0.01 * eq_prev:
                continue
            cash -= alloc
            sh = alloc / (r.e_adj * (1 + r.c_in))
            pos.append(
                {
                    "sh": sh,
                    "val": sh * r.e_adj,
                    "exit": int(r.exit_idx),
                    "x": r.x_adj,
                    "c_out": r.c_out,
                    "ac": ac_lookup(r.sym),
                    "ac_ok_from": t + (1 if r.after_close else 0),
                    "beta": r.beta,
                }
            )
            traded += alloc
        keep = []
        for p in pos:
            if t >= p["ac_ok_from"]:
                px = p["ac"][t]
                if np.isfinite(px):
                    p["val"] = p["sh"] * px
            if p["exit"] == t:
                proceeds = p["sh"] * p["x"] * (1 - p["c_out"])
                cash += proceeds
                traded += proceeds
            else:
                keep.append(p)
        pos = keep
        eq = cash + sum(p["val"] for p in pos)
        ret = eq / eq_prev - 1
        rh = ret - hedge_w * (spy_r[t] if np.isfinite(spy_r[t]) else 0.0)
        out[t] = [ret, rh, sum(p["val"] for p in pos) / eq, len(pos), traded / eq_prev]
        eq_prev = eq
    return pd.DataFrame(
        out, columns=["ret", "ret_hedged", "gross", "n_pos", "turnover"]
    )


# ---------------------------------------------------------------- metrics
def perf_stats(ret: pd.Series, dates: pd.DatetimeIndex | None = None) -> dict:
    r = ret.dropna()
    if len(r) < 20:
        return {}
    eq = (1 + r).cumprod()
    yrs = len(r) / 252.0
    cagr = eq.iloc[-1] ** (1 / yrs) - 1 if eq.iloc[-1] > 0 else -1.0
    vol = r.std(ddof=1) * math.sqrt(252)
    sharpe = r.mean() / r.std(ddof=1) * math.sqrt(252) if r.std() > 0 else np.nan
    dn = r[r < 0]
    sortino = (
        r.mean() / math.sqrt((dn**2).sum() / len(r)) * math.sqrt(252)
        if len(dn)
        else np.nan
    )
    mdd = float((eq / eq.cummax() - 1).min())
    return {
        "cagr": cagr,
        "vol": vol,
        "sharpe": sharpe,
        "sortino": sortino,
        "maxdd": mdd,
        "n_days": len(r),
        "skew": float(stats.skew(r)),
        "kurt": float(stats.kurtosis(r, fisher=False)),
    }


def event_stats(x: pd.Series, week: pd.Series | None = None) -> dict:
    x = x.dropna()
    n = len(x)
    if n < 2:
        return {"n": n}
    sd = x.std(ddof=1)
    out = {
        "n": n,
        "mean_bps": x.mean() * 1e4,
        "median_bps": x.median() * 1e4,
        "t": x.mean() / (sd / math.sqrt(n)) if sd > 0 else np.nan,
        "hit": float((x > 0).mean()),
    }
    if week is not None:
        # cluster-robust t (weekly clusters of entry dates)
        resid = x - x.mean()
        s = resid.groupby(week.loc[x.index]).sum()
        var = (s**2).sum() / n**2
        out["t_cl"] = x.mean() / math.sqrt(var) if var > 0 else np.nan
    return out


def deflated_sharpe(
    sr: float, sr_trials: np.ndarray, n_obs: int, skew: float, kurt: float
) -> tuple[float, float]:
    """Bailey & Lopez de Prado DSR. All Sharpe ratios in per-period (daily) units.
    Returns (DSR probability, expected max SR under the null, per-period)."""
    sr_trials = np.asarray(sr_trials, float)
    sr_trials = sr_trials[np.isfinite(sr_trials)]
    n = len(sr_trials)
    g = 0.5772156649
    v = np.var(sr_trials, ddof=1)
    z1 = stats.norm.ppf(1 - 1.0 / n)
    z2 = stats.norm.ppf(1 - 1.0 / (n * math.e))
    sr0 = math.sqrt(v) * ((1 - g) * z1 + g * z2)
    den = math.sqrt(max(1e-12, 1 - skew * sr + (kurt - 1) / 4.0 * sr**2))
    z = (sr - sr0) * math.sqrt(n_obs - 1) / den
    return float(stats.norm.cdf(z)), float(sr0)

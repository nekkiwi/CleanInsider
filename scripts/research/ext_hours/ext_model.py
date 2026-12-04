"""Pure fill / exit / statistics model of the extended-hours limit-order study.

Spec: docs/PREREG_EXT_HOURS.md (binding). No I/O here; unit-tested in
tests/research/test_ext_hours_model.py.

Conventions
-----------
* Minute bars: ``t_ns`` = bar START as int64 ns since epoch (UTC), sorted; a bar
  starting at 16:05 covers [16:05, 16:06).
* Decision / cancel / session times: tz-aware ``pd.Timestamp``.
* Daily arrays (``ao``, ``ah``, ``al``, ``ac``): adjusted (total-return) RTH bars
  aligned to the trading calendar, as ``src.research.market.DailyPanel``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

# ---- pre-registered constants (docs/PREREG_EXT_HOURS.md §2-§6) -----------------
LATENCY_MIN = 2
NOTIONAL = 10_000.0
VOL_CAP = 0.10
K_GRID = (0, 25, 50, 100)  # bps above the reference
N_GRID = (10, 60, None)  # minutes after the decision; None = session end
PRIMARY = (50, 60)
TP, SL = 0.05, -0.05
HOLD = 5  # time exit at the close of S1 + HOLD
ENTRY_COST = 0.0005  # on top of the limit
EXIT_COST = 0.0007  # RTH one-way (also stop-market exits)
NO_ENTRY_COST = 0.0007  # next-open counterfactual entry
EXT_STRESS = 0.0025  # stress: added to the extended-hours entry
BOOT_DRAWS = 10_000
SEED = 20261204
ONE_MIN = pd.Timedelta(minutes=1)


# ------------------------------------------------------------------ time helpers
def floor_minute(ts: pd.Timestamp) -> pd.Timestamp:
    return ts.floor("min")


def ceil_minute(ts: pd.Timestamp) -> pd.Timestamp:
    f = ts.floor("min")
    return f if f == ts else f + ONE_MIN


def cancel_time(
    decision: pd.Timestamp, n_min: int | None, session_end: pd.Timestamp
) -> pd.Timestamp:
    """min(decision + N, session end - 1 min); N=None means session end."""
    c = session_end - ONE_MIN
    if n_min is not None:
        c = min(c, decision + pd.Timedelta(minutes=n_min))
    return c


# ------------------------------------------------------------------ entry model
def reference_price(
    t_ns: np.ndarray,
    close: np.ndarray,
    decision: pd.Timestamp,
    search_from: pd.Timestamp,
    fallback: float,
) -> tuple[float, str]:
    """Close of the last complete bar before the decision: bar start <
    floor-minute(decision) and >= ``search_from`` (the last RTH close's bar).
    Falls back to ``fallback`` (last raw daily close before the acceptance date)."""
    hi = int(np.searchsorted(t_ns, floor_minute(decision).value, "left"))
    lo = int(np.searchsorted(t_ns, search_from.value, "left"))
    if hi > lo and np.isfinite(close[hi - 1]):
        return float(close[hi - 1]), "bar"
    return float(fallback), "fallback"


@dataclass
class FillResult:
    shares: int
    target: int
    first_i: int  # bar index of the first fill (-1 if none)
    last_i: int  # bar index completing the filled quantity (-1 if none)
    reason: str  # filled | partial | no_bars | ran_away | cap_zero | target_zero

    @property
    def frac(self) -> float:
        return self.shares / self.target if self.target > 0 else 0.0


def simulate_fill(
    t_ns: np.ndarray,
    low: np.ndarray,
    vol: np.ndarray,
    decision: pd.Timestamp,
    cancel: pd.Timestamp,
    limit: float,
    notional: float = NOTIONAL,
    cap: float = VOL_CAP,
) -> FillResult:
    """Conservative limit-buy fill on 1-min bars.

    Eligible bars start >= ceil-minute(decision) and < cancel. A bar fills iff
    low < limit (strict trade-through) and volume > 0; at most floor(cap x volume)
    shares per bar; fills accumulate until the target. Fill price = the limit.
    """
    target = int(math.floor(notional / limit)) if limit > 0 else 0
    if target <= 0:
        return FillResult(0, target, -1, -1, "target_zero")
    lo = int(np.searchsorted(t_ns, ceil_minute(decision).value, "left"))
    hi = int(np.searchsorted(t_ns, cancel.value, "left"))
    if hi <= lo:
        return FillResult(0, target, -1, -1, "no_bars")
    v = np.asarray(vol[lo:hi], dtype=float)
    lw = np.asarray(low[lo:hi], dtype=float)
    live = v > 0
    if not live.any():
        return FillResult(0, target, -1, -1, "no_bars")
    hit = live & (lw < limit)
    if not hit.any():
        return FillResult(0, target, -1, -1, "ran_away")
    per = np.where(hit, np.floor(cap * v), 0.0).astype(np.int64)
    if per.sum() == 0:
        return FillResult(0, target, -1, -1, "cap_zero")
    cum = np.cumsum(per)
    filled = int(min(target, cum[-1]))
    first = lo + int(np.argmax(per > 0))
    last = lo + int(np.argmax(cum >= filled))
    return FillResult(
        filled, target, first, last, "filled" if filled == target else "partial"
    )


def px_before(t_ns: np.ndarray, close: np.ndarray, ts: pd.Timestamp) -> float:
    """Close of the last bar ENDING at or before ts (start <= ts - 1 min)."""
    i = int(np.searchsorted(t_ns, (ts - ONE_MIN).value, "right")) - 1
    return float(close[i]) if i >= 0 else float("nan")


# ------------------------------------------------------------------ exit model
def last_valid(arr: np.ndarray, j: int, lo: int) -> tuple[int, float]:
    for k in range(j, lo - 1, -1):
        if np.isfinite(arr[k]):
            return k, float(arr[k])
    return -1, float("nan")


@dataclass
class ExitResult:
    idx: int  # scheduled/actual exit day index (SPY measured at its close)
    price: float  # adjusted exit price (before costs)
    reason: str  # sl_gap | tp_gap | sl | tp | time
    early: bool  # prices ended before the time exit (delisted / halted)


def oco_exit(
    ao: np.ndarray,
    ah: np.ndarray,
    al: np.ndarray,
    ac: np.ndarray,
    s1: int,
    entry_adj: float,
    last_idx: int,
    lo_idx: int,
    first_day: str | tuple[float, float] = "gap",
    tp: float = TP,
    sl: float = SL,
    hold: int = HOLD,
) -> ExitResult | None:
    """OCO from the entry price armed at S1's open, daily RTH bars S1..S1+hold.

    first_day: 'gap'   position held into S1's open (ext-hours fills): open <= SL
                       exits at the open, open >= TP exits at TP (no gap credit);
               'nogap' entry AT S1's open (next-open counterfactual): S1's high/low
                       only;
               (hi, lo) adjusted high/low of the fill day's remainder (RTH fills).
    Later days always use the gap rule. Same-bar TP & SL -> SL wins; a stop on a gap
    day fills at min(SL, open). Not hit -> close of S1 + hold; prices that end
    earlier -> last available close (``early``). None if S1 + hold > last_idx.
    """
    j_end = s1 + hold
    if j_end > last_idx or not np.isfinite(entry_adj):
        return None
    up, dn = entry_adj * (1 + tp), entry_adj * (1 + sl)
    for k in range(s1, j_end + 1):
        if k == s1 and isinstance(first_day, tuple):
            o, h, lw = float("nan"), first_day[0], first_day[1]
        else:
            o, h, lw = ao[k], ah[k], al[k]
        gap = k > s1 or first_day == "gap"
        if gap and np.isfinite(o):
            if o <= dn:
                return ExitResult(k, float(o), "sl_gap", False)
            if o >= up:
                return ExitResult(k, up, "tp_gap", False)
        if np.isfinite(lw) and lw <= dn:
            return ExitResult(k, dn, "sl", False)
        if np.isfinite(h) and h >= up:
            return ExitResult(k, up, "tp", False)
    kv, px = last_valid(ac, j_end, lo_idx)
    if kv < 0:
        return None
    return ExitResult(j_end, px, "time", kv < j_end)


# ------------------------------------------------------------------ statistics
def wmean(r: np.ndarray, w: np.ndarray) -> float:
    sw = w.sum()
    return float((w * r).sum() / sw) if sw > 0 else float("nan")


def wstats(r, w, cluster) -> dict:
    """Fill-weighted mean, unweighted median, weighted hit rate and cluster-robust
    t (clusters = ``cluster`` labels; equals backtest_v2.event_stats for w = 1)."""
    r = np.asarray(r, float)
    w = np.asarray(w, float)
    cl = np.asarray(cluster)
    ok = np.isfinite(r) & (w > 0)
    r, w, cl = r[ok], w[ok], cl[ok]
    n = len(r)
    out = {"n": n, "wsum": float(w.sum())}
    if n < 2:
        out.update(mean=np.nan, median=np.nan, hit=np.nan, t_cl=np.nan)
        return out
    m = wmean(r, w)
    s = pd.Series(w * (r - m)).groupby(cl).sum().to_numpy()
    var = (s**2).sum() / w.sum() ** 2
    out.update(
        mean=m,
        median=float(np.median(r)),
        hit=wmean((r > 0).astype(float), w),
        t_cl=m / math.sqrt(var) if var > 0 else np.nan,
    )
    return out


def week_bootstrap(
    r, w, week, level: float = 0.95, draws: int = BOOT_DRAWS, seed: int = SEED
) -> tuple[float, float]:
    """Block bootstrap of the fill-weighted mean resampling whole calendar weeks
    (with replacement, as many weeks as observed). Percentile CI at ``level``."""
    r = np.asarray(r, float)
    w = np.asarray(w, float)
    wk = np.asarray(week)
    ok = np.isfinite(r) & (w > 0)
    if ok.sum() < 2:
        return float("nan"), float("nan")
    df = pd.DataFrame({"wr": w[ok] * r[ok], "w": w[ok], "g": wk[ok]})
    g = df.groupby("g")[["wr", "w"]].sum()
    swr, sw = g["wr"].to_numpy(), g["w"].to_numpy()
    rng = np.random.default_rng(seed)
    n = len(g)
    means = np.empty(draws)
    step = 1000
    for a in range(0, draws, step):
        idx = rng.integers(0, n, size=(min(step, draws - a), n))
        means[a : a + len(idx)] = swr[idx].sum(1) / sw[idx].sum(1)
    q = (1 - level) / 2
    return float(np.quantile(means, q)), float(np.quantile(means, 1 - q))


def p_one_sided(t: float) -> float:
    return float(1 - stats.norm.cdf(t)) if np.isfinite(t) else float("nan")


def holm(pvals) -> np.ndarray:
    """Holm step-down adjusted p-values (NaN-safe: NaNs stay NaN, excluded)."""
    p = np.asarray(pvals, float)
    out = np.full(len(p), np.nan)
    ok = np.where(np.isfinite(p))[0]
    m = len(ok)
    order = ok[np.argsort(p[ok])]
    running = 0.0
    for i, j in enumerate(order):
        running = max(running, min(1.0, (m - i) * p[j]))
        out[j] = running
    return out


def holm_primary(t_a: float, t_b: float, alpha: float = 0.05) -> tuple[bool, bool]:
    """Two-test Holm, one-sided: the larger t must reach z(1 - alpha/2), the other
    then z(1 - alpha). Returns (pass_a, pass_b)."""
    z1, z2 = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(1 - alpha)
    ta = t_a if np.isfinite(t_a) else -np.inf
    tb = t_b if np.isfinite(t_b) else -np.inf
    if ta >= tb:
        pa = ta >= z1
        return pa, bool(pa and tb >= z2)
    pb = tb >= z1
    return bool(pb and ta >= z2), pb

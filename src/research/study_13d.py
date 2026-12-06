"""Schedule 13D intraday study helpers (``docs/PREREG_13D.md``).

Everything trade-related reuses ``src.research.backtest_v2`` unchanged (entries,
exits, costs, portfolio); this module only adds the 13D-specific pieces:

* ``entry``           the pre-registered entries, no fall-through for ``*_skip``;
* ``exit_trade``      the six grid exits (OCO variants via ``tpsl_exit``, fixed holds
                      via ``fixed_exit``);
* ``spy_entry_adj``   SPY entry price at the fill (latency-study convention);
* ``factor_guard_ok`` the adjusted/raw factor-jump guard of the latency study;
* ``cluster_t`` / ``p_one_sided`` / ``holm`` / ``block_bootstrap_ci``  statistics;
* ``placebo_candidates`` / ``draw_placebo`` / ``placebo_rng``  G5 placebo dates;
* ``px_ending_by`` / ``reaction_path``  descriptive reaction path from p0.

Conventions (as ``scripts/research/run_latency_study.py``): timestamps tz-aware ET,
minute bars labelled by start; prices in adjusted units = raw x factor of the bar's
trading day; excess = return - SPY total return over the same interval; t-stat
clusters = non-overlapping 5-trading-day blocks of entry-day indices.
"""

from __future__ import annotations

import math
from typing import Callable, Iterable

import numpy as np
import pandas as pd
from scipy import stats

from src.research.backtest_v2 import (
    Fill,
    close_min,
    compute_entry,
    fixed_exit,
    next_rth_open_idx,
    tpsl_exit,
    vwap_entry,
)

ET = "America/New_York"
HYPS = ("F0", "F1", "F2", "F3", "F4", "F5")
ENTRIES = ("d1_pskip", "d5_pskip", "d5_skip", "next_open")
# name -> ("tpsl", tp, sl, days) | ("fixed", hold)
EXITS: dict[str, tuple] = {
    "oco5": ("tpsl", 0.05, -0.05, 5),
    "oco3": ("tpsl", 0.03, -0.03, 5),
    "oco8": ("tpsl", 0.08, -0.08, 5),
    "tp10sl5": ("tpsl", 0.10, -0.05, 5),
    "h5": ("fixed", 5),
    "h1": ("fixed", 1),
}
PRIMARY_ENTRY, PRIMARY_EXIT = "d5_pskip", "oco5"
BLOCK_TD = 5
SEED = 13
N_PLACEBO = 20
PLACEBO_WINDOW = 250
PLACEBO_EXCL = 21
N_BOOT = 10_000
FACTOR_GUARD = 0.10
REACTION_MIN = (1, 5, 10, 30, 60)


# ------------------------------------------------------------------ trades
def entry(
    mode: str,
    t_acc: pd.Timestamp,
    bars: pd.DataFrame | None,
    d: dict,
    cal: pd.DatetimeIndex,
    cal_pos: dict,
) -> Fill | None:
    """Pre-registered entry. ``*_skip`` modes: unfilled window -> None (never the
    next open); ``next_open``: first RTH open strictly after acceptance."""
    if mode not in ENTRIES:
        raise ValueError(f"entry mode {mode!r} is not pre-registered")
    f = compute_entry(mode, t_acc, bars, d, cal, cal_pos)
    if f is not None and mode.endswith("skip") and f.kind not in ("rth", "ext"):
        raise AssertionError("skip entry fell through")  # defensive, never expected
    return f


def exit_trade(
    name: str, fill: Fill, d: dict, last_idx: int, rem: tuple
) -> tuple[int, float, str] | None:
    spec = EXITS[name]
    if spec[0] == "tpsl":
        _, tp, sl, days = spec
        return tpsl_exit(
            fill, d, last_idx, tp=tp, sl=sl, max_days=days, rem_hi=rem[0], rem_lo=rem[1]
        )
    res = fixed_exit(fill, d, spec[1], last_idx)
    return None if res is None else (res[0], res[1], "time")


def spy_entry_adj(
    fill: Fill, spy_bars: pd.DataFrame | None, spy: dict, cal_pos: dict
) -> float:
    """SPY entry price (adjusted units) matching the fill, as in the latency study:
    minute VWAP over the same window for rth/ext fills, open / close otherwise,
    prior close (re-factored) if missing."""
    if fill.kind in ("rth", "ext"):
        sf = vwap_entry(spy_bars, fill.ts, 0, cal_pos, min_dollars=0.0)
        px = sf.price if sf is not None else np.nan
    elif fill.kind == "open":
        px = spy["ro"][fill.day_idx]
    else:
        px = spy["rc"][fill.day_idx]
    j = fill.day_idx
    if not np.isfinite(px) and j > 0:
        px = spy["rc"][j - 1] * spy["factor"][j - 1] / spy["factor"][j]
    return float(px * spy["factor"][j])


def factor_guard_ok(ff: np.ndarray, entry_idx: int, exit_idx: int) -> bool:
    """``ff`` = forward-filled adj/raw factor. False if it moves > 10 % (log)
    between entry and exit day (split / adjustment artefact inside the hold)."""
    r = ff[exit_idx] / ff[entry_idx]
    return bool(np.abs(np.log(r)) <= FACTOR_GUARD)


def window_dollars(bars: pd.DataFrame | None, fill: Fill, win: int = 5) -> float:
    """Dollar volume of the minute bars in the fill window [ts, ts + win)."""
    if bars is None or fill.kind not in ("rth", "ext"):
        return float("nan")
    lo = bars["t"].searchsorted(fill.ts, "left")
    hi = bars["t"].searchsorted(fill.ts + pd.Timedelta(minutes=win), "left")
    w = bars.iloc[lo:hi]
    px, v = w["vw"].to_numpy(float), w["v"].to_numpy(float)
    ok = np.isfinite(px)
    return float((px[ok] * v[ok]).sum())


# ------------------------------------------------------------------ statistics
def blocks_of(entry_idx) -> np.ndarray:
    return np.asarray(entry_idx, dtype=np.int64) // BLOCK_TD


def cluster_t(x, blocks) -> tuple[float, float, int]:
    """(mean, cluster-robust t, n clusters), formula of ``backtest_v2.event_stats``."""
    x = np.asarray(x, float)
    b = np.asarray(blocks)
    ok = np.isfinite(x)
    x, b = x[ok], b[ok]
    n = len(x)
    if n < 2:
        return (float(x.mean()) if n else float("nan")), float("nan"), n
    resid = x - x.mean()
    s = pd.Series(resid).groupby(b).sum()
    var = float((s**2).sum()) / n**2
    t = float(x.mean() / math.sqrt(var)) if var > 0 else float("nan")
    return float(x.mean()), t, int(len(s))


def p_one_sided(t: float, n_clusters: int) -> float:
    """P(T >= t) under H0: mean <= 0, Student t with G - 1 df (small-cluster
    correction of the cluster-robust t). NaN t or < 2 clusters -> 1.0."""
    if not np.isfinite(t) or n_clusters < 2:
        return 1.0
    return float(stats.t.sf(t, n_clusters - 1))


def holm(p: Iterable[float]) -> np.ndarray:
    """Holm step-down adjusted p-values (NaN treated as 1, counted in m)."""
    p = np.asarray(list(p), float)
    p = np.where(np.isfinite(p), p, 1.0)
    m = len(p)
    order = np.argsort(p, kind="stable")
    adj = np.empty(m)
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, (m - k) * p[i])
        adj[i] = min(1.0, run)
    return adj


def block_bootstrap_ci(
    x, blocks, n_boot: int = N_BOOT, seed: int = SEED, alpha: float = 0.05
) -> tuple[float, float]:
    """Percentile CI of the mean, resampling whole blocks with replacement."""
    x = np.asarray(x, float)
    b = np.asarray(blocks)
    ok = np.isfinite(x)
    x, b = x[ok], b[ok]
    if len(x) < 2:
        return float("nan"), float("nan")
    g = pd.Series(x).groupby(b)
    sums = g.sum().to_numpy()
    cnts = g.size().to_numpy().astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(sums), size=(n_boot, len(sums)))
    means = sums[idx].sum(1) / cnts[idx].sum(1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


# ------------------------------------------------------------------ placebo
def placebo_rng(accession: str, seed: int = SEED) -> np.random.Generator:
    """Per-event generator: seed 13 + the accession digits, so an event's draws
    do not depend on which other events exist."""
    digits = int("".join(ch for ch in str(accession) if ch.isdigit()) or 0)
    return np.random.default_rng([seed, digits])


def placebo_candidates(
    center: int,
    last_ok: int,
    excl_sessions: np.ndarray,
    window: int = PLACEBO_WINDOW,
    excl: int = PLACEBO_EXCL,
) -> np.ndarray:
    """Trading-day indices within ``center`` +/- ``window`` (clipped to
    [0, last_ok]) that are more than ``excl`` sessions away from ``center`` and
    from every index in ``excl_sessions`` (13D filings on the subject CIK)."""
    lo, hi = max(0, center - window), min(last_ok, center + window)
    if hi < lo:
        return np.empty(0, dtype=np.int64)
    c = np.arange(lo, hi + 1, dtype=np.int64)
    bad = np.r_[np.asarray(excl_sessions, dtype=np.int64), center]
    if len(bad):
        bad = np.sort(bad)
        # distance to the nearest excluded session
        i = np.searchsorted(bad, c)
        left = np.abs(c - bad[np.clip(i - 1, 0, len(bad) - 1)])
        right = np.abs(bad[np.clip(i, 0, len(bad) - 1)] - c)
        c = c[np.minimum(left, right) > excl]
    return c


def draw_placebo(
    cands: np.ndarray,
    is_liquid: Callable[[int], bool],
    rng: np.random.Generator,
    n: int = N_PLACEBO,
) -> list[int]:
    """Up to ``n`` distinct candidates, uniform among those passing ``is_liquid``
    (random permutation, first ``n`` liquid ones, in draw order)."""
    out: list[int] = []
    for c in rng.permutation(np.asarray(cands, dtype=np.int64)):
        if is_liquid(int(c)):
            out.append(int(c))
            if len(out) == n:
                break
    return out


# ------------------------------------------------------------------ reaction path
def px_ending_by(bars: pd.DataFrame | None, t: pd.Timestamp) -> tuple[float, object]:
    """(close, bar start) of the last 1-min bar that ENDS at or before ``t``
    (start <= t - 1 min), as ``run_latency_study._px_at``; (nan, None) if none."""
    if bars is None or not len(bars):
        return float("nan"), None
    i = int(bars["t"].searchsorted(t - pd.Timedelta(minutes=1), "right")) - 1
    if i < 0:
        return float("nan"), None
    return float(bars["c"].iloc[i]), bars["t"].iloc[i]


def day_bars(bars: pd.DataFrame | None, day: pd.Timestamp) -> pd.DataFrame | None:
    """Bars starting in [day 04:00, day 20:00) ET (``day`` naive date)."""
    if bars is None or not len(bars):
        return None
    s = pd.Timestamp(day).tz_localize(ET) + pd.Timedelta(hours=4)
    e = pd.Timestamp(day).tz_localize(ET) + pd.Timedelta(hours=20)
    lo, hi = bars["t"].searchsorted(s, "left"), bars["t"].searchsorted(e, "left")
    return bars.iloc[lo:hi]


def reference_price(
    bars: pd.DataFrame | None,
    t0: pd.Timestamp,
    d: dict,
    cal: pd.DatetimeIndex,
    pos: dict,
) -> tuple[float, str]:
    """p0 in adjusted units and its source ('minute' | 'prior_close' | 'none').

    Minute: close of the last bar of the acceptance day (04:00-20:00) that ends
    at or before acceptance, x that day's factor. Otherwise: the last regular
    close strictly before the acceptance date (``ac``)."""
    day = t0.tz_localize(None).normalize()
    k = pos.get(day)
    if k is not None:
        p, _ = px_ending_by(day_bars(bars, day), t0)
        if np.isfinite(p) and np.isfinite(d["factor"][k]):
            return float(p * d["factor"][k]), "minute"
    j = int(cal.searchsorted(day, "left")) - 1
    if j >= 0 and np.isfinite(d["ac"][j]):
        return float(d["ac"][j]), "prior_close"
    return float("nan"), "none"


def _adj_after(bars, t, d, pos) -> float:
    p, start = px_ending_by(bars, t)
    if start is None:
        return float("nan")
    k = pos.get(start.tz_localize(None).normalize())
    return float(p * d["factor"][k]) if k is not None else float("nan")


def reaction_path(
    t0: pd.Timestamp,
    b: pd.DataFrame | None,
    sb: pd.DataFrame | None,
    d: dict,
    spy: dict,
    cal: pd.DatetimeIndex,
    pos: dict,
    last_idx: int,
) -> dict | None:
    """Raw and SPY-excess returns from p0 to acceptance + 1/5/10/30/60 min, the
    same-day close (if acceptance is before it), the next RTH open and the closes
    of sessions d0+1..d0+5 (d0 = acceptance-day session, or the last session
    before a non-trading day). Both legs use the same baseline kind: if either p0
    is not a minute price, both fall back to the prior regular close."""
    day = t0.tz_localize(None).normalize()
    p0, src = reference_price(b, t0, d, cal, pos)
    s0, ssrc = reference_price(sb, t0, spy, cal, pos)
    if src != ssrc:
        j = int(cal.searchsorted(day, "left")) - 1
        if j < 0:
            return None
        p0, s0, src = float(d["ac"][j]), float(spy["ac"][j]), "prior_close"
    if not (np.isfinite(p0) and np.isfinite(s0)):
        return None
    k_day = pos.get(day)
    d0 = k_day if k_day is not None else int(cal.searchsorted(day, "left")) - 1
    j1 = next_rth_open_idx(t0, cal)
    if d0 < 0 or d0 + 5 > last_idx or j1 > last_idx:
        return None
    s = pd.Timestamp(day).tz_localize(ET) + pd.Timedelta(hours=4)
    bd = None if b is None else b[b["t"] >= s]
    sbd = None if sb is None else sb[sb["t"] >= s]
    rec: dict = {"p0_source": src}

    def put(key, p, q):
        r = p / p0 - 1 if np.isfinite(p) else np.nan
        rs = q / s0 - 1 if np.isfinite(q) else np.nan
        rec[f"raw_{key}"] = r
        rec[f"ex_{key}"] = r - rs

    for m in REACTION_MIN:
        tm = t0 + pd.Timedelta(minutes=m)
        p = _adj_after(bd, tm, d, pos)
        q = _adj_after(sbd, tm, spy, pos)
        put(f"m{m}", p0 if not np.isfinite(p) else p, s0 if not np.isfinite(q) else q)
    if k_day is not None and (t0.hour * 60 + t0.minute) < close_min(day):
        put("same_close", d["ac"][k_day], spy["ac"][k_day])
    else:
        put("same_close", np.nan, np.nan)
    put("next_open", d["ao"][j1], spy["ao"][j1])
    for k in range(1, 6):
        put(f"day{k}", d["ac"][d0 + k], spy["ac"][d0 + k])
    return rec

"""Returns, costs and statistics for the Swedish PDMR study (PREREG sections 3-5).

Pure functions on prepared bar frames (see :func:`prices.prepare_daily`):
daily frames are indexed by tz-naive session date and carry ``Open``,
``Close`` (split-adjusted, not dividend-adjusted), ``Adj Close``, ``Volume``,
``adj_factor`` (= Adj Close / Close) and ``adj_open`` (= Open x adj_factor).

Total return of a trade = exit ``Adj Close`` / (entry price x that day's
adjustment factor) - 1. Excess = stock total return - index price return over
the same window. Net = excess - round-trip costs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sps

from src.research.eu_mar.events_se import Sessions

# --- costs (PREREG section 4) -------------------------------------------------------
COMMISSION_BPS = 5.0
P3_ENTRY_SPREAD_MULT = 1.5
THIN_SPREAD_BPS = 125.0  # S7 (SEK 3-10M), exploratory only


def spread_bps(turnover: float) -> float:
    """One-way spread/impact by 20-session median turnover (SEK)."""
    if not np.isfinite(turnover):
        return np.nan
    if turnover >= 200e6:
        return 10.0
    if turnover >= 50e6:
        return 25.0
    if turnover >= 10e6:
        return 50.0
    if turnover >= 3e6:
        return THIN_SPREAD_BPS
    return np.nan


def cost_bucket(turnover: float) -> str:
    if not np.isfinite(turnover):
        return "n/a"
    if turnover >= 200e6:
        return ">=200M"
    if turnover >= 50e6:
        return "50-200M"
    if turnover >= 10e6:
        return "10-50M"
    if turnover >= 3e6:
        return "3-10M"
    return "<3M"


def round_trip_cost(turnover: float, p3: bool = False, mult: float = 1.0) -> float:
    """Round-trip cost as a return fraction: commission + spread at entry and
    exit; the P3 entry spread is x1.5; ``mult`` scales everything (x2 test)."""
    s = spread_bps(turnover)
    entry = COMMISSION_BPS + s * (P3_ENTRY_SPREAD_MULT if p3 else 1.0)
    exit_ = COMMISSION_BPS + s
    return (entry + exit_) * mult / 1e4


# --- trades -----------------------------------------------------------------------------
def _bar(daily: pd.DataFrame, d: pd.Timestamp) -> pd.Series | None:
    if d in daily.index:
        b = daily.loc[d]
        return b if isinstance(b, pd.Series) else b.iloc[-1]
    return None


def exit_bar(daily: pd.DataFrame, target: pd.Timestamp, after: pd.Timestamp):
    """Last bar with an adjusted close in (after, target]; ``early`` if the data
    end before ``target`` (position exits at the last available close)."""
    win = daily.loc[(daily.index > after) & (daily.index <= target)]
    win = win.loc[win["Adj Close"].notna()]
    if win.empty:
        return None, None
    early = bool(daily.index.max() < target)
    return win.index[-1], early


def stock_trade(
    daily: pd.DataFrame,
    ses: Sessions,
    entry_idx: int,
    exit_idx: int,
    kind: str,
    entry_price: float | None = None,
) -> dict:
    """Stock leg. ``kind``: 'open' (entry at the session open), 'close' (at the
    session close) or 'price' (``entry_price`` in the daily Open/Close basis on
    the entry session, e.g. a 60m bar open). Returns ``ok`` False + reason if the
    entry bar is missing / has no volume / no exit bar exists."""
    d0 = ses.dates[entry_idx]
    target = ses.dates[min(exit_idx, len(ses) - 1)]
    b = _bar(daily, d0)
    if b is None or not np.isfinite(b.get("Adj Close", np.nan)):
        return {"ok": False, "reason": "no_entry_bar"}
    if not (b["Volume"] > 0):
        return {"ok": False, "reason": "no_volume_entry"}
    f = b["adj_factor"]
    if kind == "open":
        px_raw = b["Open"]
    elif kind == "close":
        px_raw = b["Close"]
    else:
        px_raw = entry_price
    if not (px_raw is not None and np.isfinite(px_raw) and px_raw > 0):
        return {"ok": False, "reason": "no_entry_price"}
    entry_adj = px_raw * f
    if kind == "close":
        dx, early = exit_bar(daily, target, d0)
        if dx is None and daily.index.max() <= d0 < target:
            dx, early = d0, True  # data end on the entry day: exit at that close
    else:
        # same-day exit allowed for open/intraday entries (one-day holds)
        dx, early = exit_bar(daily, target, d0 - pd.Timedelta(days=1))
    if dx is None:
        return {"ok": False, "reason": "no_exit_bar"}
    exit_adj = daily.loc[dx, "Adj Close"]
    return {
        "ok": True,
        "entry_date": d0,
        "exit_date": dx,
        "early_end": early,
        "entry_px": float(px_raw),
        "ret": float(exit_adj / entry_adj - 1.0),
    }


def index_return(
    idx: pd.DataFrame, entry_date, exit_date, kind: str, use_prev_close: bool
) -> float:
    """Index price return over the trade window. Open entries use the index
    Open, or the previous session's close when the PREREG fallback is on."""
    e = pd.Timestamp(entry_date)
    x = pd.Timestamp(exit_date)
    if x not in idx.index or e not in idx.index:
        return np.nan
    if kind == "open":
        if use_prev_close:
            prev = idx.loc[idx.index < e, "Close"].dropna()
            p0 = prev.iat[-1] if len(prev) else np.nan
        else:
            p0 = idx.loc[e, "Open"]
    else:
        p0 = idx.loc[e, "Close"]
    p1 = idx.loc[x, "Close"]
    return float(p1 / p0 - 1.0) if np.isfinite(p0) and p0 > 0 else np.nan


def p3_entry_bar(h60: pd.DataFrame, pub: pd.Timestamp, session_close: pd.Timestamp):
    """First 60-minute bar starting >= publication + 5 min and before the
    session close (bar stamps = bar start, Stockholm). Returns (start, open)."""
    t = pub + pd.Timedelta(minutes=5)
    w = h60.loc[(h60.index >= t) & (h60.index < session_close)]
    if w.empty:
        return None, np.nan
    return w.index[0], float(w["Open"].iat[0])


def path_returns(daily: pd.DataFrame, d0, entry_adj_px: float, n: int) -> list[float]:
    """Cumulative total return from the entry price to the close of each of the
    first ``n`` available bars from ``d0`` (inclusive)."""
    w = daily.loc[daily.index >= pd.Timestamp(d0), "Adj Close"].dropna().iloc[:n]
    out = list(w.to_numpy() / entry_adj_px - 1.0)
    return out + [np.nan] * (n - len(out))


# --- statistics -----------------------------------------------------------------------------
def week_groups(dates) -> np.ndarray:
    """Calendar-week cluster id (ISO year-week) of each date."""
    iso = pd.DatetimeIndex(dates).isocalendar()
    return (iso["year"].astype(int) * 100 + iso["week"].astype(int)).to_numpy()


def block_bootstrap_ci(
    x: np.ndarray,
    groups: np.ndarray,
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile CI of the per-event mean, resampling whole calendar weeks."""
    x = np.asarray(x, float)
    if len(x) < 2:
        return (np.nan, np.nan)
    codes, inv = np.unique(groups, return_inverse=True)
    s = np.bincount(inv, weights=x)
    c = np.bincount(inv).astype(float)
    g = len(codes)
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    step = max(1, 2_000_000 // max(g, 1))
    for k in range(0, n_boot, step):
        m = min(step, n_boot - k)
        idx = rng.integers(0, g, size=(m, g))
        means[k : k + m] = s[idx].sum(1) / c[idx].sum(1)
    lo, hi = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def clustered_t(x: np.ndarray, groups: np.ndarray) -> dict:
    """Mean with a cluster-robust (week) standard error; one-sided p for
    H1: mean > 0 from a t distribution with G - 1 degrees of freedom."""
    x = np.asarray(x, float)
    n = len(x)
    codes, inv = np.unique(groups, return_inverse=True)
    g = len(codes)
    if n < 2 or g < 2:
        return {
            "mean": float(np.mean(x)) if n else np.nan,
            "se": np.nan,
            "t": np.nan,
            "p": np.nan,
            "G": g,
        }
    m = x.mean()
    sg = np.bincount(inv, weights=x - m)
    var = g / (g - 1) * np.sum(sg**2) / n**2
    se = float(np.sqrt(var))
    t = m / se if se > 0 else np.nan
    p = float(sps.t.sf(t, g - 1)) if np.isfinite(t) else np.nan
    return {"mean": float(m), "se": se, "t": float(t), "p": p, "G": g}


def holm(pvals: list[float]) -> list[float]:
    """Holm step-down adjusted p-values (NaN-safe: NaN stays NaN, counts in m)."""
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(np.where(np.isnan(p), np.inf, p))
    adj = np.full(m, np.nan)
    running = 0.0
    for rank, i in enumerate(order):
        if np.isnan(p[i]):
            continue
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return list(adj)


def summarize(
    df: pd.DataFrame,
    half_col: str = "half",
    seed: int = 0,
    n_boot: int = 10_000,
) -> dict:
    """PREREG section-5 statistics for one trade set. Needs columns ``gross_ex``
    (gross excess), ``net_ex``, ``net_raw`` (raw total return - costs),
    ``net_ex_x2`` (costs x 2), ``entry_date`` and ``half_col``."""
    n = len(df)
    if n == 0:
        return {"N": 0}
    x = df["net_ex"].to_numpy(float)
    gr = week_groups(df["entry_date"])
    ct = clustered_t(x, gr)
    lo, hi = (
        block_bootstrap_ci(x, gr, n_boot=n_boot, seed=seed)
        if n >= 2
        else (
            np.nan,
            np.nan,
        )
    )
    out = {
        "N": n,
        "weeks": ct["G"],
        "gross_mean": float(df["gross_ex"].mean()),
        "net_mean": float(x.mean()),
        "ci_lo": lo,
        "ci_hi": hi,
        "t": ct["t"],
        "p": ct["p"],
        "median": float(np.median(x)),
        "hit": float((x > 0).mean()),
        "sd": float(x.std(ddof=1)) if n > 1 else np.nan,
        "raw_net_mean": float(df["net_raw"].mean()),
        "x2_mean": float(df["net_ex_x2"].mean()),
    }
    for h, g in df.groupby(half_col):
        out[f"half:{h}"] = float(g["net_ex"].mean())
        out[f"halfN:{h}"] = len(g)
    return out

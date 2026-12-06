"""Reusable pieces of the 8-K return study (docs/PREREG_8K.md §2, §3.3, §4-§7).

Event table, the §3.3 earnings-window rule, the §2 issuer cooldown, side-aware
bracket exits (short = exact mirror of ``backtest_v2.tpsl_exit``), short costs
(borrow, SSR), Holm, week-block bootstrap, a side-aware slot portfolio, the
deflated Sharpe with a given trial dispersion, and the abnormal reaction path.
Prices follow ``backtest_v2``: raw fills converted to adjusted (total-return)
units with the day's factor; daily-bar brackets, stop wins ties, gaps at the open.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

from src.research.backtest_v2 import (
    RTH_COST,
    Fill,
    close_min,
    next_rth_open_idx,
    tpsl_exit,
)
from src.research.edgar8k import data_dir

ET = "America/New_York"
IS_END = pd.Timestamp("2023-01-01", tz=ET)  # IS < this <= HO
SUB_PERIODS = (
    ("2016-2018", "2016-01-01", "2019-01-01"),
    ("2019-2020", "2019-01-01", "2021-01-01"),
    ("2021-2022", "2021-01-01", "2023-01-01"),
)
BORROW_PER_DAY = 0.0001  # 1 bp per calendar day held (shorts)
SSR_EXTRA = 0.0010  # +10 bps entry cost when entry <= 90 % of prior close
SSR_LEVEL = 0.90


# ----------------------------------------------------------------------------- events
def load_events() -> pd.DataFrame:
    """events_classified + the filings_8k data guards (ticker_reuse, has_prior_bar,
    close_prior, ticker_tier)."""
    ev = pd.read_parquet(data_dir() / "events_classified.parquet")
    f = pd.read_parquet(
        data_dir() / "filings_8k.parquet",
        columns=[
            "accession",
            "ticker_reuse",
            "has_prior_bar",
            "close_prior",
            "ticker_tier",
            "form",
        ],
    ).drop_duplicates("accession")
    return ev.merge(f, on="accession", how="left")


def event_day(t: pd.Timestamp, cal: pd.DatetimeIndex):
    """Acceptance date if it is a trading day, else the next trading day."""
    d = t.tz_localize(None).normalize()
    i = int(cal.searchsorted(d, "left"))
    return cal[i] if i < len(cal) else None


def event_class(r) -> str | None:
    """Descriptive class label (one per filing; buyback wins over 5.02 labels only
    when the filing is not a departure)."""
    if r.get("dep_is_departure"):
        if r.get("with_earnings"):
            return "D_with_earnings"
        return f"D_{r['dep_class']}"
    if r.get("bb_positive"):
        return "B_with_earnings" if r.get("with_earnings") else "B_standalone"
    if r.get("dep_class") in ("appointment", "interim_exit"):
        return r["dep_class"]
    return None


def earnings_window_flag(
    ev: pd.DataFrame, filings: pd.DataFrame, cal: pd.DatetimeIndex, hold: int = 5
) -> pd.Series:
    """§3.3: True if the same CIK filed an 8-K with Item 2.02 accepted from the start
    of the trading day 2 sessions before the event's trading day through the close
    of the scheduled exit day (event trading day + ``hold``).

    ``filings``: columns cik, acceptance_dt (tz ET), items, form. The event filing
    itself is ignored.
    """
    f = filings[
        (filings["form"] == "8-K")
        & filings["items"].fillna("").str.contains(r"(?:^|,)\s*2\.02", regex=True)
    ]
    by = {}
    for k, g in f.groupby("cik"):
        g = g.sort_values("acceptance_dt")
        by[int(k)] = (
            pd.DatetimeIndex(g["acceptance_dt"]).asi8,
            g["accession"].to_numpy(),
        )
    out = np.zeros(len(ev), bool)
    for i, r in enumerate(ev.itertuples(index=False)):
        hit = by.get(int(r.cik))
        if hit is None:
            continue
        t = r.acceptance_dt
        j0 = int(cal.searchsorted(t.tz_localize(None).normalize(), "left"))
        lo_d = cal[max(0, j0 - 2)]
        hi_d = cal[min(len(cal) - 1, j0 + hold)]
        lo = pd.Timestamp(lo_d).tz_localize(ET)
        hi = pd.Timestamp(hi_d).tz_localize(ET) + pd.Timedelta(minutes=close_min(hi_d))
        ts, accs = hit
        a = np.searchsorted(ts, lo.value, "left")
        b = np.searchsorted(ts, hi.value, "right")
        out[i] = bool((accs[a:b] != r.accession).any())
    return pd.Series(out, index=ev.index)


def apply_cooldown(ev: pd.DataFrame, cal: pd.DatetimeIndex, days: int = 5) -> pd.Series:
    """§2: keep the first event per CIK; drop any event within ``days`` trading days
    after the last kept one (filled or not). Returns a keep mask."""
    keep = pd.Series(False, index=ev.index)
    td = cal.searchsorted(
        ev["acceptance_dt"].dt.tz_localize(None).dt.normalize(), "left"
    )
    tds = pd.Series(td, index=ev.index)
    for _, g in ev.sort_values("acceptance_dt").groupby("cik", sort=False):
        last = None
        for ix in g.index:
            if last is None or tds[ix] - last > days:
                keep[ix] = True
                last = tds[ix]
    return keep


# ----------------------------------------------------------------------------- exits
def tpsl_exit_side(
    fill: Fill,
    d: dict,
    last_idx: int,
    width: float,
    side: int,
    max_days: int = 5,
    rem_hi: float | None = None,
    rem_lo: float | None = None,
):
    """Symmetric bracket +/-``width`` from the fill. side=+1: ``tpsl_exit``.
    side=-1 (short): TP at -width, SL at +width; stop wins ties; an open beyond a
    level fills at the open. Returns (exit_idx, exit_adj_px, reason) or None."""
    if side == 1:
        return tpsl_exit(
            fill, d, last_idx, width, -width, max_days, rem_hi=rem_hi, rem_lo=rem_lo
        )
    j_end = fill.day_idx + max_days
    if j_end > last_idx:
        return None
    f0 = d["factor"][fill.day_idx]
    if not np.isfinite(f0):
        return None
    e = fill.price * f0
    sl, tp = e * (1 + width), e * (1 - width)  # stop above, target below
    days = []
    if fill.kind == "open" or fill.pre_rth:
        days.append((fill.day_idx, fill.kind != "open"))
    elif not fill.after_close and rem_hi is not None and np.isfinite(rem_hi):
        hi, lo = rem_hi * f0, rem_lo * f0
        if hi >= sl:
            return fill.day_idx, sl, "sl"
        if lo <= tp:
            return fill.day_idx, tp, "tp"
    days += [(k, True) for k in range(fill.day_idx + 1, j_end + 1)]
    for k, gap_ok in days:
        o, h, lw = d["ao"][k], d["ah"][k], d["al"][k]
        if not (np.isfinite(o) and np.isfinite(h) and np.isfinite(lw)):
            continue
        if gap_ok and o >= sl:
            return k, float(o), "sl_gap"
        if gap_ok and o <= tp:
            return k, float(o), "tp_gap"
        if h >= sl:
            return k, sl, "sl"
        if lw <= tp:
            return k, tp, "tp"
    k = j_end
    while k >= fill.day_idx and not np.isfinite(d["ac"][k]):
        k -= 1
    if k < fill.day_idx:
        return None
    return j_end, float(d["ac"][k]), "time"


def trade_costs(
    side: int,
    entry_raw: float,
    prior_close_raw: float,
    entry_date,
    exit_date,
    c_in: float = RTH_COST,
    c_out: float = RTH_COST,
) -> dict:
    """One-way costs; shorts add borrow (1 bp per calendar day, at least one day)
    and +10 bps entry cost when the entry price is <= 90 % of the prior close."""
    borrow = ssr = 0.0
    if side == -1:
        days = (pd.Timestamp(exit_date) - pd.Timestamp(entry_date)).days
        borrow = BORROW_PER_DAY * max(1, days)
        if np.isfinite(prior_close_raw) and entry_raw <= SSR_LEVEL * prior_close_raw:
            ssr = SSR_EXTRA
    return {"c_in": c_in + ssr, "c_out": c_out, "borrow": borrow, "ssr": ssr > 0}


def net_return(side: int, gross_long: float, c_in, c_out, borrow, mult: float = 1.0):
    """Sign-adjusted gross minus (multiplied) costs. gross_long = x/e - 1."""
    return side * gross_long - mult * (c_in + c_out + borrow)


# ----------------------------------------------------------------------------- stats
def one_sided_p(t: float) -> float:
    return float(1 - stats.norm.cdf(t)) if np.isfinite(t) else float("nan")


def holm(p: np.ndarray) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (NaN kept as NaN, counted in K)."""
    p = np.asarray(p, float)
    k = len(p)
    q = np.where(np.isfinite(p), p, 1.0)
    order = np.argsort(q, kind="mergesort")
    adj = np.empty(k)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (k - rank) * q[i]))
        adj[i] = run
    adj[~np.isfinite(p)] = np.nan
    return adj


def week_key(ts: pd.Series) -> pd.Series:
    """Entry calendar week (Mon-Sun) cluster key."""
    return ts.dt.tz_localize(None).dt.to_period("W").astype(str)


def clustered_t(x: pd.Series, cl: pd.Series) -> float:
    x = x.dropna()
    n = len(x)
    if n < 2:
        return float("nan")
    s = (x - x.mean()).groupby(cl.loc[x.index]).sum()
    var = (s**2).sum() / n**2
    return float(x.mean() / math.sqrt(var)) if var > 0 else float("nan")


def block_bootstrap_ci(
    x: pd.Series, cl: pd.Series, n_boot: int = 5000, seed: int = 8, alpha=0.05
) -> tuple[float, float]:
    """Percentile CI of the mean from resampling whole clusters with replacement."""
    x = x.dropna()
    if len(x) < 2:
        return float("nan"), float("nan")
    g = cl.loc[x.index]
    sums = x.groupby(g).sum().to_numpy()
    cnts = x.groupby(g).size().to_numpy()
    m = len(sums)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, m, size=(n_boot, m))
    means = sums[idx].sum(1) / cnts[idx].sum(1)
    return float(np.quantile(means, alpha / 2)), float(
        np.quantile(means, 1 - alpha / 2)
    )


def dsr_sigma(
    sr_d: float,
    n_trials: int,
    sigma_ann: float,
    n_obs: int,
    skew: float = 0.0,
    kurt: float = 3.0,
) -> tuple[float, float]:
    """Deflated Sharpe probability with a given trial count and annualised trial-SR
    dispersion (Bailey & Lopez de Prado). Returns (DSR, SR0 annualised)."""
    g = 0.5772156649
    sd = sigma_ann / math.sqrt(252)
    z1 = stats.norm.ppf(1 - 1.0 / n_trials)
    z2 = stats.norm.ppf(1 - 1.0 / (n_trials * math.e))
    sr0 = sd * ((1 - g) * z1 + g * z2)
    den = math.sqrt(max(1e-12, 1 - skew * sr_d + (kurt - 1) / 4.0 * sr_d**2))
    z = (sr_d - sr0) * math.sqrt(n_obs - 1) / den
    return float(stats.norm.cdf(z)), float(sr0 * math.sqrt(252))


# ----------------------------------------------------------------------------- portfolio
def simulate_portfolio_sided(
    trades: pd.DataFrame,
    n_days: int,
    spy_ac: np.ndarray,
    slot: float = 0.10,
    gross_cap: float = 1.0,
    ac_lookup=None,
) -> pd.DataFrame:
    """``backtest_v2.simulate_portfolio`` with a ``side`` column (+1/-1) and an
    optional ``borrow`` column (fraction of entry notional, paid at exit).

    A short of notional N (cash N set aside as collateral) is worth 2N - mark;
    gross exposure counts |mark|. side=+1 rows behave exactly like the original.
    """
    tr = trades.sort_values(["entry_idx", "entry_ts"]).reset_index(drop=True)
    if "side" not in tr:
        tr["side"] = 1
    if "borrow" not in tr:
        tr["borrow"] = 0.0
    by_day: dict[int, list] = {}
    for r in tr.itertuples(index=False):
        by_day.setdefault(int(r.entry_idx), []).append(r)
    first = int(tr["entry_idx"].min()) if len(tr) else 0
    cash, eq_prev = 1.0, 1.0
    pos: list[dict] = []
    out = np.full((n_days, 5), np.nan)
    spy_r = np.r_[np.nan, spy_ac[1:] / spy_ac[:-1] - 1]

    def value(p):
        return p["mark"] if p["side"] == 1 else 2 * p["basis"] - p["mark"]

    for t in range(first, n_days):
        traded = 0.0
        hedge_w = (
            sum(p["side"] * p["mark"] * p["beta"] for p in pos) / eq_prev
            if eq_prev > 0
            else 0
        )
        for r in by_day.get(t, []):
            gross = sum(abs(p["mark"]) for p in pos)
            room = gross_cap * eq_prev - gross
            alloc = min(slot * eq_prev, cash, room)
            if alloc < 0.01 * eq_prev:
                continue
            cash -= alloc
            sh = alloc / (r.e_adj * (1 + r.c_in))
            pos.append(
                {
                    "sh": sh,
                    "basis": sh * r.e_adj,
                    "mark": sh * r.e_adj,
                    "side": int(r.side),
                    "exit": int(r.exit_idx),
                    "x": r.x_adj,
                    "c_out": r.c_out,
                    "borrow": float(r.borrow),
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
                    p["mark"] = p["sh"] * px
            if p["exit"] == t:
                xv = p["sh"] * p["x"]
                if p["side"] == 1:
                    proceeds = xv * (1 - p["c_out"])
                else:
                    proceeds = 2 * p["basis"] - xv - xv * p["c_out"]
                proceeds -= p["basis"] * p["borrow"]
                cash += proceeds
                traded += abs(proceeds)
            else:
                keep.append(p)
        pos = keep
        eq = cash + sum(value(p) for p in pos)
        ret = eq / eq_prev - 1
        rh = ret - hedge_w * (spy_r[t] if np.isfinite(spy_r[t]) else 0.0)
        out[t] = [
            ret,
            rh,
            sum(abs(p["mark"]) for p in pos) / eq,
            len(pos),
            traded / eq_prev,
        ]
        eq_prev = eq
    return pd.DataFrame(
        out, columns=["ret", "ret_hedged", "gross", "n_pos", "turnover"]
    )


# ----------------------------------------------------------------------------- paths
PATH_MIN = (1, 5, 10, 30, 60)


def _last_close_before(b: pd.DataFrame | None, t: pd.Timestamp) -> tuple[float, int]:
    """(close, row) of the last bar that ends at or before t."""
    if b is None or not len(b):
        return float("nan"), -1
    i = int(b["t"].searchsorted(t - pd.Timedelta(minutes=1), "right")) - 1
    return (float(b["c"].iloc[i]), i) if i >= 0 else (float("nan"), -1)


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
    """Abnormal (stock - SPY) path from the last trade before acceptance (same
    day from 04:00 ET; else the prior regular close, for both legs) at
    +1/5/10/30/60 min, the first close after acceptance, the next open and the
    closes of trading days 1-5 after that close. Adjusted units throughout."""
    day = t0.tz_localize(None).normalize()
    start = t0.normalize() + pd.Timedelta(hours=4)
    bd = b[b["t"] >= start] if b is not None else None
    sbd = sb[sb["t"] >= start] if sb is not None else None
    p0, ip = _last_close_before(bd, t0)
    s0, isb = _last_close_before(sbd, t0)
    j_prev = int(cal.searchsorted(day, "left")) - 1
    if np.isfinite(p0) and np.isfinite(s0) and day in pos:
        e, se = p0 * d["factor"][pos[day]], s0 * spy["factor"][pos[day]]
        base = "last_trade"
    else:
        if j_prev < 0:
            return None
        e = d["rc"][j_prev] * d["factor"][j_prev]
        se = spy["rc"][j_prev] * spy["factor"][j_prev]
        base = "prior_close"
    if not (np.isfinite(e) and np.isfinite(se)):
        return None

    def adj_at(bars, t, dd):
        px, i = _last_close_before(bars, t)
        if i < 0:
            return float("nan")
        k = pos.get(bars["t"].iloc[i].tz_localize(None).normalize())
        return px * dd["factor"][k] if k is not None else float("nan")

    rec = {"base": base}
    for m in PATH_MIN:
        tm = t0 + pd.Timedelta(minutes=m)
        p = adj_at(bd, tm, d) if bd is not None else float("nan")
        s = adj_at(sbd, tm, spy) if sbd is not None else float("nan")
        p = e if not np.isfinite(p) else p
        s = se if not np.isfinite(s) else s
        rec[f"m{m}"] = (p / e - 1) - (s / se - 1)
    j1 = next_rth_open_idx(t0, cal)
    jc = pos[day] if (day in pos and t0.hour * 60 + t0.minute < close_min(day)) else j1
    if jc + 5 > last_idx or j1 > last_idx:
        return None
    rec["close"] = (d["ac"][jc] / e - 1) - (spy["ac"][jc] / se - 1)
    rec["next_open"] = (d["ao"][j1] / e - 1) - (spy["ao"][j1] / se - 1)
    for k in range(1, 6):
        j = jc + k
        rec[f"day{k}"] = (d["ac"][j] / e - 1) - (spy["ac"][j] / se - 1)
    return rec

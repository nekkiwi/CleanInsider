"""Decision-time (point-in-time) features for the TabPFN challenger study.

Every feature for an event is computable at its EDGAR acceptance time ``t_acc``.
Timestamp logic per feature (``j`` = index of the last trading day strictly
before the acceptance calendar date, i.e. the last *completed* daily bar; minute
bars are labelled by their start ``t`` and are complete at ``t + 1 min``, so a
minute bar is usable only if ``t + 1 min <= t_acc``):

Filing (Form 4 content, public at ``t_acc``)
  is_ceo, is_cfo, is_pres, is_other_officer, is_dir, is_10pct, is_ceo_cfo
                     role flags parsed from the filer's title (shared regexes)
  log_value          log(total purchase $ in the filing)
  log_qty            log(shares bought in the filing)
  dpos_own           shares bought / shares owned before (= owned_after - qty),
                     clipped to [0, 10]; 10 when no prior holdings ("New")
  log_owned_after    log1p(shares owned after the transaction)
  insider_px_vs_prev insider's purchase price / raw close on day j - 1
  filing_lag_days    acceptance date - (earliest) trade date, calendar days
History (filings accepted <= t_acc; filings_all starts 2009)
  n_insiders_30d     distinct insiders with purchase filings for the issuer
                     accepted in [t_acc - 30d, t_acc] (incl. this one)
  n_insider_365d     same insider's purchase filings accepted in
                     [t_acc - 365d, t_acc)  (strictly before)
Intraday (minute bars of the acceptance day with t + 1min <= t_acc)
  ret_open_to_acc    last complete RTH bar close / first RTH bar open - 1
  ret_last5m         last complete bar close / close of last bar complete by
                     t_acc - 5 min - 1   (bars from 04:00 ET on that day)
  ret_last30m        same with 30 minutes
  minutes_since_open (t_acc - 09:30 ET) in minutes
  dow                weekday of t_acc (0 = Monday)
Daily (adjusted closes up to and including day j only)
  ret_1d/5d/20d/60d  ac[j] / ac[j-k] - 1
  rvol20             annualised stdev of the 20 daily log returns ending at j
  log_adv            log median $volume over the 20 sessions ending at j
  log_price          log raw close at j
  dist_52w_high/low  ac[j] / max(ah[j-251..j]) - 1, ac[j] / min(al[j-251..j]) - 1
  spy_ret_1d/5d/20d, spy_rvol20   same for SPY
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping

import numpy as np
import pandas as pd

ROLE_COLS = [
    "is_ceo",
    "is_cfo",
    "is_pres",
    "is_other_officer",
    "is_dir",
    "is_10pct",
    "is_ceo_cfo",
]
FILING_COLS = [
    "log_value",
    "log_qty",
    "dpos_own",
    "log_owned_after",
    "insider_px_vs_prev",
    "filing_lag_days",
]
HIST_COLS = ["n_insiders_30d", "n_insider_365d"]
INTRADAY_COLS = [
    "ret_open_to_acc",
    "ret_last5m",
    "ret_last30m",
    "minutes_since_open",
    "dow",
]
DAILY_COLS = [
    "ret_1d",
    "ret_5d",
    "ret_20d",
    "ret_60d",
    "rvol20",
    "log_adv",
    "log_price",
    "dist_52w_high",
    "dist_52w_low",
]
SPY_COLS = ["spy_ret_1d", "spy_ret_5d", "spy_ret_20d", "spy_rvol20"]
FEATURE_COLS = (
    ROLE_COLS + FILING_COLS + HIST_COLS + INTRADAY_COLS + DAILY_COLS + SPY_COLS
)

# Officers that are neither CEO/CFO nor President (COO, CTO, GC, EVP, SVP, ...).
OTHER_OFFICER_RE = re.compile(
    r"(?<![a-z])(?:coo|cto|cio|cao|cco|chro|cmo|gc|evp|svp|vp|treas\w*|secr\w*|"
    r"controller)(?![a-z])|chief|officer|general counsel|vice\s*pres",
    re.IGNORECASE,
)
DPOS_CAP = 10.0
NAN = float("nan")


def other_officer_flag(title: pd.Series, is_ceo, is_cfo, is_pres) -> pd.Series:
    t = title.fillna("").astype(str)
    hit = t.str.contains(OTHER_OFFICER_RE)
    return hit & ~(np.asarray(is_ceo) | np.asarray(is_cfo) | np.asarray(is_pres))


# ---------------------------------------------------------------- daily helpers
def _ret(a: np.ndarray, j: int, k: int) -> float:
    if j - k < 0:
        return NAN
    x0, x1 = a[j - k], a[j]
    if not (np.isfinite(x0) and np.isfinite(x1)) or x0 <= 0:
        return NAN
    return float(x1 / x0 - 1)


def _rvol(a: np.ndarray, j: int, n: int = 20) -> float:
    if j - n < 0:
        return NAN
    w = a[j - n : j + 1]
    lr = np.diff(np.log(w))
    lr = lr[np.isfinite(lr)]
    if len(lr) < max(10, n // 2):
        return NAN
    return float(np.std(lr, ddof=1) * math.sqrt(252))


def daily_features(d: Mapping, j: int) -> dict:
    """Features from one symbol's calendar-aligned daily arrays, using only
    indices <= j (the last completed session before the acceptance date)."""
    out = dict.fromkeys(DAILY_COLS, NAN)
    if d is None or j < 0:
        return out
    ac = np.asarray(d["ac"], float)
    for k, name in ((1, "ret_1d"), (5, "ret_5d"), (20, "ret_20d"), (60, "ret_60d")):
        out[name] = _ret(ac, j, k)
    out["rvol20"] = _rvol(ac, j, 20)
    lo = max(0, j - 19)
    dv = np.asarray(d["dollar_vol"], float)[lo : j + 1]
    dv = dv[np.isfinite(dv) & (dv > 0)]
    if len(dv) >= 15:
        out["log_adv"] = float(np.log(np.median(dv)))
    rc = float(d["rc"][j])
    if np.isfinite(rc) and rc > 0:
        out["log_price"] = math.log(rc)
    lo = max(0, j - 251)
    hi_w = np.asarray(d["ah"], float)[lo : j + 1]
    lo_w = np.asarray(d["al"], float)[lo : j + 1]
    if np.isfinite(ac[j]) and np.isfinite(hi_w).sum() >= 20:
        out["dist_52w_high"] = float(ac[j] / np.nanmax(hi_w) - 1)
        out["dist_52w_low"] = float(ac[j] / np.nanmin(lo_w) - 1)
    return out


def spy_features(spy: Mapping, j: int) -> dict:
    ac = np.asarray(spy["ac"], float)
    return {
        "spy_ret_1d": _ret(ac, j, 1),
        "spy_ret_5d": _ret(ac, j, 5),
        "spy_ret_20d": _ret(ac, j, 20),
        "spy_rvol20": _rvol(ac, j, 20),
    }


# ---------------------------------------------------------------- intraday
def usable_bars(bars: pd.DataFrame | None, t_acc: pd.Timestamp) -> pd.DataFrame | None:
    """Minute bars of the acceptance day that are complete by t_acc."""
    if bars is None or len(bars) == 0:
        return None
    day0 = t_acc.normalize()
    t = bars["t"]
    m = (t >= day0) & (t + pd.Timedelta(minutes=1) <= t_acc)
    return bars.loc[m]


def _last_close_by(b: pd.DataFrame, x: pd.Timestamp) -> float:
    m = b["t"] + pd.Timedelta(minutes=1) <= x
    if not m.any():
        return NAN
    return float(b.loc[m, "c"].iloc[-1])


def intraday_features(bars: pd.DataFrame | None, t_acc: pd.Timestamp) -> dict:
    out = dict.fromkeys(INTRADAY_COLS, NAN)
    out["minutes_since_open"] = (
        t_acc - (t_acc.normalize() + pd.Timedelta(hours=9, minutes=30))
    ).total_seconds() / 60.0
    out["dow"] = float(t_acc.dayofweek)
    b = usable_bars(bars, t_acc)
    if b is None or len(b) == 0:
        return out
    b = b.sort_values("t")
    p_acc = float(b["c"].iloc[-1])
    rth = b[b["t"] >= t_acc.normalize() + pd.Timedelta(hours=9, minutes=30)]
    if len(rth):
        o = float(rth["o"].iloc[0])
        if o > 0:
            out["ret_open_to_acc"] = float(rth["c"].iloc[-1] / o - 1)
    for mins, name in ((5, "ret_last5m"), (30, "ret_last30m")):
        p0 = _last_close_by(b, t_acc - pd.Timedelta(minutes=mins))
        if np.isfinite(p0) and p0 > 0:
            out[name] = p_acc / p0 - 1
    return out


# ---------------------------------------------------------------- history
def count_in_window(
    times: np.ndarray, t: np.datetime64, days: int, inclusive_end: bool
) -> int:
    """Number of sorted `times` in [t - days, t] (or [t - days, t))."""
    lo = np.searchsorted(times, t - np.timedelta64(days, "D"), "left")
    hi = np.searchsorted(times, t, "right" if inclusive_end else "left")
    return int(max(0, hi - lo))


def distinct_in_window(
    times: np.ndarray, keys: np.ndarray, t: np.datetime64, days: int
) -> int:
    lo = np.searchsorted(times, t - np.timedelta64(days, "D"), "left")
    hi = np.searchsorted(times, t, "right")
    return len(set(keys[lo:hi]))


# ---------------------------------------------------------------- filing
def filing_features(ev: Mapping, prev_close: float) -> dict:
    qty = float(ev["qty"])
    owned = float(ev.get("owned_after", NAN))
    before = owned - qty if np.isfinite(owned) else NAN
    if np.isfinite(before) and before > 0:
        dpos = min(qty / before, DPOS_CAP)
    elif np.isfinite(before):
        dpos = DPOS_CAP  # no prior holdings ("New")
    else:
        dpos = NAN
    price = float(ev["price"])
    acc_day = pd.Timestamp(ev["acceptance_dt"]).tz_localize(None).normalize()
    lag = (acc_day - pd.Timestamp(ev["trade_date"]).normalize()).days
    return {
        "log_value": math.log(max(float(ev["value"]), 1.0)),
        "log_qty": math.log(max(qty, 1.0)),
        "dpos_own": dpos,
        "log_owned_after": math.log1p(max(owned, 0.0)) if np.isfinite(owned) else NAN,
        "insider_px_vs_prev": (
            price / prev_close - 1
            if np.isfinite(prev_close) and prev_close > 0 and price > 0
            else NAN
        ),
        "filing_lag_days": float(lag),
    }


def event_features(
    ev: Mapping,
    d: Mapping | None,
    spy: Mapping,
    j: int,
    bars: pd.DataFrame | None,
    insider_times: np.ndarray,
    issuer_times: np.ndarray,
    issuer_keys: np.ndarray,
) -> dict:
    """All features for one event.

    ev: acceptance_dt (tz-aware ET), trade_date, price, qty, value, owned_after,
        role flags (is_ceo, is_cfo, is_pres, is_other_officer, is_dir, is_10pct).
    d / spy: calendar-aligned daily arrays (ac, ah, al, rc, dollar_vol); only
        indices <= j are read.  j = last trading day strictly before acc date.
    bars: this symbol's minute bars (t tz-aware ET, o, c), any range.
    insider_times: sorted acceptance times (datetime64, naive ET) of this
        insider's purchase filings; issuer_times/issuer_keys: sorted acceptance
        times + insider keys of all purchase filings for the issuer.
    """
    t_acc = pd.Timestamp(ev["acceptance_dt"])
    t64 = np.datetime64(t_acc.tz_localize(None), "ns")
    out = {c: float(bool(ev[c])) for c in ROLE_COLS if c != "is_ceo_cfo"}
    out["is_ceo_cfo"] = float(bool(ev["is_ceo"]) or bool(ev["is_cfo"]))
    prev_close = float(d["rc"][j]) if d is not None and j >= 0 else NAN
    out.update(filing_features(ev, prev_close))
    out["n_insiders_30d"] = float(
        distinct_in_window(issuer_times, issuer_keys, t64, 30)
    )
    out["n_insider_365d"] = float(
        count_in_window(insider_times, t64, 365, inclusive_end=False)
    )
    out.update(intraday_features(bars, t_acc))
    out.update(daily_features(d, j))
    out.update(spy_features(spy, j))
    return {c: out[c] for c in FEATURE_COLS}

"""Pure metrics for the news-timestamp spot check (minute bars around a stamp).

Convention: a 1-min bar stamped ``m`` covers [m, m+1). ``t0`` = stamp floored to the
minute. The price *at* boundary ``t0 + k`` is the last close of bars starting before
``t0 + k`` (forward-filled). The partial minute that holds the stamp is counted
*after* the stamp, which biases against finding pre-stamp moves.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

RTH_OPEN = pd.Timedelta(hours=9, minutes=31)  # first bar whose return is intraday
RTH_CLOSE = pd.Timedelta(hours=16)


def price_path(close: pd.Series, t0: pd.Timestamp, pre: int, post: int) -> np.ndarray:
    """Price at boundaries t0-pre .. t0+post (len pre+post+1), forward-filled.

    ``close`` is indexed by bar start (tz-aware); NaN before the first bar.
    """
    grid = pd.date_range(
        t0 - pd.Timedelta(minutes=pre + 1), periods=pre + post + 1, freq="min"
    )
    c = close.sort_index()
    c = c[~c.index.duplicated(keep="last")]
    pos = c.index.searchsorted(grid, side="right") - 1
    vals = c.to_numpy(dtype=float)
    out = np.where(pos >= 0, vals[np.clip(pos, 0, None)], np.nan)
    return out


def n_bars(close: pd.Series, start: pd.Timestamp, end: pd.Timestamp) -> int:
    """Number of real bars with start in [start, end)."""
    idx = close.index
    return int(((idx >= start) & (idx < end)).sum())


def window_metrics(
    sym_close: pd.Series,
    spy_close: pd.Series,
    t: pd.Timestamp,
    pre: int = 60,
    post: int = 60,
    win: int = 30,
    min_bars: int = 10,
) -> dict | None:
    """Log returns over [t0-win, t0) and [t0, t0+win), raw and minus SPY, plus the
    per-minute abnormal returns for bars t0-pre .. t0+post-1 (NaN outside RTH).

    Returns None when either window has fewer than ``min_bars`` real symbol bars.
    """
    t0 = pd.Timestamp(t).floor("min")
    w = pd.Timedelta(minutes=win)
    if (
        n_bars(sym_close, t0 - w, t0) < min_bars
        or n_bars(sym_close, t0, t0 + w) < min_bars
    ):
        return None
    ps = price_path(sym_close, t0, pre, post)  # ps[pre] = price at t0
    pm = price_path(spy_close, t0, pre, post)
    with np.errstate(divide="ignore", invalid="ignore"):
        ls, lm = np.log(ps), np.log(pm)
    i0 = pre
    rb, ra = ls[i0] - ls[i0 - win], ls[i0 + win] - ls[i0]
    mb, ma = lm[i0] - lm[i0 - win], lm[i0 + win] - lm[i0]
    r1 = np.diff(ls)  # r1[j] = return of bar starting t0 - pre + j
    m1 = np.diff(lm)
    starts = pd.date_range(
        t0 - pd.Timedelta(minutes=pre), periods=pre + post, freq="min"
    )
    tod = starts - starts.normalize()
    rth = (tod >= RTH_OPEN) & (tod < RTH_CLOSE)
    abn1 = np.where(rth, r1 - m1, np.nan)
    raw1 = np.where(rth, r1, np.nan)
    # largest |cumulative abnormal move| over any win-minute window in the span
    cum = np.concatenate([[0.0], np.nancumsum(np.nan_to_num(abn1))])
    moves = np.abs(cum[win:] - cum[:-win])  # window j covers bars j..j+win-1
    centre = np.arange(len(moves)) + win / 2.0 - pre  # minutes relative to t0
    return {
        "ret_before": rb,
        "ret_after": ra,
        "abn_before": rb - mb,
        "abn_after": ra - ma,
        "maxwin_centre": float(centre[int(np.argmax(moves))]) if len(moves) else np.nan,
        "abn_1m": abn1,
        "raw_1m": raw1,
    }


def summarize(rows: list[dict]) -> dict:
    """Aggregate a list of ``window_metrics`` outputs."""
    if not rows:
        return {"n": 0}
    ab = np.abs([r["abn_before"] for r in rows])
    aa = np.abs([r["abn_after"] for r in rows])
    rb = np.abs([r["ret_before"] for r in rows])
    ra = np.abs([r["ret_after"] for r in rows])
    ok = np.isfinite(ab) & np.isfinite(aa)
    share = float((ab[ok] > aa[ok]).mean()) if ok.any() else np.nan
    n = int(ok.sum())
    se = float(np.sqrt(share * (1 - share) / n)) if n else np.nan
    mc = np.array([r["maxwin_centre"] for r in rows], dtype=float)
    return {
        "n": n,
        "share_abn_before_gt_after": share,
        "se_share": se,
        "median_abs_abn_before_bps": float(np.nanmedian(ab) * 1e4),
        "median_abs_abn_after_bps": float(np.nanmedian(aa) * 1e4),
        "median_abs_ret_before_bps": float(np.nanmedian(rb) * 1e4),
        "median_abs_ret_after_bps": float(np.nanmedian(ra) * 1e4),
        "share_raw_before_gt_after": float(np.nanmean(rb > ra)),
        "share_maxwin_centre_before_0": float(np.nanmean(mc < 0)),
    }


def event_curve(rows: list[dict], pre: int = 60) -> pd.DataFrame:
    """Mean / median |abnormal 1-min return| per minute offset (bps)."""
    if not rows:
        return pd.DataFrame(
            columns=["k", "mean_abs_abn_bps", "median_abs_abn_bps", "n"]
        )
    a = np.abs(np.vstack([r["abn_1m"] for r in rows]))
    k = np.arange(a.shape[1]) - pre
    return pd.DataFrame(
        {
            "k": k,
            "mean_abs_abn_bps": np.nanmean(a, axis=0) * 1e4,
            "median_abs_abn_bps": np.nanmedian(a, axis=0) * 1e4,
            "n": np.isfinite(a).sum(axis=0),
        }
    )

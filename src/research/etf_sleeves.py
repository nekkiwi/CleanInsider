"""ETF sleeves for the idle-cash study (``docs/PREREG_IDLE_CASH.md`` §2, §3, §6).

Pure functions (no network unless a ``fetch_*`` function is called):

* data: yfinance auto-adjusted (total-return) OHLC, FRED ``DTB3``, Ken French daily
  portfolio zips, stooq gold; each download is written to its own folder under
  ``CACHE/raw_etf/`` and only parsed as data;
* ``dtb3_to_daily_rf``: discount-basis 3-month bill yield -> daily return;
* month-end signals: Faber 10-month SMA and 12-month absolute momentum vs T-bills;
* ``build_sleeve``: monthly target weights -> daily sleeve series per the sleeve
  file contract (signal at the month's last trading day close, trade at the next
  trading day's close, per-side costs, daily weight drift);
* ``splice_returns``: back-fill an ETF's return history with proxies by return
  chaining.

Conventions. ``ret[t]`` of an asset is ``close[t] / close[t-1] - 1`` on adjusted
(total-return) closes; ``mid[t]`` is ``(open[t] + close[t]) / 2 / close[t-1] - 1``.
Sleeve ``cost[t]`` is expressed as a fraction of the sleeve value at the previous
close (the base of ``ret``), so ``ret = gross - cost`` exactly and "costs x2" is
``ret - cost``.
"""

from __future__ import annotations

import io
import os
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

TBILL = "TBILL"  # synthetic S1 instrument: BIL, then SGOV (see the build script)
S2_ASSETS = ("SPY", "EFA", "IEF", "VNQ", "GLD", "DBC")
COST_BPS = {
    "SGOV": 2.0,
    "BIL": 2.0,
    TBILL: 2.0,
    "SPY": 2.0,
    "IEF": 2.0,
    "EFA": 2.0,
    "VNQ": 5.0,
    "GLD": 5.0,
    "DBC": 5.0,
    "MTUM": 5.0,
    "QUAL": 5.0,
}
FRED_DTB3_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DTB3"
FRENCH_BASE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FRENCH_FILES = {
    "mom10": "10_Portfolios_Prior_12_2_Daily_CSV.zip",
    "op": "Portfolios_Formed_on_OP_Daily_CSV.zip",
}
BILL_DAYS = 91  # 13-week bill maturity used for the DTB3 conversion


# ----------------------------------------------------------------------------- paths
def cache_root() -> Path:
    """``$IDLE_CASH_CACHE`` or ``<main checkout>/data/research_idle_cash``."""
    env = os.environ.get("IDLE_CASH_CACHE")
    if env:
        return Path(env)
    from src.research.edgar8k import main_checkout

    return main_checkout() / "data" / "research_idle_cash"


# ----------------------------------------------------------------------------- yfinance
def fetch_yf(
    tickers, start: str, end: str, dest: Path, auto_adjust: bool = True
) -> list[str]:
    """One batched yfinance download -> ``dest/{T}.parquet``.

    ``auto_adjust=True``: total-return-adjusted OHLC. ``auto_adjust=False``:
    split-adjusted raw OHLC plus ``adj close`` and the cash actions (``dividends``,
    ``capital gains`` where Yahoo has them). Returns the tickers with data."""
    import yfinance as yf

    dest.mkdir(parents=True, exist_ok=True)
    df = yf.download(
        list(tickers),
        start=start,
        end=end,
        auto_adjust=auto_adjust,
        actions=not auto_adjust,
        group_by="ticker",
        progress=False,
        threads=False,
    )
    got = []
    for t in tickers:
        if t not in df.columns.get_level_values(0):
            continue
        g = df[t].dropna(subset=["Close"])
        if g.empty:
            continue
        g = g.rename(columns=str.lower)
        keep = ["open", "high", "low", "close", "volume"]
        keep += [
            c
            for c in ("adj close", "dividends", "capital gains", "stock splits")
            if c in g.columns
        ]
        g = g[keep]
        g.index = pd.DatetimeIndex(g.index).tz_localize(None).normalize()
        g.index.name = "date"
        g.to_parquet(dest / f"{_safe(t)}.parquet")
        got.append(t)
    return got


def tr_from_raw(df: pd.DataFrame) -> pd.DataFrame:
    """Total-return daily returns from split-adjusted raw OHLC + cash actions.

    On an ex-date the holder keeps the cash: ``ret = (close + cash) / close_prev - 1``
    and ``mid = ((open + close) / 2 + cash) / close_prev - 1`` with cash =
    dividends + capital gains. Returns columns ``ret``, ``mid``, ``level`` (total
    return index, 1 at the first close)."""
    cash = pd.Series(0.0, index=df.index)
    for c in ("dividends", "capital gains"):
        if c in df.columns:
            cash = cash + df[c].fillna(0.0)
    c = df["close"]
    prev = c.shift(1)
    ret = (c + cash) / prev - 1.0
    mid = ((df["open"] + c) / 2.0 + cash) / prev - 1.0
    level = (1.0 + ret.fillna(0.0)).cumprod()
    return pd.DataFrame({"ret": ret, "mid": mid, "level": level})


def infer_missing_cash(
    raw: pd.DataFrame,
    ref_ret: pd.Series,
    min_bps: float = 20.0,
    quiet_frac: float = 0.25,
    window: int = 5,
) -> pd.Series:
    """Distributions missing from Yahoo's action list, inferred from a reference
    total-return series (Alpaca all-adjusted closes).

    A date t is flagged when the reference return exceeds Yahoo's total return by
    g >= ``min_bps`` on t only (|gap| < ``quiet_frac`` x g on t-1 and t+1: a
    one-off level step like an ex-dividend, not a bad close that reverses next
    day) and Yahoo has no cash action within ``window`` sessions of t. Returns the
    implied cash amount per share (g x previous raw close), indexed by date."""
    tr = tr_from_raw(raw)
    idx = tr.index.intersection(ref_ret.dropna().index)
    gap = (ref_ret.reindex(idx) - tr["ret"].reindex(idx)) * 1e4
    cash = pd.Series(0.0, index=raw.index)
    for c in ("dividends", "capital gains"):
        if c in raw.columns:
            cash = cash + raw[c].fillna(0.0)
    has_cash = (cash > 0).astype(int)
    near = has_cash.rolling(2 * window + 1, center=True, min_periods=1).max()
    prev_close = raw["close"].shift(1)
    g = gap.to_numpy()
    out = {}
    for i in range(1, len(idx)):
        q = quiet_frac * g[i]
        nxt_quiet = i == len(idx) - 1 or abs(g[i + 1]) < q  # last date: no t+1 yet
        if (
            g[i] >= min_bps
            and abs(g[i - 1]) < q
            and nxt_quiet
            and near.get(idx[i], 0) == 0
        ):
            out[idx[i]] = g[i] / 1e4 * prev_close[idx[i]]
    return pd.Series(out, dtype=float)


def load_yf(dest: Path, ticker: str) -> pd.DataFrame | None:
    fp = dest / f"{_safe(ticker)}.parquet"
    return pd.read_parquet(fp) if fp.exists() else None


def _safe(t: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", t)


# ----------------------------------------------------------------------------- FRED rf
def parse_dtb3(text: str) -> pd.Series:
    """FRED fredgraph csv -> Series of DTB3 (percent, discount basis), NaN dropped."""
    df = pd.read_csv(io.StringIO(text))
    date_col = df.columns[0]
    s = pd.to_numeric(df["DTB3"], errors="coerce")
    s.index = pd.to_datetime(df[date_col])
    return s.dropna().sort_index().rename("DTB3")


def dtb3_to_daily_rf(dtb3: pd.Series, dates: pd.DatetimeIndex) -> pd.Series:
    """Daily risk-free return on ``dates`` from the DTB3 discount yield.

    A 91-day bill bought at discount yield ``d`` (percent, actual/360) costs
    ``P = 1 - d/100 * 91/360`` per 1 face, so it grows by ``1/P`` over 91 calendar
    days. The return credited on date ``t`` covers the ``n`` calendar days since the
    previous date in ``dates`` at the yield known on that previous date:

        rf[t] = (1 / P(d[t_prev])) ** (n / 91) - 1

    (DTB3 forward-filled across days without a quote). The first date gets 0.
    """
    dates = pd.DatetimeIndex(dates)
    d = dtb3.sort_index().reindex(dates.union(dtb3.index)).ffill().reindex(dates)
    price = 1.0 - d.to_numpy() / 100.0 * BILL_DAYS / 360.0
    n = np.r_[0, np.diff(dates.asi8) / 86_400e9]
    prev_price = np.r_[np.nan, price[:-1]]
    rf = np.power(1.0 / prev_price, n / BILL_DAYS) - 1.0
    rf[0] = 0.0
    return pd.Series(rf, index=dates, name="rf")


# ----------------------------------------------------------------------------- French
def parse_french_daily(raw_zip: bytes, column: str) -> pd.Series:
    """Value-weighted daily return (decimal) of ``column`` from a French daily zip.

    The CSV holds several blocks; the first block after a header line containing
    "Value Weight" is used. Values are in percent; -99.99 / -999 mark missing."""
    with zipfile.ZipFile(io.BytesIO(raw_zip)) as zf:
        name = next(n for n in zf.namelist() if n.lower().endswith(".csv"))
        lines = zf.read(name).decode("latin-1").splitlines()
    start = None
    for i, ln in enumerate(lines):
        if "value weight" in ln.lower():
            start = i + 1
            break
    if start is None:  # single-block file: header is the first line with a comma
        start = next(i for i, ln in enumerate(lines) if ln.startswith(","))
    header = [h.strip() for h in lines[start].split(",")]
    rows = []
    for ln in lines[start + 1 :]:
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) < 2 or not re.fullmatch(r"\d{8}", parts[0]):
            break
        rows.append(parts)
    df = pd.DataFrame(rows, columns=header[: len(rows[0])])
    idx = pd.to_datetime(df.iloc[:, 0], format="%Y%m%d")
    s = pd.to_numeric(df[column], errors="coerce")
    s[s <= -99.0] = np.nan
    return pd.Series(s.to_numpy() / 100.0, index=idx, name=column).dropna()


# ----------------------------------------------------------------------------- stooq
def parse_stooq(text: str) -> pd.Series:
    """stooq csv/txt (``<DATE>`` YYYYMMDD or Date ISO, ``<CLOSE>``/Close) -> close."""
    df = pd.read_csv(io.StringIO(text))
    df.columns = [c.strip("<>").lower() for c in df.columns]
    d = df["date"].astype(str)
    idx = pd.to_datetime(
        d, format="%Y%m%d" if d.str.fullmatch(r"\d{8}").all() else None
    )
    return pd.Series(df["close"].to_numpy(float), index=idx, name="close").sort_index()


# ----------------------------------------------------------------------------- calendar
def nyse_sessions(start: str, end: str) -> pd.DatetimeIndex:
    import exchange_calendars as xcals

    cal = xcals.get_calendar("XNYS", start=start, end=end)
    return pd.DatetimeIndex(cal.sessions_in_range(start, end)).tz_localize(None)


def month_end_dates(dates: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Last date of each month in ``dates`` whose month is complete (a later date of
    a later month exists in ``dates``)."""
    dates = pd.DatetimeIndex(dates).sort_values()
    per = dates.to_period("M")
    last = pd.Series(dates, index=per).groupby(level=0).max()
    return pd.DatetimeIndex(last.to_numpy()[:-1])


def next_dates(dates: pd.DatetimeIndex, when: pd.DatetimeIndex) -> pd.Series:
    """Map each date in ``when`` to the next date in ``dates`` (NaT if none)."""
    dates = pd.DatetimeIndex(dates).sort_values()
    pos = dates.searchsorted(when, side="right")
    out = [dates[p] if p < len(dates) else pd.NaT for p in pos]
    return pd.Series(out, index=when)


# ----------------------------------------------------------------------------- levels
def level_from_returns(ret: pd.Series) -> pd.Series:
    """Index level (1 before the first return) from daily returns; NaN stays NaN."""
    r = ret.dropna()
    return (1.0 + r).cumprod()


def returns_on_calendar(level: pd.Series, dates: pd.DatetimeIndex) -> pd.Series:
    """Daily returns on ``dates`` from a level series of any calendar (as-of fill
    inside the series' own range, NaN outside)."""
    level = level.dropna().sort_index()
    if level.empty:
        return pd.Series(np.nan, index=dates)
    lv = level.reindex(dates.union(level.index)).ffill().reindex(dates)
    lv[(dates < level.index[0]) | (dates > level.index[-1])] = np.nan
    r = lv / lv.shift(1) - 1.0
    return r


def splice_returns(
    primary: pd.Series, proxies: list[tuple[str, pd.Series]], primary_name: str
) -> tuple[pd.Series, list[dict]]:
    """Return-chain ``primary`` back in time with proxies in preference order.

    All series are daily returns on the same calendar. The primary is used from its
    first valid return; each proxy fills only the dates before the earliest date
    already covered (so a more-preferred source is never overwritten). Returns the
    spliced series and the source segments ``[{source, start, end}]``."""
    out = primary.copy()
    first = out.first_valid_index()
    segments = [{"source": primary_name, "start": first, "end": out.last_valid_index()}]
    for name, px in proxies:
        if first is None:
            break
        px = px.reindex(out.index)
        early = px[(px.index < first)].dropna()
        # contiguous block ending right before `first`
        if early.empty:
            continue
        idx = out.index
        pos_first = idx.get_loc(first)
        block_start = pos_first
        while block_start > 0 and not np.isnan(px.iloc[block_start - 1]):
            block_start -= 1
        if block_start == pos_first:
            continue
        out.iloc[block_start:pos_first] = px.iloc[block_start:pos_first].to_numpy()
        new_first = idx[block_start]
        segments.append({"source": name, "start": new_first, "end": idx[pos_first - 1]})
        first = new_first
    return out, segments[::-1]


# ----------------------------------------------------------------------------- signals
def month_end_closes(
    tr_close: pd.DataFrame, signal_dates: pd.DatetimeIndex
) -> pd.DataFrame:
    """Total-return closes at each signal date (exact date, NaN if missing)."""
    return tr_close.reindex(signal_dates)


def faber_sma_signal(
    tr_close: pd.DataFrame, signal_dates: pd.DatetimeIndex, window: int = 10
) -> pd.DataFrame:
    """1.0 if the month-end close > mean of the last ``window`` month-end closes
    (incl. the current one), 0.0 otherwise, NaN with < ``window`` month-ends."""
    me = month_end_closes(tr_close, signal_dates)
    sma = me.rolling(window, min_periods=window).mean()
    sig = (me > sma).astype(float)
    return sig.where(sma.notna() & me.notna())


def abs_momentum_signal(
    tr_close: pd.DataFrame,
    tbill_close: pd.Series,
    signal_dates: pd.DatetimeIndex,
    lookback: int = 12,
) -> pd.DataFrame:
    """1.0 if the asset's ``lookback``-month total return (month-end to month-end)
    exceeds the T-bill instrument's over the same months, else 0.0; NaN if either
    return is unavailable."""
    me = month_end_closes(tr_close, signal_dates)
    tb = tbill_close.reindex(signal_dates)
    r = me / me.shift(lookback) - 1.0
    rtb = tb / tb.shift(lookback) - 1.0
    sig = r.gt(rtb, axis=0).astype(float)
    return sig.where(r.notna() & rtb.notna().to_numpy()[:, None])


def trend_weights(
    signal: pd.DataFrame, tbill: str = TBILL, optional: tuple[str, ...] = ()
) -> pd.DataFrame:
    """Equal weight per asset; an asset whose signal is 0 sends its share to
    ``tbill``. Rows where a required asset's signal is NaN are dropped (sleeve not
    yet defined). An ``optional`` asset with a NaN signal is left out of that month
    and the equal weight is re-spread over the assets present (prereg §3)."""
    required = [c for c in signal.columns if c not in optional]
    sig = signal[signal[required].notna().all(axis=1)]
    n = sig.notna().sum(axis=1)
    on = sig.fillna(0.0)
    w = on.div(n, axis=0)
    w[tbill] = (n - on.sum(axis=1)) / n  # exact zero when every asset is held
    return w


def fixed_weights(weights: dict, signal_dates: pd.DatetimeIndex) -> pd.DataFrame:
    return pd.DataFrame(
        {k: np.full(len(signal_dates), v) for k, v in weights.items()},
        index=signal_dates,
    )


# ----------------------------------------------------------------------------- builder
def build_sleeve(
    ret: pd.DataFrame,
    targets: pd.DataFrame,
    cost_bps: dict,
    mid: pd.DataFrame | None = None,
    rf_assets: tuple[str, ...] = (TBILL,),
    switches: dict | None = None,
) -> pd.DataFrame:
    """Daily sleeve series from monthly targets.

    ``ret`` / ``mid``: daily asset returns (columns = assets) on the trading
    calendar. ``targets``: index = signal dates (month's last trading day), rows sum
    to 1. Each target is traded at the close of the next date in ``ret.index``; the
    first such trade opens the sleeve (no cost: entering the sleeve is the
    account's flow cost). Between trades weights drift with asset returns.

    On a trade date t: gross g = w.r with pre-trade weights, then rebalancing cost
    k = sum |w_target - w_drifted| * c (fraction of value at close t), recorded as
    cost = k * (1 + g) relative to the previous close, ret = g - cost,
    turnover = sum |dw| / 2.

    ``switches``: {date: (asset, extra per-unit cost fraction)} - an instrument
    switch at that date's close (sell + buy of the asset's whole weight): cost =
    w_asset * extra, turnover += w_asset. Used for BIL -> SGOV.

    Columns: ret, ret_mid, cost, turnover, flow_cost, w_rf, rebal. Weight-based
    columns (ret_mid, flow_cost, w_rf) use the holdings during day t (after the
    close of t-1). ``rebal`` is True on every trade date."""
    assets = list(targets.columns)
    dates = ret.index
    R = ret.reindex(columns=assets).to_numpy(float)
    M = mid.reindex(columns=assets).to_numpy(float) if mid is not None else None
    c = np.array([cost_bps[a] / 1e4 for a in assets])
    rf_mask = np.array([a in rf_assets for a in assets])
    trade_on = next_dates(dates, targets.index).dropna()
    tgt_by_trade = {d: targets.loc[s].to_numpy(float) for s, d in trade_on.items()}
    switches = {pd.Timestamp(k): v for k, v in (switches or {}).items()}
    sw_idx = {d: (assets.index(a), x) for d, (a, x) in switches.items() if a in assets}

    rows = []
    w = None
    for i, d in enumerate(dates):
        tgt = tgt_by_trade.get(d)
        if w is None:
            if tgt is not None:
                w = tgt.copy()
            continue
        held = w > 0
        r = np.where(held, R[i], 0.0)
        if np.isnan(r).any():
            raise ValueError(f"missing return for a held asset on {d.date()}")
        g = float(w @ r)
        if M is not None:
            m = np.where(held, M[i], 0.0)
            gm = float(w @ m) if not np.isnan(m).any() else np.nan
        else:
            gm = np.nan
        flow = float(w @ c)
        wrf = float(w[rf_mask].sum())
        w_post = w * (1.0 + r) / (1.0 + g)
        k = 0.0
        turn = 0.0
        if tgt is not None:
            dw = np.abs(tgt - w_post)
            k += float(dw @ c)
            turn += float(dw.sum() / 2.0)
            w_post = tgt.copy()
        if d in sw_idx:
            j, extra = sw_idx[d]
            k += float(w_post[j] * extra)
            turn += float(w_post[j])
        cost = k * (1.0 + g)
        rows.append((d, g - cost, gm, cost, turn, flow, wrf, tgt is not None))
        w = w_post
    out = pd.DataFrame(
        rows,
        columns=[
            "date",
            "ret",
            "ret_mid",
            "cost",
            "turnover",
            "flow_cost",
            "w_rf",
            "rebal",
        ],
    ).set_index("date")
    out["rebal"] = out["rebal"].astype(bool)
    return out


# ----------------------------------------------------------------------------- metrics
def max_drawdown(ret: pd.Series) -> float:
    """Max drawdown (positive fraction) of the level built from ``ret`` (start = 1)."""
    lv = np.r_[1.0, (1.0 + ret.fillna(0.0).to_numpy()).cumprod()]
    peak = np.maximum.accumulate(lv)
    return float(1.0 - (lv / peak).min())


def perf(ret: pd.Series, rf: pd.Series) -> dict:
    r = ret.dropna()
    ex = r - rf.reindex(r.index).fillna(0.0)
    years = len(r) / 252.0
    total = float((1.0 + r).prod())
    return {
        "start": r.index[0].date(),
        "end": r.index[-1].date(),
        "cagr": total ** (1.0 / years) - 1.0 if years > 0 else np.nan,
        "vol": float(r.std() * np.sqrt(252)),
        "sharpe": (
            float(ex.mean() / ex.std() * np.sqrt(252)) if ex.std() > 0 else np.nan
        ),
        "maxdd": max_drawdown(r),
    }


def window_stats(ret: pd.Series, start: str, end: str) -> tuple[float, float]:
    """Return and MaxDD from the close of ``start`` to the close of ``end``."""
    r = ret[(ret.index > pd.Timestamp(start)) & (ret.index <= pd.Timestamp(end))]
    if r.empty or ret.first_valid_index() > pd.Timestamp(start):
        return np.nan, np.nan
    return float((1.0 + r).prod() - 1.0), max_drawdown(r)

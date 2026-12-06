"""S3a: long-only US stock factor sleeve, strictly point-in-time.

Pre-registered in docs/PREREG_IDLE_CASH.md Â§2 ("S3a details"):

* rebalance date ``t`` = last trading day of each month, trades at ``t+1``'s close;
* universe: issuer CIKs with XBRL shares facts, mapped to tickers with
  ``TickerPIT.ticker_at(cik, t)`` (observations strictly before ``t``), Alpaca SIP
  daily bars (delisted symbols included); eligibility raw close >= $5, >= 15 valid
  sessions of the last 20, 20-day median $-volume >= $5M; market cap = PIT shares
  (``XbrlPIT.shares_asof``, split-adjusted with the raw/adjusted close ratio as H5)
  x raw close at ``t``; top 1,000 by market cap;
* signals: 12-1 momentum (adjusted close at t-21 / t-252 - 1, >= 200 valid closes)
  and gross profitability (``XbrlPIT.gp_to_assets_asof``); composite = mean of the
  cross-sectional percentile ranks; top decile held equal weight;
* data guards: adjustment artifacts in the prior 252 days, > 5x market-cap jumps
  with < 20 % price moves, and (added, see ``MAX_GAP``) price series with a long
  hole inside the momentum window (spliced re-used symbols);
* delistings: the position is held at its last close and turns to cash
  (sensitivity: -30 % when the last raw close is < $5);
* costs per side: 10 bps + clip(30 / sqrt(adv20 / $1M), 2, 50) bps.

Bars are read from the existing caches (``research_13d/bars``, ``bars``) first and
from ``research_idle_cash/bars`` for symbols fetched by this study; existing files
are never rewritten.
"""

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.research.hyp_engine import half_spread
from src.research.xbrl_pit import CACHE, DATA_ROOT

S3A_DIR = os.path.join(CACHE, "s3a")
SLEEVE_DIR = os.path.join(CACHE, "sleeves")
OWN_BAR_DIR = os.path.join(CACHE, "bars")
BAR_STORES = (
    os.path.join(DATA_ROOT, "research_13d", "bars"),
    os.path.join(DATA_ROOT, "bars"),
    OWN_BAR_DIR,
)
DATA_END = pd.Timestamp("2026-12-02")

MIN_PRICE = 5.0
LIQ_WINDOW = 20
MIN_VALID = 15
MIN_DOLLAR_VOL = 5e6
TOP_N = 1000
MOM_LONG = 252
MOM_SKIP = 21
MOM_MIN_VALID = 200
MOM_FILL = 5  # sessions a momentum endpoint may be carried from an earlier close
ART_WINDOW = 252
MCAP_JUMP = 5.0
MCAP_JUMP_PX = 0.2
MAX_GAP = 10  # added guard: longest run of missing sessions inside the window
SPLIT_SNAP = 0.2  # H5: raw/adjusted ratio used only when it moves > 20 %
FIXED_COST = 10e-4
DELIST_HAIRCUT = 0.30
DELIST_PX = 5.0
BIL_COST = 2e-4


# ------------------------------------------------------------------ bar panel
def store_paths(sym: str) -> tuple[str, str] | None:
    """(raw, all) parquet paths from the first store holding both files."""
    name = f"{sym.replace('/', '_')}.parquet"
    for root in BAR_STORES:
        r = os.path.join(root, "daily_raw", name)
        a = os.path.join(root, "daily_all", name)
        if os.path.exists(r) and os.path.exists(a):
            return r, a
    return None


def empty_symbols() -> set[str]:
    """Symbols some store already asked Alpaca for and got nothing back."""
    out: set[str] = set()
    for root in BAR_STORES:
        fp = os.path.join(root, "_empty_daily_raw.txt")
        if os.path.exists(fp):
            with open(fp) as f:
                out |= set(f.read().split())
    return out


def calendar() -> pd.DatetimeIndex:
    p = store_paths("SPY")
    if p is None:
        raise RuntimeError("SPY daily bars missing")
    d = pd.read_parquet(p[0], columns=["date"])["date"]
    cal = pd.DatetimeIndex(sorted(d.unique()))
    return cal[cal <= DATA_END]


@dataclass
class Panel:
    """Raw / adjusted daily arrays [symbol, day] aligned to the SPY calendar."""

    cal: pd.DatetimeIndex
    syms: list[str]
    rc: np.ndarray  # raw close
    ac: np.ndarray  # adjusted close
    ao: np.ndarray  # adjusted open
    dv: np.ndarray  # raw $-volume (volume x vwap, raw close if vwap missing)
    idx: dict = field(init=False)

    def __post_init__(self):
        self.idx = {s: i for i, s in enumerate(self.syms)}
        self.ac_ff = pd.DataFrame(self.ac.T).ffill().to_numpy().T
        self.rc_ff = pd.DataFrame(self.rc.T).ffill().to_numpy().T
        valid = np.isfinite(self.ac)
        m = valid.shape[1]
        self.last_valid = np.where(
            valid.any(1), m - 1 - np.argmax(valid[:, ::-1], axis=1), -1
        )
        self.first_valid = np.where(valid.any(1), np.argmax(valid, axis=1), m)
        self.n_valid_cum = np.concatenate(
            [np.zeros((len(self.syms), 1), np.int32), np.cumsum(valid, 1, np.int32)],
            axis=1,
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            la = np.abs(np.log(self.ac_ff[:, 1:] / self.ac_ff[:, :-1]))
            lr = np.abs(np.log(self.rc_ff[:, 1:] / self.rc_ff[:, :-1]))
        art = np.zeros(valid.shape, np.int32)
        art[:, 1:] = (la > 0.4) & (lr < 0.1)
        self.art_cum = np.cumsum(art, axis=1, dtype=np.int32)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = pd.DataFrame(self.dv.T).rolling(20, min_periods=15).median()
        self.adv_before = med.shift(1).to_numpy(np.float32).T

    @classmethod
    def load(cls, syms, cal: pd.DatetimeIndex) -> Panel:
        keep, rows = [], {k: [] for k in ("rc", "ac", "ao", "dv")}
        for s in syms:
            p = store_paths(s)
            if p is None:
                continue
            r = pd.read_parquet(p[0]).drop_duplicates("date").set_index("date")
            a = pd.read_parquet(p[1]).drop_duplicates("date").set_index("date")
            r, a = r.reindex(cal), a.reindex(cal)
            if not np.isfinite(a["c"].to_numpy(float)).any():
                continue
            rcl = r["c"].to_numpy(float)
            vw = r["vw"].to_numpy(float) if "vw" in r else np.full(len(cal), np.nan)
            rows["rc"].append(rcl)
            rows["ac"].append(a["c"].to_numpy(float))
            rows["ao"].append(a["o"].to_numpy(float))
            rows["dv"].append(
                r["v"].to_numpy(float) * np.where(np.isfinite(vw), vw, rcl)
            )
            keep.append(s)
        arr = {
            k: np.vstack(v) if v else np.empty((0, len(cal))) for k, v in rows.items()
        }
        return cls(cal, keep, arr["rc"], arr["ac"], arr["ao"], arr["dv"])

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez(
            path,
            cal=self.cal.values,
            syms=np.array(self.syms, dtype=object),
            rc=self.rc,
            ac=self.ac,
            ao=self.ao,
            dv=self.dv,
        )

    @classmethod
    def from_npz(cls, path: str) -> Panel:
        z = np.load(path, allow_pickle=True)
        return cls(
            pd.DatetimeIndex(z["cal"]),
            list(z["syms"]),
            z["rc"],
            z["ac"],
            z["ao"],
            z["dv"],
        )

    # -------------------------------------------------------------- per-day stats
    def liquidity(self, j: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(raw close at j, # valid sessions, median $-vol) over the 20 sessions
        ending at j (inclusive: the signal uses data up to t's close)."""
        lo = max(0, j - LIQ_WINDOW + 1)
        dv = self.dv[:, lo : j + 1]
        ok = np.isfinite(dv) & np.isfinite(self.rc[:, lo : j + 1])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(np.where(ok, dv, np.nan), axis=1)
        return self.rc[:, j], ok.sum(1), med

    def eligible(self, j: int) -> np.ndarray:
        px, nv, med = self.liquidity(j)
        return (
            np.isfinite(px)
            & (px >= MIN_PRICE)
            & (nv >= MIN_VALID)
            & (med >= MIN_DOLLAR_VOL)
        )

    def _endpoint(self, i: np.ndarray, j: int) -> np.ndarray:
        """Adjusted close at day j, carried from up to MOM_FILL sessions earlier."""
        out = np.full(len(i), np.nan)
        if j < 0:
            return out
        for k in range(MOM_FILL + 1):
            if j - k < 0:
                break
            v = self.ac[i, j - k]
            take = ~np.isfinite(out) & np.isfinite(v)
            out[take] = v[take]
        return out

    def momentum(self, i: np.ndarray, j: int) -> np.ndarray:
        """12-1 momentum at day j for symbol rows i (NaN when unavailable)."""
        i = np.asarray(i, int)
        out = np.full(len(i), np.nan)
        lo = j - MOM_LONG
        if lo < 0:
            return out
        n_valid = self.n_valid_cum[i, j + 1] - self.n_valid_cum[i, lo]
        a_s, a_l = self._endpoint(i, j - MOM_SKIP), self._endpoint(i, lo)
        ok = (n_valid >= MOM_MIN_VALID) & np.isfinite(a_s) & np.isfinite(a_l)
        ok &= self.max_gap(i, lo, j) <= MAX_GAP
        out[ok] = a_s[ok] / a_l[ok] - 1
        return out

    def max_gap(self, i: np.ndarray, lo: int, j: int) -> np.ndarray:
        """Longest run of missing sessions between the first and last valid close
        in [lo, j] (a re-used symbol spliced to an old one leaves such a hole)."""
        out = np.zeros(len(i), int)
        for n, r in enumerate(i):
            v = np.flatnonzero(np.isfinite(self.ac[r, lo : j + 1]))
            if v.size > 1:
                out[n] = int(np.diff(v).max()) - 1
        return out

    def artifact(self, i: np.ndarray, j: int) -> np.ndarray:
        """True if any day in the prior ART_WINDOW sessions shows an adjustment
        artifact (|adj log-ret| > 0.4 with |raw log-ret| < 0.1)."""
        lo = max(0, j - ART_WINDOW)
        return (self.art_cum[i, j] - self.art_cum[i, lo]) > 0

    def factor_at(self, i: int, j: int) -> float:
        """Adjusted / raw close at the last valid day <= j (first valid if none)."""
        if j < 0:
            j = 0
        a, r = self.ac_ff[i, j], self.rc_ff[i, j]
        if not (np.isfinite(a) and np.isfinite(r)):
            k = self.first_valid[i]
            if k >= len(self.cal):
                return np.nan
            a, r = self.ac[i, k], self.rc[i, k]
        return a / r if r > 0 else np.nan


def split_ratio(f_end: float, f_t: float) -> float:
    """Shares multiplier from the fact's period end to t (H5): the adjusted/raw
    close ratio, used only when it moves > 20 % (dividends move it slightly)."""
    if not (np.isfinite(f_end) and np.isfinite(f_t)) or f_end <= 0:
        return 1.0
    r = f_t / f_end
    return r if abs(r - 1) > SPLIT_SNAP else 1.0


def month_ends(cal: pd.DatetimeIndex, start: str, end: str) -> list[int]:
    """Indices of the last trading day of each month in [start, end] (months)."""
    s = pd.Series(np.arange(len(cal)), index=cal)
    last = s.groupby(cal.to_period("M")).max()
    p0, p1 = pd.Period(start, "M"), pd.Period(end, "M")
    return [int(v) for p, v in last.items() if p0 <= p <= p1]


def map_tickers(tp, ciks, t, known: set[str] | None = None) -> dict[int, str]:
    """{cik: ticker} at t via ``TickerPIT.ticker_at`` (reuse guard on). A ticker
    claimed by several CIKs goes to the most recently observed one; exact ties
    are dropped (ambiguous). ``known``: optional set of tickers with bars."""
    best: dict[str, tuple[int, list[int]]] = {}
    for c in ciks:
        pt = tp.ticker_at(c, t)
        if pt is None or (known is not None and pt.ticker not in known):
            continue
        cur = best.get(pt.ticker)
        if cur is None or pt.days_since_last_seen < cur[0]:
            best[pt.ticker] = (pt.days_since_last_seen, [int(c)])
        elif pt.days_since_last_seen == cur[0]:
            cur[1].append(int(c))
    return {v[1][0]: tk for tk, v in best.items() if len(v[1]) == 1}


def composite_select(mom: np.ndarray, gpa: np.ndarray, decile: float = 0.1):
    """Composite = mean of percentile ranks; returns (composite, held mask). The
    top ``max(1, round(N * decile))`` names are held (ties: input order)."""
    mom, gpa = np.asarray(mom, float), np.asarray(gpa, float)
    comp = (
        pd.Series(mom).rank(pct=True).to_numpy()
        + pd.Series(gpa).rank(pct=True).to_numpy()
    ) / 2
    held = np.zeros(len(comp), bool)
    if len(comp):
        n = max(1, int(np.floor(len(comp) * decile + 0.5)))
        order = np.argsort(-comp, kind="stable")
        held[order[:n]] = True
    return comp, held


def cost_per_side(adv):
    """10 bps + half-spread proxy (repo standard, hyp_engine.half_spread); an
    unknown ADV costs the 50 bps cap."""
    adv = np.where(np.isfinite(adv), adv, 0.0)
    return FIXED_COST + half_spread(adv)


# ---------------------------------------------------------------- sleeve returns
def simulate(
    cal: pd.DatetimeIndex,
    targets: dict[int, dict[int, float]],
    ac: np.ndarray,
    ao: np.ndarray,
    rc: np.ndarray,
    adv_before: np.ndarray,
    last_valid: np.ndarray,
    rebal_days: list[int],
    bil: tuple[np.ndarray, np.ndarray] | None = None,
    delist_haircut: float = 0.0,
) -> pd.DataFrame:
    """Daily sleeve series per the sleeve file contract.

    ``targets``: {trade day index: {row: weight}} (rows index ``ac`` etc.). An
    empty target holds the T-bill ETF ``bil`` = (adjusted close, adjusted open)
    (cash if None). Trades fill at the trade day's close; that day's return
    accrues to the old book and the trading cost is deducted from it. A holding
    whose bars end before the last calendar day is delisted: it is held at its
    last close and turns to cash on the next session (minus ``delist_haircut``
    when its last raw close is < $5). Cash earns 0."""
    m = len(cal)
    ac_ff = pd.DataFrame(ac.T).ffill().to_numpy().T if len(ac) else ac
    rebal_set = set(rebal_days)
    w: dict[int, float] = {}
    w_bil = 1.0 if bil is not None else 0.0
    cash = 1.0 - w_bil
    recs = []
    for k in range(m):
        r_tot = r_mid = cost = turn = 0.0
        flow = w_bil * BIL_COST + sum(
            wi * float(cost_per_side(adv_before[i, k])) for i, wi in w.items()
        )
        if k > 0:
            new_w: dict[int, float] = {}
            for i, wi in w.items():
                lv = last_valid[i]
                if k > lv and lv < m - 1:  # delisted: last close -> cash
                    hit = delist_haircut if rc[i, lv] < DELIST_PX else 0.0
                    r_tot -= wi * hit
                    r_mid -= wi * hit
                    cash += wi * (1 - hit)
                    continue
                p0, p1 = ac_ff[i, k - 1], ac_ff[i, k]
                ri = p1 / p0 - 1 if np.isfinite(p0) and np.isfinite(p1) else 0.0
                if np.isfinite(ac[i, k]) and np.isfinite(p0):
                    o = ao[i, k] if np.isfinite(ao[i, k]) else ac[i, k]
                    r_mid += wi * ((o + ac[i, k]) / 2 / p0 - 1)
                r_tot += wi * ri
                new_w[i] = wi * (1 + ri)
            if w_bil > 0 and bil is not None:
                b_c, b_o = bil
                rb = b_c[k] / b_c[k - 1] - 1
                rb = rb if np.isfinite(rb) else 0.0
                mid = (b_o[k] + b_c[k]) / 2 / b_c[k - 1] - 1
                r_tot += w_bil * rb
                r_mid += w_bil * (mid if np.isfinite(mid) else 0.0)
                w_bil *= 1 + rb
            tot = sum(new_w.values()) + w_bil + cash
            w = {i: v / tot for i, v in new_w.items()}
            w_bil, cash = w_bil / tot, cash / tot
        if k in targets:
            tgt = targets[k]
            new_bil = 1.0 if (not tgt and bil is not None) else 0.0
            new_cash = 1.0 if (not tgt and bil is None) else 0.0
            buys = sells = 0.0
            for i in set(w) | set(tgt):
                d = tgt.get(i, 0.0) - w.get(i, 0.0)
                cost += abs(d) * float(cost_per_side(adv_before[i, k]))
                buys, sells = buys + max(d, 0.0), sells + max(-d, 0.0)
            d_bil = new_bil - w_bil
            cost += abs(d_bil) * BIL_COST
            buys, sells = buys + max(d_bil, 0.0), sells + max(-d_bil, 0.0)
            turn = max(buys, sells)
            w, w_bil, cash = dict(tgt), new_bil, new_cash
            r_tot -= cost
        recs.append((r_tot, r_mid, cost, turn, flow, w_bil, k in rebal_set))
    cols = ["ret", "ret_mid", "cost", "turnover", "flow_cost", "w_rf", "rebal"]
    out = pd.DataFrame(recs, columns=cols, index=pd.DatetimeIndex(cal, name="date"))
    out["rebal"] = out["rebal"].astype(bool)
    return out

"""Helpers for the pre-registered long-horizon hypotheses study
(docs/PREREG_HYPOTHESES.md): dense market matrices, trade construction,
a capital-constrained slot portfolio and the statistics used as gates.

Conventions: trading-day index t refers to `DailyPanel.cal`. Matrices are
[ticker, day]. A trade enters at the raw open of `entry` (converted to adjusted
units with that day's factor) and exits at the adjusted close of `entry + hold`
(last valid close if the symbol stopped trading).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

from src.research.market import DailyPanel

GAMMA = 0.5772156649


# ----------------------------------------------------------------- market matrices
class Market:
    def __init__(self, panel: DailyPanel, tickers: list[str]):
        self.panel = panel
        self.cal = panel.cal
        self.tickers = list(tickers)
        self.tid = {s: i for i, s in enumerate(self.tickers)}
        n, m = len(self.tickers), len(self.cal)
        self.ac = np.full((n, m), np.nan)
        self.rc = np.full((n, m), np.nan)
        self.ro = np.full((n, m), np.nan)
        self.dv = np.full((n, m), np.nan, dtype=np.float32)
        for i, s in enumerate(self.tickers):
            d = panel.get(s, cache=False)
            if d is None:
                continue
            self.ac[i], self.rc[i], self.ro[i] = d["ac"], d["rc"], d["ro"]
            self.dv[i] = d["dollar_vol"]
        self.factor = self.ac / self.rc
        valid = np.isfinite(self.ac)
        self.last_valid = np.where(
            valid.any(1), m - 1 - np.argmax(valid[:, ::-1], axis=1), -1
        )
        # forward-filled adjusted / raw close (delisting: last trade carried)
        self.ac_ff = pd.DataFrame(self.ac.T).ffill().to_numpy().T
        self.rc_ff = pd.DataFrame(self.rc.T).ffill().to_numpy().T
        # adjustment-artifact days: big adjusted move with a normal raw move
        with np.errstate(divide="ignore", invalid="ignore"):
            la = np.abs(np.log(self.ac_ff[:, 1:] / self.ac_ff[:, :-1]))
            lr = np.abs(np.log(self.rc_ff[:, 1:] / self.rc_ff[:, :-1]))
        art = np.zeros((n, m), dtype=np.int32)
        art[:, 1:] = ((la > 0.4) & (lr < 0.1)).astype(np.int32)
        self.art_cum = np.cumsum(art, axis=1)
        # rolling 20d median $vol ending at t-1 (liquidity known before day t)
        dvf = pd.DataFrame(self.dv.T.astype(float))
        med = dvf.rolling(20, min_periods=15).median().shift(1)
        self.adv_before = med.to_numpy().T
        self.px_before = np.full((n, m), np.nan)
        self.px_before[:, 1:] = self.rc[:, :-1]
        # 120d beta vs SPY ending at t (inclusive), min 60 obs, shrunk 50% to 1
        spy = panel.get("SPY")
        self.spy_ac, self.spy_ro, self.spy_rc = spy["ac"], spy["ro"], spy["rc"]
        self.spy_r = np.r_[np.nan, self.spy_ac[1:] / self.spy_ac[:-1] - 1]
        rs = pd.DataFrame(self.ac.T).pct_change(fill_method=None)
        rm = pd.Series(self.spy_r)
        cov = rs.rolling(120, min_periods=60).cov(rm)
        var = rm.rolling(120, min_periods=60).var()
        beta = cov.div(var, axis=0).to_numpy().T
        self.beta = np.where(np.isfinite(beta), 0.5 * beta + 0.5, 1.0)

    def dip60(self, tk: np.ndarray, j: np.ndarray) -> np.ndarray:
        """Total return from close j-60 to close j (NaN if either missing)."""
        out = np.full(len(tk), np.nan)
        ok = j >= 60
        out[ok] = self.ac[tk[ok], j[ok]] / self.ac[tk[ok], j[ok] - 60] - 1
        return out


def next_open_idx(acc: pd.Series, cal: pd.DatetimeIndex) -> np.ndarray:
    """First trading day whose 09:30 open is strictly after the acceptance time."""
    day = acc.dt.tz_localize(None).dt.normalize().to_numpy()
    mins = (acc.dt.hour * 60 + acc.dt.minute).to_numpy()
    i = cal.searchsorted(day, "left")
    same = (i < len(cal)) & (cal[np.minimum(i, len(cal) - 1)] == day) & (mins < 570)
    return np.where(same, i, cal.searchsorted(day, "right"))


def half_spread(adv: np.ndarray) -> np.ndarray:
    return np.clip(30.0 / np.sqrt(np.maximum(adv, 1.0) / 1e6), 2.0, 50.0) * 1e-4


# ----------------------------------------------------------------- trades
def build_trades(
    mk: Market,
    tk: np.ndarray,
    entry: np.ndarray,
    hold: int,
    adv: np.ndarray,
    beta: np.ndarray,
    cost_mult: float = 1.0,
    delist_haircut: float = 0.0,
) -> pd.DataFrame:
    """Vectorised trade records; rows failing entry/data guards are dropped.

    Exits beyond the data end are kept as open positions (`complete` False,
    marked to market by the simulator, no event-level return)."""
    m = len(mk.cal)
    exit_ = entry + hold
    ok = (entry >= 1) & (entry < m)
    tk, entry, exit_, adv, beta = tk[ok], entry[ok], exit_[ok], adv[ok], beta[ok]
    complete = exit_ < m
    ex_c = np.minimum(exit_, m - 1)
    ro = mk.ro[tk, entry]
    f0 = mk.factor[tk, entry]
    e_adj = ro * f0
    good = np.isfinite(e_adj) & (e_adj > 0)
    # guard 2: adjustment artifact inside [entry, exit]
    art = mk.art_cum[tk, ex_c] - mk.art_cum[tk, entry - 1]
    good &= art == 0
    lv = mk.last_valid[tk]
    x_idx = np.minimum(ex_c, lv)
    good &= x_idx >= entry
    x_idx = np.maximum(x_idx, 0)
    x_adj = mk.ac_ff[tk, x_idx]
    early = lv < exit_
    distress = early & complete & (mk.rc_ff[tk, x_idx] < 5.0)
    x_adj = np.where(distress, x_adj * (1.0 - delist_haircut), x_adj)
    good &= np.isfinite(x_adj)
    c = (0.0010 + half_spread(adv)) * cost_mult
    spy_e = mk.spy_ro[entry] * (mk.spy_ac[entry] / mk.spy_rc[entry])
    spy_ret = np.where(complete, mk.spy_ac[ex_c] / spy_e - 1, np.nan)
    df = pd.DataFrame(
        {
            "tk": tk,
            "entry": entry,
            "exit": exit_,
            "e_adj": e_adj,
            "x_adj": x_adj,
            "c": c,
            "beta": beta,
            "adv": adv,
            "early": early & complete,
            "complete": complete,
            "spy_ret": spy_ret,
            "_ok": good,
        }
    )
    df["net"] = df["x_adj"] * (1 - df["c"]) / (df["e_adj"] * (1 + df["c"])) - 1
    df["net_ex"] = df["net"] - df["spy_ret"]
    df["pos"] = np.flatnonzero(ok)
    return df[df["_ok"]].drop(columns="_ok")


# ----------------------------------------------------------------- portfolio
def simulate(
    tr: pd.DataFrame,
    mk: Market,
    t0: int,
    t1: int,
    slot: float = 0.025,
    max_pos: int = 40,
    book: float = 1e5,
) -> dict:
    """Capital-constrained slot book. `tr` must be sorted in processing order
    (entry day, then acceptance time). Daily returns for days t0..t1."""
    ent = tr["entry"].to_numpy()
    order = np.argsort(ent, kind="stable")
    ent = ent[order]
    cols = {k: tr[k].to_numpy()[order] for k in ("tk", "exit", "e_adj", "x_adj")}
    cols["c"] = tr["c"].to_numpy()[order]
    cols["beta"] = tr["beta"].to_numpy()[order]
    cols["adv"] = tr["adv"].to_numpy()[order]
    starts = np.searchsorted(ent, np.arange(t0, t1 + 2), "left")
    n = t1 - t0 + 1
    ret = np.zeros(n)
    hed = np.zeros(n)
    npos = np.zeros(n)
    gross_s = np.zeros(n)
    cash, eq_prev = 1.0, 1.0
    p_tk: list[int] = []
    p_sh: list[float] = []
    p_val: list[float] = []
    p_exit: list[int] = []
    p_x: list[float] = []
    p_c: list[float] = []
    p_b: list[float] = []
    held: set[int] = set()
    cap_ratio: list[float] = []
    n_trades = 0
    ac_ff = mk.ac_ff
    spy_r = mk.spy_r
    for k in range(n):
        t = t0 + k
        hw = sum(v * b for v, b in zip(p_val, p_b)) / eq_prev
        for q in range(starts[k], starts[k + 1]):
            tkq = int(cols["tk"][q])
            if tkq in held or len(p_tk) >= max_pos:
                continue
            gross = sum(p_val)
            alloc = min(slot * eq_prev, cash, eq_prev - gross)
            if alloc < 0.25 * slot * eq_prev:
                continue
            cash -= alloc
            sh = alloc / (cols["e_adj"][q] * (1 + cols["c"][q]))
            p_tk.append(tkq)
            p_sh.append(sh)
            p_val.append(sh * cols["e_adj"][q])
            p_exit.append(int(cols["exit"][q]))
            p_x.append(float(cols["x_adj"][q]))
            p_c.append(float(cols["c"][q]))
            p_b.append(float(cols["beta"][q]))
            held.add(tkq)
            cap_ratio.append(alloc * book / max(cols["adv"][q], 1.0))
            n_trades += 1
        i = 0
        while i < len(p_tk):
            px = ac_ff[p_tk[i], t]
            if np.isfinite(px):
                p_val[i] = p_sh[i] * px
            if p_exit[i] == t:
                cash += p_sh[i] * p_x[i] * (1 - p_c[i])
                held.discard(p_tk[i])
                for lst in (p_tk, p_sh, p_val, p_exit, p_x, p_c, p_b):
                    lst.pop(i)
                continue
            i += 1
        eq = cash + sum(p_val)
        r = eq / eq_prev - 1
        ret[k] = r
        sr = spy_r[t] if np.isfinite(spy_r[t]) else 0.0
        hed[k] = r - hw * sr
        npos[k] = len(p_tk)
        gross_s[k] = sum(p_val) / eq if eq > 0 else 0.0
        eq_prev = eq
    idx = mk.cal[t0 : t1 + 1]
    return {
        "ret": pd.Series(ret, idx),
        "hedged": pd.Series(hed, idx),
        "npos": pd.Series(npos, idx),
        "gross": pd.Series(gross_s, idx),
        "n_trades": n_trades,
        "cap_median": float(np.median(cap_ratio)) if cap_ratio else np.nan,
    }


# ----------------------------------------------------------------- statistics
def sharpe(r: pd.Series) -> float:
    r = r.dropna()
    sd = r.std(ddof=1)
    return float(r.mean() / sd * math.sqrt(252)) if sd > 0 else float("nan")


def nw_alpha(
    y: np.ndarray, x: np.ndarray, lags: int = 10
) -> tuple[float, float, float]:
    """OLS y = a + b x with Newey-West (Bartlett) SE. Returns (a_ann, t_a, b)."""
    ok = np.isfinite(y) & np.isfinite(x)
    y, x = y[ok], x[ok]
    if len(y) < 30:
        return float("nan"), float("nan"), float("nan")
    X = np.column_stack([np.ones_like(x), x])
    xtx_inv = np.linalg.inv(X.T @ X)
    b = xtx_inv @ X.T @ y
    u = y - X @ b
    xu = X * u[:, None]
    s = xu.T @ xu
    for lag in range(1, lags + 1):
        w = 1 - lag / (lags + 1)
        g = xu[lag:].T @ xu[:-lag]
        s += w * (g + g.T)
    v = xtx_inv @ s @ xtx_inv
    return float(b[0] * 252), float(b[0] / math.sqrt(v[0, 0])), float(b[1])


def dsr_prob(r: pd.Series, n_trials: int, sigma_ann: float = 0.28) -> float:
    r = r.dropna()
    if len(r) < 30 or r.std() == 0:
        return float("nan")
    sr = r.mean() / r.std(ddof=1)
    sd = sigma_ann / math.sqrt(252)
    z1 = stats.norm.ppf(1 - 1.0 / n_trials)
    z2 = stats.norm.ppf(1 - 1.0 / (n_trials * math.e))
    sr0 = sd * ((1 - GAMMA) * z1 + GAMMA * z2)
    sk = float(stats.skew(r))
    ku = float(stats.kurtosis(r, fisher=False))
    den = math.sqrt(max(1e-12, 1 - sk * sr + (ku - 1) / 4.0 * sr**2))
    return float(stats.norm.cdf((sr - sr0) * math.sqrt(len(r) - 1) / den))


def cagr_mdd(r: pd.Series) -> tuple[float, float]:
    r = r.dropna()
    eq = (1 + r).cumprod()
    yrs = len(r) / 252.0
    cagr = eq.iloc[-1] ** (1 / yrs) - 1 if eq.iloc[-1] > 0 and yrs > 0 else -1.0
    return float(cagr), float((eq / eq.cummax() - 1).min())


def event_level(tr: pd.DataFrame, hold: int) -> dict:
    """Issuer-deduped (next event only after the previous hold ended) net excess."""
    tr = tr.sort_values(["entry", "pos"])
    keep = np.zeros(len(tr), bool)
    last: dict[int, int] = {}
    for i, (k, e, x) in enumerate(zip(tr["tk"], tr["entry"], tr["exit"])):
        if k not in last or e > last[k]:
            keep[i] = True
            last[k] = x
    x = tr.loc[keep, "net_ex"]
    n = len(x)
    if n < 5:
        return {"ev_n": n}
    blocks = tr.loc[keep, "entry"] // hold
    resid = x - x.mean()
    var = (resid.groupby(blocks.values).sum() ** 2).sum() / n**2
    return {
        "ev_n": n,
        "ev_mean_bps": x.mean() * 1e4,
        "ev_median_bps": x.median() * 1e4,
        "ev_t_cl": x.mean() / math.sqrt(var) if var > 0 else np.nan,
        "ev_hit": float((x > 0).mean()),
        "ev_early_share": float(tr.loc[keep, "early"].mean()),
    }

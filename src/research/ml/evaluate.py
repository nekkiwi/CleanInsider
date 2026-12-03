"""Evaluation for the challenger study: per-event stats, frozen-sizing portfolio
sim, alpha/beta vs SPY with Newey-West t, per-year/period tables, AUC/rank-IC
and deflated Sharpe.  Portfolio logic is the skeptic's ``run_port`` (10% per
name, gross <= 100%, 7 bps one-way already inside c_in/c_out)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

from src.research.backtest_v2 import deflated_sharpe, perf_stats, simulate_portfolio

ET = "America/New_York"
OOS_START = "2018-01-01"
OOS_END = "2026-05-23"
SUB_PERIODS = [
    ("2018-20", "2018-01-01", "2021-01-01"),
    ("2021-23", "2021-01-01", "2024-01-01"),
    ("2024-26", "2024-01-01", "2026-05-23"),
]


def cluster_t(x: np.ndarray, cl: np.ndarray) -> float:
    x = np.asarray(x, float)
    n = len(x)
    if n < 3:
        return np.nan
    r = x - x.mean()
    s = pd.Series(r).groupby(np.asarray(cl)).sum()
    var = float((s**2).sum()) / n**2
    return float(x.mean() / math.sqrt(var)) if var > 0 else np.nan


def event_stats(tr: pd.DataFrame) -> dict:
    x = tr["net_ex"].to_numpy(float)
    if len(x) == 0:
        return {"n": 0}
    return {
        "n": len(x),
        "mean_bps": x.mean() * 1e4,
        "median_bps": float(np.median(x)) * 1e4,
        "t_cl": cluster_t(x, tr["week"].to_numpy()),
        "hit": float((x > 0).mean()),
    }


def run_port(tr: pd.DataFrame, panel, start: str, end: str) -> pd.DataFrame:
    spy = panel.get("SPY")
    t = tr[
        (tr["acceptance_dt"] >= pd.Timestamp(start, tz=ET))
        & (tr["acceptance_dt"] < pd.Timestamp(end, tz=ET))
    ]
    res = simulate_portfolio(
        t,
        len(panel.cal),
        spy["ac"],
        slot=0.10,
        gross_cap=1.0,
        ac_lookup=lambda s: panel.get(s)["ac"],
    )
    res.index = panel.cal
    res = res[(res.index >= pd.Timestamp(start)) & (res.index < pd.Timestamp(end))]
    return res


def newey_west_ols(y: np.ndarray, x: np.ndarray, lags: int = 5) -> dict:
    """OLS y = a + b x with Newey-West (Bartlett) standard errors."""
    ok = np.isfinite(y) & np.isfinite(x)
    y, x = y[ok], x[ok]
    X = np.column_stack([np.ones_like(x), x])
    xtx_inv = np.linalg.inv(X.T @ X)
    beta = xtx_inv @ X.T @ y
    u = y - X @ beta
    Xu = X * u[:, None]
    S = Xu.T @ Xu
    for lag in range(1, lags + 1):
        w = 1 - lag / (lags + 1)
        g = Xu[lag:].T @ Xu[:-lag]
        S += w * (g + g.T)
    cov = xtx_inv @ S @ xtx_inv
    se = np.sqrt(np.diag(cov))
    return {
        "alpha_ann": beta[0] * 252,
        "alpha_t_nw": beta[0] / se[0],
        "beta": beta[1],
        "beta_t_nw": beta[1] / se[1],
    }


def port_summary(res: pd.DataFrame, spy_ret: pd.Series, n_trades: int) -> dict:
    s = perf_stats(res["ret"])
    if not s:
        return {}
    act = res.dropna(subset=["ret"])
    months = (pd.Timestamp(OOS_END) - pd.Timestamp(OOS_START)).days / 30.44
    nw = newey_west_ols(
        act["ret"].to_numpy(float), spy_ret.reindex(act.index).to_numpy(float)
    )
    out = {
        "sharpe": s["sharpe"],
        "cagr": s["cagr"],
        "vol": s["vol"],
        "maxdd": s["maxdd"],
        "avg_pos": float(act["n_pos"].mean()),
        "trades": n_trades,
        "trades_per_month": n_trades / months,
        "daily_sr": act["ret"].mean() / act["ret"].std(ddof=1),
        "n_days": len(act),
        "skew": s["skew"],
        "kurt": s["kurt"],
    }
    out.update(nw)
    for lab, a, b in SUB_PERIODS:
        rp = res[(res.index >= a) & (res.index < b)]
        out[f"SR_{lab}"] = perf_stats(rp["ret"]).get("sharpe", np.nan)
    return out


def per_year(tr: pd.DataFrame, res: pd.DataFrame) -> pd.DataFrame:
    rows = []
    yrs = tr["acceptance_dt"].dt.year
    for y in sorted(set(res.index.year)):
        r = res[res.index.year == y]["ret"].dropna()
        x = tr.loc[yrs == y, "net_ex"]
        rows.append(
            {
                "year": y,
                "n": len(x),
                "mean_bps": x.mean() * 1e4 if len(x) else np.nan,
                "sharpe": (
                    r.mean() / r.std(ddof=1) * math.sqrt(252)
                    if len(r) > 20 and r.std() > 0
                    else np.nan
                ),
                "ret": float((1 + r).prod() - 1),
            }
        )
    return pd.DataFrame(rows)


def rank_metrics(scores: np.ndarray, net_ex: np.ndarray) -> dict:
    from sklearn.metrics import roc_auc_score

    ok = np.isfinite(scores) & np.isfinite(net_ex)
    s, y = scores[ok], net_ex[ok]
    if len(s) < 10 or len(np.unique(y > 0)) < 2:
        return {"auc": np.nan, "rank_ic": np.nan}
    return {
        "auc": float(roc_auc_score(y > 0, s)),
        "rank_ic": float(stats.spearmanr(s, y).statistic),
    }


def dsr_table(daily: dict[str, pd.Series]) -> pd.DataFrame:
    """Deflated Sharpe for every config vs the set of all evaluated configs."""
    srs = {k: v.mean() / v.std(ddof=1) for k, v in daily.items()}
    trials = np.array(list(srs.values()))
    rows = []
    for k, v in daily.items():
        p, sr0 = deflated_sharpe(
            srs[k],
            trials,
            len(v),
            float(stats.skew(v)),
            float(stats.kurtosis(v, fisher=False)),
        )
        rows.append(
            {
                "config": k,
                "sharpe_ann": srs[k] * math.sqrt(252),
                "dsr_prob": p,
                "sr0_ann": sr0 * math.sqrt(252),
                "n_trials": len(trials),
            }
        )
    return pd.DataFrame(rows)

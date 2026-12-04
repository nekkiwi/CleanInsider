"""Pure statistics for the pre-registered news test (``docs/PREREG_NEWS.md``).

* :func:`cluster_ols` -- OLS with cluster-robust (sandwich) standard errors.
* :func:`diff_test` -- H1: difference in means D=1 minus D=0 (OLS on [1, D]).
* :func:`mean_test` -- H2: mean (OLS on [1]), one- and two-sided p.
* :func:`block_bootstrap_ci` -- percentile CI resampling whole clusters.
* :func:`holm` -- Holm-Bonferroni adjusted p-values.

Clusters are the non-overlapping blocks of 5 entry trading days
(``entry_idx // 5``). Standard errors use the CR1 small-sample factor
``G/(G-1) * (N-1)/(N-K)`` (Stata's default; slightly larger than CR0) and p-values
use a t distribution with ``G - 1`` degrees of freedom -- both the conservative
choice where the pre-registration is silent.
"""

from __future__ import annotations

import numpy as np
from scipy import stats

BOOT_SEED = 20261204
N_BOOT = 10_000


def _codes(groups) -> tuple[np.ndarray, int]:
    _, inv = np.unique(np.asarray(groups), return_inverse=True)
    return inv, int(inv.max()) + 1 if len(inv) else 0


def cluster_ols(
    y, X, groups, *, small_sample: bool = True
) -> tuple[np.ndarray, np.ndarray, int]:
    """OLS of ``y`` on ``X`` (n x k) with cluster-robust covariance.

    Returns ``(beta, se, n_clusters)``. ``small_sample=False`` gives CR0.
    """
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    if X.ndim == 1:
        X = X[:, None]
    n, k = X.shape
    g, n_g = _codes(groups)
    xtx_inv = np.linalg.inv(X.T @ X)
    beta = xtx_inv @ (X.T @ y)
    u = y - X @ beta
    score = np.zeros((n_g, k))
    np.add.at(score, g, X * u[:, None])
    meat = score.T @ score
    v = xtx_inv @ meat @ xtx_inv
    if small_sample and n_g > 1 and n > k:
        v *= n_g / (n_g - 1) * (n - 1) / (n - k)
    return beta, np.sqrt(np.diag(v)), n_g


def _p_values(t: float, df: int) -> tuple[float, float]:
    """(one-sided p for the effect > 0, two-sided p)."""
    if not np.isfinite(t) or df < 1:
        return float("nan"), float("nan")
    return float(stats.t.sf(t, df)), float(2 * stats.t.sf(abs(t), df))


def diff_test(y, d, groups) -> dict:
    """Difference in means D=1 minus D=0 with clustered t (two-sided p)."""
    y = np.asarray(y, float)
    d = np.asarray(d, float)
    n1, n0 = int((d == 1).sum()), int((d == 0).sum())
    out = {"n": len(y), "n1": n1, "n0": n0}
    if n1 < 2 or n0 < 2:
        return out | {"diff": np.nan, "se": np.nan, "t": np.nan, "p_two": np.nan}
    beta, se, n_g = cluster_ols(y, np.column_stack([np.ones_like(d), d]), groups)
    t = beta[1] / se[1] if se[1] > 0 else np.nan
    p_one, p_two = _p_values(t, n_g - 1)
    return out | {
        "mean1": float(y[d == 1].mean()),
        "mean0": float(y[d == 0].mean()),
        "diff": float(beta[1]),
        "se": float(se[1]),
        "t": float(t),
        "p_one_pos": p_one,
        "p_two": p_two,
        "n_clusters": n_g,
    }


def mean_test(y, groups) -> dict:
    """Mean with clustered t; ``p_one`` tests mean > 0, ``p_two`` mean != 0."""
    y = np.asarray(y, float)
    if len(y) < 2:
        return {"n": len(y), "mean": np.nan, "se": np.nan, "t": np.nan}
    beta, se, n_g = cluster_ols(y, np.ones((len(y), 1)), groups)
    t = beta[0] / se[0] if se[0] > 0 else np.nan
    p_one, p_two = _p_values(t, n_g - 1)
    return {
        "n": len(y),
        "mean": float(beta[0]),
        "se": float(se[0]),
        "t": float(t),
        "p_one": p_one,
        "p_two": p_two,
        "n_clusters": n_g,
    }


def block_bootstrap_ci(
    y,
    groups,
    d=None,
    *,
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
    level: float = 0.95,
) -> dict:
    """Percentile CI of the mean (``d`` None) or of mean(D=1) - mean(D=0).

    Whole clusters are drawn with replacement (``G`` draws per resample). Resamples
    without a D=1 or a D=0 observation are discarded (count in ``n_invalid``).
    """
    y = np.asarray(y, float)
    g, n_g = _codes(groups)
    if n_g < 2:
        return {"lo": np.nan, "hi": np.nan, "n_valid": 0, "n_invalid": n_boot}
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_g, size=(n_boot, n_g))
    if d is None:
        s = np.bincount(g, weights=y, minlength=n_g)
        c = np.bincount(g, minlength=n_g).astype(float)
        stat = s[draws].sum(1) / c[draws].sum(1)
        ok = np.isfinite(stat)
    else:
        d = np.asarray(d, float)
        s1 = np.bincount(g, weights=y * d, minlength=n_g)
        c1 = np.bincount(g, weights=d, minlength=n_g)
        s0 = np.bincount(g, weights=y * (1 - d), minlength=n_g)
        c0 = np.bincount(g, weights=1 - d, minlength=n_g)
        a1, b1 = s1[draws].sum(1), c1[draws].sum(1)
        a0, b0 = s0[draws].sum(1), c0[draws].sum(1)
        ok = (b1 > 0) & (b0 > 0)
        stat = np.full(n_boot, np.nan)
        stat[ok] = a1[ok] / b1[ok] - a0[ok] / b0[ok]
    a = (1 - level) / 2
    lo, hi = np.quantile(stat[ok], [a, 1 - a]) if ok.any() else (np.nan, np.nan)
    return {
        "lo": float(lo),
        "hi": float(hi),
        "n_valid": int(ok.sum()),
        "n_invalid": int((~ok).sum()),
    }


def holm(pvals) -> np.ndarray:
    """Holm-Bonferroni step-down adjusted p-values (same order as input)."""
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p, kind="stable")
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * p[i]))
        adj[i] = run
    return adj

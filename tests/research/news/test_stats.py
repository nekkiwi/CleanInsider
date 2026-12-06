"""Clustered OLS t, block bootstrap and Holm for the pre-registered news test."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.research.backtest_v2 import event_stats  # noqa: E402
from src.research.news.stats import (  # noqa: E402
    block_bootstrap_ci,
    cluster_ols,
    diff_test,
    holm,
    mean_test,
)


def test_holm_known_example():
    adj = holm([0.01, 0.04, 0.03, 0.005])
    np.testing.assert_allclose(adj, [0.03, 0.06, 0.06, 0.02])


def test_holm_caps_at_one_and_is_monotone():
    p = np.array([0.5, 0.2, 0.9, 0.001, 0.3, 0.04, 0.6])
    adj = holm(p)
    assert (adj <= 1).all() and (adj >= p).all()
    order = np.argsort(p)
    assert (np.diff(adj[order]) >= -1e-15).all()


def test_cr0_mean_matches_latency_study_t_cl():
    rng = np.random.default_rng(1)
    y = pd.Series(rng.normal(0.002, 0.05, 400))
    wk = pd.Series(rng.integers(0, 60, 400))
    ref = event_stats(y, wk)["t_cl"]
    beta, se, _ = cluster_ols(y, np.ones((400, 1)), wk, small_sample=False)
    assert beta[0] / se[0] == pytest.approx(ref, rel=1e-10)


def test_cr1_is_larger_than_cr0():
    rng = np.random.default_rng(2)
    y = rng.normal(size=200)
    g = rng.integers(0, 30, 200)
    _, se0, _ = cluster_ols(y, np.ones(200), g, small_sample=False)
    _, se1, n_g = cluster_ols(y, np.ones(200), g)
    assert se1[0] / se0[0] == pytest.approx(np.sqrt(n_g / (n_g - 1)), rel=1e-12)


def test_diff_singleton_clusters_equals_hc0():
    rng = np.random.default_rng(3)
    d = (rng.random(300) < 0.3).astype(float)
    y = 0.01 * d + rng.normal(0, 0.03, 300)
    beta, se, _ = cluster_ols(
        y, np.column_stack([np.ones(300), d]), np.arange(300), small_sample=False
    )
    y1, y0 = y[d == 1], y[d == 0]
    assert beta[1] == pytest.approx(y1.mean() - y0.mean(), abs=1e-14)
    hc0 = np.sqrt(y1.var() / len(y1) + y0.var() / len(y0))
    assert se[1] == pytest.approx(hc0, rel=1e-10)


def test_diff_test_fields_and_sign():
    rng = np.random.default_rng(4)
    d = np.r_[np.ones(500), np.zeros(500)]
    y = np.r_[rng.normal(0.02, 0.01, 500), rng.normal(0.0, 0.01, 500)]
    g = np.arange(1000) // 5
    r = diff_test(y, d, g)
    assert r["n1"] == 500 and r["n0"] == 500
    assert r["diff"] == pytest.approx(r["mean1"] - r["mean0"])
    assert r["t"] > 10 and r["p_two"] < 1e-10


def test_mean_test_one_sided():
    rng = np.random.default_rng(5)
    y = rng.normal(-0.01, 0.02, 300)
    r = mean_test(y, np.arange(300) // 3)
    assert r["t"] < 0
    assert r["p_one"] > 0.99
    assert r["p_two"] == pytest.approx(2 * (1 - r["p_one"]), rel=1e-9)


def test_bootstrap_deterministic_and_covers_mean():
    rng = np.random.default_rng(6)
    y = rng.normal(0.003, 0.02, 2000)
    g = np.arange(2000) // 4
    a = block_bootstrap_ci(y, g, n_boot=2000)
    b = block_bootstrap_ci(y, g, n_boot=2000)
    assert a == b
    assert a["lo"] < y.mean() < a["hi"]
    se = mean_test(y, g)["se"]
    assert a["hi"] - a["lo"] == pytest.approx(2 * 1.96 * se, rel=0.1)


def test_bootstrap_diff_and_invalid_resamples():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    d = np.array([1.0, 0.0, 0.0, 0.0])
    r = block_bootstrap_ci(y, np.arange(4), d, n_boot=500)
    assert r["n_invalid"] > 0  # draws without the single D=1 cluster
    assert r["n_valid"] + r["n_invalid"] == 500
    rng = np.random.default_rng(7)
    d = (rng.random(3000) < 0.4).astype(float)
    y = 0.01 * d + rng.normal(0, 0.02, 3000)
    r = block_bootstrap_ci(y, np.arange(3000) // 5, d, n_boot=2000)
    assert r["lo"] < 0.01 < r["hi"]

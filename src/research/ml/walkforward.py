"""Expanding-window walk-forward with purge and inner cross-fit thresholds.

Pre-registered design:
  * test periods: calendar years 2018..2025 and 2026-01-01 -> 2026-05-22;
  * training set: all labelled U1 events accepted before the test period whose
    entry is more than PURGE_TD trading days before the test start and whose
    exit is before it (5-trading-day purge);
  * thresholds come from TRAINING predictions only: out-of-fold scores from an
    inner K-fold cross-fit over contiguous time blocks of the training set (each
    inner fit purges PURGE_TD trading days around the held-out block).
    P1 threshold = 70th percentile of OOF scores over the training U1 events;
    P2 threshold = 30th percentile of OOF scores over training CEO/CFO events.
  * the test period is scored by a model fit on the whole training set.
"""

from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np
import pandas as pd

from src.research.ml.features import FEATURE_COLS
from src.research.ml.models import fit_predict, is_regressor

ET = "America/New_York"
PURGE_TD = 5
INNER_K = 5
P1_Q = 0.70
P2_Q = 0.30
WINSOR = (0.01, 0.99)
TEST_PERIODS = [(f"{y}-01-01", f"{y + 1}-01-01") for y in range(2018, 2026)] + [
    ("2026-01-01", "2026-05-23")
]
HOLDOUT_PERIOD = ("2026-05-23", "2026-12-03")


def train_mask(df: pd.DataFrame, start: str, start_idx: int) -> np.ndarray:
    t0 = pd.Timestamp(start, tz=ET)
    return (
        df["in_u1"].to_numpy()
        & df["has_label"].to_numpy()
        & (df["acceptance_dt"] < t0).to_numpy()
        & (df["entry_idx"] < start_idx - PURGE_TD).to_numpy()
        & (df["exit_idx"] < start_idx).to_numpy()
    )


def test_mask(df: pd.DataFrame, start: str, end: str) -> np.ndarray:
    a, b = pd.Timestamp(start, tz=ET), pd.Timestamp(end, tz=ET)
    return (
        df["has_label"].to_numpy()
        & (df["acceptance_dt"] >= a).to_numpy()
        & (df["acceptance_dt"] < b).to_numpy()
    )


def shuffle_within_year(y: np.ndarray, years: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    y = np.asarray(y).copy()
    for yr in np.unique(years):
        ix = np.flatnonzero(years == yr)
        y[ix] = y[rng.permutation(ix)]
    return y


def target(df: pd.DataFrame, regress: bool) -> np.ndarray:
    ne = df["net_ex"].to_numpy(float)
    return ne if regress else (ne > 0).astype(int)


def winsorize_train(y: np.ndarray) -> np.ndarray:
    lo, hi = np.quantile(y, WINSOR)
    return np.clip(y, lo, hi)


def inner_blocks(entry_idx: np.ndarray, k: int = INNER_K) -> list[tuple]:
    """Contiguous time blocks (rows assumed sorted by acceptance). Returns
    (held_out_positions, fit_positions) with a PURGE_TD gap on both sides."""
    n = len(entry_idx)
    edges = np.linspace(0, n, k + 1).astype(int)
    out = []
    for b in range(k):
        held = np.arange(edges[b], edges[b + 1])
        if len(held) == 0:
            continue
        lo, hi = entry_idx[held].min(), entry_idx[held].max()
        fit = np.flatnonzero(
            ((entry_idx < lo - PURGE_TD) | (entry_idx > hi + PURGE_TD))
        )
        fit = np.setdiff1d(fit, held)
        out.append((held, fit))
    return out


def run_model(
    df: pd.DataFrame,
    model: str,
    cal: pd.DatetimeIndex,
    seed: int = 0,
    shuffle_seed: int | None = None,
    periods: list[tuple] | None = None,
    max_train: int | None = None,
    log: Callable[[str], None] = print,
) -> pd.DataFrame:
    """Walk-forward scores for every labelled test event (U1 and RULE rows).

    Returns columns: event_id, period, score, thr_p1, thr_p2, n_train.
    """
    periods = periods or TEST_PERIODS
    regress = is_regressor(model)
    df = df.sort_values("acceptance_dt").reset_index(drop=True)
    X_all = df[FEATURE_COLS].to_numpy(np.float32)
    years = df["acceptance_dt"].dt.year.to_numpy()
    outs = []
    for start, end in periods:
        t0 = time.time()
        sidx = int(cal.searchsorted(pd.Timestamp(start), "left"))
        tr = np.flatnonzero(train_mask(df, start, sidx))
        te = np.flatnonzero(test_mask(df, start, end))
        if len(te) == 0 or len(tr) < 50:
            continue
        if max_train is not None and len(tr) > max_train:
            rng = np.random.default_rng(seed)
            tr = np.sort(rng.choice(tr, max_train, replace=False))
        y = target(df.iloc[tr], regress)
        if shuffle_seed is not None:
            y = shuffle_within_year(y, years[tr], shuffle_seed + sidx)
        if regress:
            y = winsorize_train(y)
        Xtr = X_all[tr]
        # inner cross-fit -> out-of-fold training scores
        oof = np.full(len(tr), np.nan)
        for held, fit in inner_blocks(df["entry_idx"].to_numpy()[tr]):
            if len(fit) < 50:
                continue
            oof[held] = fit_predict(model, Xtr[fit], y[fit], [Xtr[held]], seed)[0]
        ok = np.isfinite(oof)
        ceo = df["is_ceo_cfo"].to_numpy()[tr] > 0.5
        thr1 = float(np.quantile(oof[ok], P1_Q))
        thr2 = float(np.quantile(oof[ok & ceo], P2_Q)) if (ok & ceo).sum() else np.nan
        score = fit_predict(model, Xtr, y, [X_all[te]], seed)[0]
        outs.append(
            pd.DataFrame(
                {
                    "event_id": df["event_id"].to_numpy()[te],
                    "period": start[:4] if start[:4] != "2026" else "2026H1",
                    "score": score,
                    "thr_p1": thr1,
                    "thr_p2": thr2,
                    "n_train": len(tr),
                }
            )
        )
        log(
            f"[{model} seed={seed} shuf={shuffle_seed}] {start}: train={len(tr)} "
            f"test={len(te)} thr1={thr1:.4f} thr2={thr2:.4f} {time.time() - t0:.0f}s"
        )
    return pd.concat(outs, ignore_index=True) if outs else pd.DataFrame()


def select(df: pd.DataFrame, scores: pd.DataFrame, policy: str) -> pd.DataFrame:
    """Rows of `df` selected by policy P1 (U1, score >= 70th pct thr) or P2
    (RULE events with score >= 30th pct thr of CEO/CFO training scores)."""
    m = df.merge(scores[["event_id", "score", "thr_p1", "thr_p2"]], on="event_id")
    if policy == "P1":
        return m[m["in_u1"] & (m["score"] >= m["thr_p1"])]
    if policy == "P2":
        return m[m["in_rule"] & (m["score"] >= m["thr_p2"])]
    raise ValueError(policy)

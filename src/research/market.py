"""Daily market panel built from the bar cache: trading calendar, raw/adjusted
price arrays aligned to the calendar, and split/dividend factors.

factor(sym, day) = adj_close / raw_close on `day`; a raw price observed at any time
on `day` times factor(day) is in adjusted (total-return) units, comparable to the
adjusted series on every other day.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.research.bars import load_daily


class DailyPanel:
    def __init__(self, end: str | None = None):
        spy = load_daily("SPY", "raw")
        if spy is None:
            raise RuntimeError("SPY daily bars missing; run build_bar_store daily")
        cal = pd.DatetimeIndex(spy["date"].sort_values().unique())
        if end is not None:
            cal = cal[cal <= pd.Timestamp(end)]
        self.cal = cal
        self.pos = {d: i for i, d in enumerate(cal)}
        self._cache: dict[str, dict | None] = {}

    # -- calendar ---------------------------------------------------------------
    def td_on_or_after(self, day) -> int:
        """Index of first trading day >= day (len(cal) if none)."""
        return int(self.cal.searchsorted(pd.Timestamp(day).normalize(), "left"))

    def td_before(self, day) -> int:
        """Index of last trading day strictly < day (-1 if none)."""
        return int(self.cal.searchsorted(pd.Timestamp(day).normalize(), "left")) - 1

    def is_td(self, day) -> bool:
        return pd.Timestamp(day).normalize() in self.pos

    # -- prices -----------------------------------------------------------------
    def get(self, sym: str, cache: bool = True) -> dict | None:
        if sym in self._cache:
            return self._cache[sym]
        raw = load_daily(sym, "raw")
        adj = load_daily(sym, "all")
        if raw is None or adj is None or raw.empty:
            self._cache[sym] = None
            return None
        n = len(self.cal)
        out = {}
        r = raw.drop_duplicates("date").set_index("date").reindex(self.cal)
        a = adj.drop_duplicates("date").set_index("date").reindex(self.cal)
        for k in ("o", "h", "l", "c", "v", "vw"):
            out["r" + k] = r[k].to_numpy(dtype=float) if k in r else np.full(n, np.nan)
        for k in ("o", "h", "l", "c"):
            out["a" + k] = a[k].to_numpy(dtype=float)
        out["factor"] = out["ac"] / out["rc"]
        out["dollar_vol"] = out["rv"] * np.where(
            np.isfinite(out["rvw"]), out["rvw"], out["rc"]
        )
        for k in ("rh", "rl", "rv", "rvw"):
            del out[k]
        if cache:
            self._cache[sym] = out
        return out

    def drop(self, sym: str) -> None:
        self._cache.pop(sym, None)

    def liquidity_before(self, sym: str, day, lookback: int = 20):
        """(last raw close, median $vol over last `lookback` sessions) strictly
        before calendar date `day`. Requires >= 15 valid sessions."""
        d = self.get(sym)
        if d is None:
            return np.nan, np.nan
        j = self.td_before(day)
        if j < 0:
            return np.nan, np.nan
        lo = max(0, j - lookback + 1)
        dv = d["dollar_vol"][lo : j + 1]
        c = d["rc"][lo : j + 1]
        ok = np.isfinite(dv)
        if ok.sum() < 15 or not np.isfinite(c[-1]):
            return np.nan, np.nan
        return float(c[-1]), float(np.nanmedian(dv))

    def beta_before(
        self,
        sym: str,
        day,
        spy: dict,
        lookback: int = 120,
        shrink: float = 0.5,
        min_obs: int = 60,
    ) -> float:
        d = self.get(sym)
        j = self.td_before(day)
        if d is None or j < 2:
            return 1.0
        lo = max(1, j - lookback + 1)
        rs = d["ac"][lo : j + 1] / d["ac"][lo - 1 : j] - 1
        rm = spy["ac"][lo : j + 1] / spy["ac"][lo - 1 : j] - 1
        ok = np.isfinite(rs) & np.isfinite(rm)
        if ok.sum() < min_obs:
            return 1.0
        b = np.cov(rs[ok], rm[ok])[0, 1] / np.var(rm[ok], ddof=1)
        return float(shrink * b + (1 - shrink) * 1.0)

"""Layered bar loader + PREREG liquidity (synthetic bars, no network)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.research import bars8k as B


def _bars(dates, close, vol, vw=None):
    return pd.DataFrame(
        {
            "date": dates,
            "o": close,
            "h": close,
            "l": close,
            "c": close,
            "v": vol,
            "vw": vw if vw is not None else close,
        }
    )


@pytest.fixture
def stores(tmp_path, monkeypatch):
    own, main = tmp_path / "own", tmp_path / "main"
    for base in (own, main):
        for adj in ("raw", "all"):
            (base / f"daily_{adj}").mkdir(parents=True)
    monkeypatch.setattr(B, "own_bar_dir", lambda: own)
    monkeypatch.setattr(B, "main_bar_dir", lambda: main)
    dates = pd.bdate_range("2020-01-01", periods=40)
    spy = _bars(dates, np.full(40, 300.0), np.full(40, 1e8))
    for adj in ("raw", "all"):
        spy.to_parquet(main / f"daily_{adj}" / "SPY.parquet", index=False)
    return own, main, dates


def test_reserved_windows_names():
    assert B.is_reserved_name("PRN") and B.is_reserved_name("CON.A")
    assert not B.is_reserved_name("PRNT")
    assert B._fname("PRN") == "_PRN.parquet"
    assert B._fname("BRK.B") == "BRK.B.parquet"


def test_layered_lookup_prefers_own_layer(stores):
    own, main, dates = stores
    a = _bars(dates, np.full(40, 1.0), np.full(40, 1.0))
    b = _bars(dates, np.full(40, 2.0), np.full(40, 1.0))
    a.to_parquet(main / "daily_raw" / "XYZ.parquet", index=False)
    assert B.load_daily_layered("XYZ")["c"].iat[0] == 1.0
    b.to_parquet(own / "daily_raw" / "XYZ.parquet", index=False)
    assert B.load_daily_layered("XYZ")["c"].iat[0] == 2.0
    assert B.load_daily_layered("NOPE") is None


def test_liquidity_uses_close_times_volume_strictly_before(stores):
    own, main, dates = stores
    close = np.arange(1, 41, dtype=float) + 10  # 11..50
    vol = np.full(40, 1e6)
    vw = close * 3  # must NOT be used (PREREG: close x volume)
    for adj in ("raw", "all"):
        _bars(dates, close, vol, vw).to_parquet(
            own / f"daily_{adj}" / "XYZ.parquet", index=False
        )
    p = B.LayeredPanel()
    day = dates[30]  # acceptance day: uses sessions 11..30 (indices 10..29)
    c, adv = p.liquidity_before("XYZ", day)
    assert c == close[29]
    assert adv == pytest.approx(np.median(close[10:30] * 1e6))
    assert p.has_bar_before("XYZ", day)


def test_liquidity_needs_15_valid_sessions(stores):
    own, main, dates = stores
    close = np.full(40, 20.0)
    vol = np.full(40, 1e6)
    vol[16:30] = np.nan  # only 6 valid sessions in the 20-day window before day 30
    for adj in ("raw", "all"):
        _bars(dates, close, vol).to_parquet(
            own / f"daily_{adj}" / "XYZ.parquet", index=False
        )
    c, adv = B.LayeredPanel().liquidity_before("XYZ", dates[30])
    assert np.isnan(c) and np.isnan(adv)

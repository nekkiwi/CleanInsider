import os

import numpy as np
import pandas as pd

from src.research import bars, bars13d


def _write(root, sym, closes, vols):
    days = pd.bdate_range("2020-01-01", periods=len(closes))
    df = pd.DataFrame(
        {"o": closes, "h": closes, "l": closes, "c": closes, "v": vols, "vw": closes}
    )
    df["date"] = days
    for adj in ("raw", "all"):
        os.makedirs(os.path.join(root, f"daily_{adj}"), exist_ok=True)
        df.to_parquet(os.path.join(root, f"daily_{adj}", f"{sym}.parquet"))
    return days


def test_store_repoint_and_liquidity(tmp_path, monkeypatch):
    root = str(tmp_path / "bars")
    monkeypatch.setattr(bars13d, "BAR_DIR_13D", root)
    monkeypatch.setattr(bars, "BAR_DIR", os.path.join("data", "bars"))
    n = 30
    days = _write(root, "SPY", [300.0] * n, [1e8] * n)
    # $12 x 500k = $6M/day: passes primary; $8 x 400k = $3.2M: prefilter only
    _write(root, "LIQ", [12.0] * n, [5e5] * n)
    _write(root, "MID", [8.0] * n, [4e5] * n)
    with bars13d.store_13d():
        assert bars.BAR_DIR == root
    assert bars.BAR_DIR == os.path.join("data", "bars")

    p = bars13d.panel()
    assert bars.BAR_DIR == root
    day = days[25]
    assert bars13d.is_liquid(p, "LIQ", day)
    assert not bars13d.is_liquid(p, "MID", day)
    assert bars13d.is_liquid(p, "MID", day, bars13d.PREFILTER)
    assert not bars13d.is_liquid(p, "NOPE", day, bars13d.PREFILTER)
    # < 15 sessions strictly before day -> unknown
    c, m = bars13d.liquidity(p, "LIQ", days[14])
    assert np.isnan(c) and np.isnan(m)
    assert bars13d.liquidity(p, "LIQ", days[15]) == (12.0, 6e6)


def test_is_liquid_cik(tmp_path, monkeypatch):
    class FakePIT:
        def ticker_at(self, cik, day):
            return None if cik == "0" else type("H", (), {"ticker": "LIQ"})()

    class FakePanel:
        def liquidity_before(self, sym, day, lookback):
            return 20.0, 1e7

    assert bars13d.is_liquid_cik(FakePanel(), FakePIT(), "1", "2020-02-01") == (
        True,
        "LIQ",
    )
    assert bars13d.is_liquid_cik(FakePanel(), FakePIT(), "0", "2020-02-01") == (
        False,
        None,
    )

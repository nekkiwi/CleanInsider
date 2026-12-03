"""Offline replay parity of the live signal code vs research (2025-01..2026-12).

Needs the git-ignored research data (events + daily bar cache) and ~1 min, so
it is marked slow and skipped when the data is absent:
    pytest tests/live/test_replay_parity.py -m slow
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        not Path("data/research/events.parquet").exists()
        or not Path("data/bars/daily_raw").exists(),
        reason="research data not present",
    ),
]

# Known, explained divergence under the pre-registered $-volume definition
# (median raw close x volume) vs research's VWAP x volume: CCNE 2026-04-27,
# median $vol 5.010M (close) vs 4.987M (VWAP) around the $5M line.
KNOWN_CLOSE_BASIS_ONLY_LIVE = {"0001409722-26-000010"}


def test_identical_with_research_dollar_volume_definition():
    from src.research.live_parity import run_parity

    res = run_parity(basis="vwap")
    assert len(res.research) > 100
    assert res.only_research == set() and res.only_live == set()


def test_preregistered_config_differs_only_by_known_threshold_case():
    from src.research.live_parity import run_parity

    res = run_parity()
    assert res.only_research == set()
    assert res.only_live == KNOWN_CLOSE_BASIS_ONLY_LIVE

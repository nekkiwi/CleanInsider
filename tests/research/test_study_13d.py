"""Tests for the Schedule 13D study helpers (src/research/study_13d.py). No network."""

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.research import study_13d as S  # noqa: E402
from src.research.backtest_v2 import compute_entry  # noqa: E402

ET = "America/New_York"
CAL = pd.DatetimeIndex(
    pd.to_datetime(
        [
            "2024-03-04",
            "2024-03-05",
            "2024-03-06",
            "2024-03-07",
            "2024-03-08",
            "2024-03-11",
            "2024-03-12",
            "2024-03-13",
            "2024-03-14",
            "2024-03-15",
        ]
    )
)
POS = {d: i for i, d in enumerate(CAL)}


def ts(s):
    return pd.Timestamp(s, tz=ET)


def bars(start, n, px=10.0, vol=5000, step=0.0):
    t = pd.date_range(ts(start), periods=n, freq="min")
    p = px + step * np.arange(n)
    return pd.DataFrame(
        {"t": t, "o": p, "h": p + 0.01, "l": p - 0.01, "c": p, "v": vol, "vw": p}
    )


def daily(n=len(CAL), px=10.0, factor=1.0):
    a = np.full(n, px)
    return {
        "ro": a.copy(),
        "rc": a.copy(),
        "ao": a * factor,
        "ah": a * factor,
        "al": a * factor,
        "ac": a * factor,
        "factor": np.full(n, factor),
    }


# ------------------------------------------------------------------ entries
def test_pskip_unfilled_window_never_falls_through():
    # thin prior 5 minutes ($10 x 100 x 5 = $5k < $100k) -> prior gate fails
    b = bars("2024-03-05 10:00", 60, vol=100)
    t = ts("2024-03-05 10:00:30")
    d = daily()
    assert S.entry("d5_pskip", t, b, d, CAL, POS) is None
    # the fall-through variant would have bought the next open instead
    f = compute_entry("d5_pfall", t, b, d, CAL, POS)
    assert f is not None and f.kind == "open"


def test_skip_on_night_and_non_trading_day_is_unfilled():
    d = daily()
    b = bars("2024-03-05 04:00", 16 * 60, vol=100_000)
    assert S.entry("d5_pskip", ts("2024-03-05 21:30"), b, d, CAL, POS) is None
    assert S.entry("d5_skip", ts("2024-03-09 11:00"), b, d, CAL, POS) is None  # Sat


def test_pskip_fills_with_prior_volume():
    b = bars("2024-03-05 10:00", 60, vol=5000, step=0.01)
    f = S.entry("d5_pskip", ts("2024-03-05 10:00:30"), b, daily(), CAL, POS)
    # window [ceil(10:05:30)=10:06, 10:11); prior 10:01..10:05 = $250k
    assert f is not None and f.kind == "rth" and f.ts == ts("2024-03-05 10:06")
    assert f.price == pytest.approx(np.mean(10.0 + 0.01 * np.arange(6, 11)))


def test_entry_rejects_unregistered_mode():
    with pytest.raises(ValueError):
        S.entry("d5_pfall", ts("2024-03-05 10:00"), None, daily(), CAL, POS)


def test_next_open_entry():
    f = S.entry("next_open", ts("2024-03-05 17:00"), None, daily(), CAL, POS)
    assert f.kind == "open" and f.day_idx == 2


# ------------------------------------------------------------------ statistics
def test_holm_matches_hand_computation():
    p = [0.01, 0.04, 0.03, 0.20]
    # sorted 0.01,0.03,0.04,0.20 -> 0.04, 0.09, 0.09 (monotone), 0.20
    np.testing.assert_allclose(S.holm(p), [0.04, 0.09, 0.09, 0.20])


def test_holm_caps_and_nan_counts_as_one():
    adj = S.holm([0.5, np.nan, 0.001])
    assert adj[2] == pytest.approx(0.003)
    assert adj[0] == pytest.approx(1.0) and adj[1] == pytest.approx(1.0)


def test_cluster_t_matches_event_stats_formula():
    from src.research.backtest_v2 import event_stats

    rng = np.random.default_rng(0)
    x = pd.Series(rng.normal(0.01, 0.05, 50))
    blocks = pd.Series(np.arange(50) // 3)
    m, t, g = S.cluster_t(x, blocks)
    ref = event_stats(x, blocks)
    assert t == pytest.approx(ref["t_cl"]) and m == pytest.approx(x.mean())
    assert g == blocks.nunique()


def test_p_one_sided():
    assert S.p_one_sided(np.nan, 10) == 1.0
    assert S.p_one_sided(0.0, 10) == pytest.approx(0.5)
    assert S.p_one_sided(3.0, 100) < 0.01


def test_block_bootstrap_ci_deterministic_and_brackets_mean():
    rng = np.random.default_rng(1)
    x = rng.normal(0.02, 0.05, 200)
    b = np.arange(200) // 4
    lo, hi = S.block_bootstrap_ci(x, b, n_boot=2000)
    assert lo < x.mean() < hi
    assert (lo, hi) == S.block_bootstrap_ci(x, b, n_boot=2000)


# ------------------------------------------------------------------ placebo
def test_placebo_candidates_exclusion_rules():
    c = S.placebo_candidates(100, last_ok=300, excl_sessions=np.array([150]))
    # window
    assert c.min() == 0 and c.max() == 300
    # +/-21 around the event itself and around the other 13D
    for bad in (100, 79, 121, 129, 171, 150):
        assert bad not in c
    for ok in (78, 122, 128, 172):
        assert ok in c


def test_placebo_candidates_clipped_to_window_and_data_end():
    c = S.placebo_candidates(600, last_ok=700, excl_sessions=np.array([], int))
    assert c.min() == 350 and c.max() == 700
    assert S.placebo_candidates(10, last_ok=5, excl_sessions=np.array([])).size == 0


def test_draw_placebo_liquid_distinct_deterministic():
    cands = np.arange(0, 500)
    liquid = lambda i: i % 3 != 0  # noqa: E731
    a = S.draw_placebo(cands, liquid, S.placebo_rng("0000123456-16-000001"))
    b = S.draw_placebo(cands, liquid, S.placebo_rng("0000123456-16-000001"))
    c = S.draw_placebo(cands, liquid, S.placebo_rng("0000123456-16-000002"))
    assert a == b and a != c
    assert len(a) == 20 and len(set(a)) == 20 and all(i % 3 for i in a)


def test_draw_placebo_fewer_than_n_when_scarce():
    got = S.draw_placebo(np.arange(10), lambda i: i < 4, S.placebo_rng("1"))
    assert sorted(got) == [0, 1, 2, 3]


# ------------------------------------------------------------------ reaction path
def test_reference_price_last_bar_ending_before_acceptance():
    b = bars("2024-03-05 10:00", 30, step=0.1)  # close at 10:0k = 10 + 0.1k
    d = daily()
    # 10:05:30 -> bar 10:04 (ends 10:05) is the last one ENDING by then
    p, src = S.reference_price(b, ts("2024-03-05 10:05:30"), d, CAL, POS)
    assert src == "minute" and p == pytest.approx(10.4)
    # exactly on a minute: 10:05:00 -> bar 10:04 too (10:05 bar ends 10:06)
    p, _ = S.reference_price(b, ts("2024-03-05 10:05:00"), d, CAL, POS)
    assert p == pytest.approx(10.4)


def test_reference_price_uses_factor_and_fallbacks():
    d = daily(factor=0.5)
    d["ac"] = np.arange(len(CAL), dtype=float) + 1.0
    b = bars("2024-03-05 10:00", 30)
    p, src = S.reference_price(b, ts("2024-03-05 10:10"), d, CAL, POS)
    assert src == "minute" and p == pytest.approx(5.0)  # raw 10 x factor 0.5
    # before the first bar of the day -> prior regular close (ac of 03-04)
    p, src = S.reference_price(b, ts("2024-03-05 09:00"), d, CAL, POS)
    assert src == "prior_close" and p == pytest.approx(1.0)
    # 03:00 on a trading day: no 04:00-20:00 bar yet -> prior close
    p, src = S.reference_price(b, ts("2024-03-05 03:00"), d, CAL, POS)
    assert src == "prior_close"
    # Saturday -> last close before (Friday 03-08 = index 4)
    p, src = S.reference_price(None, ts("2024-03-09 12:00"), d, CAL, POS)
    assert src == "prior_close" and p == pytest.approx(5.0)


def test_reference_price_ignores_bars_after_20h_and_previous_day():
    d = daily()
    b = pd.concat([bars("2024-03-04 19:00", 60, px=9.0), bars("2024-03-05 20:00", 30)])
    # 21:00 on 03-05: bars of 03-05 start at 20:00 (outside 04:00-20:00) -> prior
    p, src = S.reference_price(
        b.reset_index(drop=True), ts("2024-03-05 21:00"), d, CAL, POS
    )
    assert src == "prior_close"


def test_reaction_path_excess_and_horizons():
    d, spy = daily(), daily(px=100.0)
    d["ac"] = d["ac"].copy()
    d["ac"][2:] = 11.0  # day1 close (03-06) +10 %
    b = bars("2024-03-05 10:00", 120, step=0.01)
    sb = bars("2024-03-05 10:00", 120, px=100.0)
    rec = S.reaction_path(
        ts("2024-03-05 10:30:10"), b, sb, d, spy, CAL, POS, len(CAL) - 1
    )
    # p0 = close of bar 10:29 = 10.29; +5 min -> bar 10:34 = 10.34
    assert rec["p0_source"] == "minute"
    assert rec["ex_m5"] == pytest.approx(10.34 / 10.29 - 1)
    assert rec["raw_day1"] == pytest.approx(11.0 / 10.29 - 1)
    assert rec["ex_same_close"] == pytest.approx(10.0 / 10.29 - 1)
    # after the close: no same-day close
    rec = S.reaction_path(ts("2024-03-05 16:30"), b, sb, d, spy, CAL, POS, len(CAL) - 1)
    assert np.isnan(rec["ex_same_close"])


def test_factor_guard():
    ff = np.array([1.0, 1.0, 0.5, 0.5])
    assert S.factor_guard_ok(ff, 0, 1) and not S.factor_guard_ok(ff, 0, 2)

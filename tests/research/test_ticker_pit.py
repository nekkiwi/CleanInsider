import pandas as pd
import pytest

from src.research.ticker_pit import (
    PitTicker,
    TickerPIT,
    build_observations,
    normalize_cik,
    normalize_ticker,
)


def _pit(rows, lookback=730):
    obs = pd.DataFrame(rows, columns=["cik", "ticker", "date", "source"])
    return TickerPIT(obs, lookback_days=lookback)


@pytest.mark.parametrize(
    "raw,want",
    [
        ("aapl", "AAPL"),
        (" BRK.B ", "BRK.B"),
        ("BRK-B", "BRK.B"),
        ("BRK/B", "BRK.B"),
        ("BF B", "BF.B"),
        ("NYSE: CO", "CO"),
        ("(NYSE:FBC)", "FBC"),
        ("(CALX)", "CALX"),
        ("LEN, LEN.B", "LEN"),
        ("Z AND ZG", "Z"),
        ("MOGA/MOGB", "MOGA"),
        ("NRCIA/B", "NRCIA"),
        ("QADA_QADB", "QADA"),
        ("dcbf.ob", "DCBF"),
        ("CRDA.", "CRDA"),
        ("XPEL, INC.", "XPEL"),
        ("OV6:GR", None),
        ("NONE", None),
        ("N.A.", None),
        ("N/A", None),
        ("..", None),
        ("", None),
        (None, None),
        (float("nan"), None),
        ("TOOLONGX", None),
        ("N O G", None),
    ],
)
def test_normalize_ticker(raw, want):
    assert normalize_ticker(raw) == want


def test_normalize_cik():
    assert normalize_cik("0000320193") == "320193"
    assert normalize_cik(320193) == "320193"
    assert normalize_cik("abc") is None


def test_strictly_before_date():
    p = _pit([("1", "AAA", "2020-01-10", "form345")])
    # observation on the query date itself is NOT used
    assert p.ticker_at("1", "2020-01-10") is None
    assert p.ticker_at("1", "2020-01-11") == PitTicker("AAA", "form345", 1)
    # tz-aware timestamps are converted to the ET calendar date
    ts = pd.Timestamp("2020-01-10 23:30", tz="America/New_York")
    assert p.ticker_at("0001", ts) is None
    assert p.ticker_at(1, ts.tz_convert("UTC")) is None  # 2020-01-11 04:30Z


def test_lookback_window():
    p = _pit([("1", "AAA", "2020-01-01", "form345")], lookback=30)
    assert p.ticker_at("1", "2020-01-31").ticker == "AAA"
    assert p.ticker_at("1", "2020-02-01") is None
    assert p.ticker_at("1", "2020-02-01", lookback_days=60).days_since_last_seen == 31


def test_cik_ticker_change_uses_latest_prior():
    p = _pit(
        [
            ("1", "FB", "2021-06-01", "form345"),
            ("1", "FB", "2021-09-01", "form345"),
            ("1", "META", "2022-07-01", "openinsider"),
        ]
    )
    assert p.ticker_at("1", "2022-07-01").ticker == "FB"
    hit = p.ticker_at("1", "2022-07-02")
    assert hit == PitTicker("META", "openinsider", 1)


def test_ticker_reuse_guard():
    # CIK 1 used XYZ until 2018; CIK 2 took the symbol over in 2019
    p = _pit(
        [
            ("1", "XYZ", "2018-03-01", "form345"),
            ("2", "XYZ", "2019-05-01", "form345"),
        ]
    )
    assert p.ticker_at("1", "2019-01-01").ticker == "XYZ"
    # once another CIK is seen with XYZ (before the query date) CIK 1 maps to None
    assert p.ticker_at("1", "2019-06-01") is None
    assert p.ticker_at("1", "2019-06-01", guard_reuse=False).ticker == "XYZ"
    # ... but the reuse observation on the query date itself is not yet known
    assert p.ticker_at("1", "2019-05-01").ticker == "XYZ"
    assert p.ticker_at("2", "2019-06-01").ticker == "XYZ"
    iv = p.intervals()
    assert set(iv["cik"]) == {"1", "2"} and (iv["ticker"] == "XYZ").all()
    cov = p.coverage()
    assert cov["n_ciks"] == 2 and cov["share_tickers_multi_cik"] == 1.0


def test_same_day_conflict_majority_then_alpha():
    p = _pit(
        [
            ("1", "AAA", "2020-01-01", "form345"),
            ("1", "AAA", "2020-01-01", "form345"),
            ("1", "AAA", "2020-01-05", "form345"),
            ("1", "AAB", "2020-01-05", "form345"),
        ]
    )
    assert p.ticker_at("1", "2020-01-06").ticker == "AAA"
    p2 = _pit([("1", "BBB", "2020-01-05", "form345"), ("1", "AAA", "2020-01-05", "x")])
    assert p2.ticker_at("1", "2020-01-06").ticker == "AAA"


def test_unknown_cik():
    assert _pit([("1", "AAA", "2020-01-01", "form345")]).ticker_at("9", "2021") is None


def test_build_observations_from_sources(tmp_path):
    f = pd.DataFrame(
        {
            "ISSUERCIK": ["0000000001", "0000000001", "0000000002"],
            "ISSUERTRADINGSYMBOL": ["aaa", "NYSE: AAA", "OV6:GR"],
            "FILING_DATE": pd.to_datetime(["2020-01-02", "2020-01-03", "2020-01-02"]),
        }
    )
    o = pd.DataFrame(
        {
            "path_cik": ["1"],
            "ticker": ["AAA"],
            "acceptance_dt": pd.to_datetime(["2020-01-03 18:00"]).tz_localize(
                "America/New_York"
            ),
        }
    )
    fp, op = tmp_path / "f.parquet", tmp_path / "o.parquet"
    f.to_parquet(fp)
    o.to_parquet(op)
    obs = build_observations(str(fp), str(op))
    assert list(obs["cik"]) == ["1", "1"]
    assert list(obs["source"]) == ["form345", "both"]
    assert list(obs["n"]) == [1, 2]
    p = TickerPIT.load(cache=None, form345_path=str(fp), oi_path=str(op))
    assert p.ticker_at("1", "2020-01-04") == PitTicker("AAA", "both", 1)

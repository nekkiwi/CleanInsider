"""8-K data layer parsers (synthetic data, no network)."""

from __future__ import annotations

import json
from datetime import date, datetime
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from src.research import edgar8k as E

ET = ZoneInfo("America/New_York")


# ----------------------------------------------------------------------------- times
def test_header_acceptance_parses_local_eastern():
    hdr = "<SEC-HEADER>\n<ACCEPTANCE-DATETIME>20240705163015\nACCESSION NUMBER: x"
    assert E.parse_header_acceptance(hdr) == datetime(2024, 7, 5, 16, 30, 15, tzinfo=ET)
    assert E.parse_header_acceptance("no header here") is None


def test_submissions_acceptance_is_utc_dst_and_standard():
    # verified convention: the trailing Z is genuine UTC (88/88 headers matched)
    summer = E.parse_submissions_acceptance("2024-07-05T20:30:15.000Z", "utc")
    assert summer == datetime(2024, 7, 5, 16, 30, 15, tzinfo=ET)
    assert summer.utcoffset().total_seconds() == -4 * 3600
    winter = E.parse_submissions_acceptance("2024-01-05T21:30:15.000Z", "utc")
    assert winter == datetime(2024, 1, 5, 16, 30, 15, tzinfo=ET)
    # day rolls back across midnight UTC
    late = E.parse_submissions_acceptance("2023-02-08T01:00:00.000Z", "utc")
    assert late.date() == date(2023, 2, 7) and late.hour == 20


def test_submissions_acceptance_et_convention_and_bad_value():
    v = E.parse_submissions_acceptance("2024-07-05T16:30:15.000Z", "et")
    assert v == datetime(2024, 7, 5, 16, 30, 15, tzinfo=ET)
    with pytest.raises(ValueError):
        E.parse_submissions_acceptance("2024-07-05T16:30:15.000Z", "pst")


# ----------------------------------------------------------------------------- items
@pytest.mark.parametrize(
    "raw,expected",
    [
        ("5.02,9.01", ["5.02", "9.01"]),
        (["2.02", "9.01"], ["2.02", "9.01"]),
        ("Item 5.02, Item 5.02", ["5.02"]),
        ("", []),
        (None, []),
        (float("nan"), []),
        ("1.03,2.01,7.01", ["1.03", "2.01", "7.01"]),
    ],
)
def test_parse_items(raw, expected):
    assert E.parse_items(raw) == expected


def test_exclusion_flags_only_global_exclusions_in_fixed_order():
    assert E.exclusion_flags(["5.01", "8.01", "1.03"]) == "1.03,5.01"
    assert E.exclusion_flags(["5.02", "9.01"]) == ""
    assert E.exclusion_flags(["2.01", "3.01"]) == "2.01,3.01"


def test_rows_from_columnar_keeps_8k_and_8ka_only():
    block = {
        "accessionNumber": ["a1", "a2", "a3"],
        "filingDate": ["2020-01-02"] * 3,
        "acceptanceDateTime": ["2020-01-02T15:00:00.000Z"] * 3,
        "form": ["8-K", "4", "8-K/A"],
        "items": ["5.02", "", "5.02"],
        "primaryDocument": ["d.htm", "x.xml", "e.htm"],
    }
    rows = E.rows_from_columnar(block, 42)
    assert [r[1] for r in rows] == ["a1", "a3"]
    assert rows[0][0] == 42 and rows[0][-1] == "d.htm"
    raw = b'{"cik":"42","filings":{"recent":%s}}' % json.dumps(block).encode()
    assert len(E.submissions_rows(raw, 42)) == 2
    assert E.submissions_rows(b'{"form":["4"]}', 42) == []


# ----------------------------------------------------------------------------- sessions
class FakeCal:
    """Trading days Mon-Fri except 2024-07-04; 2024-07-03 closes at 13:00."""

    def is_trading_day(self, d):
        return d.weekday() < 5 and d != date(2024, 7, 4)

    def session_close(self, d):
        h = 13 if d == date(2024, 7, 3) else 16
        return datetime(d.year, d.month, d.day, h, 0, tzinfo=ET)


@pytest.mark.parametrize(
    "ts,label",
    [
        ((2024, 7, 2, 9, 29, 59), "pre"),
        ((2024, 7, 2, 9, 30, 0), "rth"),
        ((2024, 7, 2, 15, 49, 59), "rth"),
        ((2024, 7, 2, 15, 50, 0), "ah"),
        ((2024, 7, 2, 20, 0, 0), "ah"),
        ((2024, 7, 2, 20, 0, 1), "overnight"),
        ((2024, 7, 2, 3, 59, 59), "overnight"),
        ((2024, 7, 2, 4, 0, 0), "pre"),
        ((2024, 7, 3, 12, 49, 59), "rth"),  # early close
        ((2024, 7, 3, 12, 50, 0), "ah"),
        ((2024, 7, 4, 11, 0, 0), "overnight"),  # holiday
        ((2024, 7, 6, 11, 0, 0), "overnight"),  # Saturday
    ],
)
def test_session_label(ts, label):
    assert E.session_label(datetime(*ts, tzinfo=ET), FakeCal()) == label


def test_session_label_converts_utc_input():
    t = datetime(2024, 1, 5, 14, 30, 0, tzinfo=ZoneInfo("UTC"))  # 09:30 EST
    assert E.session_label(t, FakeCal()) == "rth"


# ----------------------------------------------------------------------------- tickers
def _f345():
    raw = pd.DataFrame(
        {
            "ISSUERCIK": ["1", "1", "1", "2", "3", "3"],
            "ISSUERTRADINGSYMBOL": ["OLD", "NEW", "NYSE: NEW", "abc", "XYZ", "NONE"],
            "FILING_DATE": [
                "2017-01-10",
                "2019-06-01",
                "2019-07-01",
                "2018-03-01",
                "2020-05-01",
                "2016-05-01",
            ],
        }
    )
    return E.prep_f345(raw)


def test_clean_symbol():
    assert E.clean_symbol(" brk-b ") == "BRK.B"
    assert E.clean_symbol("NASDAQ: aapl") == "AAPL"
    assert E.clean_symbol("None") is None
    assert E.clean_symbol("N/A") is None
    assert E.clean_symbol(None) is None
    assert E.clean_symbol("123") is None


def test_map_tickers_tiers():
    f = _f345()
    tm = E.TickerMap(f, {1: "CUR1", 4: "FOUR", 3: "XYZ"})
    ev = pd.DataFrame(
        {
            "cik": [1, 1, 1, 2, 3, 4, 5, 1],
            "event_date": [
                "2018-01-01",  # before: OLD (2017-01-10, within 2y)
                "2019-06-01",  # same day filing counts as on/before -> NEW
                "2016-06-01",  # nothing before; after within 1y -> OLD
                "2021-01-01",  # cik 2 last 2018-03-01 > 2y before, none after -> none
                "2019-06-01",  # cik 3: after within 1y (2020-05-01) -> XYZ
                "2019-01-01",  # cik 4 only in current map
                "2019-01-01",  # unknown cik
                "2023-01-01",  # cik 1: last 2019-07-01 > 2y -> current map CUR1
            ],
        }
    )
    m = E.map_tickers(ev, tm)
    assert m["ticker"].tolist() == [
        "OLD",
        "NEW",
        "OLD",
        None,
        "XYZ",
        "FOUR",
        None,
        "CUR1",
    ]
    assert m["ticker_tier"].tolist() == [
        "f345_before",
        "f345_before",
        "f345_after",
        None,
        "f345_after",
        "current_map",
        None,
        "current_map",
    ]


def test_ticker_reuse_guard():
    f = E.prep_f345(
        pd.DataFrame(
            {
                "ISSUERCIK": ["10", "11", "12"],
                "ISSUERTRADINGSYMBOL": ["ABC", "ABC", "DEF"],
                "FILING_DATE": ["2018-01-01", "2020-06-01", "2018-01-01"],
            }
        )
    )
    ev = pd.DataFrame(
        {
            "cik": [10, 10, 11, 12, 13],
            "event_date": [
                "2018-02-01",
                "2019-12-01",
                "2021-12-01",
                "2018-02-01",
                "2018-02-01",
            ],
            "ticker": ["ABC", "ABC", "ABC", "DEF", "DEF"],
        }
    )
    flags = E.ticker_reuse_flags(ev, f).tolist()
    # cik 11 filed ABC 2020-06-01: within 1y of 2019-12-01 for cik 10 -> reuse
    # cik 13 maps (current map) to DEF used by cik 12 within 1y -> reuse
    assert flags == [False, True, False, False, True]


def test_current_ticker_map_first_ticker_per_cik():
    raw = b'{"0":{"cik_str":5,"ticker":"AAA","title":"x"},"1":{"cik_str":5,"ticker":"AAB","title":"x"}}'
    assert E.load_current_ticker_map(raw) == {5: "AAA"}


# ----------------------------------------------------------------------------- EFTS
def test_parse_efts_hits():
    j = {
        "hits": {
            "total": {"value": 2, "relation": "eq"},
            "hits": [
                {
                    "_id": "0001193125-24-000001:d123ex991.htm",
                    "_source": {
                        "adsh": "0001193125-24-000001",
                        "ciks": ["0000320193"],
                        "file_type": "EX-99.1",
                        "form": "8-K",
                        "items": ["8.01", "9.01"],
                        "file_date": "2024-01-02",
                    },
                }
            ],
        }
    }
    total, hits = E.parse_efts_hits(j)
    assert total == 2
    h = hits[0]
    assert h["adsh"] == "0001193125-24-000001"
    assert h["ciks"] == [320193]
    assert h["doc"] == "d123ex991.htm"
    assert h["items"] == "8.01,9.01"


def test_efts_url_quotes_and_dates():
    u = E.efts_url('"share repurchase"', date(2020, 1, 1), date(2020, 3, 31), 200)
    assert "q=%22share+repurchase%22" in u
    assert "startdt=2020-01-01" in u and "enddt=2020-03-31" in u and "from=200" in u


def test_retry_after_parsing():
    assert E.retry_after_seconds("30") == 30.0
    assert E.retry_after_seconds(None) is None
    assert E.retry_after_seconds("garbage") is None


def test_rate_limiter_rejects_over_budget():
    with pytest.raises(ValueError):
        E.RateLimiter(2.5)

"""Synthetic, network-free tests for the Schedule 13D event table."""

from datetime import date, datetime

import pandas as pd
import pytest

from src.live.market_calendar import ET, MarketCalendar
from src.research import events_13d as ev13
from src.research.ticker_pit import TickerPIT


@pytest.fixture(scope="module")
def cal():
    return MarketCalendar(start=date(2015, 1, 1), end=date(2027, 12, 31))


@pytest.fixture(scope="module")
def sessions(cal):
    return ev13.SessionClassifier(cal)


def _et(*a):
    return datetime(*a, tzinfo=ET)


# --- PIT ticker strictness --------------------------------------------------


def test_ticker_at_strictly_before_acceptance_date():
    obs = pd.DataFrame(
        [("123", "OLD", "2020-01-02", "form345"), ("123", "NEW", "2020-03-10", "both")],
        columns=["cik", "ticker", "date", "source"],
    )
    pit = TickerPIT(obs)
    # observation dated on the acceptance day itself must not be used
    assert pit.ticker_at(123, date(2020, 3, 10)).ticker == "OLD"
    assert pit.ticker_at(123, date(2020, 3, 11)).ticker == "NEW"
    assert pit.ticker_at(123, date(2020, 1, 2)) is None
    # tz-aware acceptance -> ET calendar date (evening ET is still that day)
    assert pit.ticker_at(123, pd.Timestamp("2020-03-10 21:00", tz=ET)).ticker == "OLD"


def test_build_events_uses_acceptance_date_for_ticker_and_liquidity(sessions, cal):
    seen = {}

    def ticker_at(cik, day):
        seen["ticker_day"] = day
        return None if day <= date(2020, 3, 10) else type("H", (), {"ticker": "X"})

    parsed = pd.DataFrame([_parsed("0001-20-000001", _et(2020, 3, 10, 18, 0, 5))])
    ev = ev13.build_events(
        parsed,
        ticker_at,
        lambda s, d: True,
        sessions,
        ev13.RepeatFiler(_no_pairs()),
        cal.trading_days_between,
    )
    assert seen["ticker_day"] == date(2020, 3, 10)
    assert ev["ticker"].isna().all() and not ev["F0"].any()


# --- sessions ---------------------------------------------------------------


@pytest.mark.parametrize(
    "ts,want_sess,want_ok",
    [
        (_et(2023, 11, 22, 3, 59, 59), "night", False),
        (_et(2023, 11, 22, 4, 0, 0), "pre", False),
        (_et(2023, 11, 22, 9, 29, 59), "pre", False),
        (_et(2023, 11, 22, 9, 30, 0), "rth", True),
        (_et(2023, 11, 22, 15, 49, 59), "rth", True),
        (_et(2023, 11, 22, 15, 50, 0), "rth", False),
        (_et(2023, 11, 22, 16, 0, 0), "ah", False),
        (_et(2023, 11, 22, 19, 59, 59), "ah", False),
        (_et(2023, 11, 22, 20, 0, 0), "night", False),
        # early close (day after Thanksgiving, close 13:00)
        (_et(2023, 11, 24, 12, 49, 59), "rth", True),
        (_et(2023, 11, 24, 12, 50, 0), "rth", False),
        (_et(2023, 11, 24, 13, 0, 0), "ah", False),
        (_et(2023, 11, 24, 16, 30, 0), "ah", False),
        # holiday and weekend
        (_et(2023, 11, 23, 11, 0, 0), "night", False),
        (_et(2023, 11, 25, 11, 0, 0), "night", False),
    ],
)
def test_session_classification(sessions, ts, want_sess, want_ok):
    sess, _, ok = sessions.classify(ts)
    assert (sess, ok) == (want_sess, want_ok)


def test_session_accepts_utc_input(sessions):
    utc = pd.Timestamp("2023-11-22 14:30", tz="UTC").to_pydatetime()  # 09:30 ET
    assert sessions.classify(utc)[0] == "rth"


# --- purpose keywords -------------------------------------------------------


@pytest.mark.parametrize(
    "text,want",
    [
        (
            "The Reporting Persons intend to explore strategic alternatives",
            {"strategic_alternative"},
        ),
        ("may NOMINATE candidates for election", {"nominate"}),
        ("the nomination of two directors", {"nominate"}),
        ("a proxy contest at the annual meeting", {"proxy"}),
        ("may engage in the solicitation of proxies", {"proxy"}),
        ("seeks board\n  representation", {"board_seats"}),
        ("asked for two board seats", {"board_seats"}),
        ("pursue a sale of the Company", {"sale_of_company"}),
        ("urged the board to sell the Issuer", {"sale_of_company"}),
        ("sent a letter to the Board on May 1", {"letter_to_board"}),
        ("On May 1 delivered a letter outlining concerns", {"letter_to_board"}),
        ("made a presentation to the Company's management", {"letter_to_board"}),
    ],
)
def test_purpose_keywords_positive(text, want):
    assert set(ev13.purpose_matches(text)) == want


@pytest.mark.parametrize(
    "text",
    [
        "The Reporting Persons may seek to change the board of directors",
        "may seek to change the present board of directors or management of the "
        "Issuer, including changing the number or term of directors",
        "acquired the shares for investment purposes",
        "an extraordinary corporate transaction, such as a merger, reorganization "
        "or liquidation",
        "a sale or transfer of a material amount of assets of the Issuer",
        "any action similar to any of those enumerated above",
        "notes denominated in U.S. dollars",
        "a member of the Nominating and Corporate Governance Committee",
        "",
        None,
    ],
)
def test_purpose_keywords_negative_boilerplate(text):
    assert ev13.purpose_matches(text) == []


# --- dedupe -----------------------------------------------------------------


def test_dedupe_blocks_within_five_trading_days_of_kept(cal):
    t = ["AAA", "AAA", "AAA", "AAA", "BBB"]
    acc = [
        _et(2023, 1, 3, 10),  # kept
        _et(2023, 1, 3, 9, 45),  # same day, earlier -> this one kept instead
        _et(2023, 1, 10, 10),  # 5 trading days after 1/3 -> dropped
        _et(2023, 1, 11, 10),  # 6 trading days after kept 1/3 -> kept
        _et(2023, 1, 4, 10),  # other ticker
    ]
    keep = ev13.dedupe_keep(t, acc, cal.trading_days_between)
    assert list(keep) == [False, True, False, True, True]


def test_dedupe_dropped_event_does_not_block(cal):
    # 1/3 kept; 1/9 dropped (4 td); 1/11 is 6 td after the kept 1/3 -> kept,
    # although it is only 2 td after the dropped 1/9
    t = ["A", "A", "A"]
    acc = [_et(2023, 1, 3, 10), _et(2023, 1, 9, 10), _et(2023, 1, 11, 10)]
    assert list(ev13.dedupe_keep(t, acc, cal.trading_days_between)) == [
        True,
        False,
        True,
    ]


def test_build_events_dedupes_per_stream(sessions, cal):
    rows = [
        _parsed("0001-20-000001", _et(2020, 3, 10, 10, 0, 1)),
        _parsed("0001-20-000002", _et(2020, 3, 11, 10, 0, 1)),  # dup initial
        _parsed("0001-20-000003", _et(2020, 3, 11, 11, 0, 1), form="SC 13D/A"),
    ]
    ev = _build(rows, sessions, cal).set_index("accession")
    assert ev.loc["0001-20-000001", "F0"]
    assert not ev.loc["0001-20-000002", "F0"]
    assert ev.loc["0001-20-000003", "dedupe_keep"]  # amendment stream separate
    assert ev.loc["0001-20-000003", "F4"]


# --- split / sample window --------------------------------------------------


def test_split_and_sample_boundaries():
    assert ev13.split_of(_et(2021, 12, 31, 23, 59, 59)) == "train"
    assert ev13.split_of(_et(2022, 1, 1, 0, 0, 0)) == "holdout"
    assert not ev13.in_sample(_et(2016, 1, 3, 12))
    assert ev13.in_sample(_et(2016, 1, 4, 0, 0, 1))
    assert ev13.in_sample(_et(2026, 11, 24, 23, 59))
    assert not ev13.in_sample(_et(2026, 11, 25, 0, 0))


def test_split_uses_et_date_for_utc_input(sessions, cal):
    # 2022-01-01 03:00 UTC = 2021-12-31 22:00 ET -> train
    acc = pd.Timestamp("2022-01-01 03:00", tz="UTC").tz_convert(ET)
    ev = _build([_parsed("0001-21-000009", acc)], sessions, cal)
    assert ev["split"].iloc[0] == "train"


# --- misc -------------------------------------------------------------------


def test_stake_and_repeat_filer():
    assert ev13.stake_ge10(10.0) and not ev13.stake_ge10(9.99)
    assert not ev13.stake_ge10(None) and not ev13.stake_ge10(float("nan"))
    pairs = pd.DataFrame(
        {
            "accession": list("abcd"),
            "date_filed": [
                date(2018, 1, 1), date(2019, 1, 1), date(2020, 1, 1), date(2020, 6, 1)
            ],  # fmt: skip
            "subject_cik": [1, 2, 2, 3],
            "filer_cik": [9, 9, 9, 9],
        }
    )
    rf = ev13.RepeatFiler(pairs)
    assert rf.n_subjects(9, date(2020, 6, 1)) == 2  # 6/1 itself excluded
    assert rf.is_repeat([9], date(2020, 6, 2))
    assert not rf.is_repeat([9], date(2022, 1, 1))  # 2018/2019 out of window


def test_index_initial_pairs_skips_ambiguous():
    idx = pd.DataFrame(
        {
            "accession": ["a", "a", "b", "b", "c"],
            "form_type": ["SC 13D"] * 5,
            "cik": [1, 9, 2, 3, 4],
            "date_filed": [date(2020, 1, 2)] * 5,
        }
    )
    listed = {1, 2, 3}
    pairs = ev13.index_initial_pairs(
        idx, lambda c, d: object() if c in listed else None
    )
    assert pairs[["accession", "subject_cik", "filer_cik"]].values.tolist() == [
        ["a", 1, 9]
    ]


def test_filer_name_list_merges_group_members():
    got = ev13.filer_name_list(["ELLIOTT ASSOCIATES, L.P."], ["Paul  Singer", ""])
    assert got == ["ELLIOTT ASSOCIATES, L.P.", "Paul Singer"]


# --- helpers ----------------------------------------------------------------


def _no_pairs():
    return pd.DataFrame(columns=["accession", "date_filed", "subject_cik", "filer_cik"])


def _parsed(acc, ts, form="SC 13D"):
    return {
        "accession": acc,
        "form_type": form,
        "acceptance_dt": pd.Timestamp(ts),
        "filed_as_of": pd.Timestamp(ts).strftime("%Y%m%d"),
        "subject_cik": 111,
        "subject_name": "TARGET INC",
        "filer_ciks": [921669],
        "filer_names": ["ICAHN CARL C"],
        "is_amendment": form.endswith("/A"),
        "amendment_no": None,
        "pct_class": 12.5,
        "cusip": None,
        "item4_text": "intends to nominate directors",
        "item4_present": True,
        "header_ok": True,
    }


def _build(rows, sessions, cal):
    hit = type("H", (), {"ticker": "TGT", "source": "form345"})
    return ev13.build_events(
        pd.DataFrame(rows),
        lambda c, d: hit,
        lambda s, d: True,
        sessions,
        ev13.RepeatFiler(_no_pairs()),
        cal.trading_days_between,
    )

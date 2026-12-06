"""Benzinga loader, syndication/roundup flags and the prior-news window."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.research.news.benzinga import (  # noqa: E402
    clean_benzinga,
    coverage_table,
    normalize_title,
    prior_news,
)


def U(s):
    return pd.Timestamp(s, tz="UTC")


def raw(rows):
    return pd.DataFrame(rows, columns=["published_utc", "stock", "title"]).assign(
        published_utc=lambda d: pd.to_datetime(d["published_utc"], utc=True)
    )


def test_normalize_title():
    s = normalize_title(pd.Series(["  XYZ Beats Q3 EPS; $0.50!  ", None]))
    assert s.tolist() == ["xyz beats q3 eps 0 50", ""]


def test_clean_columns_tz_and_dedup():
    df = clean_benzinga(
        raw(
            [
                ("2019-03-01 15:00", "abc", "ABC Raises Guidance"),
                ("2019-03-01 15:00", "ABC", "abc raises guidance!"),  # dup norm
                ("2019-03-01 15:05", "ABC", None),
                ("2019-03-01 15:06", None, "x"),
            ]
        )
    )
    assert list(df.columns) == [
        "published_utc",
        "published_et",
        "ticker",
        "title",
        "title_norm",
        "n_tickers_same_title_30min",
        "is_roundup",
    ]
    assert len(df) == 1
    assert df.loc[0, "ticker"] == "ABC"
    assert str(df["published_et"].dt.tz) == "America/New_York"
    assert df.loc[0, "published_et"].hour == 10  # 15:00 UTC = 10:00 EST


def test_syndication_count_and_roundup_flag():
    t = "Shares of several companies trading higher"
    df = clean_benzinga(
        raw(
            [
                ("2019-03-01 15:00", "AAA", t),
                ("2019-03-01 15:20", "BBB", t),  # within 30 min of AAA
                ("2019-03-01 15:20", "BBB", t + " "),  # same norm -> dropped dup
                ("2019-03-01 16:10", "CCC", t),  # 50 min after BBB, 70 after AAA
                ("2019-03-01 15:00", "DDD", "DDD Wins Navy Contract"),
                ("2019-03-02 15:00", "EEE", "12 Stocks Moving In Friday's Session"),
            ]
        )
    ).set_index("ticker")
    n = df["n_tickers_same_title_30min"]
    assert n["AAA"] == 2 and n["BBB"] == 2 and n["CCC"] == 1
    assert n["DDD"] == 1 and n["EEE"] == 1
    r = df["is_roundup"]
    assert r["AAA"] and r["BBB"] and not r["CCC"]
    assert not r["DDD"]
    assert r["EEE"]  # single ticker, but a roundup template


def test_same_title_same_ticker_repeats_count_once():
    t = "AAA announces dividend"
    df = clean_benzinga(
        raw([("2019-03-01 15:00", "AAA", t), ("2019-03-01 15:10", "AAA", t)])
    )
    assert (df["n_tickers_same_title_30min"] == 1).all()
    assert not df["is_roundup"].any()


def news_frame():
    return clean_benzinga(
        raw(
            [
                ("2019-01-01 12:00", "AAA", "AAA first headline"),  # coverage start
                ("2019-01-10 14:00", "AAA", "AAA early"),
                ("2019-01-10 15:00", "AAA", "AAA mid"),
                ("2019-01-10 15:30", "AAA", "AAA same minute"),
                ("2019-01-10 15:31", "AAA", "AAA after"),
                ("2019-01-09 12:00", "BBB", "BBB first headline"),
                ("2019-02-01 12:00", "ZZZ", "ZZZ archive end"),
            ]
        )
    )


def events_frame(rows):
    df = pd.DataFrame(rows, columns=["ticker", "acceptance_dt"])
    df["acceptance_dt"] = pd.to_datetime(df["acceptance_dt"]).dt.tz_localize(
        "America/New_York"
    )
    return df


def test_prior_news_window_edges_and_same_minute():
    news = news_frame()
    # acceptance 10:30:20 ET = 15:30:20 UTC
    ev = events_frame([("AAA", "2019-01-10 10:30:20")])
    out = prior_news(ev, news, hours=1.5)
    # window (14:00:20, 15:30): 15:00 counts; 14:00 (before lower edge) excluded;
    # 15:30 headline in the acceptance minute excluded by default; 15:31 is after
    assert out.loc[0, "n_prior"] == 1
    assert bool(out.loc[0, "has_prior"])
    out2 = prior_news(ev, news, hours=1.5, include_same_minute=True)
    assert out2.loc[0, "n_prior"] == 2


def test_prior_news_lower_edge_exclusive_and_exact_stamp():
    news = news_frame()
    # acceptance exactly 15:00:00 UTC; lower edge exactly 14:00 (exclusive)
    ev = events_frame([("AAA", "2019-01-10 10:00:00")])
    out = prior_news(ev, news, hours=1, include_same_minute=True)
    assert out.loc[0, "n_prior"] == 0  # 14:00 on the edge, 15:00 == acceptance
    assert out.loc[0, "has_prior"] is not pd.NA and not out.loc[0, "has_prior"]
    out = prior_news(ev, news, hours=1.01, include_same_minute=True)
    assert out.loc[0, "n_prior"] == 1


def test_prior_news_coverage_nan():
    news = news_frame()
    ev = events_frame(
        [
            ("BBB", "2019-01-09 20:00:00"),  # 13 h after BBB coverage start < 24 h
            ("BBB", "2019-01-10 08:00:00"),  # 25 h after -> covered, no news
            ("QQQ", "2019-01-10 08:00:00"),  # ticker never in archive
            ("AAA", "2019-02-05 08:00:00"),  # after archive end (2019-02-01)
        ]
    )
    out = prior_news(ev, news, hours=24)
    assert np.isnan(out.loc[0, "n_prior"]) and out.loc[0, "has_prior"] is pd.NA
    assert out.loc[1, "n_prior"] == 0 and not out.loc[1, "has_prior"]
    assert np.isnan(out.loc[2, "n_prior"])
    assert np.isnan(out.loc[3, "n_prior"])


def test_prior_news_filtered_subset_uses_full_coverage():
    news = news_frame()
    cov = coverage_table(news)
    sub = news[news["title"] != "AAA mid"]
    ev = events_frame([("AAA", "2019-01-10 10:30:20")])
    out = prior_news(ev, sub, hours=1.5, coverage=cov)
    assert out.loc[0, "n_prior"] == 0
    # BBB filtered out entirely but covered -> 0, not NaN
    ev = events_frame([("BBB", "2019-01-12 08:00:00")])
    out = prior_news(ev, news[news["ticker"] != "BBB"], hours=24, coverage=cov)
    assert out.loc[0, "n_prior"] == 0


@pytest.mark.parametrize("hours", [24, 72])
def test_prior_news_index_preserved(hours):
    news = news_frame()
    ev = events_frame([("AAA", "2019-01-10 10:30:20")]).set_index(
        pd.Index([42], name="eid")
    )
    out = prior_news(ev, news, hours=hours)
    assert list(out.index) == [42]

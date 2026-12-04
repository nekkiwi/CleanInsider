"""Pure logic of the pre-registered Swedish PDMR study (synthetic data only)."""

import numpy as np
import pandas as pd
import pytest

from src.research.eu_mar import events_se as E
from src.research.eu_mar import prices as P
from src.research.eu_mar import study as S

TZ = "Europe/Stockholm"


def _ts(s: str) -> pd.Timestamp:
    return pd.Timestamp(s, tz=TZ)


def _pit(**over) -> pd.DataFrame:
    base = {
        "published_at": _ts("2024-06-10 10:15:30"),
        "issuer": "Exempel AB",
        "pdmr": "Person A",
        "is_ceo": True,
        "is_cfo": False,
        "is_related_party": False,
        "share_program_linked": False,
        "nature": "BUY",
        "is_share": True,
        "isin": "SE0000000001",
        "volume": 1000.0,
        "volume_unit": "Antal",
        "price": 60.0,
        "currency": "SEK",
        "venue": "NASDAQ STOCKHOLM AB",
    }
    base.update(over)
    return pd.DataFrame([base])


# --- rows and events ---------------------------------------------------------------------
def test_filter_rows_each_filter():
    rows = pd.concat(
        [
            _pit(),
            _pit(nature="SELL"),
            _pit(is_share=False),
            _pit(share_program_linked=True),
            _pit(venue="Utanför handelsplats"),
            _pit(venue="OTC MARKET"),
            _pit(currency="EUR"),
            _pit(volume_unit="Belopp"),
            _pit(is_ceo=False),
            _pit(is_ceo=False, is_cfo=True),
            _pit(published_at=_ts("2026-11-26 10:00:00")),  # after the window
            _pit(venue="FIRST NORTH SWEDEN - SME GROWTH MARKET"),
        ],
        ignore_index=True,
    )
    out, funnel = E.filter_rows(rows)
    assert len(out) == 3  # base, CFO row, First North row
    assert funnel[0] == ("point-in-time rows", 12)
    assert [n for _, n in funnel][-1] == 3


def test_aggregate_events_same_second_and_value():
    rows = pd.concat(
        [
            _pit(volume=1000.0, price=50.0),
            _pit(volume=1000.0, price=70.0, pdmr="Holding AB", is_related_party=True),
            _pit(published_at=_ts("2024-06-10 10:15:31"), volume=10.0),
        ],
        ignore_index=True,
    )
    ev = E.aggregate_events(rows)
    assert len(ev) == 2
    first = ev.iloc[0]
    assert first["value"] == pytest.approx(120_000.0)
    assert first["vwap"] == pytest.approx(60.0)
    assert first["n_pdmr"] == 2 and bool(first["any_related"])
    assert not bool(first["all_related"])
    assert first["segment"] == "main"
    assert "pdmr" not in ev.columns


def test_market_segment():
    assert E.market_segment("FIRST NORTH SWEDEN") == "first_north"
    assert E.market_segment("NASDAQ STOCKHOLM AB") == "main"
    assert E.market_segment("SPOTLIGHT STOCK MARKET") == "other"
    assert E.market_segment(None) == "other"


# --- time split (real XSTO calendar, incl. a half day) -----------------------------------
@pytest.fixture(scope="module")
def xsto():
    return E.Sessions.xsto(start="2019-01-01", end="2020-12-31")


@pytest.mark.parametrize(
    "stamp, timing, entry_date",
    [
        ("2019-04-17 09:00:00", "intraday", "2019-04-17"),  # at the open
        ("2019-04-17 17:19:59", "intraday", "2019-04-17"),
        ("2019-04-17 17:20:00", "ooh", "2019-04-18"),  # last 10 min
        ("2019-04-17 08:59:59", "ooh", "2019-04-17"),  # before the open
        ("2019-04-18 12:49:59", "intraday", "2019-04-18"),  # half day, close 13:00
        ("2019-04-18 12:50:00", "ooh", "2019-04-23"),  # Easter: next is Tuesday
        ("2019-04-18 14:00:00", "ooh", "2019-04-23"),
        ("2019-04-20 11:00:00", "ooh", "2019-04-23"),  # Saturday
        ("2019-04-22 08:00:00", "ooh", "2019-04-23"),  # Easter Monday (holiday)
    ],
)
def test_classify_timing(xsto, stamp, timing, entry_date):
    out = E.classify_timing(pd.Series([_ts(stamp)]), xsto).iloc[0]
    assert out["timing"] == timing
    assert xsto.dates[out["entry_idx"]] == pd.Timestamp(entry_date)
    if timing == "intraday":
        assert out["t0"] == out["entry_idx"]
    else:
        assert out["t0"] == -1


def test_cooldown_counts_untraded_and_chains():
    ev = pd.DataFrame(
        {
            "isin": ["A", "A", "A", "A", "B"],
            "published_at": pd.to_datetime(
                ["2024-01-01", "2024-01-02", "2024-01-05", "2024-03-01", "2024-01-02"]
            ),
            "entry_idx": [10, 15, 18, 40, 15],
        }
    )
    keep = E.apply_cooldown(ev, n=5)
    # 15-10=5 -> dropped; 18-15=3 -> dropped (earlier event counts though untraded)
    assert keep.tolist() == [True, False, False, True, True]


# --- prices: raw close, universe, guards --------------------------------------------------
def _sched(days: list[str]) -> E.Sessions:
    d = pd.DatetimeIndex(pd.to_datetime(days))
    opens = (d + pd.Timedelta(hours=9)).tz_localize(TZ)
    closes = (d + pd.Timedelta(hours=17, minutes=30)).tz_localize(TZ)
    return E.Sessions(d, pd.DatetimeIndex(opens), pd.DatetimeIndex(closes))


def test_raw_close_unsplits():
    d = pd.DataFrame(
        {"Close": [10.0, 10.0, 10.0, 10.0], "Stock Splits": [0.0, 4.0, 0.0, 0.2]},
        index=pd.date_range("2024-01-01", periods=4),
    )
    rc = E.raw_close(d)
    # before the 4:1 split and the 1:5 reverse split: x4 x0.2
    assert rc.tolist() == pytest.approx([8.0, 2.0, 2.0, 10.0])


def _daily(n=30, close=50.0, vol=300_000.0, start="2024-01-01"):
    idx = pd.bdate_range(start, periods=n)
    d = pd.DataFrame(
        {
            "Open": close,
            "Close": close,
            "Adj Close": close,
            "Volume": vol,
            "Stock Splits": 0.0,
        },
        index=idx,
    )
    return P.prepare_daily(d)


def test_pre_event_stats_and_universe():
    d = _daily(n=30)
    ses = _sched([x.strftime("%Y-%m-%d") for x in d.index])
    pub = d.index[25]
    d.loc[d.index[24], "Volume"] = 0.0  # zero volume counts as turnover 0
    d = d.drop(d.index[20])  # a missing bar is invalid
    st = E.pre_event_stats(d, pub, ses)
    assert st["n_valid"] == 19
    assert st["median_turnover"] == pytest.approx(15e6)
    assert st["last_raw_close"] == pytest.approx(50.0)
    assert E.in_universe(st)
    assert not E.in_universe({**st, "median_turnover": 9.9e6})
    assert not E.in_universe({**st, "last_raw_close": 1.9})
    assert not E.in_universe({**st, "n_valid": 14})


def test_pre_event_stats_strictly_before_publication():
    d = _daily(n=30)
    ses = _sched([x.strftime("%Y-%m-%d") for x in d.index])
    d.loc[d.index[25], "Close"] = 999.0  # publication day must not be used
    st = E.pre_event_stats(P.prepare_daily(d), d.index[25], ses)
    assert st["last_raw_close"] == pytest.approx(50.0)


def test_price_guard():
    assert E.price_guard_ok(100.0, 60.0)
    assert not E.price_guard_ok(100.0, 40.0)  # ratio 2.5
    assert not E.price_guard_ok(10.0, 25.0)  # ratio 0.4
    assert not E.price_guard_ok(np.nan, 25.0)


def test_adjustment_artifact():
    d = _daily(n=10)
    d["Adj Close"] = d["Close"]
    d.loc[d.index[5] :, "Adj Close"] = 80.0  # adj jumps, raw flat
    assert E.adjustment_artifact(d, d.index[3], d.index[7])
    assert not E.adjustment_artifact(d, d.index[6], d.index[9])
    # a real move in both raw and adjusted is not an artifact
    d2 = _daily(n=10)
    d2.loc[d2.index[5] :, ["Close", "Adj Close"]] = 80.0
    d2 = P.prepare_daily(d2)
    assert not E.adjustment_artifact(d2, d2.index[0], d2.index[9])


# --- costs ------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "turn, s",
    [(250e6, 10), (200e6, 10), (100e6, 25), (50e6, 25), (20e6, 50), (5e6, 125)],
)
def test_spread_buckets(turn, s):
    assert S.spread_bps(turn) == s


def test_round_trip_cost():
    assert S.round_trip_cost(100e6) == pytest.approx((5 + 25 + 5 + 25) / 1e4)
    assert S.round_trip_cost(100e6, p3=True) == pytest.approx((5 + 37.5 + 5 + 25) / 1e4)
    assert S.round_trip_cost(20e6, mult=2.0) == pytest.approx(2 * 110 / 1e4)
    assert np.isnan(S.round_trip_cost(1e6))


# --- returns ----------------------------------------------------------------------------------
def _trade_frame():
    idx = pd.bdate_range("2024-03-01", periods=12)
    close = np.array(
        [100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111], float
    )
    # dividend of 2 with ex-date index 6: adj factor < 1 before it
    factor = np.where(np.arange(12) < 6, 0.98, 1.0)
    d = pd.DataFrame(
        {
            "Open": close - 0.5,
            "Close": close,
            "Adj Close": close * factor,
            "Volume": 1e5,
            "Stock Splits": 0.0,
        },
        index=idx,
    )
    return P.prepare_daily(d), _sched([x.strftime("%Y-%m-%d") for x in idx])


def test_stock_trade_open_and_close_with_adjustment():
    d, ses = _trade_frame()
    t = S.stock_trade(d, ses, 2, 6, "open")
    assert t["ok"] and not t["early_end"]
    # entry 101.5 x 0.98 (dividend-adjusted basis), exit Adj Close day 6 = 106
    assert t["ret"] == pytest.approx(106 / (101.5 * 0.98) - 1)
    t2 = S.stock_trade(d, ses, 2, 7, "close")
    assert t2["ret"] == pytest.approx(107 / (102 * 0.98) - 1)
    t3 = S.stock_trade(d, ses, 2, 2, "open")  # one-day hold: open -> close
    assert t3["ret"] == pytest.approx(102 / 101.5 - 1)


def test_stock_trade_early_end_and_missing_entry():
    d, ses = _trade_frame()
    short = d.iloc[:9]
    t = S.stock_trade(short, ses, 5, 10, "close")
    assert t["ok"] and t["early_end"] and t["exit_date"] == d.index[8]
    no_vol = d.copy()
    no_vol.loc[d.index[2], "Volume"] = 0
    assert S.stock_trade(no_vol, ses, 2, 6, "open")["reason"] == "no_volume_entry"
    assert (
        S.stock_trade(d.drop(d.index[2]), ses, 2, 6, "open")["reason"] == "no_entry_bar"
    )


def test_index_return_prev_close_fallback():
    idx = pd.DataFrame(
        {"Open": [100.0, 100.0, 103.0], "Close": [100.0, 102.0, 104.0]},
        index=pd.bdate_range("2024-03-01", periods=3),
    )
    e, x = idx.index[1], idx.index[2]
    assert S.index_return(idx, e, x, "open", False) == pytest.approx(0.04)
    assert S.index_return(idx, e, x, "open", True) == pytest.approx(0.04)
    assert S.index_return(idx, e, x, "close", False) == pytest.approx(104 / 102 - 1)
    e2 = idx.index[2]
    assert S.index_return(idx, e2, x, "open", True) == pytest.approx(104 / 102 - 1)


def test_p3_entry_bar_after_pub_plus_5():
    h = pd.DataFrame(
        {"Open": [10.0, 11.0, 12.0]},
        index=pd.DatetimeIndex(
            [_ts("2024-03-01 09:00"), _ts("2024-03-01 10:00"), _ts("2024-03-01 17:00")]
        ),
    )
    close = _ts("2024-03-01 17:30")
    assert S.p3_entry_bar(h, _ts("2024-03-01 09:55:00"), close) == (h.index[1], 11.0)
    assert S.p3_entry_bar(h, _ts("2024-03-01 09:55:01"), close) == (h.index[2], 12.0)
    assert S.p3_entry_bar(h, _ts("2024-03-01 17:10:00"), close)[0] is None


# --- statistics --------------------------------------------------------------------------------
def test_holm():
    adj = S.holm([0.01, 0.04, 0.03])
    assert adj == pytest.approx([0.03, 0.06, 0.06])
    assert np.isnan(S.holm([0.01, np.nan])[1])


def test_clustered_t_and_bootstrap():
    rng = np.random.default_rng(1)
    x = rng.normal(0.01, 0.02, 400)
    g = np.repeat(np.arange(100), 4)
    ct = S.clustered_t(x, g)
    assert ct["G"] == 100 and ct["p"] < 0.001
    lo, hi = S.block_bootstrap_ci(x, g, n_boot=2000, seed=3)
    assert lo < x.mean() < hi
    # perfectly correlated clusters: clustered SE ~ sqrt(4) x iid SE
    y = np.repeat(rng.normal(0, 1, 100), 4)
    se_iid = y.std(ddof=1) / np.sqrt(len(y))
    assert S.clustered_t(y, g)["se"] == pytest.approx(2 * se_iid, rel=0.1)


def test_week_groups():
    w = S.week_groups(pd.to_datetime(["2024-01-01", "2024-01-07", "2024-01-08"]))
    assert w[0] == w[1] != w[2]


# --- mapping helpers ---------------------------------------------------------------------------
def test_yahoo_candidates():
    assert P.yahoo_candidates("VOLVB") == ["VOLVB.ST", "VOLV-B.ST"]
    assert P.yahoo_candidates("SAAB B") == ["SAAB-B.ST"]
    assert P.yahoo_candidates("FREEM") == ["FREEM.ST"]


def test_figi_home_tickers_fallback():
    recs = [
        {"ticker": "INVEB", "exchCode": "EO", "marketSector": "Equity"},
        {"ticker": "INVEBEUR", "exchCode": "EO", "marketSector": "Equity"},
        {"ticker": "IVSBF", "exchCode": "US", "marketSector": "Equity"},
    ]
    assert P.figi_home_tickers(recs) == (["INVEB"], "composite")
    recs.append({"ticker": "INVEB", "exchCode": "SS", "marketSector": "Equity"})
    assert P.figi_home_tickers(recs) == (["INVEB"], "SS")
    assert P.figi_home_tickers([]) == ([], "none")


def test_name_score():
    assert P.name_score("AB Volvo (publ)", "Volvo, AB ser. B") == 1.0
    assert P.name_score("Investor AB", "INVESTOR AB-B SHS") >= 0.9
    assert P.name_score("Exempel AB", "Helt Annat Bolag") < 0.5


def test_share_class():
    assert P.share_class("Atlas Copco AB ser. A") == "A"
    assert P.share_class("SLOTT B") == "B"
    assert P.share_class("Haldex AB") is None
    assert P.share_class(None) is None


def test_successor_isins_same_lei_and_class():
    reg = pd.DataFrame(
        {
            "isin": ["OLD1", "NEW1", "NEW1", "NEWB", "OTHER"],
            "lei": ["L1", "L1", "L1", "L1", "L2"],
            "instrument_name": [
                "Exempel AB ser. A",
                "Exempel A",
                "Exempel AB ser. A",
                "Exempel AB ser. B",
                "Exempel AB ser. A",
            ],
            "is_share": True,
        }
    )
    assert P.successor_isins(reg, "OLD1") == ["NEW1"]
    assert P.successor_isins(reg, "MISSING") == []

"""Signal engine: roles, point-in-time clusters, filters, entry timing, replay."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

from src.live.config import StrategyConfig, UniverseConfig
from src.live.form4 import ReportingOwner, parse_form4_xml
from src.live.market_calendar import MarketCalendar
from src.live.market_data import DailyBar, UniverseStats, universe_stats
from src.live.signal import (
    SignalContext,
    classify_roles,
    count_cluster,
    evaluate,
    event_from_filing,
    plan_entry,
    replay_events,
)
from tests.live.fakes import et, make_filing


def _upd(cfg, **kw):
    return cfg.model_copy(update=kw)


CAL = MarketCalendar(start=date(2025, 1, 1), end=date(2027, 12, 31))
FIX = Path(__file__).parent / "fixtures" / "edgar"


def _owner(title: str, officer: bool = True, director: bool = False) -> ReportingOwner:
    return ReportingOwner("1", "X", officer, director, False, False, title)


def test_classify_roles():
    assert {"CEO", "OFFICER"} <= classify_roles(_owner("President and CEO"))
    assert "PRES" in classify_roles(_owner("President and CEO"))
    assert "CFO" in classify_roles(_owner("EVP, Chief Financial Officer"))
    assert "PRES" not in classify_roles(_owner("Senior Vice President"))
    assert "CEO" not in classify_roles(_owner("SVP and Secretary"))
    assert classify_roles(_owner("", officer=False, director=True)) == {"DIR"}


def test_event_from_real_fixture_ceo_purchase():
    xml = (FIX / "form4_owls_ceo_purchase.xml").read_bytes()
    f = parse_form4_xml(xml, "0000000000-26-000001", et(2026, 12, 3, 6, 33, 30))
    ev = event_from_filing(f)
    assert ev is not None and ev.ticker == "OWLS"
    assert "CEO" in ev.roles and ev.value and ev.value > 0
    assert ev.is_10b5_1 is False


def test_event_none_for_sales_and_awards():
    xml = (FIX / "form4_keys_sale_gift.xml").read_bytes()
    assert event_from_filing(parse_form4_xml(xml, "x", et(2026, 12, 3, 9))) is None
    assert event_from_filing(make_filing("a", et(2026, 12, 1, 10), code="S")) is None


def test_cluster_is_point_in_time():
    t0 = et(2026, 12, 1, 10)
    a = event_from_filing(make_filing("0001-26-000001", t0, owner_cik="1"))
    b = event_from_filing(
        make_filing("0001-26-000002", t0 + timedelta(days=3), owner_cik="2")
    )
    c_late = event_from_filing(
        make_filing("0001-26-000003", t0 + timedelta(days=5), owner_cik="3")
    )
    old = event_from_filing(
        make_filing("0001-26-000004", t0 - timedelta(days=31), owner_cik="4")
    )
    same_owner = event_from_filing(
        make_filing("0001-26-000005", t0 + timedelta(days=1), owner_cik="1")
    )
    other_issuer = event_from_filing(
        make_filing(
            "0001-26-000006", t0 + timedelta(days=1), owner_cik="7", issuer_cik="555"
        )
    )
    hist = [a, c_late, old, same_owner, other_issuer]
    # b sees a (and a's repeat) but NOT the later c, the >30d-old one, or other issuers
    assert count_cluster(b, hist, 30) == 2
    assert count_cluster(a, [], 30) == 1


def _ctx(**kw) -> SignalContext:
    base = dict(
        cluster_count=2,
        stats=UniverseStats(50.0, 10e6, 20),
        trading_days_since_last_entry=None,
        already_held=False,
    )
    base.update(kw)
    return SignalContext(**base)


def test_evaluate_filters():
    cfg = StrategyConfig()
    ev = event_from_filing(make_filing("0001-26-000001", et(2026, 12, 1, 10)))
    assert evaluate(ev, _ctx(), cfg) == (True, ())
    assert "cluster:1<2" in evaluate(ev, _ctx(cluster_count=1), cfg)[1]
    assert any(
        r.startswith("price")
        for r in evaluate(ev, _ctx(stats=UniverseStats(5.0, 10e6, 20)), cfg)[1]
    )
    assert any(
        r.startswith("adv")
        for r in evaluate(ev, _ctx(stats=UniverseStats(50.0, 1e6, 20)), cfg)[1]
    )
    assert "cooldown:3d" in evaluate(ev, _ctx(trading_days_since_last_entry=3), cfg)[1]
    assert evaluate(ev, _ctx(trading_days_since_last_entry=5), cfg)[0]
    assert "already_held" in evaluate(ev, _ctx(already_held=True), cfg)[1]
    director = event_from_filing(
        make_filing("0001-26-000002", et(2026, 12, 1, 10), title="", is_director=True)
    )
    assert any(r.startswith("role") for r in evaluate(director, _ctx(), cfg)[1])
    plan = event_from_filing(
        make_filing(
            "0001-26-000003",
            et(2026, 12, 1, 10),
            footnote="Purchased under a Rule 10b5-1 plan",
        )
    )
    assert "10b5_1" in evaluate(plan, _ctx(), cfg)[1]
    assert evaluate(plan, _ctx(), _upd(cfg, exclude_10b5_1=False))[0]
    small = _upd(cfg, min_transaction_value=1_000_000)
    assert any(r.startswith("value") for r in evaluate(ev, _ctx(), small)[1])


def test_universe_stats_median_and_lookback():
    bars = [
        DailyBar(date(2026, 11, i), 10, 10, 10, 10.0 + i, 1000) for i in range(1, 26)
    ]
    s = universe_stats(bars, 20)
    assert s.n_bars == 20 and s.last_close == 35.0
    # closes 16..35 -> median of an even count = (25 + 26) / 2
    assert s.median_dollar_volume == 25_500.0


def test_plan_entry_immediate_rth_ext_and_stale():
    cfg = StrategyConfig()
    acc = et(2026, 12, 1, 11, 0)
    plan, skip = plan_entry(acc, acc + timedelta(seconds=40), cfg, CAL, 120)
    assert skip is None and plan.session == "rth"
    _, skip = plan_entry(acc, acc + timedelta(minutes=31), cfg, CAL, 120)
    assert skip == "stale"
    # after hours, ext disabled -> next open
    ah = et(2026, 12, 1, 17, 0)
    plan, _ = plan_entry(ah, ah + timedelta(seconds=40), cfg, CAL, 120)
    assert plan.session == "next_open" and plan.not_before == et(2026, 12, 2, 9, 30)
    # ext allowed -> trade now in post-market
    plan, _ = plan_entry(
        ah, ah + timedelta(seconds=40), _upd(cfg, allow_extended_hours=True), CAL, 120
    )
    assert plan.session == "ext"
    # evening filing before Thanksgiving -> Friday half-day open
    plan, _ = plan_entry(et(2026, 11, 25, 21), et(2026, 11, 25, 21, 1), cfg, CAL, 120)
    assert plan.not_before == et(2026, 11, 27, 9, 30)


def test_plan_entry_next_open_mode():
    cfg = _upd(StrategyConfig(), entry_mode="next_open")
    acc = et(2026, 12, 1, 11, 0)
    plan, _ = plan_entry(acc, acc + timedelta(seconds=30), cfg, CAL, 120)
    assert plan.session == "next_open" and plan.not_before == et(2026, 12, 2, 9, 30)
    pre = et(2026, 12, 1, 7, 0)
    plan, _ = plan_entry(pre, pre, cfg, CAL, 120)
    assert plan.not_before == et(2026, 12, 1, 9, 30)


def test_replay_parity_cluster_and_cooldown():
    cfg = _upd(
        StrategyConfig(),
        universe=UniverseConfig(min_price=0, min_median_dollar_volume=0),
    )
    t0 = et(2026, 12, 1, 10)
    events = [
        event_from_filing(
            make_filing("0001-26-000001", t0, owner_cik="1")
        ),  # cluster 1
        event_from_filing(
            make_filing("0001-26-000002", t0 + timedelta(hours=1), owner_cik="2")
        ),  # cluster 2 -> enter
        event_from_filing(
            make_filing("0001-26-000003", t0 + timedelta(hours=2), owner_cik="3")
        ),  # cooldown
    ]
    bars = [
        DailyBar(date(2026, 11, 1) + timedelta(days=i), 1, 1, 1, 50, 1e6)
        for i in range(30)  # through Mon 2026-11-30, the session before
    ]
    decisions = replay_events(
        list(reversed(events)),
        lambda s, d, n: bars,
        cfg,
        CAL,
        latency=timedelta(seconds=45),
    )
    assert [d.accepted for d in decisions] == [False, True, False]
    assert decisions[0].reasons == ("cluster:1<2",)
    assert decisions[2].reasons[0].startswith("cooldown")

"""Pre-registered forward test (docs/PREREGISTRATION.md): config pins and the
live behaviours the spec requires."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import pytest

from src.live.config import load_config
from src.live.execution import client_order_id
from src.live.form4 import parse_form4_xml
from src.live.market_data import DailyBar, universe_stats
from src.live.signal import (
    acceptance_session,
    cooldown_gap,
    event_from_filing,
    is_cooldown_anchor,
    plan_entry,
    replay_events,
)
from tests.live.fakes import et, make_filing, snapshot_result
from tests.live.test_trading_flow import CAL, make_env

ACC1 = "0001234567-26-000001"
ACC2 = "0001234567-26-000002"
ACC3 = "0001234567-26-000003"
CFG = load_config(Path("config/live.yaml"), env={})


# ------------------------------------------------------------------ pins
def test_live_yaml_matches_preregistration():
    s, r, x = CFG.strategy, CFG.risk, CFG.execution
    assert CFG.paper is True
    assert sorted(s.roles) == ["CEO", "CFO"]
    assert s.min_cluster_insiders == 1  # no cluster requirement
    assert s.exclude_10b5_1 is False  # no 10b5-1 exclusion
    assert s.min_transaction_value == 10_000
    u = s.universe
    assert (u.min_price, u.min_median_dollar_volume, u.adv_lookback_days) == (
        10.0,
        5_000_000,
        20,
    )
    assert u.require_prior_session_bar and u.min_valid_bars == 15
    assert s.entry_mode == "on_detection" and s.last_acceptance_before_close_min == 10
    assert not s.allow_extended_hours
    assert (s.cooldown_days, s.hold_days) == (5, 5)
    assert (s.take_profit, s.stop_loss) == (0.05, -0.05)
    assert x.exit_protection == "oco_after_fill"  # priced from the actual fill
    assert (x.limit_buffer_bps, x.max_buffer_bps) == (10, 50)
    assert (x.cancel_unfilled_after_min, x.cancel_anchor) == (10, "acceptance")
    assert (r.per_name_pct, r.max_gross_exposure, r.max_positions) == (0.10, 1.0, 10)


# ------------------------------------------------------------------ session
@pytest.mark.parametrize(
    "t,label",
    [
        (et(2026, 12, 1, 9, 29, 59), "pre"),
        (et(2026, 12, 1, 9, 30, 0), "rth"),
        (et(2026, 12, 1, 15, 49, 59), "rth"),
        (et(2026, 12, 1, 15, 50, 0), "rth_late"),
        (et(2026, 12, 1, 16, 0, 0), "ah"),
        (et(2026, 11, 27, 12, 49, 59), "rth"),  # day after Thanksgiving: 13:00
        (et(2026, 11, 27, 12, 50, 0), "rth_late"),
        (et(2026, 11, 27, 13, 5, 0), "ah"),
        (et(2026, 11, 26, 11, 0, 0), "nontrading"),  # Thanksgiving
        (et(2026, 11, 28, 11, 0, 0), "nontrading"),  # Saturday
    ],
)
def test_acceptance_session_calendar_aware(t, label):
    assert acceptance_session(t, CAL, 10) == label


def test_on_detection_plan_window_and_skips():
    s, w = CFG.strategy, timedelta(minutes=10)
    acc = et(2026, 12, 1, 11, 0)
    plan, skip = plan_entry(acc, acc + timedelta(seconds=50), s, CAL, 120, w)
    assert skip is None and plan.session == "rth" and plan.deadline == acc + w
    assert plan_entry(acc, acc + w, s, CAL, 120, w) == (None, "stale")
    ah = et(2026, 12, 1, 17, 0)
    assert plan_entry(ah, ah, s, CAL, 120, w) == (None, "session:ah")
    pre = et(2026, 12, 1, 8, 0)
    assert plan_entry(pre, et(2026, 12, 1, 9, 31), s, CAL, 120, w) == (
        None,
        "session:pre",
    )


# ------------------------------------------------------------------ universe
def _bars(days, close=20.0, vol=1e6, vwap=None):
    return [DailyBar(d, close, close, close, close, vol, vwap) for d in days]


def test_universe_session_aligned_like_research():
    acc_day = date(2026, 12, 1)
    sess = CAL.sessions_before(acc_day, 20)
    assert sess[-1] == date(2026, 11, 30) and len(sess) == 20
    ok = universe_stats(_bars(sess), 20, sessions=sess, min_valid=15, require_last=True)
    assert ok is not None and ok.last_close == 20.0 and ok.n_bars == 20
    # no bar on the session right before the acceptance date -> not in universe
    assert (
        universe_stats(
            _bars(sess[:-1]), 20, sessions=sess, min_valid=15, require_last=True
        )
        is None
    )
    # fewer than 15 of the 20 sessions traded -> not in universe
    assert (
        universe_stats(
            _bars(sess[-14:]), 20, sessions=sess, min_valid=15, require_last=True
        )
        is None
    )
    # bars outside the window (older) are ignored, not back-filled
    old = _bars([date(2026, 10, 1)], close=1.0, vol=1.0)
    s2 = universe_stats(old + _bars(sess), 20, sessions=sess, min_valid=15)
    assert s2.n_bars == 20
    # $-volume basis: close (spec text) vs VWAP (research build)
    b = _bars(sess, close=20.0, vol=1e5, vwap=30.0)
    assert universe_stats(b, 20, sessions=sess).median_dollar_volume == 2e6
    assert (
        universe_stats(b, 20, sessions=sess, price="vwap").median_dollar_volume == 3e6
    )


# ------------------------------------------------------------------ parser
def _xml(ticker="ACME", ad="A", titles=("Chief Executive Officer",)):
    owners = "".join(
        f"""<reportingOwner><reportingOwnerId><rptOwnerCik>{100 + i}</rptOwnerCik>
        <rptOwnerName>Owner {i}</rptOwnerName></reportingOwnerId>
        <reportingOwnerRelationship><isOfficer>{int(bool(t))}</isOfficer>
        <isDirector>{int(not t)}</isDirector><officerTitle>{t}</officerTitle>
        </reportingOwnerRelationship></reportingOwner>"""
        for i, t in enumerate(titles)
    )
    return f"""<?xml version="1.0"?><ownershipDocument><documentType>4</documentType>
    <issuer><issuerCik>0000001000</issuerCik><issuerName>Acme</issuerName>
    <issuerTradingSymbol>{ticker}</issuerTradingSymbol></issuer>{owners}
    <nonDerivativeTable><nonDerivativeTransaction>
    <securityTitle><value>Common</value></securityTitle>
    <transactionDate><value>2026-12-01</value></transactionDate>
    <transactionCoding><transactionCode>P</transactionCode></transactionCoding>
    <transactionAmounts><transactionShares><value>1,000</value></transactionShares>
    <transactionPricePerShare><value>12.5</value></transactionPricePerShare>
    <transactionAcquiredDisposedCode><value>{ad}</value></transactionAcquiredDisposedCode>
    </transactionAmounts></nonDerivativeTransaction></nonDerivativeTable>
    </ownershipDocument>""".encode()


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("GEF, GEF-B", "GEF"),
        ("HEI, HEI.A", "HEI"),
        ("brk-b", "BRK.B"),
        ("NONE", ""),
        ("N/A", ""),
        (" abc ", "ABC"),
    ],
)
def test_ticker_normalisation(raw, expected):
    assert parse_form4_xml(_xml(ticker=raw), "a").ticker == expected


def test_code_p_counts_even_with_disposed_box():
    f = parse_form4_xml(_xml(ad="D"), "a", et(2026, 12, 1, 11))
    assert len(f.purchases()) == 1 and f.purchase_value == 12_500


def test_role_uses_primary_owner_title_like_openinsider():
    f = parse_form4_xml(
        _xml(titles=("", "Chief Executive Officer")), "a", et(2026, 12, 1, 11)
    )
    ev = event_from_filing(f)
    assert "CEO" not in ev.roles and ev.owner_key == "100"
    f2 = parse_form4_xml(
        _xml(titles=("President &amp; CEO", "")), "a", et(2026, 12, 1, 11)
    )
    assert "CEO" in event_from_filing(f2).roles
    f3 = parse_form4_xml(_xml(titles=("Co-CEO",)), "a", et(2026, 12, 1, 11))
    assert "CEO" in event_from_filing(f3).roles


# ------------------------------------------------------------------ cooldown
def test_cooldown_gap_maps_nontrading_days_forward():
    # Saturday anchor counts as the following Monday (research td_idx)
    assert cooldown_gap(CAL, et(2026, 11, 28, 10), et(2026, 11, 30, 10)) == 0
    assert cooldown_gap(CAL, et(2026, 11, 30, 17), et(2026, 12, 7, 10)) == 5
    assert cooldown_gap(CAL, et(2026, 11, 30, 17), et(2026, 12, 4, 10)) == 4


def test_cooldown_anchor_reason_classes():
    assert is_cooldown_anchor(())
    assert is_cooldown_anchor(("session:ah",)) and is_cooldown_anchor(("stale",))
    assert is_cooldown_anchor(("already_held",)) and is_cooldown_anchor(("gate:kill",))
    assert not is_cooldown_anchor(("cooldown:2d",))
    assert not is_cooldown_anchor(("role:DIR",)) and not is_cooldown_anchor(("adv:1",))


def test_replay_ah_filing_blocks_next_rth_and_blocked_do_not_extend():
    s = CFG.strategy
    sess = CAL.sessions_before(date(2026, 12, 31), 60)
    bars = _bars(sess, close=50.0, vol=1e6)

    def bars_fn(sym, d, n):
        return [b for b in bars if b.day < d]

    evs = [
        event_from_filing(make_filing(ACC1, et(2026, 12, 1, 17, 0))),  # AH: anchor
        event_from_filing(make_filing(ACC2, et(2026, 12, 7, 11, 0))),  # +4 td: blocked
        event_from_filing(make_filing(ACC3, et(2026, 12, 8, 11, 0))),  # +5 td: trades
    ]
    out = replay_events(
        evs, bars_fn, s, CAL, timedelta(minutes=1), timedelta(minutes=10)
    )
    assert [d.reasons for d in out] == [("session:ah",), ("cooldown:4d",), ()]
    assert [d.cooldown_anchor for d in out] == [True, False, True]


# ------------------------------------------------------------------ daemon flow
def test_daemon_prereg_entry_fill_priced_oco_and_acceptance_cancel(tmp_path):
    t = et(2026, 12, 1, 11, 0)
    env = make_env(tmp_path, t, CFG)
    env.md.liquid("ACME")
    assert env.daemon.startup()
    # no cluster partner needed; detected 40 s after acceptance
    env.poller.queue.append(snapshot_result(make_filing(ACC1, t), ACC1))
    env.clock.advance(seconds=40)
    env.daemon.tick()
    coid = client_order_id(ACC1, "entry")
    req = env.broker.submitted[0]
    assert req.client_order_id == coid
    assert req.limit_price == round(50.02 * 1.001, 2)  # ask + 10 bps
    assert req.qty == int(100_000 * 0.10 // req.limit_price)  # 10% of equity
    sig = env.store.get_signal(ACC1)
    assert sig.deadline == t + timedelta(minutes=10)
    assert sig.cooldown_anchor_at == t
    # fill BELOW the limit: OCO is priced off the actual fill, not the limit
    env.broker.fill(coid, 49.90)
    env.clock.advance(seconds=20)
    env.daemon.tick()
    oco = env.broker.submitted[-1]
    assert oco.order_class == "oco"
    assert (oco.take_profit_price, oco.stop_loss_price) == (
        round(49.90 * 1.05, 2),
        round(49.90 * 0.95, 2),
    )


def test_cancel_clock_starts_at_acceptance_not_submission(tmp_path):
    t = et(2026, 12, 1, 11, 0)
    env = make_env(tmp_path, t, CFG)
    env.md.liquid("ACME")
    env.daemon.startup()
    env.poller.queue.append(snapshot_result(make_filing(ACC1, t), ACC1))
    env.clock.advance(minutes=6)  # late detection: submitted at 11:06
    env.daemon.tick()
    coid = client_order_id(ACC1, "entry")
    assert env.broker.submitted and env.broker.submitted[0].client_order_id == coid
    env.clock.set(et(2026, 12, 1, 11, 9, 50))
    env.daemon.tick()
    assert env.broker.get_order_by_client_id(coid).status != "canceled"
    env.clock.set(et(2026, 12, 1, 11, 10, 20))  # acceptance + 10 min (sub + 4)
    env.daemon.tick()
    assert env.broker.get_order_by_client_id(coid).status == "canceled"


def test_detection_after_window_and_after_hours_are_skipped_with_reason(tmp_path):
    t = et(2026, 12, 1, 11, 0)
    env = make_env(tmp_path, t, CFG)
    env.md.liquid("ACME")
    env.md.liquid("BETA")
    env.daemon.startup()
    env.clock.set(t + timedelta(minutes=10, seconds=5))
    env.poller.queue.append(snapshot_result(make_filing(ACC1, t), ACC1))
    env.daemon.tick()
    assert env.store.get_signal(ACC1).reasons == ("stale",)
    ah = et(2026, 12, 1, 16, 30)
    env.clock.set(ah + timedelta(seconds=30))
    env.poller.queue.append(
        snapshot_result(make_filing(ACC2, ah, ticker="BETA", issuer_cik="2"), ACC2)
    )
    env.daemon.tick()
    sig = env.store.get_signal(ACC2)
    assert sig.status == "skipped" and sig.reasons == ("session:ah",)
    assert sig.cooldown_anchor_at == ah  # still blocks the issuer for 5 sessions
    nxt = et(2026, 12, 2, 10, 0)
    env.clock.set(nxt + timedelta(seconds=30))
    env.poller.queue.append(
        snapshot_result(make_filing(ACC3, nxt, ticker="BETA", issuer_cik="2"), ACC3)
    )
    env.daemon.tick()
    assert env.store.get_signal(ACC3).reasons[0].startswith("cooldown:1d")
    assert not any(r.symbol == "BETA" for r in env.broker.submitted)

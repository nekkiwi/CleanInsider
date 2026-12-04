"""Data-quality monitoring: detection latency, missed-filing audit, SIP fill
check (src/live/latency.py, coverage.py, fill_audit.py). None of it may change
a trading decision."""

from __future__ import annotations

from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

from src.live.config import LiveConfig, load_config
from src.live.coverage import CoverageAuditor, coverage_lines, coverage_snapshot
from src.live.edgar_feed import (
    EdgarHTTPError,
    EdgarPoller,
    daily_index_url,
    filing_index_url,
    parse_daily_form4_index,
)
from src.live.fill_audit import FillAuditor, fill_audit_report
from src.live.latency import lag_stats, latency_report
from src.live.market_data import IntradayBar, Quote
from src.live.store import Store
from tests.live.fakes import (
    FakeClock,
    FakeMarketData,
    RecordingNotifier,
    et,
    make_filing,
    snapshot_result,
)
from tests.live.test_prereg import _xml
from tests.live.test_trading_flow import CAL, make_env

CFG = load_config(Path("config/live.yaml"), env={})  # the frozen variant A rule
DAY = date(2026, 12, 2)  # Wednesday
ACC_SEEN = "0001234567-26-000001"
ACC_AH = "0001234567-26-000002"
ACC_SALE = "0001234567-26-000003"
ACC_CEO = "0001234567-26-000004"
ACC_BROKEN = "0001234567-26-000005"


# --------------------------------------------------------------------------- #
# latency
# --------------------------------------------------------------------------- #
def test_lag_stats_nearest_rank():
    st = lag_stats([1, 2, 3, 4, 100])
    assert (st.n, st.median_s, st.p90_s, st.max_s) == (5, 3, 100, 100)
    assert lag_stats([]).n == 0 and lag_stats([]).text() == "n/a"


def test_daemon_records_detection_timestamps_and_keeps_first(tmp_path):
    t0 = et(2026, 12, 3, 10, 0)
    env = make_env(tmp_path, t0 + timedelta(seconds=40), CFG)
    env.md.liquid("ACME")
    acc = "0001234567-26-000010"
    res = replace(
        snapshot_result(make_filing(acc, t0), acc),
        seen_at=t0 + timedelta(seconds=20),
        fetched_at=t0 + timedelta(seconds=25),
    )
    env.poller.queue.append(res)
    env.daemon.poll_feed()
    (t,) = env.store.filing_timings(t0 - timedelta(hours=1), t0 + timedelta(hours=1))
    assert t.feed_seen_at == t0 + timedelta(seconds=20)
    assert t.fetched_at == t0 + timedelta(seconds=25)
    assert t.feed_updated == t0  # snapshot_result uses accepted_at as <updated>
    # a later re-record (e.g. decide retry) never overwrites the first sighting
    env.store.record_filing(
        acc, "parsed", feed_seen_at=t0 + timedelta(minutes=9), fetched_at=t0
    )
    (t,) = env.store.filing_timings(t0 - timedelta(hours=1), t0 + timedelta(hours=1))
    assert t.feed_seen_at == t0 + timedelta(seconds=20)

    rep = latency_report(
        env.store, CAL, t0 - timedelta(hours=1), t0 + timedelta(hours=1)
    )
    assert rep.n_window == 1 and rep.late_window == 0
    assert rep.detect_window.median_s == 20 and rep.fetch_window.median_s == 25
    assert rep.submit.n == 1  # the signal was entered: submit lag measured
    assert any("latency detect" in line for line in rep.lines())


def test_latency_counts_late_window_filings(tmp_path):
    store = Store(tmp_path / "l.db")
    t0 = et(2026, 12, 3, 11, 0)
    for i, lag in enumerate((30, 700)):  # second one parsed after 11:40 min
        store.record_filing(
            f"0001234567-26-00010{i}",
            "ignored",
            accepted_at=t0,
            feed_seen_at=t0 + timedelta(seconds=lag - 5),
            fetched_at=t0 + timedelta(seconds=lag),
        )
    store.record_filing(  # after hours: not in the entry window
        "0001234567-26-000199",
        "ignored",
        accepted_at=et(2026, 12, 3, 17, 0),
        feed_seen_at=et(2026, 12, 3, 17, 0, 10),
        fetched_at=et(2026, 12, 3, 17, 0, 12),
    )
    rep = latency_report(store, CAL, et(2026, 12, 3), et(2026, 12, 4))
    assert rep.n_filings == 3 and rep.n_window == 2 and rep.late_window == 1
    assert rep.worst[0]["fetch_lag_s"] == 700


def test_poller_stamps_seen_and_fetched_times():
    clock = FakeClock(et(2026, 12, 3, 10, 0, 5))

    class Client:
        def get(self, url):  # noqa: ANN001
            clock.advance(seconds=1)
            if "getcurrent" in url:
                return _atom(ACC_SEEN)
            if url.endswith("-index.htm"):
                return _index_html("2026-12-03 10:00:00")
            return _xml()

    (r,) = EdgarPoller(Client(), is_known=lambda a: False, now=clock.now).poll_once()
    assert r.filing is not None and r.error is None
    assert r.seen_at == et(2026, 12, 3, 10, 0, 6)  # right after the feed GET
    assert r.fetched_at == et(2026, 12, 3, 10, 0, 8)  # after index + XML


# --------------------------------------------------------------------------- #
# EDGAR daily index
# --------------------------------------------------------------------------- #
def _idx(rows: list[tuple[str, str, str]]) -> bytes:
    head = (
        "Description:           Daily Index of EDGAR Dissemination Feed by Form Type\n"
        "Last Data Received:    December 2, 2026\n\n"
        "Form Type   Company Name                                                  "
        "CIK         Date Filed  File Name\n" + "-" * 140 + "\n"
    )
    body = "".join(
        f"{form:<12}{'SOME COMPANY INC':<62}{cik:<12}20261202    "
        f"edgar/data/{cik}/{acc}.txt\n"
        for form, cik, acc in rows
    )
    return (head + body).encode("latin-1")


def test_parse_daily_index_keeps_original_form4_once():
    raw = _idx(
        [
            ("4", "1000", ACC_SEEN),
            ("4", "9001", ACC_SEEN),  # same filing under the reporting owner
            ("4/A", "1000", ACC_AH),
            ("40-F", "1000", ACC_SALE),
            ("424B2", "1000", ACC_CEO),
        ]
    )
    assert parse_daily_form4_index(raw.decode()) == {ACC_SEEN: "1000"}
    assert daily_index_url(date(2026, 12, 2)) == (
        "https://www.sec.gov/Archives/edgar/daily-index/2026/QTR4/form.20261202.idx"
    )
    assert filing_index_url("0000001000", ACC_SEEN) == (
        "https://www.sec.gov/Archives/edgar/data/1000/000123456726000001/"
        "0001234567-26-000001-index.htm"
    )


# --------------------------------------------------------------------------- #
# missed-filing audit
# --------------------------------------------------------------------------- #
def _index_html(accepted: str, xml: str = "form4.xml") -> bytes:
    return (
        f'<html><div class="infoHead">Accepted</div><div class="info">{accepted}</div>'
        f'<a href="/Archives/edgar/data/1000/x/xslF345X05/{xml}">html</a>'
        f'<a href="/Archives/edgar/data/1000/x/{xml}">{xml}</a></html>'
    ).encode()


def _atom(acc: str) -> bytes:
    folder = acc.replace("-", "")
    return f"""<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom">
    <entry><title>4 - ACME (0001000) (Issuer)</title>
    <link href="https://www.sec.gov/Archives/edgar/data/1000/{folder}/{acc}-index.htm"/>
    <summary>AccNo: {acc}</summary><updated>2026-12-03T10:00:00-05:00</updated>
    <category term="4"/><id>urn:x:accession-number={acc}</id></entry></feed>""".encode()


class FakeEdgar:
    def __init__(self, routes: dict[str, bytes | Exception]) -> None:
        self.routes = routes
        self.calls: list[str] = []

    def get(self, url: str) -> bytes:
        self.calls.append(url)
        item = self.routes.get(url)
        if item is None:
            raise EdgarHTTPError(url, 404, "not found")
        if isinstance(item, Exception):
            raise item
        return item


def _audit_env(tmp_path, now: datetime, routes: dict):
    store = Store(tmp_path / "c.db")
    store.record_filing(  # the daemon saw this one (and ran that day)
        ACC_SEEN,
        "ignored",
        accepted_at=et(2026, 12, 2, 10, 0),
        feed_seen_at=et(2026, 12, 2, 10, 0, 20),
        fetched_at=et(2026, 12, 2, 10, 0, 30),
        seen_at=et(2026, 12, 2, 10, 0, 30),
    )
    clock = FakeClock(now)
    md = FakeMarketData(clock)
    md.liquid("ACME")
    notifier = RecordingNotifier()
    client = FakeEdgar(routes)
    aud = CoverageAuditor(CFG, store, client, md, CAL, notifier, clock)
    return store, aud, client, notifier, clock


def _routes() -> dict:
    x = "https://www.sec.gov/Archives/edgar/data/1000/x/form4.xml"
    return {
        daily_index_url(DAY): _idx(
            [
                ("4", "1000", ACC_SEEN),
                ("4", "1000", ACC_AH),
                ("4", "1000", ACC_SALE),
                ("4", "1000", ACC_CEO),
                ("4", "1000", ACC_BROKEN),
            ]
        ),
        filing_index_url("1000", ACC_AH): _index_html("2026-12-02 17:30:00"),
        filing_index_url("1000", ACC_SALE): _index_html(
            "2026-12-02 11:00:00", "sale.xml"
        ),
        filing_index_url("1000", ACC_CEO): _index_html("2026-12-02 14:15:00"),
        # ACC_BROKEN: index page 404 -> unresolved
        x: _xml(),
        "https://www.sec.gov/Archives/edgar/data/1000/x/sale.xml": _xml(ad="D").replace(
            b"<transactionCode>P", b"<transactionCode>S"
        ),
    }


def test_coverage_audit_classifies_missed_filings(tmp_path):
    store, aud, client, notifier, clock = _audit_env(
        tmp_path, et(2026, 12, 3, 7, 0), _routes()
    )
    assert aud.pending_days(date(2026, 12, 3)) == [DAY]
    steps = 0
    while aud.step():
        steps += 1
        assert steps < 20
    status, s = store.coverage_day(DAY)
    assert status == "done"
    assert (s["index_form4"], s["seen"], s["missing"]) == (5, 1, 4)
    assert s["outside"] == {"ah": 1}
    assert s["window"] == {"not_purchase": 1, "purchase": 0, "qualifying": 1}
    assert s["unresolved"] == 1
    (q,) = [m for m in s["missed_window"] if m["cls"] == "qualifying"]
    assert q["ticker"] == "ACME" and q["accession"] == ACC_CEO
    assert s["seen_window"] == 1 and s["late_window"] == 0
    # the after-hours filing is classified from its index page alone (no XML)
    assert not any("sale" in c for c in client.calls[:2])
    assert notifier.titles() == [f"Missed 1 qualifying filing(s) on {DAY.isoformat()}"]
    # missed filings are NOT fed into the trading tables
    assert store.get_event(ACC_CEO) is None and store.get_signal(ACC_CEO) is None
    assert not store.has_filing(ACC_CEO)
    # done days are not audited again
    assert aud.pending_days(date(2026, 12, 3)) == [] and not aud.step()
    lines = coverage_lines(store, date(2026, 11, 1))
    assert "missed in entry window: 2 (qualifying 1)" in lines[0]
    (snap,) = coverage_snapshot(store, date(2026, 11, 1))
    assert snap["missed_qualifying"][0]["ticker"] == "ACME"


def test_coverage_audit_never_runs_in_regular_hours(tmp_path):
    _, aud, client, _, clock = _audit_env(tmp_path, et(2026, 12, 3, 11, 0), _routes())
    assert not aud.step() and client.calls == []
    clock.set(et(2026, 12, 3, 16, 30))
    assert aud.step() and client.calls == [daily_index_url(DAY)]


def test_coverage_audit_waits_for_unpublished_index_then_gives_up(tmp_path):
    store, aud, client, _, clock = _audit_env(tmp_path, et(2026, 12, 3, 7, 0), {})
    assert aud.step()  # 404: retry in 30 minutes
    assert store.coverage_day(DAY) is None
    assert not aud.step()  # backoff
    clock.advance(minutes=31)
    assert aud.step() and len(client.calls) == 2
    clock.set(et(2026, 12, 7, 7, 0))  # 5 days later (still in lookback): give up
    assert aud.step()
    assert store.coverage_day(DAY)[0] == "unavailable"
    assert any("unavailable" in x for x in coverage_lines(store, date(2026, 11, 1)))


def test_coverage_transient_error_keeps_item_and_resumes(tmp_path):
    routes = _routes()
    routes[filing_index_url("1000", ACC_AH)] = EdgarHTTPError("u", 503, "busy")
    store, aud, client, _, _ = _audit_env(tmp_path, et(2026, 12, 3, 7, 0), routes)
    aud.step()  # index
    aud.step()  # ACC_AH fails transiently, stays at the head
    st, s = store.coverage_day(DAY)
    assert st == "pending" and s["queue"][0][0] == ACC_AH
    routes[filing_index_url("1000", ACC_AH)] = _index_html("2026-12-02 17:30:00")
    while aud.step():
        pass
    assert store.coverage_day(DAY)[1]["outside"] == {"ah": 1}


def test_coverage_counts_seen_but_late(tmp_path):
    store, aud, _, _, _ = _audit_env(tmp_path, et(2026, 12, 3, 7, 0), _routes())
    store.record_filing(
        "0001234567-26-000077",
        "ignored",
        accepted_at=et(2026, 12, 2, 12, 0),
        feed_seen_at=et(2026, 12, 2, 12, 14),
        fetched_at=et(2026, 12, 2, 12, 14, 5),
    )
    while aud.step():
        pass
    s = store.coverage_day(DAY)[1]
    assert s["seen_window"] == 2 and s["late_window"] == 1


def test_daemon_runs_coverage_outside_rth_and_swallows_errors(tmp_path):
    env = make_env(tmp_path, et(2026, 12, 3, 7, 0))

    class Boom:
        calls = 0

        def step(self):
            Boom.calls += 1
            raise RuntimeError("index parser blew up")

    env.daemon.coverage = Boom()
    env.daemon.tick()  # must not raise, must not touch the breaker
    assert Boom.calls == 1
    assert not env.daemon.risk.breaker.is_open()
    env.clock.set(et(2026, 12, 3, 11, 0))
    env.daemon._last.pop("coverage", None)
    env.daemon.tick()
    assert Boom.calls == 1  # regular hours: skipped


# --------------------------------------------------------------------------- #
# SIP fill check
# --------------------------------------------------------------------------- #
def _q(t: datetime, bid: float, ask: float) -> Quote:
    return Quote(bid, ask, 100, 100, t)


def _bar(t: datetime, low: float, high: float) -> IntradayBar:
    return IntradayBar(t, low, high, low, high, 1000)


def _order(store: Store, coid: str, symbol: str, limit: float, t: datetime) -> None:
    store.insert_order_intent(
        coid,
        accession=None,
        symbol=symbol,
        side="buy",
        purpose="entry",
        qty=10,
        limit_price=limit,
        extended_hours=False,
        now=t,
    )
    store.update_order(coid, t, status="new", submitted_at=t)


def test_fill_audit_entries_and_exits(tmp_path):
    t = et(2026, 12, 3, 10, 2)
    clock = FakeClock(t + timedelta(minutes=30))
    md = FakeMarketData(clock)
    store = Store(tmp_path / "f.db")
    # filled entry: SIP ask 50.10 at submit and at fill, paper filled at 50.00
    _order(store, "e1", "AAA", 50.15, t)
    store.update_order(
        "e1", t + timedelta(seconds=3), status="filled", filled_qty=10,
        filled_avg_price=50.00, filled_at=t + timedelta(seconds=3),
    )  # fmt: skip
    md.sip["AAA"] = [_q(t - timedelta(seconds=1), 50.00, 50.10)]
    md.minute["AAA"] = [_bar(t.replace(second=0), 50.02, 50.30)]
    # unfilled entry whose limit the tape traded through
    _order(store, "e2", "BBB", 20.00, t)
    store.update_order("e2", t + timedelta(minutes=8), status="canceled")
    md.sip["BBB"] = [_q(t - timedelta(seconds=2), 20.01, 20.05)]
    md.minute["BBB"] = [_bar(t.replace(second=0) + timedelta(minutes=2), 19.98, 20.06)]
    # too recent to audit (free plan: SIP only >= 15 min old)
    _order(store, "e3", "CCC", 10.0, t + timedelta(minutes=20))
    store.update_order("e3", t + timedelta(minutes=21), status="canceled")
    # closed position: stop exit priced above the SIP bid (paper flatters)
    store.upsert_position(
        "e1", accession=None, symbol="AAA", qty=10, entry_price=50.0,
        entry_time=t, planned_exit_date=date(2026, 12, 10), tp_price=52.5,
        sl_price=47.5, now=t,
    )  # fmt: skip
    xt = t + timedelta(minutes=5)
    store.update_position(
        "e1", xt, status="closed", exit_reason="stop_loss", exit_price=47.5,
        exit_time=xt, realized_pnl=-25.0,
    )  # fmt: skip
    md.sip["AAA"].append(_q(xt - timedelta(seconds=1), 47.00, 47.10))
    md.minute["AAA"].append(_bar(xt.replace(second=0), 46.90, 47.20))

    aud = FillAuditor(LiveConfig(), store, md, clock)
    assert aud.run() == 3
    assert aud.run() == 0  # idempotent
    rows = {r["key"]: r for r in store.fill_audits(t - timedelta(days=1))}
    e1 = rows["entry:e1"]
    assert e1["outcome"] == "filled"
    assert e1["paper_edge_bps"] == pytest.approx(0.10 / 50.05 * 1e4, abs=0.01)
    assert e1["shortfall_ref_bps"] == pytest.approx((50.0 / 50.10 - 1) * 1e4, abs=0.01)
    assert e1["detail"] == "fill_below_sip_low"  # 50.00 < SIP window low 50.02
    e2 = rows["entry:e2"]
    assert e2["outcome"] == "unfilled" and e2["touched"] == 1
    assert "entry:e3" not in rows
    x = rows["exit:e1"]
    assert x["paper_edge_bps"] == pytest.approx(0.5 / 47.05 * 1e4, abs=0.01)
    assert x["detail"] == "stop_loss:fill_above_sip_high"

    rep = fill_audit_report(store, t - timedelta(days=1))
    assert (rep.entries_filled, rep.entries_unfilled, rep.unfilled_touched) == (1, 1, 1)
    assert rep.fills_below_sip_low == 1 and rep.exits_above_sip_high == 1
    assert len(rep.lines()) == 3


def test_fill_audit_retries_then_records_error(tmp_path):
    from src.live.broker import BrokerUnavailable

    t = et(2026, 12, 3, 10, 0)
    clock = FakeClock(t + timedelta(hours=1))
    store = Store(tmp_path / "r.db")
    _order(store, "e1", "AAA", 10.0, t)
    store.update_order("e1", t + timedelta(minutes=10), status="canceled")

    class Down(FakeMarketData):
        def sip_quote_at(self, *a, **k):  # noqa: ANN002, ANN003
            raise BrokerUnavailable("market data sip_quotes: 403")

    cfg = LiveConfig.model_validate({"monitoring": {"fill_audit_max_retries": 2}})
    aud = FillAuditor(cfg, store, Down(clock), clock)
    assert aud.run() == 0  # first failure: retry later
    assert aud.run() == 1  # second: give up, record the error
    (row,) = store.fill_audits(t - timedelta(days=1))
    assert row["outcome"] == "error" and row["error"] == "BrokerUnavailable"
    assert fill_audit_report(store, t - timedelta(days=1)).errors == 1


def test_daily_report_includes_monitoring_lines(tmp_path):
    env = make_env(tmp_path, et(2026, 12, 3, 20, 10))
    assert env.daemon.daily_report(date(2026, 12, 3))
    body = env.notifier.alerts[-1].body
    assert "coverage audit: no days audited yet" in body
    assert "SIP fill check: no orders audited yet" in body


def test_snapshot_has_monitoring_section(tmp_path):
    from src.live.dashboard import build_snapshot

    store = Store(tmp_path / "s.db")
    snap = build_snapshot(
        LiveConfig(), store, CAL, datetime(2026, 12, 3, 16, tzinfo=timezone.utc), env={}
    )
    m = snap["monitoring"]
    assert m["available"] and m["latency_today"]["n_filings"] == 0
    assert "worst" not in m["latency_today"]  # accession ids stay in the CLI
    assert m["coverage"] == [] and m["fill_audit"]["entries_filled"] == 0


# --------------------------------------------------------------------------- #
# transient fetch failures are retried, not marked seen
# --------------------------------------------------------------------------- #
class FlakyEdgar:
    """Feed lists one filing; its index page fails ``fail_times`` times."""

    def __init__(self, clock: FakeClock, acc: str, fail_times: int) -> None:
        self.clock, self.acc, self.fail_left = clock, acc, fail_times

    def get(self, url: str) -> bytes:
        if "getcurrent" in url:
            return _atom(self.acc)
        if url.endswith("-index.htm"):
            if self.fail_left > 0:
                self.fail_left -= 1
                raise EdgarHTTPError(url, 503, "service unavailable")
            return _index_html("2026-12-03 10:00:00")
        return _xml()


def _flaky_env(tmp_path, fail_times: int):
    t0 = et(2026, 12, 3, 10, 0, 10)
    env = make_env(tmp_path, t0, CFG)
    env.md.liquid("ACME")
    acc = "0001234567-26-000042"
    env.daemon.poller = EdgarPoller(
        FlakyEdgar(env.clock, acc, fail_times),
        is_known=env.store.has_filing,
        now=env.clock.now,
    )
    return env, acc, t0


def test_transient_fetch_failure_is_retried_and_traded(tmp_path):
    env, acc, t0 = _flaky_env(tmp_path, fail_times=1)
    env.daemon.poll_feed()
    assert not env.store.has_filing(acc)  # not marked seen: retry stays possible
    env.clock.advance(seconds=15)
    env.daemon.poll_feed()
    assert env.store.filing_status(acc) == "parsed"
    sig = env.store.get_signal(acc)
    assert sig is not None and sig.accepted
    (t,) = env.store.filing_timings(t0 - timedelta(hours=1), t0 + timedelta(hours=1))
    assert t.feed_seen_at == t0  # latency counts from the FIRST sighting


def test_transient_fetch_failure_gives_up_after_max_attempts(tmp_path):
    env, acc, _ = _flaky_env(tmp_path, fail_times=99)
    for _ in range(2):
        env.daemon.poll_feed()
        env.clock.advance(seconds=15)
        assert not env.store.has_filing(acc)
    env.daemon.poll_feed()  # third failure: the poller gives up
    assert env.store.filing_status(acc) == "parse_error"
    env.clock.advance(seconds=15)
    env.daemon.poll_feed()  # known now: not fetched again
    assert env.store.filing_status(acc) == "parse_error"

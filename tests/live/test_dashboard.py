"""Private dashboard feed: snapshot builder (read-only, no bars, no secrets)
and the Cloudflare KV publisher (no-op without env, never blocks / raises)."""

from __future__ import annotations

import json
import threading
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

from src.live.broker import BrokerPosition, BrokerUnavailable
from src.live.config import LiveConfig
from src.live.dashboard import (
    AlertLog,
    AlertRecordingNotifier,
    DashboardPublisher,
    KVPusher,
    KVPushError,
    build_snapshot,
    clock_skew_s,
    scrub,
    secret_values,
)
from src.live.notify import Alert, Severity
from src.live.prereg import KV_TRADE
from src.live.shadow import KV_SHADOW, ShadowLeg, TradeEval
from src.live.store import EventRow, SignalRow, Store
from tests.live.fakes import FakeBroker, FakeClock, RecordingNotifier, et
from tests.live.test_trading_flow import CAL, make_env

ROOT = Path(__file__).resolve().parents[2]
SAMPLE = ROOT / "dashboard" / "sample" / "snapshot.json"
NOW = et(2026, 12, 4, 12, 0)  # Friday, regular hours

DUMMY_SECRETS = {
    "ALPACA_API_KEY": "PKDUMMYKEY0123456789",
    "ALPACA_SECRET_KEY": "dummy-alpaca-secret-abcdefghijkl",
    "NTFY_TOPIC": "dummy-ntfy-topic-xyz987",
    "NTFY_TOKEN": "tk_dummytoken0000",
    "STATE_ENCRYPTION_KEY": "c3RhdGUta2V5LWR1bW15LXZhbHVlLTAwMDA=",
    "SEC_USER_AGENT": "DummyBot hidden.person@example.org",
    "CLOUDFLARE_API_TOKEN": "cf-dummy-token-123456789",
    "CLOUDFLARE_ACCOUNT_ID": "acct0dummy0000000000",
    "CLOUDFLARE_KV_NAMESPACE_ID": "ns0dummy00000000000",
    "TELEGRAM_BOT_TOKEN": "123456:dummyTelegramToken",
}
CF_ENV = ("CLOUDFLARE_API_TOKEN", "CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_KV_NAMESPACE_ID")


@pytest.fixture(autouse=True)
def _no_cloudflare_env(monkeypatch):
    for k in CF_ENV:
        monkeypatch.delenv(k, raising=False)


# --------------------------------------------------------------------------- #
# fixture store
# --------------------------------------------------------------------------- #
def _event(acc: str, ticker: str, t: datetime, roles=("CEO",), value=500_000.0):
    return EventRow(
        acc, "1000", ticker, "o1", "Sample Person", roles, "CEO", t, t.date(),
        1000.0, value / 1000.0, value, False,
    )  # fmt: skip


def _signal(acc: str, ticker: str, t: datetime, ok: bool, reasons=(), status=None):
    return SignalRow(
        acc, ticker, "1000", t + timedelta(seconds=20), ok, tuple(reasons),
        "rth" if ok else None, None, None,
        status or ("submitted" if ok else "skipped"),
        {"cluster": 1, "roles": ["CEO"], "value": 500_000.0},
    )  # fmt: skip


def build_store(path: Path) -> Store:
    s = Store(path)
    today = NOW - timedelta(hours=1)
    for acc, st in (("f1", "parsed"), ("f2", "ignored"), ("f3", "parse_error")):
        s.record_filing(acc, st, seen_at=today)
    # open position FAKE1 (entered today)
    s.upsert_event(_event("acc-1", "FAKE1", et(2026, 12, 4, 11, 0)))
    s.upsert_signal(_signal("acc-1", "FAKE1", et(2026, 12, 4, 11, 0), True))
    s.insert_order_intent(
        "ci2-acc1-e0", accession="acc-1", symbol="FAKE1", side="buy",
        purpose="entry", qty=100, limit_price=50.1, extended_hours=False,
        now=et(2026, 12, 4, 11, 0, 30),
    )  # fmt: skip
    s.update_order(
        "ci2-acc1-e0", et(2026, 12, 4, 11, 1), status="filled", filled_qty=100,
        filled_avg_price=50.0, submitted_at=et(2026, 12, 4, 11, 0, 31),
        broker_order_id="b1",
    )  # fmt: skip
    s.upsert_position(
        "ci2-acc1-e0", accession="acc-1", symbol="FAKE1", qty=100, entry_price=50.0,
        entry_time=et(2026, 12, 4, 11, 1), planned_exit_date=date(2026, 12, 11),
        tp_price=52.5, sl_price=47.5, now=et(2026, 12, 4, 11, 1),
    )  # fmt: skip
    # skipped filing today
    s.upsert_event(_event("acc-2", "DEMO2", et(2026, 12, 4, 10, 0), roles=("DIR",)))
    s.upsert_signal(
        _signal("acc-2", "DEMO2", et(2026, 12, 4, 10, 0), False, ("role:DIR",))
    )
    # closed trade FAKE2 with cached prereg + shadow records
    s.upsert_position(
        "ci2-acc3-e0", accession="acc-3", symbol="FAKE2", qty=50, entry_price=80.0,
        entry_time=et(2026, 11, 25, 10, 0), planned_exit_date=date(2026, 12, 3),
        tp_price=84.0, sl_price=76.0, now=et(2026, 11, 25, 10, 0),
    )  # fmt: skip
    s.update_position(
        "ci2-acc3-e0", et(2026, 12, 2, 14, 0), status="closed", exit_reason="tp",
        exit_price=84.0, exit_time=et(2026, 12, 2, 14, 0), realized_pnl=200.0,
    )  # fmt: skip
    rec = {
        "symbol": "FAKE2", "entry_time": et(2026, 11, 25, 10).isoformat(),
        "exit_time": et(2026, 12, 2, 14).isoformat(), "entry": 80.0, "exit": 84.0,
        "spy_entry": 600.0, "spy_exit": 606.0, "raw": 0.05, "excess": 0.04,
        "reason": "tp",
    }  # fmt: skip
    s.kv_set(KV_TRADE + "ci2-acc3-e0", json.dumps(rec))

    def leg(px: float, r: str, x: float) -> ShadowLeg:
        return ShadowLeg(et(2026, 12, 2, 14), px, r, False, False, x)

    ev = TradeEval(
        "ci2-acc3-e0", "acc-3", "FAKE2", et(2026, 11, 25, 10), 80.0,
        et(2026, 12, 2, 14), 84.0, "tp", 0.04,
        {"A": leg(84.0, "tp", 0.0401), "B": leg(83.2, "tp", 0.03),
         "C": leg(83.2, "tp", 0.03)},
    )  # fmt: skip
    s.kv_set(KV_SHADOW + "ci2-acc3-e0", ev.to_json())
    s.record_equity(date(2026, 12, 3), 100_000.0, et(2026, 12, 3, 16))
    s.record_equity(date(2026, 12, 4), 100_500.0, NOW)
    return s


def _broker() -> FakeBroker:
    b = FakeBroker(FakeClock(NOW), equity=100_500.0)
    b.positions["FAKE1"] = BrokerPosition("FAKE1", 100, 50.0, 51.0, 5100.0)
    return b


def _snap(store, broker=None, env=None, alert_log=None, cfg=None):
    return build_snapshot(
        cfg or LiveConfig(),
        store,
        CAL,
        NOW,
        broker=broker,
        status={"running": True, "holder": "test", "lease_until": NOW},
        alert_log=alert_log,
        env=env or {},
    )


def _keys(d: dict, prefix: str = "") -> set[str]:
    out = set()
    for k, v in d.items():
        out.add(prefix + k)
        if isinstance(v, dict) and k not in ("skip_reasons", "exit_mix"):
            out |= _keys(v, prefix + k + ".")
    return out


# --------------------------------------------------------------------------- #
# snapshot builder
# --------------------------------------------------------------------------- #
def test_snapshot_has_every_section_of_the_sample_contract(tmp_path):
    snap = _snap(build_store(tmp_path / "live.db"), _broker())
    sample = json.loads(SAMPLE.read_text(encoding="utf-8"))
    assert sample["sample"] is True  # sample data is flagged synthetic
    want = _keys(sample) - {"sample", "sample_note"}
    missing = want - _keys(snap)
    assert not missing, sorted(missing)
    json.dumps(snap, allow_nan=False)  # strictly JSON-serialisable
    assert snap["schema_version"] == 1 and snap["variant"] == "A"


def test_snapshot_content(tmp_path):
    snap = _snap(build_store(tmp_path / "live.db"), _broker())
    st = snap["status"]
    assert st["market"]["regular_hours"] and st["poll_window"]["active"]
    assert st["kill_switch"] == {
        "active": False,
        "reason_code": None,
        "tripped_at": None,
    }
    acct = snap["account"]
    assert acct["available"] and acct["equity"] == 100_500.0
    assert acct["start_date"] == "2026-12-03" and acct["total_pnl"] == 500.0
    assert len(acct["equity_history"]) == 2
    assert acct["vs_spy"]["points"][0]["cum_excess_bps"] == pytest.approx(400.0)
    (pos,) = snap["positions"]
    assert pos["symbol"] == "FAKE1" and pos["protection"] == "unprotected"
    assert pos["unrealized_pct"] == pytest.approx(0.02)
    assert pos["days_held"] == 0 and pos["days_left"] == 5
    (tr,) = snap["closed_trades"]
    assert tr["symbol"] == "FAKE2" and tr["excess_bps"] == pytest.approx(400.0)
    pr = snap["prereg"]
    assert pr["n_scored"] == 1 and pr["mean_bps"] == pytest.approx(400.0)
    assert pr["next_look"] == 40 and pr["next_boundary_bps"] == -41.0
    assert pr["status"] == "continue" and pr["target_n"] == 200
    sh = snap["shadow"]
    assert sh["available"] and sh["n_scored"] == 1
    assert [v["variant"] for v in sh["variants"]] == ["B", "C"]
    assert sh["calibration"]["n"] == 1
    today = snap["funnel"]["today"]
    assert today["filings_seen"] == 3 and today["parse_errors"] == 1
    assert today["form4_purchases"] == 2 and today["rule_passes"] == 1
    assert today["skip_reasons"] == {"role": 1}
    assert today["entries_submitted"] == 1 and today["entries_filled"] == 1
    assert len(snap["funnel"]["days"]) == 7
    assert [e["ticker"] for e in snap["events"]] == ["FAKE1", "DEMO2"]


def test_equity_chart_skips_non_trading_days_but_the_store_keeps_them(tmp_path):
    # 2026-12-07: a mis-timed trigger started a session at 23:40 ET on Sunday;
    # startup recorded an equity row for Dec 6 and the chart showed a Sunday
    store = build_store(tmp_path / "live.db")
    store.record_equity(date(2026, 12, 6), 100_900.0, et(2026, 12, 6, 23, 40))
    acct = _snap(store, _broker())["account"]
    assert [h["day"] for h in acct["equity_history"]] == ["2026-12-03", "2026-12-04"]
    assert acct["start_date"] == "2026-12-03"
    # display only: the risk path still sees the row and its high-water mark
    assert len(store.equity_history()) == 3
    assert acct["high_water"] == store.high_water() == 100_900.0


def test_snapshot_never_fetches_bars_or_writes_trading_state(tmp_path):
    env = make_env(tmp_path, NOW)
    store = env.store
    # a closed trade WITHOUT cached records: must count as awaiting data
    store.upsert_position(
        "ci2-x-e0", accession="x", symbol="FAKE9", qty=1, entry_price=10.0,
        entry_time=et(2026, 12, 1, 10), planned_exit_date=date(2026, 12, 3),
        tp_price=None, sl_price=None, now=et(2026, 12, 1, 10),
    )  # fmt: skip
    store.update_position(
        "ci2-x-e0", et(2026, 12, 3, 15), status="closed", exit_reason="time",
        exit_price=11.0, exit_time=et(2026, 12, 3, 15), realized_pnl=1.0,
    )  # fmt: skip
    snap = env.daemon._dashboard_snapshot("periodic", {})
    assert env.md.minute_calls == 0 and env.md.bar_calls == 0
    assert snap["prereg"]["pending_data"] == 1 and snap["shadow"]["pending"] == 1
    assert store.kv_get(KV_TRADE + "ci2-x-e0") is None
    assert env.broker.submitted == []  # no orders, ever


def test_snapshot_contains_no_secret_values(tmp_path, monkeypatch):
    for k, v in DUMMY_SECRETS.items():
        monkeypatch.setenv(k, v)
    log = AlertLog()
    # an alert title that (wrongly) embeds secrets must still come out clean
    log.record(
        Alert(
            f"ERROR {DUMMY_SECRETS['NTFY_TOPIC']} {DUMMY_SECRETS['CLOUDFLARE_API_TOKEN']}",
            "b",
        ),
        NOW,
    )
    cfg = LiveConfig()
    snap = build_snapshot(
        cfg, build_store(tmp_path / "live.db"), CAL, NOW, broker=_broker(),
        alert_log=log,
    )  # fmt: skip
    text = json.dumps(snap)
    for v in DUMMY_SECRETS.values():
        assert v not in text
    assert "hidden.person@example.org" not in text
    assert cfg.sec.user_agent not in text and "admin@example.com" not in text
    assert snap["alerts"][0]["title"].startswith("ERROR ***")


def test_scrub_helpers():
    secrets = secret_values({"NTFY_TOPIC": "abcdefgh", "NTFY_TOKEN": "x"})
    assert secrets == ["abcdefgh"]  # too-short values are ignored
    assert scrub({"k abcdefgh": ["abcdefgh!", 1]}, secrets) == {"k ***": ["***!", 1]}


def test_broker_failure_marks_account_unavailable(tmp_path):
    b = _broker()
    b.fail_reads = BrokerUnavailable("down")
    snap = _snap(build_store(tmp_path / "live.db"), b)
    assert snap["account"]["available"] is False
    assert snap["positions"][0]["current_price"] is None
    assert snap["prereg"]["available"] is True


def test_empty_store_and_variant_b(tmp_path):
    snap = _snap(Store(tmp_path / "e.db"))
    assert snap["positions"] == [] and snap["closed_trades"] == []
    assert snap["prereg"]["n_scored"] == 0 and snap["account"]["available"] is False
    cfg_b = LiveConfig.model_validate(
        __import__("yaml").safe_load((ROOT / "config/live_b.yaml").read_text())
    )
    snap_b = _snap(Store(tmp_path / "b.db"), cfg=cfg_b)
    assert snap_b["shadow"] == {"available": False} and snap_b["variant"] == "B"


def test_alerts_merge_across_sessions(tmp_path):
    store = build_store(tmp_path / "live.db")
    log1 = AlertLog()
    log1.record(Alert("first", "b", Severity.INFO, ("x",)), NOW)
    _snap(store, alert_log=log1)
    log2 = AlertLog()  # new session
    log2.record(Alert("second", "b"), NOW + timedelta(minutes=1))
    snap = _snap(store, alert_log=log2)
    assert [a["title"] for a in snap["alerts"]] == ["second", "first"]


def test_alert_recording_notifier_forwards_even_if_recording_breaks():
    inner = RecordingNotifier()

    class Broken(AlertLog):
        def record(self, alert, now):  # noqa: ANN001
            raise RuntimeError("boom")

    AlertRecordingNotifier(inner, Broken()).send(Alert("t", "b"))
    assert inner.titles() == ["t"]


# --------------------------------------------------------------------------- #
# KV pusher
# --------------------------------------------------------------------------- #
class _Resp:
    def __init__(
        self, code: int, body: dict | None = None, headers: dict | None = None
    ) -> None:
        self.status_code = code
        self._body = body
        self.headers = headers or {}

    def json(self):
        if self._body is None:
            raise ValueError("no json")
        return self._body


class _Session:
    def __init__(self, resp=None, exc=None) -> None:
        self.resp, self.exc, self.calls = resp, exc, []

    def put(self, url, **kw):  # noqa: ANN001
        self.calls.append((url, kw))
        if self.exc:
            raise self.exc
        return self.resp


def test_pusher_disabled_without_env():
    assert not KVPusher.from_env({}).enabled
    assert not KVPusher.from_env({"CLOUDFLARE_API_TOKEN": "t"}).enabled
    assert "t0ken" not in repr(KVPusher("t0ken", "a", "n"))


def test_pusher_put_request_shape():
    sess = _Session(_Resp(200, {"success": True}))
    p = KVPusher("tok123", "acc", "ns", timeout_s=10, session=sess)
    p.put("snapshot:A", b"{}")
    url, kw = sess.calls[0]
    assert url == (
        "https://api.cloudflare.com/client/v4/accounts/acc/storage/kv/"
        "namespaces/ns/values/snapshot%3AA"
    )
    assert kw["headers"]["Authorization"] == "Bearer tok123"
    assert kw["timeout"] == 10 and kw["data"] == b"{}"


@pytest.mark.parametrize(
    "sess, msg",
    [
        (_Session(_Resp(403, {"success": False})), "HTTP 403"),
        (_Session(_Resp(200, {"success": False})), "HTTP 200 success=false"),
        (_Session(exc=TimeoutError("https://api.cloudflare.com/.../acc tok123")), "TimeoutError"),
    ],
)  # fmt: skip
def test_pusher_errors_hold_no_url_or_token(sess, msg):
    p = KVPusher("tok123", "acc", "ns", session=sess)
    with pytest.raises(KVPushError) as ei:
        p.put("k", b"x")
    assert str(ei.value) == msg
    assert ei.value.__cause__ is None


def test_clock_skew_from_date_header():
    hdr = {"Date": "Fri, 04 Dec 2026 17:00:00 GMT"}
    server_mid = datetime(2026, 12, 4, 17, 0, 0, tzinfo=timezone.utc).timestamp() + 0.5
    assert clock_skew_s(hdr, server_mid - 0.1, server_mid + 0.1) == 0.0
    assert clock_skew_s(hdr, server_mid + 6.9, server_mid + 7.1) == 7.0  # local fast
    assert clock_skew_s(hdr, server_mid - 3.1, server_mid - 2.9) == -3.0  # local slow
    assert clock_skew_s({}, 0, 1) is None
    assert clock_skew_s(None, 0, 1) is None
    assert clock_skew_s({"Date": "garbage"}, 0, 1) is None


def test_pusher_records_clock_skew_from_cloudflare():
    now_hdr = datetime.now(timezone.utc).strftime("%a, %d %b %Y %H:%M:%S GMT")
    p = KVPusher(
        "t",
        "a",
        "n",
        session=_Session(_Resp(200, {"success": True}, {"Date": now_hdr})),
    )
    assert p.clock_skew_s is None
    p.put("k", b"x")
    assert p.clock_skew_s is not None and abs(p.clock_skew_s) < 2.0
    # a response without a Date header keeps the last measurement
    p._session = _Session(_Resp(200, {"success": True}))
    p.put("k", b"x")
    assert p.clock_skew_s is not None


# --------------------------------------------------------------------------- #
# publisher
# --------------------------------------------------------------------------- #
class FakePusher:
    enabled = True

    def __init__(
        self, fail: Exception | None = None, block: threading.Event | None = None
    ):
        self.fail, self.block, self.bodies = fail, block, []

    def put(self, key, body):  # noqa: ANN001
        if self.block is not None:
            self.block.wait(5)
        if self.fail is not None:
            raise self.fail
        self.bodies.append((key, json.loads(body)))


def _publisher(tmp_path, pusher, cfg=None, clock=None):
    cfg = cfg or LiveConfig()
    store = Store(tmp_path / "p.db")
    notifier = RecordingNotifier()
    clock = clock or FakeClock(NOW)
    built = []

    def build(reason, state):  # noqa: ANN001
        built.append(reason)
        return {"reason": reason, "dashboard": state}

    pub = DashboardPublisher(cfg, build, notifier, store, clock, pusher=pusher)
    return pub, notifier, built, clock


def test_publisher_noop_without_env(tmp_path):
    pub, _, built, _ = _publisher(tmp_path, KVPusher.from_env({}))
    assert not pub.enabled
    assert pub.push("periodic") is False and built == []
    pub.flush("shutdown")  # returns immediately
    cfg_off = LiveConfig.model_validate({"dashboard": {"enabled": False}})
    pub2, _, built2, _ = _publisher(tmp_path, FakePusher(), cfg=cfg_off)
    assert pub2.push("periodic") is False and built2 == []


def test_publisher_pushes_snapshot_to_variant_key(tmp_path):
    fp = FakePusher()
    pub, _, _, _ = _publisher(tmp_path, fp)
    assert pub.push("periodic") and pub.wait(2)
    ((key, body),) = fp.bodies
    assert key == "snapshot:A" and body["reason"] == "periodic"
    assert pub.state()["consecutive_failures"] == 0 and pub.state()["last_push_ok"]


def test_slow_push_never_blocks_and_busy_push_is_deferred(tmp_path):
    gate = threading.Event()
    fp = FakePusher(block=gate)
    pub, _, built, _ = _publisher(tmp_path, fp)
    t0 = time.monotonic()
    assert pub.push("periodic")
    assert pub.push("daily_report") is False  # in flight: deferred
    assert time.monotonic() - t0 < 1.0
    pub.poll()  # still busy: nothing
    assert built == ["periodic"]
    gate.set()
    assert pub.wait(2)
    pub.poll()
    assert pub.wait(2) and built == ["periodic", "daily_report"]
    assert [b["reason"] for _, b in fp.bodies] == ["periodic", "daily_report"]


def test_flush_is_bounded_when_push_hangs(tmp_path):
    cfg = LiveConfig.model_validate({"dashboard": {"timeout_s": 0.1}})
    fp = FakePusher(block=threading.Event())  # never released (5 s cap)
    pub, _, _, _ = _publisher(tmp_path, fp, cfg=cfg)
    pub.push("periodic")
    t0 = time.monotonic()
    pub.flush("shutdown")
    assert time.monotonic() - t0 < 3.0


def test_failures_swallowed_and_alerted_once_per_day(tmp_path):
    fp = FakePusher(fail=KVPushError("HTTP 500"))
    pub, notifier, _, clock = _publisher(tmp_path, fp)
    for _ in range(6):
        assert pub.push("periodic") in (True, False)  # never raises
        pub.wait(2)
    titles = notifier.titles()
    assert titles.count("Dashboard push failing") == 1
    assert pub.state()["consecutive_failures"] == 6
    clock.advance(days=1)
    pub.push("periodic")
    pub.wait(2)
    assert notifier.titles().count("Dashboard push failing") == 2
    body = notifier.alerts[-1].body
    assert "HTTP 500" in body and "unaffected" in body


def test_snapshot_build_error_is_swallowed(tmp_path):
    pub, _, _, _ = _publisher(tmp_path, FakePusher())

    def boom(reason, state):  # noqa: ANN001
        raise RuntimeError("bad")

    pub._build = boom
    assert pub.push("periodic") is False


# --------------------------------------------------------------------------- #
# daemon integration
# --------------------------------------------------------------------------- #
def _with_fake_pusher(env, fp, cfg=None):
    d = env.daemon
    d.dashboard = DashboardPublisher(
        cfg or env.cfg, d._dashboard_snapshot, d.notifier, env.store, env.clock,
        pusher=fp,
    )  # fmt: skip
    return d


def test_daemon_pushes_on_interval_and_daily_report(tmp_path):
    env = make_env(tmp_path, NOW)
    fp = FakePusher()
    d = _with_fake_pusher(env, fp)
    d.tick()
    d.dashboard.wait(2)
    env.clock.advance(seconds=60)
    d.tick()
    d.dashboard.wait(2)
    assert len(fp.bodies) == 1
    env.clock.advance(seconds=241)
    d.tick()
    d.dashboard.wait(2)
    assert len(fp.bodies) == 2
    key, snap = fp.bodies[-1]
    assert key == "snapshot:A" and snap["status"]["holder"] == "test"
    assert snap["status"]["running"] is True
    d.daily_report(NOW.date())
    d.dashboard.wait(2)
    assert fp.bodies[-1][1]["push_reason"] == "daily_report"


def test_daemon_shutdown_pushes_final_snapshot(tmp_path):
    env = make_env(tmp_path, NOW)
    fp = FakePusher()
    d = _with_fake_pusher(env, fp)
    assert d.startup()
    d.shutdown()
    _, snap = fp.bodies[-1]
    assert snap["push_reason"] == "shutdown" and snap["status"]["running"] is False
    assert snap["status"]["heartbeat_detail"] == "stopped"


def test_daemon_push_failure_never_reaches_circuit_breaker(tmp_path):
    env = make_env(tmp_path, NOW)
    fp = FakePusher(fail=KVPushError("HTTP 500"))
    d = _with_fake_pusher(env, fp)
    for _ in range(8):
        d.tick()
        d.dashboard.wait(2)
        env.clock.advance(seconds=301)
    assert not d.risk.breaker.is_open()
    assert not any(t.startswith("ERROR") for t in env.notifier.titles())


def test_daemon_without_env_never_builds(tmp_path, monkeypatch):
    env = make_env(tmp_path, NOW)
    assert not env.daemon.dashboard.enabled
    called = []
    env.daemon.dashboard._build = lambda *a: called.append(a) or {}
    env.daemon.tick()
    env.daemon.daily_report(NOW.date())
    assert called == []


# --------------------------------------------------------------------------- #
# workflows / Cloudflare app (static checks)
# --------------------------------------------------------------------------- #
def _wf(name: str) -> dict:
    import yaml

    return yaml.safe_load((ROOT / ".github" / "workflows" / name).read_text())


def test_live_daemon_passes_cloudflare_env_only_to_the_daemon_step():
    steps = _wf("live_daemon.yaml")["jobs"]["daemon"]["steps"]
    for st in steps:
        env = st.get("env") or {}
        has = [k for k in CF_ENV if k in env]
        if st.get("name") == "Run live daemon":
            assert has == list(CF_ENV)
            assert all(env[k] == "${{ secrets.%s }}" % k for k in CF_ENV)
        else:
            assert has == [], st.get("name")


def test_dashboard_deploy_workflow_is_pinned_and_minimal():
    wf = _wf("dashboard_deploy.yaml")
    assert wf["permissions"] == {"contents": "read"}
    on = wf.get("on") or wf.get(True)
    assert "workflow_dispatch" in on and "dashboard/**" in on["push"]["paths"]
    uses = [s["uses"] for s in wf["jobs"]["deploy"]["steps"] if "uses" in s]
    assert uses and all(len(u.split("@")[1]) == 40 for u in uses), uses
    assert any(u.startswith("cloudflare/wrangler-action@") for u in uses)


def test_cloudflare_app_has_no_secrets_and_checks_access():
    import tomllib

    toml = (ROOT / "dashboard" / "wrangler.toml").read_text()
    assert 'id = "__KV_NAMESPACE_ID__"' in toml
    # [vars] may hold ONLY the non-secret Access identifiers (team + AUD tags)
    assert set(tomllib.loads(toml).get("vars", {})) <= {
        "ACCESS_TEAM",
        "ACCESS_AUDIENCES",
    }
    fn = (ROOT / "dashboard" / "functions" / "api" / "snapshot.js").read_text()
    assert "requireAccess(request, env)" in fn
    lib = (ROOT / "dashboard" / "lib" / "access.js").read_text()
    for s in ("Cf-Access-Jwt-Assertion", "RS256", "/cdn-cgi/access/certs", "aud"):
        assert s in lib
    index = (ROOT / "dashboard" / "public" / "index.html").read_text()
    assert "<script>" not in index and "http://" not in index
    assert "https://" not in index  # no external CDNs


def test_clock_skew_in_state_and_alerted_once_per_day(tmp_path):
    fp = FakePusher()
    pub, notifier, _, clock = _publisher(tmp_path, fp)
    assert pub.state()["clock_skew_s"] is None
    fp.clock_skew_s = 1.5  # within tolerance: shown, no alert
    pub.push("periodic")
    pub.wait(2)
    assert pub.state()["clock_skew_s"] == 1.5
    assert "Daemon clock off" not in notifier.titles()
    fp.clock_skew_s = -12.0
    for _ in range(3):
        pub.push("periodic")
        pub.wait(2)
    assert notifier.titles().count("Daemon clock off") == 1
    assert "-12.0 s" in notifier.alerts[-1].body
    clock.advance(days=1)
    pub.push("periodic")
    pub.wait(2)
    assert notifier.titles().count("Daemon clock off") == 2

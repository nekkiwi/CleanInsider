"""Variant B (TP/SL +-4%) side by side with variant A: config isolation, order-id
prefixes (no cross-adoption), startup account check, B's pre-registered stop
boundaries, the A-vs-B paired report and the workflows. Fakes only, no network.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from src.live.ab_compare import AB_LOOKS, ab_report, closed_trades, pair_trades
from src.live.config import LiveConfig, load_config
from src.live.control import FileControlPlane
from src.live.execution import accession_from_coid, client_order_id
from src.live.instance import (
    InstanceConfigError,
    check_instance_isolation,
    credentials,
)
from src.live.notify import (
    Alert,
    PrefixingNotifier,
    RedactingNotifier,
    Severity,
    alert_fill,
)
from src.live.position_manager import _purpose_of
from src.live.prereg import (
    KV_TRADE,
    PREREG_SPECS,
    SEQUENTIAL_LOOKS,
    SEQUENTIAL_LOOKS_B,
    PreregReport,
    PreregTracker,
    enforce_stop,
    prereg_spec,
    sequential_status,
)
from src.live.store import Store
from tests.live.fakes import RecordingNotifier, et, make_filing, snapshot_result
from tests.live.test_trading_flow import ACC1, _cluster, make_env

ROOT = Path(__file__).resolve().parents[2]
WF = ROOT / ".github" / "workflows"
CFG_A = load_config(ROOT / "config" / "live.yaml", env={})
CFG_B = load_config(ROOT / "config" / "live_b.yaml", env={})

B_SECTIONS = {
    "variant": "B",
    "alpaca": {
        "api_key_env": "ALPACA_API_KEY_B",
        "secret_key_env": "ALPACA_SECRET_KEY_B",
        "peer_api_key_env": "ALPACA_API_KEY",
        "peer_secret_key_env": "ALPACA_SECRET_KEY",
    },
    "execution": {"client_order_id_prefix": "ci2b"},
    "storage": {"db_path": "state/b/live.db", "log_dir": "logs/live_b"},
    "state_sync": {"git_branch": "live-state-b", "control_branch": "live-control-b"},
}


def b_cfg(**sections) -> LiveConfig:
    """Default LiveConfig turned into an isolated variant B (flow-test rules)."""
    raw = json.loads(json.dumps(B_SECTIONS))
    for k, v in sections.items():
        raw.setdefault(k, {}).update(v)
    return LiveConfig.model_validate(raw)


KEYS_A = {"ALPACA_API_KEY": "ka", "ALPACA_SECRET_KEY": "sa"}
KEYS_B = {"ALPACA_API_KEY_B": "kb", "ALPACA_SECRET_KEY_B": "sb"}


# --------------------------------------------------------------- config files
def test_variant_a_config_keeps_every_legacy_default():
    a = CFG_A
    assert a.variant == "A" and a.alert_prefix == "[A]"
    assert a.execution.client_order_id_prefix == "ci2"
    assert a.state_sync.git_branch == "live-state"
    assert a.state_sync.control_branch == "live-control"
    assert a.storage.db_path == Path("state/live.db")
    assert (a.alpaca.api_key_env, a.alpaca.secret_key_env) == (
        "ALPACA_API_KEY",
        "ALPACA_SECRET_KEY",
    )
    assert not a.alpaca.peer_check_enabled
    assert (a.strategy.take_profit, a.strategy.stop_loss) == (0.05, -0.05)
    # defaults (no variant key at all) are variant A too
    assert LiveConfig().variant == "A" and LiveConfig().alert_prefix == "[A]"


def test_variant_b_config_differs_from_a_only_where_allowed():
    a, b = CFG_A.model_dump(), CFG_B.model_dump()
    assert b["variant"] == "B" and CFG_B.alert_prefix == "[B]"
    # the ONE strategy difference
    assert (b["strategy"]["take_profit"], b["strategy"]["stop_loss"]) == (0.04, -0.04)
    for k in ("take_profit", "stop_loss"):
        a["strategy"].pop(k)
        b["strategy"].pop(k)
    assert a["strategy"] == b["strategy"]
    for section in ("risk", "cash_sweep", "schedule", "alerts"):
        assert a[section] == b[section], section
    ex_a, ex_b = dict(a["execution"]), dict(b["execution"])
    assert (ex_a.pop("client_order_id_prefix"), ex_b.pop("client_order_id_prefix")) == (
        "ci2",
        "ci2b",
    )
    assert ex_a == ex_b
    # instance isolation
    assert CFG_B.state_sync.git_branch == "live-state-b"
    assert CFG_B.state_sync.control_branch == "live-control-b"
    assert CFG_B.storage.db_path.parent != CFG_A.storage.db_path.parent
    assert CFG_B.storage.log_dir != CFG_A.storage.log_dir
    assert CFG_B.alpaca.api_key_env == "ALPACA_API_KEY_B"
    assert CFG_B.alpaca.secret_key_env == "ALPACA_SECRET_KEY_B"
    assert CFG_B.alpaca.peer_api_key_env == "ALPACA_API_KEY"
    assert CFG_B.paper is True


def test_sec_politeness_two_daemons():
    for c in (CFG_A, CFG_B):
        assert c.sec.max_requests_per_s <= 4
        assert c.sec.poll_interval_s == 15
    assert CFG_A.sec.max_requests_per_s + CFG_B.sec.max_requests_per_s < 10
    assert (CFG_A.sec.poll_offset_s, CFG_B.sec.poll_offset_s) == (0, 7)


def test_prereg_specs_match_the_config_files():
    for cfg in (CFG_A, CFG_B):
        spec = prereg_spec(cfg.variant)
        assert spec.take_profit == cfg.strategy.take_profit
        assert spec.stop_loss == cfg.strategy.stop_loss
        assert (ROOT / spec.doc).is_file()


@pytest.mark.parametrize(
    "section,update,needle",
    [
        ("execution", {"client_order_id_prefix": "ci2"}, "client_order_id_prefix"),
        ("state_sync", {"git_branch": "live-state"}, "git_branch"),
        ("state_sync", {"control_branch": "live-control"}, "control_branch"),
        ("storage", {"db_path": "state/live_b.db"}, "db_path directory"),
        ("alpaca", {"api_key_env": "ALPACA_API_KEY", "peer_api_key_env": "X_A"}, "api"),
    ],
)
def test_b_must_not_reuse_variant_a_resources(section, update, needle):
    with pytest.raises(ValidationError, match=needle):
        b_cfg(**{section: update})


def test_b_requires_peer_env_names_and_valid_prefix():
    raw = json.loads(json.dumps(B_SECTIONS))
    raw["alpaca"].pop("peer_api_key_env")
    with pytest.raises(ValidationError, match="both or neither"):
        LiveConfig.model_validate(raw)
    raw["alpaca"].pop("peer_secret_key_env")
    with pytest.raises(ValidationError, match="peer"):
        LiveConfig.model_validate(raw)
    with pytest.raises(ValidationError):
        b_cfg(execution={"client_order_id_prefix": "ci2-b"})
    with pytest.raises(ValidationError):
        LiveConfig.model_validate({"variant": "C"})


# ------------------------------------------------------------- order ids
def test_client_order_id_prefix_per_variant():
    a = client_order_id(ACC1, "entry")
    b = client_order_id(ACC1, "entry", prefix="ci2b")
    assert a == "ci2-000123456726000001-e0"
    assert b == "ci2b-000123456726000001-e0" and len(b) <= 48
    assert accession_from_coid(b, "ci2b") == ACC1
    # never cross-parsed
    assert accession_from_coid(b) is None and accession_from_coid(a, "ci2b") is None
    assert _purpose_of(b) is None and _purpose_of(a, "ci2b") is None
    assert _purpose_of(b, "ci2b") == "entry"
    assert not b.startswith("ci2-") and not a.startswith("ci2b-")
    with pytest.raises(ValueError):
        client_order_id(ACC1, "entry", prefix="ci2-x")


def _enter(env, t, acc=ACC1):
    env.md.liquid("ACME")
    env.daemon.startup()
    _cluster(env, t)
    env.poller.queue.append(snapshot_result(make_filing(acc, t), acc))
    env.clock.advance(seconds=40)
    env.daemon.tick()


def test_b_daemon_submits_ci2b_ids_with_4pct_protection(tmp_path):
    t = et(2026, 12, 1, 11, 0)
    cfg = b_cfg(strategy={"take_profit": 0.04, "stop_loss": -0.04})
    env = make_env(tmp_path, t, cfg)
    _enter(env, t)
    buys = [r for r in env.broker.submitted if r.side == "buy"]
    assert [r.client_order_id for r in buys] == [
        client_order_id(ACC1, "entry", prefix="ci2b")
    ]
    env.broker.fill(buys[0].client_order_id, 50.0)
    env.clock.advance(seconds=20)
    env.daemon.tick()
    oco = [r for r in env.broker.submitted if r.order_class == "oco"]
    assert [r.client_order_id for r in oco] == [
        client_order_id(ACC1, "protect", prefix="ci2b")
    ]
    pos = env.store.get_position(buys[0].client_order_id)
    assert (pos.tp_price, pos.sl_price) == (52.0, 48.0)


def test_reconcile_never_cross_adopts_between_variants(tmp_path):
    """Even on a misconfigured SHARED account, B ignores A's ci2- orders and A
    ignores B's ci2b- orders: no adoption, no orphan-leg cancellation."""
    t = et(2026, 12, 1, 11, 0)
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    env_a = make_env(tmp_path / "a", t)
    _enter(env_a, t)
    coid_a = client_order_id(ACC1, "entry")
    env_a.broker.fill(coid_a, 50.0)
    env_a.clock.advance(seconds=20)
    env_a.daemon.tick()  # A's OCO attached
    assert env_a.store.get_position(coid_a) is not None

    # B on the same (fake) account with a fresh store
    env_b = make_env(tmp_path / "b", env_a.clock.t, b_cfg(), broker=env_a.broker)
    env_b.md.liquid("ACME")
    env_b.daemon.startup()
    assert env_b.store.active_positions() == []
    assert "Unmanaged position ACME" in env_b.notifier.titles()
    # A's position vanishes: B must not cancel A's dangling OCO legs either
    env_a.broker.positions.clear()
    open_before = [o.id for o in env_a.broker.list_open_orders()]
    stats = env_b.pm.reconcile()
    assert stats["adopted"] == 0 and stats["orphan_legs_cancelled"] == 0
    assert [o.id for o in env_a.broker.list_open_orders()] == open_before


def test_variant_a_does_not_adopt_b_positions(tmp_path):
    t = et(2026, 12, 1, 11, 0)
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    env_b = make_env(tmp_path / "b", t, b_cfg())
    _enter(env_b, t)
    coid_b = client_order_id(ACC1, "entry", prefix="ci2b")
    env_b.broker.fill(coid_b, 50.0)
    env_a = make_env(tmp_path / "a", env_b.clock.t, broker=env_b.broker)
    env_a.md.liquid("ACME")
    env_a.daemon.startup()
    assert env_a.store.active_positions() == []
    assert env_a.store.get_order(coid_b) is None


# ------------------------------------------------------ startup isolation
def _no_network(*_a, **_k):
    raise AssertionError("must not call the broker")


def test_credentials_never_fall_back_to_variant_a_names():
    with pytest.raises(InstanceConfigError, match="ALPACA_API_KEY_B"):
        credentials(CFG_B, env=KEYS_A)
    c = credentials(CFG_B, env={**KEYS_A, **KEYS_B})
    assert (c.api_key, c.secret_key) == ("kb", "sb")
    c = credentials(CFG_A, env={**KEYS_A, **KEYS_B})
    assert (c.api_key, c.secret_key) == ("ka", "sa")


def test_isolation_check_is_a_noop_for_variant_a():
    assert check_instance_isolation(CFG_A, _no_network, env={}) is None


def test_isolation_refuses_missing_b_keys():
    with pytest.raises(InstanceConfigError, match="must be set"):
        check_instance_isolation(CFG_B, _no_network, env=KEYS_A)


def test_isolation_refuses_identical_keys_without_network():
    env = {**KEYS_A, "ALPACA_API_KEY_B": "ka", "ALPACA_SECRET_KEY_B": "sa"}
    with pytest.raises(InstanceConfigError, match="SAME Alpaca API key"):
        check_instance_isolation(CFG_B, _no_network, env=env)


def test_isolation_refuses_same_account():
    accounts = {"ka": "acct-1", "kb": "acct-1"}
    with pytest.raises(InstanceConfigError, match="SAME Alpaca account"):
        check_instance_isolation(
            CFG_B, lambda k, s: accounts[k], env={**KEYS_A, **KEYS_B}
        )


def test_isolation_passes_distinct_accounts_and_tolerates_absent_peer():
    accounts = {"ka": "acct-1", "kb": "acct-2"}
    env = {**KEYS_A, **KEYS_B}
    assert check_instance_isolation(CFG_B, lambda k, s: accounts[k], env=env) == (
        "isolated"
    )
    assert check_instance_isolation(CFG_B, _no_network, env=KEYS_B) == "peer_absent"


def test_isolation_fails_closed_when_account_id_unreadable():
    calls = []

    def boom(k, s):
        calls.append(k)
        raise ConnectionError("down")

    with pytest.raises(InstanceConfigError, match="account id"):
        check_instance_isolation(
            CFG_B, boom, env={**KEYS_A, **KEYS_B}, sleep=lambda s: None
        )
    assert len(calls) == 3  # retried, then refused


def _cmd_run_b(tmp_path, monkeypatch, env: dict[str, str]):
    import run_live

    for k in (*KEYS_A, *KEYS_B):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setenv("STATE_SYNC_BACKEND", "none")
    sent = RecordingNotifier()
    monkeypatch.setattr(run_live, "notifier_from_env", lambda: sent)
    db = tmp_path / "b" / "live.db"
    cfg = b_cfg(storage={"db_path": str(db)})
    args = argparse.Namespace(max_runtime=None, exit_when_done=False)
    return run_live.cmd_run(cfg, args), db, sent


def test_run_b_refuses_without_b_keys(tmp_path, monkeypatch):
    rc, db, sent = _cmd_run_b(tmp_path, monkeypatch, KEYS_A)
    assert rc == 5 and not db.exists()
    assert FileControlPlane(db.parent / "control.json").read().lease is None
    crit = [a for a in sent.alerts if a.severity is Severity.CRITICAL]
    assert crit and crit[0].title == "[B] Variant B NOT started"
    assert "ALPACA_API_KEY_B" in crit[0].body


def test_run_b_refuses_same_account(tmp_path, monkeypatch):
    import run_live

    monkeypatch.setattr(run_live, "account_id_for", lambda k, s, paper=True: "same")
    rc, db, sent = _cmd_run_b(tmp_path, monkeypatch, {**KEYS_A, **KEYS_B})
    assert rc == 5 and not db.exists()
    assert any("SAME Alpaca account" in a.body for a in sent.alerts)


# ------------------------------------------------------------ alerts
def test_prefixing_notifier_tags_and_keeps_redaction():
    rec = RecordingNotifier()
    n = PrefixingNotifier(RedactingNotifier(rec), "[B]")
    n.send(alert_fill("ACME", "BUY", 37, 50.0, "ci2b-1-e0"))
    n.send(Alert("[B] already tagged", "equity: 100,000.00", Severity.INFO))
    assert rec.titles()[0].startswith("[B] FILL BUY *** ACME")
    assert "37" not in rec.titles()[0]
    assert rec.titles()[1] == "[B] already tagged"
    assert "100,000" not in rec.alerts[1].body


def test_run_live_notifier_prefix_per_variant(monkeypatch):
    import run_live

    rec = RecordingNotifier()
    monkeypatch.setattr(run_live, "notifier_from_env", lambda: rec)
    run_live._notifier(CFG_A).send(Alert("Daemon started (PAPER)", "x"))
    run_live._notifier(CFG_B).send(Alert("Daemon started (PAPER)", "x"))
    assert rec.titles() == ["[A] Daemon started (PAPER)", "[B] Daemon started (PAPER)"]


def test_daily_summary_has_own_variant_line_only(tmp_path):
    t = et(2026, 12, 1, 20, 6)
    env = make_env(
        tmp_path, t, b_cfg(strategy={"take_profit": 0.04, "stop_loss": -0.04})
    )
    assert env.daemon.daily_report(date(2026, 12, 1))
    body = [a for a in env.notifier.alerts if "Daily summary" in a.title][0].body
    assert "variant: B (TP +4% / SL -4%, 5d; docs/PREREGISTRATION_B.md)" in body
    assert "PREREGISTRATION.md" not in body.replace("PREREGISTRATION_B.md", "")
    assert "ci2-" not in body and "variant: A" not in body


def test_poll_offset_wall_clock_slots(tmp_path):
    env = make_env(tmp_path, et(2026, 12, 1, 11, 0), b_cfg(sec={"poll_offset_s": 7}))
    d = env.daemon
    base = et(2026, 12, 1, 11, 0).astimezone(timezone.utc)
    due = [s for s in range(0, 45) if d._poll_due(base + timedelta(seconds=s))]
    assert due == [0, 7, 22, 37]
    env_a = make_env(
        tmp_path / "a", et(2026, 12, 1, 11, 0), b_cfg(sec={"poll_offset_s": 0})
    )
    due_a = [
        s for s in range(1, 45) if env_a.daemon._poll_due(base + timedelta(seconds=s))
    ]
    assert due_a == [1, 15, 30]
    # A's and B's slots never coincide
    assert not {s % 15 for s in due[1:]} & {s % 15 for s in due_a[1:]}


# ------------------------------------------------------------ prereg B
@pytest.mark.parametrize(
    "looks,sd_bps", [(SEQUENTIAL_LOOKS, 373.0), (SEQUENTIAL_LOOKS_B, 319.0)]
)
def test_sequential_boundaries_follow_the_frozen_derivation(looks, sd_bps):
    for n, bound in looks:
        assert bound == round(35.0 - 1.2816 * sd_bps / math.sqrt(n))
    assert [n for n, _ in looks] == [40, 80, 120, 160, 200]


def test_b_boundaries_values_and_specs():
    assert SEQUENTIAL_LOOKS_B == (
        (40, -30.0),
        (80, -11.0),
        (120, -2.0),
        (160, 3.0),
        (200, 6.0),
    )
    assert PREREG_SPECS["B"].doc == "docs/PREREGISTRATION_B.md"
    assert PREREG_SPECS["A"].looks is SEQUENTIAL_LOOKS
    with pytest.raises(ValueError):
        prereg_spec("Z")


def test_b_stops_where_a_continues():
    xs = [-0.0035] * 40  # mean -35 bps at N=40
    a = sequential_status(xs)
    b = sequential_status(xs, SEQUENTIAL_LOOKS_B)
    assert a.stopped_at is None and a.next_look == 80
    assert b.stopped_at == 40 and b.boundary_bps == -30.0
    # +4 bps at N=200 passes A's +1 boundary but stops B (+6)
    ys = [0.0004 + (0.03 if i % 2 else -0.03) for i in range(200)]
    assert sequential_status(ys).stopped_at is None
    assert sequential_status(ys, SEQUENTIAL_LOOKS_B).stopped_at == 200


def test_prereg_tracker_b_uses_b_spec(tmp_path):
    store = Store(tmp_path / "b.db")
    rep = PreregTracker(store, lambda *a: [], prereg_spec("B")).report(
        datetime(2026, 12, 3, tzinfo=timezone.utc)
    )
    assert rep.doc == "docs/PREREGISTRATION_B.md" and rep.sequential.next_look == 40
    stopped = PreregReport(
        **{
            **rep.__dict__,
            "sequential": sequential_status([-0.0035] * 40, SEQUENTIAL_LOOKS_B),
        }
    )
    sent = RecordingNotifier()

    class _Plane:
        def update(self, fn, reason):  # noqa: ANN001
            return None

    assert enforce_stop(
        stopped, store=store, control=_Plane(), notifier=sent, now=rep.as_of
    )
    assert "docs/PREREGISTRATION_B.md" in sent.alerts[0].body


# ------------------------------------------------------------ A/B report
T0 = datetime(2027, 1, 4, 15, 0, tzinfo=timezone.utc)


def _closed(store: Store, prefix: str, acc: str, excess, k: int, cache=True):
    coid = client_order_id(acc, "entry", prefix=prefix)
    entry = T0 + timedelta(days=k)
    store.upsert_position(
        coid,
        accession=acc,
        symbol=f"S{k}",
        qty=10,
        entry_price=50.0,
        entry_time=entry,
        planned_exit_date=(entry + timedelta(days=7)).date(),
        tp_price=None,
        sl_price=None,
        now=entry,
    )
    store.update_position(
        coid,
        entry,
        status="closed",
        exit_reason="time",
        exit_price=51.0,
        exit_time=entry + timedelta(days=2 + (prefix == "ci2b")),
    )
    if cache:
        store.kv_set(KV_TRADE + coid, json.dumps({"excess": excess, "reason": "time"}))


def _acc(i: int) -> str:
    return f"0001234567-27-{i:06d}"


def _stores(tmp_path, diffs, extra_a=0, extra_b=0, pending_b=0, seed=7):
    rng = random.Random(seed)
    sa, sb = Store(tmp_path / "a.db"), Store(tmp_path / "b.db")
    for i, d in enumerate(diffs):
        base = rng.gauss(0.006, 0.035)
        _closed(sa, "ci2", _acc(i), base, i)
        _closed(sb, "ci2b", _acc(i), base + d, i)
    for j in range(extra_a):
        _closed(sa, "ci2", _acc(5000 + j), 0.01, j)
    for j in range(extra_b):
        _closed(sb, "ci2b", _acc(6000 + j), 0.01, j)
    for j in range(pending_b):
        _closed(sb, "ci2b", _acc(7000 + j), 0.0, j, cache=False)
    return sa, sb


def test_ab_pairs_only_same_accession(tmp_path):
    sa, sb = _stores(tmp_path, [0.001] * 5, extra_a=2, extra_b=3, pending_b=1)
    a, pa = closed_trades(sa)
    b, pb = closed_trades(sb)
    assert (len(a), pa, len(b), pb) == (7, 0, 8, 1)
    pairs = pair_trades(a, b)
    assert len(pairs) == 5
    assert all(p.accession.startswith("0001234567-27-0000") for p in pairs)
    assert all(abs(p.diff - 0.001) < 1e-12 for p in pairs)
    assert [p.complete_at for p in pairs] == sorted(p.complete_at for p in pairs)
    rep = ab_report(sa, sb)
    assert (rep.n_pairs, rep.a_only, rep.b_only, rep.b_awaiting_data) == (5, 2, 3, 1)
    assert rep.mean_diff_bps == pytest.approx(10.0)
    assert rep.decision == "continue" and rep.next_look == 100 and rep.looks == []


def test_ab_significant_at_first_look(tmp_path):
    rng = random.Random(1)
    diffs = [0.006 + rng.gauss(0, 0.01) for _ in range(120)]
    sa, sb = _stores(tmp_path, diffs)
    rep = ab_report(sa, sb)
    assert [lk.n for lk in rep.looks] == [100]
    assert rep.looks[0].critical_t == AB_LOOKS[0][1] == 3.183
    assert rep.looks[0].significant and rep.decision.startswith(
        "B better than A at N=100"
    )
    assert any("SIGNIFICANT" in line for line in rep.lines())


def test_ab_no_difference_runs_to_final_look(tmp_path):
    rng = random.Random(2)
    diffs = [rng.gauss(0, 0.019) for _ in range(210)]
    diffs = [d - sum(diffs) / len(diffs) for d in diffs]  # mean exactly 0
    sa, sb = _stores(tmp_path, diffs)
    rep = ab_report(sa, sb)
    assert [lk.n for lk in rep.looks] == [100, 200]
    assert not any(lk.significant for lk in rep.looks)
    assert rep.decision.startswith("no significant difference at N=200")
    assert rep.next_look is None


def test_cmd_ab_report_reads_two_stores(tmp_path, capsys):
    import run_live

    sa, sb = _stores(tmp_path, [0.002] * 3)
    sa.close()
    sb.close()
    args = argparse.Namespace(
        a_db=str(tmp_path / "a.db"), b_db=str(tmp_path / "b.db"), json=True
    )
    assert run_live.cmd_ab_report(CFG_A, args) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["n_pairs"] == 3 and out["mean_diff_bps"] == pytest.approx(20.0)
    args.b_db = str(tmp_path / "missing.db")
    assert run_live.cmd_ab_report(CFG_A, args) == 2
    assert run_live.build_parser().parse_args(
        ["ab-report", "--a-db", "x", "--b-db", "y"]
    ).cmd == ("ab-report")


# ------------------------------------------------------------ workflows
def _wf(name: str) -> dict:
    return yaml.safe_load((WF / name).read_text(encoding="utf-8"))


def _run_step(wf: dict) -> dict:
    steps = wf["jobs"]["daemon"]["steps"]
    return next(s for s in steps if "run_live.py run" in s.get("run", ""))


def test_workflows_parse_with_distinct_groups_configs_and_secrets():
    a, b = _wf("live_daemon.yaml"), _wf("live_daemon_b.yaml")
    ga, gb = a["concurrency"]["group"], b["concurrency"]["group"]
    assert ga == "live-daemon" and gb == "live-daemon-b"
    assert a["concurrency"]["cancel-in-progress"] is False
    assert b["concurrency"]["cancel-in-progress"] is False
    # self-chaining: each workflow dispatches only ITSELF, after a clean exit
    for wf, own, cfg in (
        (a, "live_daemon.yaml", "config/live.yaml"),
        (b, "live_daemon_b.yaml", "config/live_b.yaml"),
    ):
        assert wf["permissions"]["actions"] == "write"
        steps = wf["jobs"]["daemon"]["steps"]
        chain = next(s for s in steps if "chain-due" in s.get("run", ""))
        assert chain["if"] == "success()"
        assert f"gh workflow run {own} " in chain["run"]
        assert f"--workflow {own} " in chain["run"]
        assert f"--config {cfg} " in chain["run"]
        other = (
            "live_daemon_b.yaml" if own == "live_daemon.yaml" else "live_daemon.yaml"
        )
        assert other not in chain["run"]
        order = [s.get("name", "") for s in steps]
        assert order.index(chain["name"]) == order.index(_run_step(wf)["name"]) + 1
    # same schedule (PyYAML parses the `on` key as True)
    assert a[True]["schedule"] == b[True]["schedule"]
    ra, rb = _run_step(a), _run_step(b)
    assert "--config config/live.yaml" in ra["run"]
    assert "--config config/live_b.yaml" in rb["run"]
    for step in (ra, rb):
        assert step["env"]["PAPER_MODE"] == "true"
        assert "LIVE_TRADING_CONFIRMED" not in step["env"]
    assert "ALPACA_API_KEY_B" not in json.dumps(a)
    assert rb["env"]["ALPACA_API_KEY_B"] == "${{ secrets.ALPACA_API_KEY_B }}"
    assert rb["env"]["ALPACA_SECRET_KEY_B"] == "${{ secrets.ALPACA_SECRET_KEY_B }}"
    assert "STATE_ENCRYPTION_KEY_B" in rb["env"]["STATE_ENCRYPTION_KEY"]
    assert b["jobs"]["daemon"]["if"] == "vars.LIVE_B_ENABLED == 'true'"
    assert "if" not in a["jobs"]["daemon"]
    # branches come from the configs and differ
    assert CFG_A.state_sync.git_branch != CFG_B.state_sync.git_branch
    assert CFG_A.state_sync.control_branch != CFG_B.state_sync.control_branch


def test_watchdog_checks_both_variants():
    w = _wf("live_watchdog.yaml")
    runs = [s.get("run", "") for s in w["jobs"]["watchdog"]["steps"]]
    assert any("--config config/live.yaml" in r for r in runs)
    b = next(
        s
        for s in w["jobs"]["watchdog"]["steps"]
        if "--config config/live_b.yaml" in s.get("run", "")
    )
    assert b["if"].startswith("always()") and "LIVE_B_ENABLED" in b["if"]
    assert "STATE_ENCRYPTION_KEY_B" in b["env"]["STATE_ENCRYPTION_KEY"]


def test_watchdog_restarts_only_its_own_variant_on_a_gap():
    # GitHub's cron stayed silent on 2026-12-07: the watchdog now starts a
    # session itself, only for status coverage_gap, never next to a live one
    w = _wf("live_watchdog.yaml")
    assert w["permissions"]["actions"] == "write"
    assert "workflow_dispatch" in w[True]  # the external trigger's entry point
    steps = w["jobs"]["watchdog"]["steps"]
    for own, cfg, sid in (
        ("live_daemon.yaml", "config/live.yaml", "lease"),
        ("live_daemon_b.yaml", "config/live_b.yaml", "lease_b"),
    ):
        check = next(s for s in steps if f"--config {cfg} " in s.get("run", ""))
        assert check["id"] == sid
        restart = steps[steps.index(check) + 1]
        assert f"steps.{sid}.outputs.status == 'coverage_gap'" in restart["if"]
        assert f"gh workflow run {own} " in restart["run"]
        assert f"--workflow {own} " in restart["run"]
        assert 'select(.status != "completed")' in restart["run"]
        other = (
            "live_daemon_b.yaml" if own == "live_daemon.yaml" else "live_daemon.yaml"
        )
        assert other not in restart["run"]
    a_restart = steps[steps.index(next(s for s in steps if s.get("id") == "lease")) + 1]
    assert a_restart["if"].startswith("failure()")
    b_restart = steps[-1]
    assert (
        b_restart["if"].startswith("always()") and "LIVE_B_ENABLED" in b_restart["if"]
    )

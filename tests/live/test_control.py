"""Tests for src.live.control (control plane) and scripts/control_watchdog.py.

Git tests use real git against temporary LOCAL bare repos only.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.live.config import StateSyncConfig  # noqa: E402
from src.live.control import (  # noqa: E402
    ControlConflict,
    ControlError,
    ControlState,
    FileControlPlane,
    GitRefControlPlane,
    Lease,
    LeaseHeld,
    acquire_lease,
    make_control_plane,
    mark_flatten_done,
    release_lease,
    request_flatten,
    reset_kill,
    set_kill,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
NOW = datetime(2026, 12, 2, 15, 0, tzinfo=timezone.utc)  # Wed 10:00 ET
needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="git not on PATH")


@pytest.fixture(autouse=True)
def _isolated_env(tmp_path, monkeypatch):
    empty = tmp_path / "empty.gitconfig"
    empty.write_text("", encoding="utf-8")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(empty))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    for var in (
        "GIT_AUTHOR_NAME",
        "GIT_AUTHOR_EMAIL",
        "GIT_COMMITTER_NAME",
        "GIT_COMMITTER_EMAIL",
        "GIT_DIR",
        "GIT_WORK_TREE",
        "STATE_SYNC_BACKEND",
        "NTFY_TOPIC",
        "SMTP_HOST",
        "TELEGRAM_BOT_TOKEN",
        "TELEGRAM_CHAT_ID",
    ):
        monkeypatch.delenv(var, raising=False)


def bump(state: ControlState) -> ControlState:
    """Test transition: kill_reason used as an integer counter."""
    return replace(state, kill_reason=str(int(state.kill_reason or 0) + 1))


# --------------------------------------------------------------------------- #
# ControlState + pure transitions
# --------------------------------------------------------------------------- #
def test_json_roundtrip_full_state():
    s = ControlState(
        kill_switch=True,
        kill_reason="drawdown",
        kill_set_at=NOW,
        kill_set_by="daemon",
        kill_reset_at=NOW - timedelta(days=1),
        kill_reset_by="cli",
        flatten_request_id="abc",
        flatten_requested_at=NOW,
        flatten_requested_by="cli",
        flatten_done_id="old",
        lease=Lease("host-1", NOW + timedelta(minutes=3)),
        lease_released_at=NOW - timedelta(hours=1),
    )
    assert ControlState.from_json(s.to_json()) == s
    assert json.loads(s.to_json())["lease"]["holder"] == "host-1"
    assert ControlState.from_json(ControlState().to_json()) == ControlState()


def test_from_json_tolerates_missing_and_unknown_keys():
    s = ControlState.from_json(
        '{"kill_switch": true, "future_field": 1, '
        '"kill_set_at": "2026-12-02T15:00:00Z"}'
    )
    assert s.kill_switch is True and s.kill_set_at == NOW and s.lease is None
    # non-UTC offsets normalise to UTC
    s2 = ControlState.from_json('{"kill_set_at": "2026-12-02T10:00:00-05:00"}')
    assert s2.kill_set_at == NOW and s2.kill_set_at.tzinfo == timezone.utc


@pytest.mark.parametrize(
    "bad", ["not json", "[]", '{"kill_switch": "yes"}', '{"lease": {"holder": "x"}}']
)
def test_from_json_rejects_garbage(bad):
    # never silently default: that would clear a tripped kill switch
    with pytest.raises(ControlError):
        ControlState.from_json(bad)


def test_lease_acquire_renew_held_expired_release():
    s = acquire_lease(ControlState(), "a", 180, NOW)
    assert s.lease == Lease("a", NOW + timedelta(seconds=180))
    # renew by the same holder
    later = NOW + timedelta(seconds=60)
    s = acquire_lease(s, "a", 180, later)
    assert s.lease.expires_at == later + timedelta(seconds=180)
    # another holder is refused while it is live
    with pytest.raises(LeaseHeld) as ei:
        acquire_lease(s, "b", 180, later)
    assert ei.value.holder == "a" and ei.value.expires_at == s.lease.expires_at
    # ... and wins after expiry
    expired = s.lease.expires_at + timedelta(seconds=1)
    s_b = acquire_lease(s, "b", 180, expired)
    assert s_b.lease.holder == "b"
    # release only by the holder
    assert release_lease(s_b, "a") == s_b
    released = release_lease(s_b, "b", now=expired)
    assert released.lease is None and released.lease_released_at == expired
    assert release_lease(s_b, "b").lease is None
    with pytest.raises(ValueError):
        acquire_lease(ControlState(), "a", 180, datetime(2026, 1, 1))  # naive


def test_kill_set_and_reset():
    s = set_kill(ControlState(), "drawdown 5%", "daemon", NOW)
    assert s.kill_switch and s.kill_reason == "drawdown" and s.kill_set_by == "daemon"
    # second trip keeps the original cause
    assert set_kill(s, "other", "cli", NOW + timedelta(minutes=1)) == s
    r = reset_kill(s, "operator", NOW + timedelta(hours=1))
    assert not r.kill_switch
    assert r.kill_reset_by == "operator" and r.kill_reset_at == NOW + timedelta(hours=1)
    assert r.kill_reason == "drawdown"  # audit trail kept (code only)
    # a reset is stamped even when the plane shows no kill: the daemon may
    # have tripped locally before mirroring it here
    again = reset_kill(r, "x", NOW + timedelta(hours=2))
    assert not again.kill_switch and again.kill_reset_by == "x"
    assert again.kill_reset_at == NOW + timedelta(hours=2)


def test_flatten_request_and_done():
    s = ControlState()
    assert not s.flatten_pending
    s1 = request_flatten(s, "cli", NOW)
    assert s1.flatten_pending and s1.flatten_requested_by == "cli"
    s2 = request_flatten(s1, "cli", NOW)
    assert s2.flatten_request_id != s1.flatten_request_id
    # acking the stale request leaves the newer one pending
    assert mark_flatten_done(s2, s1.flatten_request_id).flatten_pending
    done = mark_flatten_done(s2, s2.flatten_request_id)
    assert not done.flatten_pending


# --------------------------------------------------------------------------- #
# FileControlPlane
# --------------------------------------------------------------------------- #
def test_file_plane_missing_file_reads_default(tmp_path):
    plane = FileControlPlane(tmp_path / "state" / "control.json")
    assert plane.read() == ControlState()


def test_file_plane_update_persists_and_fn_errors_propagate(tmp_path):
    path = tmp_path / "control.json"
    plane = FileControlPlane(path)
    plane.update(lambda s: acquire_lease(s, "a", 180, NOW), "lease")
    assert FileControlPlane(path).read().lease.holder == "a"
    with pytest.raises(LeaseHeld):
        plane.update(lambda s: acquire_lease(s, "b", 180, NOW), "lease")
    assert not path.with_name("control.json.lock").exists()  # lock released
    assert plane.read().lease.holder == "a"


def test_file_plane_corrupt_file_raises(tmp_path):
    path = tmp_path / "control.json"
    path.write_text("{broken", encoding="utf-8")
    with pytest.raises(ControlError):
        FileControlPlane(path).read()


def test_file_plane_cas_under_thread_contention(tmp_path):
    path = tmp_path / "control.json"
    n_threads, per_thread = 4, 25
    errors: list[BaseException] = []

    def worker():
        plane = FileControlPlane(path, lock_timeout_s=30)
        try:
            for _ in range(per_thread):
                plane.update(bump, "bump")
        except BaseException as e:  # noqa: BLE001
            errors.append(e)

    threads = [threading.Thread(target=worker) for _ in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=60)
    assert not errors
    assert FileControlPlane(path).read().kill_reason == str(n_threads * per_thread)


def test_file_plane_breaks_stale_lock(tmp_path):
    path = tmp_path / "control.json"
    lock = path.with_name("control.json.lock")
    lock.write_text("12345 0\n", encoding="utf-8")
    old = time.time() - 120
    os.utime(lock, (old, old))
    plane = FileControlPlane(path, lock_timeout_s=2)
    assert plane.update(bump, "bump").kill_reason == "1"
    assert not lock.exists()


def test_file_plane_fresh_lock_times_out(tmp_path):
    path = tmp_path / "control.json"
    path.with_name("control.json.lock").write_text("held\n", encoding="utf-8")
    ticks = iter(range(1000))
    plane = FileControlPlane(
        path, lock_timeout_s=5, clock=lambda: float(next(ticks)), sleep=lambda s: None
    )
    with pytest.raises(ControlError, match="timed out"):
        plane.update(bump, "bump")


# --------------------------------------------------------------------------- #
# GitRefControlPlane
# --------------------------------------------------------------------------- #
CTRL = "live-control"


@pytest.fixture
def origin(tmp_path) -> Path:
    bare = tmp_path / "origin.git"
    subprocess.run(
        ["git", "init", "--bare", "-q", "--initial-branch=main", str(bare)], check=True
    )
    return bare


def clone(origin: Path, dest: Path) -> Path:
    subprocess.run(["git", "clone", "-q", str(origin), str(dest)], check=True)
    return dest


def git_plane(repo: Path, **kw) -> GitRefControlPlane:
    kw.setdefault("sleep", lambda s: None)
    return GitRefControlPlane(repo, branch=CTRL, **kw)


@needs_git
def test_git_plane_missing_branch_reads_default(origin, tmp_path):
    assert git_plane(clone(origin, tmp_path / "a")).read() == ControlState()


@needs_git
def test_git_plane_roundtrip_between_clones(origin, tmp_path):
    a = git_plane(clone(origin, tmp_path / "a"))
    b = git_plane(clone(origin, tmp_path / "b"))
    a.update(lambda s: set_kill(s, "manual", "cli", NOW), "kill")
    got = b.read()
    assert got.kill_switch and got.kill_reason == "manual"
    # one parentless commit holding just control.json
    out = subprocess.run(
        ["git", "log", "--format=%P", CTRL],
        cwd=str(origin),
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split("\n")
    assert out[0] == ""
    # unchanged result -> no new commit
    tip = subprocess.run(
        ["git", "rev-parse", CTRL], cwd=str(origin), capture_output=True, text=True
    ).stdout
    b.update(lambda s: set_kill(s, "again", "cli", NOW), "kill")
    tip2 = subprocess.run(
        ["git", "rev-parse", CTRL], cwd=str(origin), capture_output=True, text=True
    ).stdout
    assert tip == tip2


@needs_git
def test_git_plane_concurrent_updates_both_applied(origin, tmp_path):
    a = git_plane(clone(origin, tmp_path / "a"))
    b = git_plane(clone(origin, tmp_path / "b"))
    a.update(bump, "seed")  # counter = 1
    calls = {"a": 0}

    def a_fn(state: ControlState) -> ControlState:
        calls["a"] += 1
        if calls["a"] == 1:
            # B sneaks in between A's read and A's push
            b.update(bump, "b")
        return bump(state)

    result = a.update(a_fn, "a")
    assert calls["a"] == 2  # A lost the first CAS and re-applied fn
    assert result.kill_reason == "3"
    assert b.read().kill_reason == "3"


@needs_git
def test_git_plane_gives_up_after_attempts(origin, tmp_path):
    a = git_plane(clone(origin, tmp_path / "a"), attempts=2)
    b = git_plane(clone(origin, tmp_path / "b"))

    def always_race(state: ControlState) -> ControlState:
        b.update(bump, "b")
        return bump(state)

    with pytest.raises(ControlConflict):
        a.update(always_race, "a")


@needs_git
def test_git_plane_lease_held_propagates(origin, tmp_path):
    a = git_plane(clone(origin, tmp_path / "a"))
    b = git_plane(clone(origin, tmp_path / "b"))
    a.update(lambda s: acquire_lease(s, "runner-a", 180, NOW), "lease")
    with pytest.raises(LeaseHeld) as ei:
        b.update(lambda s: acquire_lease(s, "runner-b", 180, NOW), "lease")
    assert ei.value.holder == "runner-a"
    assert b.read().lease.holder == "runner-a"


@needs_git
def test_git_plane_transport_error_raises(tmp_path):
    repo = tmp_path / "repo"
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(
        ["git", "remote", "add", "origin", str(tmp_path / "nope.git")],
        cwd=str(repo),
        check=True,
    )
    with pytest.raises(ControlError):
        git_plane(repo).read()


def test_make_control_plane(tmp_path):
    db = tmp_path / "state" / "live.db"
    p = make_control_plane(StateSyncConfig(), db, env={})
    assert isinstance(p, FileControlPlane)
    assert p.path == tmp_path / "state" / "control.json"
    g = make_control_plane(StateSyncConfig(), db, env={"STATE_SYNC_BACKEND": "git"})
    assert isinstance(g, GitRefControlPlane)
    assert (g.branch, g.remote) == ("live-control", "origin")
    cfg = StateSyncConfig(backend="git", git_remote="r", repo_dir=tmp_path)
    g2 = make_control_plane(cfg, db, env={})
    assert isinstance(g2, GitRefControlPlane) and g2.repo_dir == tmp_path
    assert isinstance(
        make_control_plane(cfg, db, env={"STATE_SYNC_BACKEND": "none"}),
        FileControlPlane,
    )


# --------------------------------------------------------------------------- #
# scripts/control_watchdog.py
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def watchdog():
    spec = importlib.util.spec_from_file_location(
        "control_watchdog", REPO_ROOT / "scripts" / "control_watchdog.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture
def wd_config(tmp_path) -> tuple[Path, FileControlPlane]:
    db = tmp_path / "state" / "live.db"
    cfg = tmp_path / "live.yaml"
    cfg.write_text(
        "state_sync:\n  backend: none\n" f"storage:\n  db_path: '{db.as_posix()}'\n",
        encoding="utf-8",
    )
    return cfg, FileControlPlane(db.parent / "control.json")


def run_wd(watchdog, cfg: Path, now: datetime, capsys, *extra: str):
    rc = watchdog.main(["--config", str(cfg), *extra], now=now)
    status = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    return rc, status


def test_watchdog_gap_when_no_lease_in_window(watchdog, wd_config, capsys):
    cfg, _ = wd_config
    rc, st = run_wd(watchdog, cfg, NOW, capsys)
    assert rc == 1 and st["status"] == "coverage_gap" and st["in_window"]
    assert "no live daemon holds the lease" in st["detail"]


def test_watchdog_covered_with_live_lease(watchdog, wd_config, capsys):
    cfg, plane = wd_config
    plane.update(lambda s: acquire_lease(s, "vps", 180, NOW), "lease")
    rc, st = run_wd(watchdog, cfg, NOW, capsys)
    assert rc == 0 and st["status"] == "covered" and st["lease_holder"] == "vps"


def test_watchdog_grace_period(watchdog, wd_config, capsys):
    cfg, plane = wd_config
    plane.update(lambda s: acquire_lease(s, "vps", 180, NOW), "lease")
    expires = NOW + timedelta(seconds=180)
    rc, _ = run_wd(watchdog, cfg, expires + timedelta(minutes=9), capsys)
    assert rc == 0
    rc, st = run_wd(watchdog, cfg, expires + timedelta(minutes=11), capsys)
    assert rc == 1 and st["status"] == "coverage_gap"
    rc, _ = run_wd(
        watchdog, cfg, expires + timedelta(minutes=11), capsys, "--grace-min", "15"
    )
    assert rc == 0


def test_watchdog_recent_clean_release_is_handoff(watchdog, wd_config, capsys):
    cfg, plane = wd_config
    plane.update(lambda s: acquire_lease(s, "s1", 180, NOW), "lease")
    plane.update(lambda s: release_lease(s, "s1", now=NOW), "release")
    rc, st = run_wd(watchdog, cfg, NOW + timedelta(minutes=2), capsys)
    assert rc == 0 and st["status"] == "covered"
    rc, _ = run_wd(watchdog, cfg, NOW + timedelta(minutes=30), capsys)
    assert rc == 1


def test_watchdog_outside_window_and_holiday(watchdog, wd_config, capsys):
    cfg, _ = wd_config
    night = datetime(2026, 12, 2, 3, 0, tzinfo=timezone.utc)  # 22:00 ET Tue
    rc, st = run_wd(watchdog, cfg, night, capsys)
    assert rc == 0 and st["status"] == "outside_window"
    christmas = datetime(2026, 12, 25, 15, 0, tzinfo=timezone.utc)
    rc, st = run_wd(watchdog, cfg, christmas, capsys)
    assert rc == 0 and st["status"] == "outside_window"
    saturday = datetime(2026, 12, 5, 15, 0, tzinfo=timezone.utc)
    assert run_wd(watchdog, cfg, saturday, capsys)[0] == 0


def test_watchdog_writes_only_the_status_code_for_later_steps(
    watchdog, wd_config, capsys, monkeypatch, tmp_path
):
    # the workflow's restart step keys on steps.lease.outputs.status
    cfg, plane = wd_config
    out = tmp_path / "gh_output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(out))
    rc, _ = run_wd(watchdog, cfg, NOW, capsys)
    assert rc == 1
    plane.update(lambda s: acquire_lease(s, "vps", 180, NOW), "lease")
    rc, _ = run_wd(watchdog, cfg, NOW, capsys)
    assert rc == 0
    # public repo: the code only, no holder id / timestamps
    assert out.read_text(encoding="utf-8") == "status=coverage_gap\nstatus=covered\n"

    monkeypatch.delenv("GITHUB_OUTPUT")
    assert run_wd(watchdog, cfg, NOW, capsys)[0] == 0  # no-op outside Actions


def test_watchdog_control_error_and_alert(watchdog, wd_config, capsys, monkeypatch):
    cfg, plane = wd_config
    plane.path.parent.mkdir(parents=True, exist_ok=True)
    plane.path.write_text("{corrupt", encoding="utf-8")
    sent = []

    import src.live.notify as notify

    class Capture:
        def send(self, alert):
            sent.append(alert)

    monkeypatch.setattr(notify, "notifier_from_env", lambda env=None: Capture())
    rc, st = run_wd(watchdog, cfg, NOW, capsys, "--alert")
    assert rc == 1 and st["status"] == "control_error"
    assert len(sent) == 1 and sent[0].severity is notify.Severity.CRITICAL

    plane.path.unlink()
    rc, st = run_wd(watchdog, cfg, NOW, capsys, "--alert")
    assert rc == 1 and st["status"] == "coverage_gap"
    assert "coverage gap: no live daemon holds the lease" in sent[-1].body
    assert sent[-1].severity is notify.Severity.CRITICAL


# ------------------------------------------------------------- public repo
def test_reason_code_and_safe_id():
    from src.live.control import reason_code, safe_id

    assert reason_code("max_drawdown 15.20% >= 15.00% (pre-trade)") == "max_drawdown"
    assert reason_code("prereg_stop_edge_N40") == "prereg_stop_edge_N40"
    assert reason_code("control: manual (by x)") == "control"
    assert reason_code("$12,345.67 equity") == "12345.67"  # never the full text
    assert reason_code(None) == reason_code("  ") == "unspecified"
    assert reason_code(reason_code("max_drawdown 5%")) == "max_drawdown"
    assert len(reason_code("x" * 500)) == 64
    assert safe_id("Jane Doe <jane@example.com>") == "Jane_Doe_jane_example.com"
    assert safe_id("") == "unknown"


@needs_git
def test_git_plane_publishes_only_codes_and_generic_messages(origin, tmp_path):
    a = git_plane(clone(origin, tmp_path / "a"))
    a.update(
        lambda s: set_kill(
            s, "max_drawdown 16% (high-water 123,456.78, equity 100,000.00)", "d", NOW
        ),
        "kill by Jane Doe equity 100000",
    )
    a.update(lambda s: request_flatten(s, "Jane Doe", NOW), "flatten")
    blob = subprocess.run(
        ["git", "show", f"{CTRL}:control.json"],
        cwd=str(origin),
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    msgs = subprocess.run(
        ["git", "log", "--format=%B", CTRL],
        cwd=str(origin),
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    data = json.loads(blob)
    assert data["kill_reason"] == "max_drawdown"
    assert data["flatten_requested_by"] == "Jane_Doe"
    for text in (blob, msgs):
        assert "123,456" not in text and "100,000" not in text
        assert "100000" not in text and "Jane Doe" not in text
    allowed = {f.name for f in __import__("dataclasses").fields(ControlState)}
    assert set(data) - {"version"} <= allowed

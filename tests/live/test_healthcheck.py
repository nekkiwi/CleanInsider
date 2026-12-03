"""Tests for scripts/healthcheck.py (calls main(argv) in-process, no subprocess)."""

from __future__ import annotations

import importlib.util
import json
import sqlite3
import sys
import types
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

_spec = importlib.util.spec_from_file_location(
    "healthcheck", ROOT / "scripts" / "healthcheck.py"
)
healthcheck = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(healthcheck)


def _make_db(path: Path, ts: datetime | None, component: str = "daemon") -> Path:
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute(
        "CREATE TABLE heartbeat (component TEXT PRIMARY KEY, ts_utc TEXT NOT NULL, detail TEXT)"
    )
    if ts is not None:
        conn.execute(
            "INSERT INTO heartbeat VALUES (?, ?, ?)",
            (component, ts.isoformat(timespec="seconds"), "loop ok"),
        )
    conn.commit()
    conn.close()
    return path


def _run(capsys, argv) -> tuple[int, dict]:
    code = healthcheck.main(argv)
    out = capsys.readouterr().out.strip().splitlines()
    assert len(out) == 1  # one-line JSON
    return code, json.loads(out[0])


def test_fresh_heartbeat_ok(tmp_path, capsys):
    db = _make_db(
        tmp_path / "live.db", datetime.now(timezone.utc) - timedelta(seconds=10)
    )
    code, status = _run(capsys, ["--db", str(db), "--max-age-seconds", "180"])
    assert code == 0
    assert status["ok"] is True and status["status"] == "fresh"
    assert 0 <= status["age_s"] < 180


def test_stale_heartbeat_fails(tmp_path, capsys):
    db = _make_db(
        tmp_path / "live.db", datetime.now(timezone.utc) - timedelta(seconds=600)
    )
    code, status = _run(capsys, ["--db", str(db), "--max-age-seconds", "180"])
    assert code == 1
    assert status["status"] == "stale" and status["age_s"] >= 600


def test_missing_db_fails(tmp_path, capsys):
    code, status = _run(capsys, ["--db", str(tmp_path / "nope.db")])
    assert code == 1
    assert status["status"] == "missing_db"


def test_missing_component_row_fails(tmp_path, capsys):
    db = _make_db(tmp_path / "live.db", datetime.now(timezone.utc), component="other")
    code, status = _run(capsys, ["--db", str(db), "--component", "daemon"])
    assert code == 1
    assert status["status"] == "missing_heartbeat"


def test_missing_table_fails(tmp_path, capsys):
    db = tmp_path / "empty.db"
    sqlite3.connect(db).close()
    code, status = _run(capsys, ["--db", str(db)])
    assert code == 1
    assert status["status"] == "db_error"


def test_path_with_spaces(tmp_path, capsys):
    d = tmp_path / "dir with spaces"
    d.mkdir()
    db = _make_db(d / "live.db", datetime.now(timezone.utc))
    code, _ = _run(capsys, ["--db", str(db)])
    assert code == 0


def test_alert_sent_on_failure_only(tmp_path, capsys, monkeypatch):
    import src.live.notify as notify

    sent = []

    class Fake:
        def send(self, alert):
            sent.append(alert)

    monkeypatch.setattr(notify, "notifier_from_env", lambda env=None: Fake())
    # Never load a real .env into the test process.
    fake_dotenv = types.ModuleType("dotenv")
    fake_dotenv.load_dotenv = lambda *a, **k: False
    monkeypatch.setitem(sys.modules, "dotenv", fake_dotenv)
    db = _make_db(tmp_path / "live.db", datetime.now(timezone.utc))
    assert healthcheck.main(["--db", str(db), "--alert"]) == 0
    assert sent == []
    assert healthcheck.main(["--db", str(tmp_path / "missing.db"), "--alert"]) == 1
    assert len(sent) == 1
    assert sent[0].severity is notify.Severity.CRITICAL
    capsys.readouterr()


@pytest.mark.parametrize("ts", ["2026-12-03T15:04:05+00:00", "2026-12-03T15:04:05Z"])
def test_parse_ts_variants(ts):
    assert healthcheck._parse_ts(ts) == datetime(
        2026, 12, 3, 15, 4, 5, tzinfo=timezone.utc
    )

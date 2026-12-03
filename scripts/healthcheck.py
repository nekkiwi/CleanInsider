#!/usr/bin/env python
"""Heartbeat healthcheck for the live trading daemon (stdlib only).

Reads ``heartbeat(component, ts_utc, detail)`` from the daemon's SQLite state DB
and checks the row for ``--component`` is younger than ``--max-age-seconds``.

Exit code 0 = healthy, 1 = stale / missing / DB missing or unreadable.
Always prints a single-line JSON status to stdout.

Used as the Docker HEALTHCHECK and as a host watchdog (cron / Windows Task
Scheduler) with ``--alert``, which pushes a CRITICAL alert through
``src.live.notify.notifier_from_env()`` when unhealthy.

    python scripts/healthcheck.py --db state/live.db --max-age-seconds 180 --alert
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]


def _parse_ts(value: str) -> datetime:
    text = value.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    ts = datetime.fromisoformat(text)
    if ts.tzinfo is None:  # be lenient: treat naive timestamps as UTC
        ts = ts.replace(tzinfo=timezone.utc)
    return ts


def check_heartbeat(
    db: Path,
    component: str = "daemon",
    max_age_s: float = 180,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Return a status dict; ``status["ok"]`` is the health verdict."""
    now = now or datetime.now(timezone.utc)
    status: dict[str, Any] = {
        "ok": False,
        "status": "unknown",
        "component": component,
        "age_s": None,
        "max_age_s": max_age_s,
        "ts_utc": None,
        "detail": None,
        "db": str(db),
        "checked_at": now.isoformat(timespec="seconds"),
    }
    if not db.is_file():
        status["status"] = "missing_db"
        return status

    try:
        uri = f"{db.resolve().as_uri()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True, timeout=5)
        try:
            row = conn.execute(
                "SELECT ts_utc, detail FROM heartbeat WHERE component = ?",
                (component,),
            ).fetchone()
        finally:
            conn.close()
    except sqlite3.Error as exc:
        status["status"] = "db_error"
        status["detail"] = f"{type(exc).__name__}: {exc}"
        return status

    if row is None:
        status["status"] = "missing_heartbeat"
        return status

    ts_raw, detail = row
    status["ts_utc"] = ts_raw
    status["detail"] = detail
    try:
        ts = _parse_ts(str(ts_raw))
    except ValueError:
        status["status"] = "bad_timestamp"
        return status

    age = (now - ts).total_seconds()
    status["age_s"] = round(age, 1)
    if age > max_age_s:
        status["status"] = "stale"
    elif age < -max_age_s:
        # Heartbeat far in the future -> clock skew between writer and checker.
        status["status"] = "future_timestamp"
    else:
        status["status"] = "fresh"
        status["ok"] = True
    return status


def _send_alert(status: dict[str, Any]) -> None:
    """Best effort: alerting failures must not change the exit code."""
    try:
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from src.live.notify import alert_missing_heartbeat, notifier_from_env
    except Exception as exc:  # noqa: BLE001
        print(
            json.dumps(
                {"alert": "unavailable", "error": f"{type(exc).__name__}: {exc}"}
            ),
            file=sys.stderr,
        )
        return
    try:
        # Watchdogs (cron / Task Scheduler) don't inherit the daemon's env; pick up
        # channel settings from the repo .env when python-dotenv is installed.
        # Existing environment variables win (override=False).
        from dotenv import load_dotenv

        load_dotenv(REPO_ROOT / ".env", override=False)
    except Exception:  # noqa: BLE001 - optional dependency
        pass
    try:
        detail = (
            f"component={status['component']} status={status['status']} "
            f"db={status['db']}"
        )
        notifier_from_env().send(
            alert_missing_heartbeat(status["age_s"], detail=detail)
        )
    except Exception as exc:  # noqa: BLE001
        print(
            json.dumps({"alert": "failed", "error": f"{type(exc).__name__}: {exc}"}),
            file=sys.stderr,
        )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Live daemon heartbeat healthcheck")
    p.add_argument("--db", default="state/live.db", help="SQLite state DB path")
    p.add_argument(
        "--max-age-seconds",
        type=float,
        default=180,
        help="Max heartbeat age before unhealthy (default 180)",
    )
    p.add_argument("--component", default="daemon", help="Heartbeat component")
    p.add_argument(
        "--alert",
        action="store_true",
        help="On failure, send an alert via notifier_from_env()",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    status = check_heartbeat(Path(args.db), args.component, args.max_age_seconds)
    print(json.dumps(status, default=str))
    if not status["ok"] and args.alert:
        _send_alert(status)
    return 0 if status["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python
"""Coverage watchdog: is some live daemon holding the control-plane lease?

During the daemon's poll window (``schedule.poll_start``..``poll_end`` ET) on a
NYSE trading day, a healthy deployment always has a lease in the control plane
(``live-control`` branch on GitHub Actions, ``control.json`` next to the DB
otherwise). If the lease is missing or expired by more than ``--grace-min``
minutes, nobody is watching filings or managing positions: exit 1 and, with
``--alert``, send a CRITICAL alert through ``notifier_from_env()``.

A lease released cleanly (session handoff) within the grace period is not a gap.

``--check-state`` also inspects the PUBLIC ``live-state`` snapshot: it must be
encrypted and, when ``STATE_ENCRYPTION_KEY`` is set, open with that key (a
mismatch means the next daemon session would refuse to start).

Always prints one JSON status line (control-plane fields only: lease holder
id, timestamps, kill flag). Exit 0 = covered / outside window, 1 = gap, the
control plane could not be read, or (``--check-state``) the snapshot is
plaintext / cannot be opened.

    python scripts/control_watchdog.py --config config/live.yaml --alert
    python scripts/control_watchdog.py --config config/live_b.yaml --alert  # variant B
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.live.config import load_config  # noqa: E402
from src.live.control import ControlError, make_control_plane  # noqa: E402
from src.live.market_calendar import MarketCalendar, to_et  # noqa: E402


def _iso(dt: datetime | None) -> str | None:
    return None if dt is None else dt.isoformat(timespec="seconds")


def check_coverage(
    config_path: str | Path,
    now: datetime | None = None,
    grace_min: float = 10.0,
    calendar: MarketCalendar | None = None,
) -> dict[str, Any]:
    """Return a status dict; ``status["ok"]`` is the verdict."""
    now = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    grace = timedelta(minutes=grace_min)
    status: dict[str, Any] = {
        "ok": True,
        "status": "unknown",
        "variant": None,
        "now": _iso(now),
        "grace_s": grace.total_seconds(),
        "in_window": False,
        "lease_holder": None,
        "lease_expires_at": None,
        "lease_released_at": None,
        "kill_switch": None,
        "flatten_pending": None,
        "detail": None,
    }
    cfg = load_config(config_path)
    status["variant"] = cfg.variant
    now_et = to_et(now)
    cal = calendar or MarketCalendar()
    in_window = (
        cal.is_trading_day(now_et.date())
        and cfg.schedule.poll_start <= now_et.time() <= cfg.schedule.poll_end
    )
    status["in_window"] = in_window

    try:
        plane = make_control_plane(cfg.state_sync, cfg.storage.db_path)
        state = plane.read()
    except (ControlError, ValueError) as exc:
        status.update(
            ok=False,
            status="control_error",
            detail=f"{type(exc).__name__}: {exc}",
        )
        return status

    lease = state.lease
    status.update(
        lease_holder=lease.holder if lease else None,
        lease_expires_at=_iso(lease.expires_at) if lease else None,
        lease_released_at=_iso(state.lease_released_at),
        kill_switch=state.kill_switch,
        flatten_pending=state.flatten_pending,
    )
    if not in_window:
        status["status"] = "outside_window"
        return status

    cutoff = now - grace
    if lease is not None:
        covered = lease.expires_at >= cutoff
    else:
        released = state.lease_released_at
        covered = released is not None and released >= cutoff
    if covered:
        status["status"] = "covered"
    else:
        status.update(
            ok=False,
            status="coverage_gap",
            detail="coverage gap: no live daemon holds the lease",
        )
    return status


def check_state(config_path: str | Path, status: dict[str, Any]) -> dict[str, Any]:
    """Add ``state_snapshot``; an unsafe snapshot fails the check."""
    from src.live.state_sync import STATE_OK, inspect_remote_state

    cfg = load_config(config_path)
    state = inspect_remote_state(cfg.state_sync)
    status["state_snapshot"] = state
    if state not in STATE_OK and status["ok"]:
        status.update(
            ok=False,
            status="state_unsafe",
            detail=f"live-state snapshot check: {state}",
        )
    elif state not in STATE_OK:
        status["detail"] = f"{status['detail']}; live-state snapshot: {state}"
    return status


def _send_alert(status: dict[str, Any]) -> None:
    """Best effort: alerting failures must not change the exit code."""
    try:
        from src.live.notify import Alert, Severity, notifier_from_env

        if status["status"] == "coverage_gap":
            title = "Coverage gap: no live daemon"
            body = (
                "coverage gap: no live daemon holds the lease "
                f"(holder={status['lease_holder']}, "
                f"expires_at={status['lease_expires_at']}, now={status['now']}). "
                "Filings are not being processed and exits are not managed."
            )
        elif status["status"] == "state_unsafe":
            title = "live-state snapshot unsafe"
            body = (
                f"{status['detail']}. plaintext = readable by anyone (rotate "
                "the paper keys, push an encrypted snapshot); key_missing / "
                "key_mismatch = the next daemon session will refuse to start "
                "(check the STATE_ENCRYPTION_KEY secret)."
            )
        else:
            title = "Control plane unreadable"
            body = f"watchdog cannot read the control plane: {status['detail']}"
        if status.get("variant"):
            # side-by-side variants share one alert channel: [A] / [B]
            title = f"[{status['variant']}] {title}"
        notifier_from_env().send(
            Alert(
                title=title,
                body=body,
                severity=Severity.CRITICAL,
                tags=("watchdog", "rotating_light"),
            )
        )
    except Exception as exc:  # noqa: BLE001
        print(
            json.dumps({"alert": "failed", "error": f"{type(exc).__name__}: {exc}"}),
            file=sys.stderr,
        )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Live daemon coverage watchdog")
    p.add_argument("--config", default="config/live.yaml", help="live.yaml path")
    p.add_argument(
        "--grace-min",
        type=float,
        default=10.0,
        help="Minutes a lease may be expired before it counts as a gap (default 10)",
    )
    p.add_argument(
        "--alert", action="store_true", help="On failure, send a CRITICAL alert"
    )
    p.add_argument(
        "--check-state",
        action="store_true",
        help="also verify the live-state snapshot is encrypted (and opens)",
    )
    return p


def main(
    argv: list[str] | None = None,
    now: datetime | None = None,
    calendar: MarketCalendar | None = None,
) -> int:
    args = build_parser().parse_args(argv)
    status = check_coverage(
        args.config, now=now, grace_min=args.grace_min, calendar=calendar
    )
    if args.check_state:
        status = check_state(args.config, status)
    print(json.dumps(status, default=str))
    _write_github_output(status)
    if not status["ok"] and args.alert:
        _send_alert(status)
    return 0 if status["ok"] else 1


def _write_github_output(status: dict[str, Any]) -> None:
    """Expose the verdict code to later workflow steps (``steps.<id>.outputs.status``).

    Only the fixed status code is written (covered / coverage_gap / ...): the
    repo is public and step outputs are visible. No-op outside GitHub Actions.
    """
    path = os.environ.get("GITHUB_OUTPUT")
    if not path:
        return
    try:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(f"status={status['status']}\n")
    except OSError as exc:  # best effort: never change the exit code
        print(
            json.dumps({"github_output": "failed", "error": type(exc).__name__}),
            file=sys.stderr,
        )


def _load_dotenv() -> None:
    """Host watchdogs (cron / Task Scheduler) don't inherit the daemon's env: pick
    up alert channels from the repo .env if python-dotenv is installed. Existing
    environment variables win."""
    try:
        from dotenv import load_dotenv

        load_dotenv(REPO_ROOT / ".env", override=False)
    except Exception:  # noqa: BLE001 - optional dependency
        pass


if __name__ == "__main__":
    _load_dotenv()
    sys.exit(main())

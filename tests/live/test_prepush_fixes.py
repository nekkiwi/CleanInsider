"""Regression tests for the pre-push security review (public-repo leak paths)."""

from __future__ import annotations

import io
import logging
import sys

import pytest

from src.live.config import LiveConfig
from src.live.logging_setup import setup_logging
from src.live.notify import (
    Alert,
    RedactingNotifier,
    Severity,
    alert_error,
    redact_amounts,
    trim_error_detail,
)
from src.live.state_crypto import generate_key
from src.live.state_sync import StateSyncError
from tests.live.fakes import RecordingNotifier
from tests.live.test_state_crypto import _push_state, _sync
from tests.live.test_state_sync import (  # noqa: F401  (pytest fixtures)
    _isolated_git_config,
    clone,
    origin,
)


@pytest.mark.parametrize(
    "raw, leaked",
    [
        ('{"available":"10","code":40310000,"existing_qty":"20"}', ["10", "20"]),
        ('{"day_trading_buying_power":"4000","code":40310000}', ["4000"]),
        ("account equity of 100000", ["100000"]),
        (
            "insufficient qty available for order (requested: 20, available: 10)",
            ["20", "10"],
        ),
    ],
)
def test_redaction_covers_broker_error_bodies(raw, leaked):
    out = redact_amounts(raw)
    for num in leaked:
        assert (
            f'"{num}"' not in out and f" {num}" not in out and f":{num}" not in out
        ), out


def test_redaction_keeps_percentages():
    assert "5.0%" in redact_amounts("TP +5.0% hit on AAPL")


def test_trim_error_detail_cuts_after_http_code():
    msg = 'BrokerRejected: submit: HTTP 403: {"available":"10","requested":"20"}'
    out = trim_error_detail(msg)
    assert out.startswith("BrokerRejected: submit: HTTP 403")
    assert "available" not in out and "10" not in out.split("HTTP 403")[1]


def test_redacting_notifier_trims_error_and_breaker_alerts():
    rec = RecordingNotifier()
    n = RedactingNotifier(rec)
    n.send(alert_error("entry", RuntimeError('submit: HTTP 403: {"equity":"123456"}')))
    n.send(
        Alert(
            "Circuit breaker OPEN",
            'Last: sweep: HTTP 422: {"cash":"5000"}',
            Severity.CRITICAL,
            ("circuit_breaker",),
        )
    )
    bodies = " ".join(a.body for a in rec.alerts)
    assert "123456" not in bodies and "5000" not in bodies
    assert "HTTP 403" in bodies and "HTTP 422" in bodies


def test_public_logging_handle_error_does_not_print_args(tmp_path, monkeypatch):
    err = io.StringIO()
    monkeypatch.setattr(sys, "stderr", err)
    old_raise = logging.raiseExceptions
    try:
        setup_logging(tmp_path, console=True, public=True)
        # format/argument mismatch -> Handler.handleError
        logging.getLogger("x").info("bad %s %s", {"equity": 123456.78})
        assert "123456" not in err.getvalue()
    finally:
        logging.raiseExceptions = old_raise
        logging.captureWarnings(False)
        for h in list(logging.getLogger().handlers):
            logging.getLogger().removeHandler(h)
            h.close()


def test_sweep_buffer_must_cover_one_slot():
    with pytest.raises(ValueError, match="cash_buffer_pct"):
        LiveConfig.model_validate(
            {
                "cash_sweep": {"enabled": True, "cash_buffer_pct": 0.05},
                "risk": {"per_name_pct": 0.10},
            }
        )
    LiveConfig.model_validate(
        {
            "cash_sweep": {"enabled": False, "cash_buffer_pct": 0.05},
            "risk": {"per_name_pct": 0.10},
        }
    )


def test_required_encryption_refuses_plaintext_snapshot(origin, tmp_path):  # noqa: F811
    _push_state(origin, tmp_path, None)  # plaintext snapshot on the branch
    sync = _sync(
        clone(origin, tmp_path / "r2"),
        tmp_path / "reader" / "live.db",
        generate_key(),
        require_encryption=True,
    )
    with pytest.raises(StateSyncError, match="NOT encrypted"):
        sync.pull()

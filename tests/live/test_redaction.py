"""alerts.redact_amounts: ntfy topics are readable by anyone who knows the name."""

from __future__ import annotations

import pytest

from src.live.config import LiveConfig
from src.live.notify import Alert, RedactingNotifier, alert_fill, redact_amounts
from tests.live.fakes import RecordingNotifier, et
from tests.live.test_trading_flow import _entered, make_env


@pytest.mark.parametrize(
    "text, expected",
    [
        ("FILL SELL (TP) 37 AAPL @ 123.45", "FILL SELL (TP) *** AAPL @ 123.45"),
        (
            "BUY 37 AAPL filled at 123.4500 (notional $4,567.65)",
            "BUY *** AAPL filled at 123.4500 (notional $***)",
        ),
        ("equity: 100,000.00 (+0.50% today)", "equity: *** (+0.50% today)"),
        (
            "realized P&L: 1,234.56 (+0.12% of equity)",
            "realized P&L: *** (+0.12% of equity)",
        ),
        ('{"buying_power":"1234.56","code":403}', '{"buying_power":"***","code":403}'),
        ("store qty 10 vs broker qty 12", "store qty *** vs broker qty ***"),
        ("cash $2.5k left", "cash $*** left"),
        # kept: percentages, returns, counts, bps, symbols
        ("max_drawdown 15.20% >= 15.00%", "max_drawdown 15.20% >= 15.00%"),
        ("signals: 3 accepted / 10 purchase events", None),
        ("sweep: ETF 40.0% of equity, strategy 50.0%, cash 10.0%", None),
        ("prereg: n=12 mean=+35.1bps t=1.20", None),
    ],
)
def test_redact_amounts(text, expected):
    assert redact_amounts(text) == (text if expected is None else expected)


def test_redacting_notifier_wraps_title_and_body():
    inner = RecordingNotifier()
    RedactingNotifier(inner).send(alert_fill("AAPL", "buy", 37, 50.0, "ci2-1-e0"))
    a = inner.alerts[0]
    assert a.title == "FILL BUY *** AAPL @ 50.00"
    assert "37" not in a.body and "1,850" not in a.body and "AAPL" in a.body
    RedactingNotifier(inner).send(Alert("t", "equity 5.0%"))
    assert inner.alerts[-1].body == "equity 5.0%"


def _report(tmp_path, redact: bool) -> str:
    base = LiveConfig()
    cfg = base.model_copy(
        update={"alerts": base.alerts.model_copy(update={"redact_amounts": redact})}
    )
    env = make_env(tmp_path, et(2026, 12, 1, 20, 6), cfg)
    env.daemon.daily_report(env.clock.now().date())
    return next(a.body for a in env.notifier.alerts if "summary" in a.tags)


def test_daily_report_redacted_by_default(tmp_path):
    assert LiveConfig().alerts.redact_amounts is True
    body = _report(tmp_path, True)
    assert "equity: ***" in body and "100,000" not in body
    assert "realized P&L: ***" in body


def test_daily_report_unredacted_when_disabled(tmp_path):
    body = _report(tmp_path, False)
    assert "equity: 100,000.00" in body


def test_fill_alert_from_daemon_is_redacted(tmp_path):
    env, coid = _entered(tmp_path)
    env.broker.fill(coid, 50.0)
    env.clock.advance(seconds=20)
    env.daemon.tick()
    fills = [a for a in env.notifier.alerts if "fill" in a.tags]
    assert fills, "no fill alert"
    for a in fills:
        assert "***" in a.title and "$" not in a.body.replace("$***", "")

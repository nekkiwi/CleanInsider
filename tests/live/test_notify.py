"""Tests for src.live.notify -- fakes only, no real notifications are sent."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.live.notify import (  # noqa: E402
    Alert,
    MultiNotifier,
    NotificationError,
    NtfyNotifier,
    NullNotifier,
    RateLimitedNotifier,
    Severity,
    SmtpNotifier,
    TelegramNotifier,
    alert_daily_summary,
    alert_error,
    alert_fill,
    alert_kill_switch,
    alert_missing_heartbeat,
    notifier_from_env,
)

# --------------------------------------------------------------------------- #
# Fakes
# --------------------------------------------------------------------------- #


class FakeResponse:
    def __init__(self, status: int = 200) -> None:
        self.status_code = status

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class FakeSession:
    def __init__(self, status: int = 200, exc: Exception | None = None) -> None:
        self.calls: list[dict] = []
        self.status = status
        self.exc = exc

    def post(self, url, **kwargs):
        self.calls.append({"url": url, **kwargs})
        if self.exc is not None:
            raise self.exc
        return FakeResponse(self.status)


class FakeSMTP:
    instances: list[FakeSMTP] = []

    def __init__(self, host, port, timeout=None) -> None:
        self.host = host
        self.port = port
        self.timeout = timeout
        self.started_tls = False
        self.login_args = None
        self.sent: list = []
        FakeSMTP.instances.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def starttls(self, context=None):
        self.started_tls = True

    def login(self, user, password):
        self.login_args = (user, password)

    def send_message(self, msg):
        self.sent.append(msg)


class RecordingNotifier:
    def __init__(self) -> None:
        self.alerts: list[Alert] = []

    def send(self, alert: Alert) -> None:
        self.alerts.append(alert)


class ExplodingNotifier:
    def send(self, alert: Alert) -> None:
        raise RuntimeError("boom")


@pytest.fixture(autouse=True)
def _reset_smtp():
    FakeSMTP.instances.clear()
    yield
    FakeSMTP.instances.clear()


ALERT = Alert(
    title="Test title", body="hello body", severity=Severity.WARNING, tags=("a", "b")
)


# --------------------------------------------------------------------------- #
# Channels
# --------------------------------------------------------------------------- #


def test_ntfy_request_shape():
    session = FakeSession()
    n = NtfyNotifier(
        "my-topic", "https://ntfy.example.com/", "tok-123", session=session
    )
    n.send(ALERT)
    (call,) = session.calls
    assert call["url"] == "https://ntfy.example.com/my-topic"
    assert call["data"] == b"hello body"
    assert call["timeout"] == 10
    h = call["headers"]
    assert h["Title"] == "Test title"
    assert h["Priority"] == "4"
    assert h["Tags"] == "a,b"
    assert h["Authorization"] == "Bearer tok-123"


@pytest.mark.parametrize(
    "sev,prio",
    [(Severity.INFO, "3"), (Severity.WARNING, "4"), (Severity.CRITICAL, "5")],
)
def test_ntfy_priority_mapping(sev, prio):
    session = FakeSession()
    NtfyNotifier("t", session=session).send(Alert("x", "y", sev))
    h = session.calls[0]["headers"]
    assert h["Priority"] == prio
    assert "Authorization" not in h
    assert "Tags" not in h
    assert session.calls[0]["url"] == "https://ntfy.sh/t"


def test_ntfy_non_ascii_title_is_header_safe():
    session = FakeSession()
    NtfyNotifier("t", session=session).send(Alert("Gewinn €\nline2", "b"))
    title = session.calls[0]["headers"]["Title"]
    assert title.startswith("=?UTF-8?B?") and title.isascii()
    assert "\n" not in title


def test_ntfy_http_error_raises_notification_error():
    with pytest.raises(NotificationError):
        NtfyNotifier("t", session=FakeSession(status=500)).send(ALERT)


def test_smtp_message_shape():
    n = SmtpNotifier(
        "smtp.example.com",
        587,
        "user@example.com",
        "pw-secret",
        "bot@example.com",
        ["a@example.com", "b@example.com"],
        smtp_factory=FakeSMTP,
    )
    n.send(Alert("Kill", "body text", Severity.CRITICAL))
    (smtp,) = FakeSMTP.instances
    assert (smtp.host, smtp.port) == ("smtp.example.com", 587)
    assert smtp.started_tls
    assert smtp.login_args == ("user@example.com", "pw-secret")
    (msg,) = smtp.sent
    assert msg["Subject"] == "[CRITICAL] Kill"
    assert msg["From"] == "bot@example.com"
    assert msg["To"] == "a@example.com, b@example.com"
    assert "body text" in msg.get_content()


def test_smtp_no_starttls_no_login():
    n = SmtpNotifier(
        "h", 25, None, None, "bot@x", ["a@x"], starttls=False, smtp_factory=FakeSMTP
    )
    n.send(ALERT)
    (smtp,) = FakeSMTP.instances
    assert not smtp.started_tls
    assert smtp.login_args is None
    assert len(smtp.sent) == 1


def test_telegram_request_shape():
    session = FakeSession()
    TelegramNotifier("123:ABC", "-1001", session=session).send(ALERT)
    (call,) = session.calls
    assert call["url"] == "https://api.telegram.org/bot123:ABC/sendMessage"
    payload = call["json"]
    assert payload["chat_id"] == "-1001"
    assert payload["text"].startswith("[WARNING] Test title")
    assert "hello body" in payload["text"]
    assert payload["disable_notification"] is False


def test_telegram_truncates_long_messages():
    session = FakeSession()
    TelegramNotifier("t", "c", session=session).send(Alert("x", "y" * 10000))
    assert len(session.calls[0]["json"]["text"]) == 4096


def test_null_notifier_noop():
    NullNotifier().send(ALERT)


# --------------------------------------------------------------------------- #
# Composition
# --------------------------------------------------------------------------- #


def test_multi_failure_does_not_block_others(caplog):
    good1, good2 = RecordingNotifier(), RecordingNotifier()
    multi = MultiNotifier([good1, ExplodingNotifier(), good2])
    with caplog.at_level(logging.ERROR, logger="src.live.notify"):
        multi.send(ALERT)  # must not raise
    assert good1.alerts == [ALERT]
    assert good2.alerts == [ALERT]
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1
    assert errors[0].exc_info is not None
    assert "ExplodingNotifier" in errors[0].getMessage()


def test_multi_real_channel_failure_swallowed():
    good = RecordingNotifier()
    bad = NtfyNotifier("t", session=FakeSession(exc=ConnectionError("down")))
    MultiNotifier([bad, good]).send(ALERT)
    assert good.alerts == [ALERT]


def test_rate_limit_suppresses_duplicates_and_bypasses_critical():
    now = [1000.0]
    inner = RecordingNotifier()
    rl = RateLimitedNotifier(inner, min_interval_s=300, clock=lambda: now[0])

    rl.send(Alert("dup", "1", Severity.WARNING))
    rl.send(Alert("dup", "2", Severity.WARNING))  # suppressed
    rl.send(Alert("other", "3"))  # different title passes
    rl.send(Alert("dup", "4", Severity.CRITICAL))  # critical bypasses
    rl.send(Alert("dup", "5", Severity.CRITICAL))  # critical bypasses again
    assert [a.body.split("\n")[0] for a in inner.alerts] == ["1", "3", "4", "5"]
    # The next delivered alert with that title reports the dropped duplicate.
    assert "1 duplicate alert(s) suppressed" in inner.alerts[2].body

    # A critical send also restarts the window for that title.
    now[0] += 100
    rl.send(Alert("dup", "6", Severity.WARNING))  # suppressed (100s after "5")
    now[0] += 201
    rl.send(Alert("dup", "7", Severity.WARNING))  # 301s after "5" -> delivered
    assert inner.alerts[-1].body.startswith("7")
    assert "1 duplicate alert(s) suppressed" in inner.alerts[-1].body
    assert len(inner.alerts) == 5


def test_rate_limit_window_measured_from_last_send():
    now = [0.0]
    inner = RecordingNotifier()
    rl = RateLimitedNotifier(inner, min_interval_s=60, clock=lambda: now[0])
    rl.send(Alert("x", "a"))
    now[0] = 59
    rl.send(Alert("x", "b"))
    now[0] = 60
    rl.send(Alert("x", "c"))
    assert len(inner.alerts) == 2


# --------------------------------------------------------------------------- #
# Env wiring
# --------------------------------------------------------------------------- #


def test_env_none_configured_gives_null():
    assert isinstance(notifier_from_env({}), NullNotifier)
    assert isinstance(notifier_from_env({"NTFY_TOPIC": "  "}), NullNotifier)


def test_env_all_channels():
    env = {
        "NTFY_TOPIC": "topic-x",
        "NTFY_TOKEN": "ntfy-secret",
        "SMTP_HOST": "smtp.example.com",
        "SMTP_PORT": "2525",
        "SMTP_USER": "u@example.com",
        "SMTP_PASSWORD": "smtp-secret",
        "SMTP_TO": "a@example.com, b@example.com",
        "SMTP_STARTTLS": "false",
        "TELEGRAM_BOT_TOKEN": "tg-secret",
        "TELEGRAM_CHAT_ID": "42",
    }
    n = notifier_from_env(env)
    assert isinstance(n, MultiNotifier)
    kinds = [type(c) for c in n.notifiers]
    assert kinds == [NtfyNotifier, SmtpNotifier, TelegramNotifier]
    ntfy, smtp, tg = n.notifiers
    assert ntfy.url == "https://ntfy.sh/topic-x"
    assert smtp.port == 2525
    assert smtp.sender == "u@example.com"  # SMTP_FROM falls back to SMTP_USER
    assert smtp.recipients == ("a@example.com", "b@example.com")
    assert smtp.starttls is False
    assert tg.chat_id == "42"


def test_env_incomplete_channels_skipped():
    env = {"TELEGRAM_BOT_TOKEN": "x", "SMTP_HOST": "h"}  # no chat id, no SMTP_TO
    assert isinstance(notifier_from_env(env), NullNotifier)


def test_env_single_channel_still_multi_never_raises():
    n = notifier_from_env({"NTFY_TOPIC": "t"})
    assert isinstance(n, MultiNotifier)
    n.notifiers[0]._session = FakeSession(exc=ConnectionError("down"))
    n.send(ALERT)  # must not raise


def test_no_secrets_in_log_output(caplog):
    secrets = {
        "NTFY_TOKEN": "ntfy-SECRET-111",
        "NTFY_TOPIC": "topic-SECRET-000",
        "SMTP_PASSWORD": "smtp-SECRET-222",
        "TELEGRAM_BOT_TOKEN": "999:tg-SECRET-333",
    }
    env = {
        **secrets,
        "SMTP_HOST": "smtp.example.com",
        "SMTP_USER": "u@example.com",
        "SMTP_TO": "a@example.com",
        "TELEGRAM_CHAT_ID": "42",
    }
    with caplog.at_level(logging.DEBUG, logger="src.live.notify"):
        n = notifier_from_env(env)
        ntfy, smtp, tg = n.notifiers
        # Every channel fails with an error whose text embeds the secret.
        ntfy._session = FakeSession(
            exc=ConnectionError(
                f"https://ntfy.sh/{secrets['NTFY_TOPIC']} {secrets['NTFY_TOKEN']}"
            )
        )
        tg._session = FakeSession(
            exc=ConnectionError(
                f"Max retries for url: /bot{secrets['TELEGRAM_BOT_TOKEN']}/sendMessage"
            )
        )

        class LeakySMTP(FakeSMTP):
            def login(self, user, password):
                raise RuntimeError(f"auth failed for {user}:{password}")

        smtp._smtp_factory = LeakySMTP
        n.send(ALERT)
        repr(n)

    assert len([r for r in caplog.records if r.levelno == logging.ERROR]) == 3
    text = caplog.text
    for value in secrets.values():
        assert value not in text
    assert "***" in text


# --------------------------------------------------------------------------- #
# Formatters
# --------------------------------------------------------------------------- #


def test_formatters():
    f = alert_fill("AAPL", "buy", 10, 187.5, "ci-abc")
    assert f.title == "FILL BUY 10 AAPL @ 187.50"
    assert "ci-abc" in f.body and "$1,875.00" in f.body
    assert f.severity is Severity.INFO

    e = alert_error("submit order", ValueError("bad qty"))
    assert e.title == "ERROR: submit order"
    assert e.body == "ValueError: bad qty"
    assert e.severity is Severity.WARNING
    assert alert_error("ctx", "plain msg").body == "plain msg"

    k = alert_kill_switch("daily loss -3%")
    assert k.severity is Severity.CRITICAL and "daily loss -3%" in k.body

    s = alert_daily_summary(["a", "b"], day="2026-12-03")
    assert s.title == "Daily summary 2026-12-03" and s.body == "a\nb"
    assert alert_daily_summary([]).body == "(no activity)"

    h = alert_missing_heartbeat(245.4)
    assert h.severity is Severity.CRITICAL and "245s" in h.body
    assert "missing" in alert_missing_heartbeat(None).body

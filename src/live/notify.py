"""Operator alerting for the live trading daemon.

Channels (all optional, configured from environment variables):

* ntfy      -- ``NTFY_TOPIC`` (+ ``NTFY_SERVER``, default https://ntfy.sh; ``NTFY_TOKEN``)
* SMTP      -- ``SMTP_HOST``, ``SMTP_PORT`` (587), ``SMTP_USER``, ``SMTP_PASSWORD``,
               ``SMTP_FROM``, ``SMTP_TO`` (comma list), ``SMTP_STARTTLS`` (true)
* Telegram  -- ``TELEGRAM_BOT_TOKEN``, ``TELEGRAM_CHAT_ID``

Design rules:

* Alerting must never crash the trading loop. :class:`MultiNotifier` (what
  :func:`notifier_from_env` returns whenever a channel is configured) swallows
  and logs every channel failure at ERROR level.
* Secret values (tokens, passwords) are never logged. Channel errors whose text
  could embed a secret (e.g. the Telegram bot token is part of the URL) are
  re-raised with the secret redacted and the original exception chain dropped.
"""

from __future__ import annotations

import base64
import dataclasses
import logging
import os
import re
import smtplib
import ssl
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from email.message import EmailMessage
from enum import Enum
from typing import Any, Protocol

logger = logging.getLogger(__name__)

DEFAULT_NTFY_SERVER = "https://ntfy.sh"
DEFAULT_SMTP_PORT = 587
TELEGRAM_API = "https://api.telegram.org"
TELEGRAM_MAX_CHARS = 4096
_REDACTED = "***"


class Severity(str, Enum):
    LOW = "low"
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


NTFY_PRIORITY: dict[Severity, int] = {
    Severity.LOW: 2,
    Severity.INFO: 3,
    Severity.WARNING: 4,
    Severity.CRITICAL: 5,
}

_SEVERITY_PREFIX: dict[Severity, str] = {
    Severity.LOW: "[LOW]",
    Severity.INFO: "[INFO]",
    Severity.WARNING: "[WARNING]",
    Severity.CRITICAL: "[CRITICAL]",
}


@dataclass(frozen=True)
class Alert:
    title: str
    body: str
    severity: Severity = Severity.INFO
    tags: tuple[str, ...] = ()


class Notifier(Protocol):
    def send(self, alert: Alert) -> None: ...


class NotificationError(RuntimeError):
    """A channel failed to deliver an alert (message already secret-redacted)."""


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _redact(text: str, secrets: Iterable[str | None]) -> str:
    for secret in secrets:
        if secret:
            text = text.replace(secret, _REDACTED)
    return text


def _one_line(text: str) -> str:
    """Collapse CR/LF so a value is safe in a header / subject line."""
    return " ".join(text.splitlines()).strip()


def _header_value(text: str) -> str:
    """HTTP headers must be latin-1; encode non-ASCII as RFC 2047 (ntfy supports it)."""
    text = _one_line(text)
    if text.isascii():
        return text
    encoded = base64.b64encode(text.encode("utf-8")).decode("ascii")
    return f"=?UTF-8?B?{encoded}?="


def _default_session() -> Any:
    import requests  # local import: keeps this module importable without requests

    return requests.Session()


def _post(
    session: Any,
    url: str,
    *,
    secrets: Sequence[str | None],
    channel: str,
    timeout: float,
    **kwargs: Any,
) -> None:
    """POST and raise :class:`NotificationError` (secret-redacted) on any failure."""
    try:
        resp = session.post(url, timeout=timeout, **kwargs)
        resp.raise_for_status()
    except Exception as exc:  # noqa: BLE001 - re-raised sanitized below
        msg = _redact(f"{type(exc).__name__}: {exc}", secrets)
        raise NotificationError(f"{channel} delivery failed: {msg}") from None


# --------------------------------------------------------------------------- #
# Channels
# --------------------------------------------------------------------------- #


class NullNotifier:
    """Drops alerts (still logs them at DEBUG so nothing is invisible)."""

    def send(self, alert: Alert) -> None:
        logger.debug("NullNotifier dropped alert: %s", alert.title)


class NtfyNotifier:
    def __init__(
        self,
        topic: str,
        server: str = DEFAULT_NTFY_SERVER,
        token: str | None = None,
        session: Any | None = None,
        timeout: float = 10,
    ) -> None:
        if not topic:
            raise ValueError("ntfy topic is required")
        self.topic = topic
        self.server = (server or DEFAULT_NTFY_SERVER).rstrip("/")
        self._token = token or None
        self._session = session
        self.timeout = timeout

    @property
    def url(self) -> str:
        return f"{self.server}/{self.topic}"

    def send(self, alert: Alert) -> None:
        if self._session is None:
            self._session = _default_session()
        headers = {
            "Title": _header_value(alert.title),
            "Priority": str(NTFY_PRIORITY[alert.severity]),
        }
        if alert.tags:
            headers["Tags"] = _header_value(",".join(alert.tags))
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        _post(
            self._session,
            self.url,
            data=(alert.body or alert.title).encode("utf-8"),
            headers=headers,
            secrets=(self._token, self.topic),
            channel="ntfy",
            timeout=self.timeout,
        )
        logger.debug("ntfy alert sent: %s", alert.title)

    def __repr__(self) -> str:
        return f"NtfyNotifier(server={self.server!r})"


class SmtpNotifier:
    def __init__(
        self,
        host: str,
        port: int,
        user: str | None,
        password: str | None,
        sender: str,
        recipients: Sequence[str],
        starttls: bool = True,
        smtp_factory: Callable[..., Any] = smtplib.SMTP,
        timeout: float = 20,
    ) -> None:
        if not host:
            raise ValueError("SMTP host is required")
        if not recipients:
            raise ValueError("at least one SMTP recipient is required")
        if not sender:
            raise ValueError("SMTP sender is required")
        self.host = host
        self.port = int(port)
        self.user = user or None
        self._password = password or None
        self.sender = sender
        self.recipients = tuple(recipients)
        self.starttls = starttls
        self._smtp_factory = smtp_factory
        self.timeout = timeout

    def build_message(self, alert: Alert) -> EmailMessage:
        msg = EmailMessage()
        msg["Subject"] = _one_line(f"{_SEVERITY_PREFIX[alert.severity]} {alert.title}")
        msg["From"] = self.sender
        msg["To"] = ", ".join(self.recipients)
        if alert.severity is Severity.CRITICAL:
            msg["X-Priority"] = "1"
        body = alert.body
        if alert.tags:
            body = f"{body}\n\ntags: {', '.join(alert.tags)}"
        msg.set_content(body)
        return msg

    def send(self, alert: Alert) -> None:
        msg = self.build_message(alert)
        try:
            with self._smtp_factory(self.host, self.port, timeout=self.timeout) as smtp:
                if self.starttls:
                    smtp.starttls(context=ssl.create_default_context())
                if self.user and self._password:
                    smtp.login(self.user, self._password)
                smtp.send_message(msg)
        except Exception as exc:  # noqa: BLE001 - re-raised sanitized below
            detail = _redact(f"{type(exc).__name__}: {exc}", (self._password,))
            raise NotificationError(f"smtp delivery failed: {detail}") from None
        logger.debug("smtp alert sent: %s", alert.title)

    def __repr__(self) -> str:
        return f"SmtpNotifier(host={self.host!r}, port={self.port})"


class TelegramNotifier:
    def __init__(
        self,
        bot_token: str,
        chat_id: str,
        session: Any | None = None,
        timeout: float = 10,
    ) -> None:
        if not bot_token or not chat_id:
            raise ValueError("telegram bot_token and chat_id are required")
        self._bot_token = bot_token
        self.chat_id = str(chat_id)
        self._session = session
        self.timeout = timeout

    def format_text(self, alert: Alert) -> str:
        text = f"{_SEVERITY_PREFIX[alert.severity]} {alert.title}"
        if alert.body:
            text = f"{text}\n\n{alert.body}"
        if alert.tags:
            text = f"{text}\n\n" + " ".join(f"#{t}" for t in alert.tags)
        if len(text) > TELEGRAM_MAX_CHARS:
            text = text[: TELEGRAM_MAX_CHARS - 3] + "..."
        return text

    def send(self, alert: Alert) -> None:
        if self._session is None:
            self._session = _default_session()
        _post(
            self._session,
            f"{TELEGRAM_API}/bot{self._bot_token}/sendMessage",
            json={
                "chat_id": self.chat_id,
                "text": self.format_text(alert),
                "disable_web_page_preview": True,
                "disable_notification": alert.severity in (Severity.LOW, Severity.INFO),
            },
            secrets=(self._bot_token,),
            channel="telegram",
            timeout=self.timeout,
        )
        logger.debug("telegram alert sent: %s", alert.title)

    def __repr__(self) -> str:
        return "TelegramNotifier()"


# --------------------------------------------------------------------------- #
# Composition
# --------------------------------------------------------------------------- #


class MultiNotifier:
    """Fan out to every channel. Never raises; channel failures are logged."""

    def __init__(self, notifiers: Iterable[Notifier]) -> None:
        self.notifiers: tuple[Notifier, ...] = tuple(notifiers)

    def send(self, alert: Alert) -> None:
        for notifier in self.notifiers:
            try:
                notifier.send(alert)
            except Exception:  # noqa: BLE001 - alerting must never crash trading
                logger.error(
                    "alert channel %s failed for alert %r",
                    type(notifier).__name__,
                    alert.title,
                    exc_info=True,
                )

    def __repr__(self) -> str:
        return f"MultiNotifier({list(self.notifiers)!r})"


class RateLimitedNotifier:
    """Suppress repeat alerts with the same title within ``min_interval_s``.

    CRITICAL alerts always pass. The next alert sent after a suppression window
    notes how many duplicates were dropped.
    """

    def __init__(
        self,
        inner: Notifier,
        min_interval_s: float = 300,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.inner = inner
        self.min_interval_s = float(min_interval_s)
        self._clock = clock
        self._last_sent: dict[str, float] = {}
        self._suppressed: dict[str, int] = {}
        self._lock = threading.Lock()

    def send(self, alert: Alert) -> None:
        now = self._clock()
        with self._lock:
            last = self._last_sent.get(alert.title)
            if (
                alert.severity is not Severity.CRITICAL
                and last is not None
                and now - last < self.min_interval_s
            ):
                self._suppressed[alert.title] = self._suppressed.get(alert.title, 0) + 1
                logger.debug("rate-limited duplicate alert: %s", alert.title)
                return
            self._last_sent[alert.title] = now
            dropped = self._suppressed.pop(alert.title, 0)
        if dropped:
            alert = dataclasses.replace(
                alert,
                body=f"{alert.body}\n\n({dropped} duplicate alert(s) suppressed)",
            )
        self.inner.send(alert)


# --------------------------------------------------------------------------- #
# Environment wiring
# --------------------------------------------------------------------------- #


def _env_str(env: Mapping[str, str], key: str) -> str | None:
    value = env.get(key)
    if value is None:
        return None
    value = value.strip()
    return value or None


def _env_bool(env: Mapping[str, str], key: str, default: bool) -> bool:
    value = _env_str(env, key)
    if value is None:
        return default
    return value.lower() in {"1", "true", "yes", "on", "y"}


def notifier_from_env(env: Mapping[str, str] | None = None) -> Notifier:
    """Build a :class:`MultiNotifier` of configured channels (NullNotifier if none)."""
    env = os.environ if env is None else env
    channels: list[Notifier] = []

    topic = _env_str(env, "NTFY_TOPIC")
    if topic:
        channels.append(
            NtfyNotifier(
                topic=topic,
                server=_env_str(env, "NTFY_SERVER") or DEFAULT_NTFY_SERVER,
                token=_env_str(env, "NTFY_TOKEN"),
            )
        )

    smtp_host = _env_str(env, "SMTP_HOST")
    if smtp_host:
        recipients = [
            r.strip() for r in (_env_str(env, "SMTP_TO") or "").split(",") if r.strip()
        ]
        user = _env_str(env, "SMTP_USER")
        sender = _env_str(env, "SMTP_FROM") or user
        port_raw = _env_str(env, "SMTP_PORT")
        try:
            port = int(port_raw) if port_raw else DEFAULT_SMTP_PORT
        except ValueError:
            logger.warning(
                "SMTP_PORT is not an integer; using default %d", DEFAULT_SMTP_PORT
            )
            port = DEFAULT_SMTP_PORT
        if not recipients:
            logger.warning("SMTP_HOST set but SMTP_TO empty; email alerts disabled")
        elif not sender:
            logger.warning(
                "SMTP_HOST set but neither SMTP_FROM nor SMTP_USER; email alerts disabled"
            )
        else:
            channels.append(
                SmtpNotifier(
                    host=smtp_host,
                    port=port,
                    user=user,
                    password=_env_str(env, "SMTP_PASSWORD"),
                    sender=sender,
                    recipients=recipients,
                    starttls=_env_bool(env, "SMTP_STARTTLS", True),
                )
            )

    bot_token = _env_str(env, "TELEGRAM_BOT_TOKEN")
    chat_id = _env_str(env, "TELEGRAM_CHAT_ID")
    if bot_token and chat_id:
        channels.append(TelegramNotifier(bot_token=bot_token, chat_id=chat_id))
    elif bot_token or chat_id:
        logger.warning(
            "Telegram needs both TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID; "
            "telegram alerts disabled"
        )

    if not channels:
        logger.info("no alert channels configured; alerts are disabled")
        return NullNotifier()
    logger.info(
        "alert channels configured: %s",
        ", ".join(type(c).__name__ for c in channels),
    )
    return MultiNotifier(channels)


# --------------------------------------------------------------------------- #
# Amount redaction (ntfy topics are readable by anyone who knows the name)
# --------------------------------------------------------------------------- #
AMOUNT_REDACTED = "***"
_NUM = r"[-+]?\d[\d,]*(?:\.\d+)?"
# a number that is not part of a longer number and not a percentage
_NOT_PCT = r"(?![\d.,]|\s*%)"
_REDACTIONS: tuple[tuple[re.Pattern[str], str], ...] = (
    # $1,234.56 / $ 12k / -$5
    (re.compile(r"-?\$\s?" + _NUM + r"(?:\s?[kKmMbB]\b)?"), "$" + AMOUNT_REDACTED),
    # FILL BUY 37 AAPL / SELL (TP) 12.5 MSFT: the quantity
    (
        re.compile(r"\b(BUY|SELL)((?:\s*\([^)]*\))?)\s+\d[\d,]*(?:\.\d+)?\b"),
        r"\1\2 " + AMOUNT_REDACTED,
    ),
    # equity: 100,000.00 / "buying_power":"1234.5" / qty 37 / P&L -12.30
    (
        re.compile(
            r"(?i)(?<![A-Za-z])(equity|last_equity|cash|buying[ _]power|notional|"
            r"high[- _]water|p&l|pnl|qty|quantity|filled_qty|existing_qty|"
            r"held_for_orders|cost[ _]basis|market[ _]value|portfolio[ _]value|"
            r"available|requested|balance|shares|yield accrued)"
            r"(\W{0,4}|\s+of\s+)(" + _NUM + r")" + _NOT_PCT
        ),
        r"\1\2" + AMOUNT_REDACTED,
    ),
    # any numeric value inside a JSON-ish broker error body: "key":"123.4"
    # (error code / HTTP status stay readable)
    (
        re.compile(r'("(?!code"|status")[A-Za-z_]+"\s*:\s*"?)' + _NUM + _NOT_PCT),
        r"\1" + AMOUNT_REDACTED,
    ),
)

# error alerts can embed raw broker bodies: keep only "<type>: <what>: HTTP <code>"
_ERROR_TAGS = frozenset({"error", "circuit_breaker"})
_HTTP_CODE = re.compile(r"HTTP \d{3}")


def trim_error_detail(text: str) -> str:
    """Cut an error message after its HTTP status (or after 200 chars); the
    full detail stays in the encrypted file log."""
    m = _HTTP_CODE.search(text)
    if m:
        return text[: m.end()] + " (details in encrypted log)"
    if len(text) <= 200:
        return text
    return text[:200] + "... (details in encrypted log)"


def redact_amounts(text: str) -> str:
    """Strip dollar amounts, account balances and share quantities; keep
    percentages, returns, counts, prices and symbols."""
    for pat, repl in _REDACTIONS:
        text = pat.sub(repl, text)
    return text


class RedactingNotifier:
    """Wraps a notifier and runs :func:`redact_amounts` over title and body
    (``alerts.redact_amounts``, default on)."""

    def __init__(self, inner: "Notifier") -> None:
        self.inner = inner

    def send(self, alert: Alert) -> None:
        body = alert.body
        if _ERROR_TAGS.intersection(alert.tags):
            body = trim_error_detail(body)
        self.inner.send(
            replace(
                alert,
                title=redact_amounts(alert.title),
                body=redact_amounts(body),
            )
        )


class PrefixingNotifier:
    """Prefixes every alert title with the instance tag (``[A]`` / ``[B]``)
    so side-by-side variants sharing one alert channel stay distinguishable.
    Idempotent: an already-prefixed title is left alone."""

    def __init__(self, inner: "Notifier", prefix: str) -> None:
        self.inner = inner
        self.prefix = prefix.strip()

    def send(self, alert: Alert) -> None:
        if not self.prefix or alert.title.startswith(self.prefix + " "):
            self.inner.send(alert)
            return
        self.inner.send(replace(alert, title=f"{self.prefix} {alert.title}"))


# --------------------------------------------------------------------------- #
# Alert formatters
# --------------------------------------------------------------------------- #


def _fmt_num(value: float) -> str:
    return f"{float(value):g}"


def alert_fill(
    symbol: str,
    side: str,
    qty: float,
    price: float,
    client_order_id: str,
) -> Alert:
    side_u = str(side).upper()
    notional = float(qty) * float(price)
    return Alert(
        title=f"FILL {side_u} {_fmt_num(qty)} {symbol} @ {float(price):.2f}",
        body=(
            f"{side_u} {_fmt_num(qty)} {symbol} filled at {float(price):.4f} "
            f"(notional ${notional:,.2f})\nclient_order_id: {client_order_id}"
        ),
        severity=Severity.INFO,
        tags=("fill", str(side).lower(), symbol),
    )


def alert_error(
    context: str,
    exc_or_msg: BaseException | str,
    severity: Severity = Severity.WARNING,
) -> Alert:
    if isinstance(exc_or_msg, BaseException):
        detail = f"{type(exc_or_msg).__name__}: {exc_or_msg}"
    else:
        detail = str(exc_or_msg)
    return Alert(
        title=f"ERROR: {context}",
        body=detail,
        severity=severity,
        tags=("error", "warning"),
    )


def alert_kill_switch(reason: str) -> Alert:
    return Alert(
        title="KILL SWITCH TRIPPED",
        body=(
            f"Reason: {reason}\n\nNew entries are halted. Investigate, then run "
            "`python run_live.py reset-kill-switch --config config/live.yaml`."
        ),
        severity=Severity.CRITICAL,
        tags=("kill_switch", "rotating_light"),
    )


def alert_daily_summary(lines: Sequence[str], day: str | None = None) -> Alert:
    title = f"Daily summary {day}" if day else "Daily summary"
    return Alert(
        title=title,
        body="\n".join(lines) if lines else "(no activity)",
        severity=Severity.LOW,
        tags=("summary", "bar_chart"),
    )


def alert_missing_heartbeat(age_s: float | None, detail: str = "") -> Alert:
    if age_s is None:
        body = "Daemon heartbeat is missing."
    else:
        body = f"Daemon heartbeat is {float(age_s):.0f}s old."
    if detail:
        body = f"{body}\n{detail}"
    body += "\nThe trading daemon may be down or hung; check logs and `status`."
    return Alert(
        title="Heartbeat stale",
        body=body,
        severity=Severity.CRITICAL,
        tags=("heartbeat", "rotating_light"),
    )


__all__ = [
    "Alert",
    "MultiNotifier",
    "NotificationError",
    "Notifier",
    "NtfyNotifier",
    "NullNotifier",
    "RateLimitedNotifier",
    "RedactingNotifier",
    "Severity",
    "SmtpNotifier",
    "TelegramNotifier",
    "alert_daily_summary",
    "alert_error",
    "alert_fill",
    "alert_kill_switch",
    "alert_missing_heartbeat",
    "notifier_from_env",
    "redact_amounts",
]

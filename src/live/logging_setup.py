"""Logging for the live daemon.

Full JSON lines always go to ``logs/live/live.jsonl`` (daily rotation). That
file may hold account data; on GitHub Actions it is shipped only encrypted
(``run_live.py seal-logs``).

The console has two modes:

* ``full`` (local / VPS / Docker): the same JSON lines on stderr.
* ``public`` (GitHub Actions -- the repo and therefore the job logs are
  PUBLIC): an allow-list. Only

  - lines from the ``live.status`` logger (coarse status: started, heartbeat
    counts, stopped -- callers must put nothing but counts/flags there),
  - WARNING+ from our own loggers as the STATIC message template (``%s``
    arguments, ``extra`` fields and exception text are dropped; only the
    exception TYPE is shown),
  - WARNING+ from third-party loggers as ``<level> <logger>`` only,

  reach stdout. Uncaught exceptions (main thread and threads) are logged to the
  file and reported on stderr by type only, so a traceback can never print
  account data or secrets. Static templates are safe because the codebase does
  not build log messages with f-strings / concatenation (pinned by a test).
"""

from __future__ import annotations

import json
import logging
import logging.handlers
import os
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping, Optional, TextIO

STATUS_LOGGER = "live.status"
OWN_LOGGER_PREFIXES = ("src.", "run_live", "live.")
CONSOLE_ENV = "LIVE_CONSOLE"

_RESERVED = set(logging.LogRecord("", 0, "", 0, "", (), None).__dict__.keys()) | {
    "message",
    "asctime",
}


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": datetime.fromtimestamp(record.created, timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        for k, v in record.__dict__.items():
            if k not in _RESERVED and not k.startswith("_"):
                payload[k] = v
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def _is_own(name: str) -> bool:
    return name.startswith(OWN_LOGGER_PREFIXES) or name == "__main__"


class PublicConsoleFilter(logging.Filter):
    """Allow-list for the public console (see module docstring)."""

    def filter(self, record: logging.LogRecord) -> bool:
        if record.name == STATUS_LOGGER:
            return True
        return record.levelno >= logging.WARNING


class PublicConsoleFormatter(logging.Formatter):
    """One plain line per record; never args / extras / exception text."""

    def format(self, record: logging.LogRecord) -> str:
        ts = datetime.fromtimestamp(record.created, timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
        if record.name == STATUS_LOGGER:
            text = record.getMessage()  # status lines carry counts only
        elif _is_own(record.name) and isinstance(record.msg, str):
            text = record.msg  # static template; arguments withheld
        else:
            text = "(details in the encrypted log)"
        if record.exc_info and record.exc_info[0] is not None:
            text += f" [{record.exc_info[0].__name__}]"
        text = " ".join(text.split())  # one line
        return f"{ts} {record.levelname} {record.name}: {text}"


def is_public_console(env: Mapping[str, str] | None = None) -> bool:
    """Public console on GitHub Actions (or ``LIVE_CONSOLE=public``)."""
    env = os.environ if env is None else env
    mode = env.get(CONSOLE_ENV, "").strip().lower()
    return mode == "public" or env.get("GITHUB_ACTIONS", "").lower() == "true"


def gh_add_mask(value: Optional[str], stream: TextIO | None = None) -> None:
    """Ask GitHub Actions to mask ``value`` in all later log output.

    No-op outside Actions or for short values (masking "1" would garble logs).
    Repo secrets are masked automatically; use this for DERIVED values.
    """
    if not value or len(str(value)) < 4 or os.environ.get("GITHUB_ACTIONS") != "true":
        return
    out = stream or sys.stdout
    for line in str(value).splitlines():
        if line.strip():
            out.write(f"::add-mask::{line.strip()}\n")
    out.flush()


def install_public_excepthooks() -> None:
    """Uncaught exceptions: full traceback to the file log, type only on stderr."""
    file_log = logging.getLogger("run_live.fatal")

    def _hook(exc_type, exc, tb) -> None:  # noqa: ANN001
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc, tb)
            return
        file_log.critical("uncaught exception", exc_info=(exc_type, exc, tb))
        sys.stderr.write(
            f"FATAL uncaught {exc_type.__name__} (details in the encrypted log)\n"
        )

    def _thread_hook(args: threading.ExceptHookArgs) -> None:
        if args.exc_type is SystemExit:
            return
        file_log.critical(
            "uncaught exception in thread",
            exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
        )
        sys.stderr.write(
            f"FATAL uncaught {args.exc_type.__name__} in a thread "
            "(details in the encrypted log)\n"
        )

    sys.excepthook = _hook
    threading.excepthook = _thread_hook


def setup_logging(
    log_dir: Path,
    level: int = logging.INFO,
    console: bool = True,
    public: Optional[bool] = None,
) -> None:
    """File JSON log + optional console. ``public=None`` -> auto (GitHub Actions)."""
    log_dir.mkdir(parents=True, exist_ok=True)
    root = logging.getLogger()
    root.setLevel(level)
    for h in list(root.handlers):
        root.removeHandler(h)
    fh = logging.handlers.TimedRotatingFileHandler(
        log_dir / "live.jsonl",
        when="midnight",
        backupCount=60,
        encoding="utf-8",
        utc=True,
    )
    fh.setFormatter(JsonFormatter())
    root.addHandler(fh)
    public = is_public_console() if public is None else public
    if public:
        install_public_excepthooks()
        if console:
            ch = logging.StreamHandler(sys.stdout)
            ch.addFilter(PublicConsoleFilter())
            ch.setFormatter(PublicConsoleFormatter())
            root.addHandler(ch)
        # Python's last-resort handler would print unformatted records
        logging.lastResort = None
        # Handler.handleError prints raw record args (account values) to stderr
        # on any formatting/IO error -- suppress it on a public console
        logging.raiseExceptions = False
        # route warnings.warn() through the filtered handlers, not raw stderr
        logging.captureWarnings(True)
    elif console:
        ch = logging.StreamHandler()
        ch.setFormatter(JsonFormatter())
        root.addHandler(ch)
    # urllib3/requests debug noise can leak URLs; keep it at WARNING
    logging.getLogger("urllib3").setLevel(logging.WARNING)

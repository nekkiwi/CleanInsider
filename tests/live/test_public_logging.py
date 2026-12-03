"""Public GitHub Actions console: no account data, amounts, symbols or tracebacks."""

from __future__ import annotations

import ast
import io
import json
import logging
import re
import sys
import threading
from pathlib import Path

import pytest

from src.live.logging_setup import (
    STATUS_LOGGER,
    PublicConsoleFilter,
    PublicConsoleFormatter,
    gh_add_mask,
    install_public_excepthooks,
    is_public_console,
    setup_logging,
)

ROOT = Path(__file__).resolve().parents[2]
SECRETISH = ("123456.78", "AAPL", "42 shares", "Traceback", "s3cr3t")


def _record(name, level, msg, args=(), exc_info=None, **extra):
    r = logging.LogRecord(name, level, __file__, 1, msg, args, exc_info)
    for k, v in extra.items():
        setattr(r, k, v)
    return r


def _render(rec):
    if not PublicConsoleFilter().filter(rec):
        return None
    return PublicConsoleFormatter().format(rec)


@pytest.fixture
def restore_logging(monkeypatch):
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    monkeypatch.setattr(threading, "excepthook", threading.excepthook)
    monkeypatch.setattr(logging, "lastResort", logging.lastResort)
    yield
    for h in list(root.handlers):
        root.removeHandler(h)
        h.close()
    for h in handlers:
        root.addHandler(h)
    root.setLevel(level)


def test_status_lines_pass_through():
    out = _render(_record(STATUS_LOGGER, logging.INFO, "heartbeat: positions=%d", (3,)))
    assert out.endswith("live.status: heartbeat: positions=3")


def test_own_warning_shows_template_without_arguments_or_extras():
    rec = _record(
        "src.live.risk",
        logging.WARNING,
        "fill %s qty %s equity %s",
        ("AAPL", "42 shares", "123456.78"),
        equity=123456.78,
    )
    out = _render(rec)
    assert "fill %s qty %s equity %s" in out
    assert not any(s in out for s in SECRETISH)


def test_exception_shows_type_only():
    try:
        raise ValueError("equity 123456.78 for AAPL key s3cr3t")
    except ValueError:
        rec = _record(
            "src.live.daemon", logging.ERROR, "task failed", exc_info=sys.exc_info()
        )
    out = _render(rec)
    assert out.endswith("task failed [ValueError]")
    assert not any(s in out for s in SECRETISH)


def test_third_party_messages_are_withheld():
    out = _render(
        _record("alpaca.common", logging.ERROR, "account equity 123456.78 AAPL")
    )
    assert "alpaca.common" in out and "123456.78" not in out and "AAPL" not in out


def test_info_from_non_status_loggers_is_dropped():
    assert _render(_record("src.live.execution", logging.INFO, "submitted")) is None


def test_is_public_console():
    assert is_public_console({"GITHUB_ACTIONS": "true"})
    assert is_public_console({"LIVE_CONSOLE": "public"})
    assert not is_public_console({})


def test_setup_logging_public_end_to_end(tmp_path, capsys, restore_logging):
    setup_logging(tmp_path, public=True)
    log = logging.getLogger("src.live.position_manager")
    log.info("fill %s %s @ %s", "AAPL", 42, 123456.78)
    log.warning("rejected %s", "AAPL", extra={"equity": 123456.78})
    logging.getLogger(STATUS_LOGGER).info("daemon started (%s)", "PAPER")
    try:
        raise RuntimeError("account s3cr3t equity 123456.78")
    except RuntimeError:
        log.exception("task failed")
    sys.excepthook(KeyError, KeyError("AAPL 123456.78"), None)
    for h in logging.getLogger().handlers:
        h.flush()
    cap = capsys.readouterr()
    console = cap.out + cap.err
    assert "daemon started (PAPER)" in console
    assert "rejected %s" in console and "[RuntimeError]" in console
    assert "FATAL uncaught KeyError" in console
    assert not any(s in console for s in SECRETISH)
    # the file log keeps everything (it is shipped encrypted)
    lines = (tmp_path / "live.jsonl").read_text(encoding="utf-8").splitlines()
    text = "\n".join(lines)
    assert "AAPL" in text and "123456.78" in text and "s3cr3t" in text
    assert all(json.loads(x) for x in lines)


def test_thread_exceptions_are_contained(tmp_path, capsys, restore_logging):
    setup_logging(tmp_path, public=True)
    install_public_excepthooks()

    def boom():
        raise RuntimeError("equity 123456.78")

    t = threading.Thread(target=boom)
    t.start()
    t.join()
    cap = capsys.readouterr()
    assert "FATAL uncaught RuntimeError in a thread" in cap.err
    assert "123456.78" not in cap.out + cap.err


def test_gh_add_mask(monkeypatch):
    buf = io.StringIO()
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    gh_add_mask("Research ops@example.com", buf)
    assert buf.getvalue() == ""
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    gh_add_mask("Research ops@example.com", buf)
    gh_add_mask("x", buf)  # too short to mask safely
    gh_add_mask(None, buf)
    assert buf.getvalue() == "::add-mask::Research ops@example.com\n"


# ----------------------------------------------------------------------------
_LEVELS = {"debug", "info", "warning", "error", "critical", "exception"}


def _dynamic_log_messages(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    bad = []
    for node in ast.walk(tree):
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in _LEVELS
            and node.args
        ):
            continue
        recv = ast.unparse(node.func.value)
        if not re.search(r"(^|\.)_?(log|status_log|file_log|logger)$", recv):
            continue
        msg = node.args[0]
        if not (isinstance(msg, ast.Constant) and isinstance(msg.value, str)):
            bad.append(f"{path.name}:{node.lineno}")
    return bad


def test_log_messages_are_static_templates():
    """The public console prints message TEMPLATES; a dynamic message (f-string,
    concatenation, .format) would leak its values. Use %s args / extra=."""
    files = list((ROOT / "src" / "live").glob("*.py")) + [ROOT / "run_live.py"]
    bad = [b for f in files for b in _dynamic_log_messages(f)]
    assert not bad, bad


def test_daemon_status_line_has_counts_only(tmp_path, caplog):
    from tests.live.fakes import et
    from tests.live.test_trading_flow import make_env

    env = make_env(tmp_path, et(2026, 12, 1, 11, 0))
    env.daemon.startup()
    with caplog.at_level(logging.INFO, logger=STATUS_LOGGER):
        env.daemon.tick()
    lines = [r.getMessage() for r in caplog.records if r.name == STATUS_LOGGER]
    assert lines, "no status line"
    assert re.fullmatch(
        r"heartbeat (active|idle): positions=\d+ open_orders=\d+ "
        r"signals_today=\d+ accepted_today=\d+ kill_switch=(on|off) "
        r"breaker=(open|closed)",
        lines[-1],
    )

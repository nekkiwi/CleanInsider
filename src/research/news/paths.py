"""Filesystem roots for the news research track.

The research data (events, bar caches) lives under ``data/`` of the main checkout.
When code runs from a git worktree, point ``CLEANINSIDER_DATA`` at that directory;
otherwise ``./data`` (repo root as cwd) is used.

``NEWS_DIR`` is the only place this track writes caches. Existing stores such as
``data/bars`` and ``data/research/events.parquet`` are read-only here.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv


def data_root() -> Path:
    """Return the research data root (env ``CLEANINSIDER_DATA`` or ``./data``)."""
    return Path(os.environ.get("CLEANINSIDER_DATA") or "data").resolve()


def news_dir() -> Path:
    """Return (and create) the git-ignored cache directory of this track."""
    p = data_root() / "research_news"
    p.mkdir(parents=True, exist_ok=True)
    return p


def load_env() -> None:
    """Load ``.env`` from the checkout that owns the data root, then from cwd.

    Values are only placed into ``os.environ``; never print them.
    """
    load_dotenv(data_root().parent / ".env")
    load_dotenv(Path.cwd() / ".env")

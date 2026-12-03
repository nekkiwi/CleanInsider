"""Persist the live SQLite store between ephemeral hosts (GitHub Actions).

On a VPS / local box the DB file simply lives on disk: :class:`NoopStateSync`.

On GitHub Actions every job starts on a fresh runner, so the daemon pulls the
last snapshot before opening the store and pushes a consistent snapshot every
``push_interval_min`` and on exit. :class:`GitBranchStateSync` stores that
snapshot as the single file ``live.db`` on an orphan branch (``live-state``),
written with git plumbing only -- the working tree and index are never touched.
By default each push is a parentless commit force-pushed over the branch, so
the branch never grows beyond one snapshot.

Losing state is non-fatal (the daemon reconciles with the broker on start);
callers should treat :class:`StateSyncError` as a warning, not a crash.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Mapping, Optional, Protocol, Sequence

if TYPE_CHECKING:  # pragma: no cover
    from src.live.config import StateSyncConfig
    from src.live.store import Store

log = logging.getLogger(__name__)

SQLITE_MAGIC = b"SQLite format 3\x00"
BOT_NAME = "cleaninsider-bot"
BOT_EMAIL = "cleaninsider-bot@users.noreply.github.com"
GIT_TIMEOUT_S = 60.0
BACKEND_ENV = "STATE_SYNC_BACKEND"

_MISSING_REF_MARKERS = ("couldn't find remote ref", "could not find remote ref")
_CRED_RE = re.compile(r"(\w+://)[^/@\s]+@")


class StateSyncError(RuntimeError):
    """State could not be pulled or pushed."""


class StateSync(Protocol):
    def pull(self) -> bool:
        """Restore the remote snapshot to db_path if present; True if restored."""
        ...

    def push(self, store: "Store", reason: str) -> None:
        """Upload a consistent snapshot of ``store``; StateSyncError on failure."""
        ...


def _redact(text: str) -> str:
    """Strip credentials embedded in URLs (https://user:token@host -> ***)."""
    return _CRED_RE.sub(r"\1***@", text)


class NoopStateSync:
    """Local file / VPS: the DB already persists on disk."""

    def pull(self) -> bool:
        return False

    def push(self, store: "Store", reason: str) -> None:
        log.debug("state sync disabled; skipping push (%s)", reason)


class GitBranchStateSync:
    """Snapshot the store to a single-file orphan branch on a git remote."""

    def __init__(
        self,
        repo_dir: Path,
        db_path: Path,
        branch: str = "live-state",
        remote: str = "origin",
        runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
        file_name: str = "live.db",
        keep_history: bool = False,
        *,
        push_attempts: int = 3,
        backoff_s: float = 2.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if "/" in file_name or "\\" in file_name or not file_name:
            raise ValueError("file_name must be a plain file name")
        self.repo_dir = Path(repo_dir)
        self.db_path = Path(db_path)
        self.branch = branch
        self.remote = remote
        self.file_name = file_name
        self.keep_history = keep_history
        self._run = runner
        self._push_attempts = max(1, push_attempts)
        self._backoff_s = backoff_s
        self._sleep = sleep
        self._identity: Optional[dict[str, str]] = None

    # ------------------------------------------------------------------ #
    @property
    def _tracking_ref(self) -> str:
        return f"refs/remotes/{self.remote}/{self.branch}"

    def _git(
        self, args: Sequence[str], *, stdin: bytes | None = None
    ) -> subprocess.CompletedProcess:
        cmd = ["git", *args]
        try:
            return self._run(
                cmd,
                cwd=str(self.repo_dir),
                input=stdin,
                capture_output=True,
                check=False,
                timeout=GIT_TIMEOUT_S,
                env=self._git_env(),
            )
        except subprocess.TimeoutExpired as e:
            raise StateSyncError(f"git {args[0]} timed out after {e.timeout}s") from e
        except OSError as e:  # git missing, bad cwd
            raise StateSyncError(f"cannot run git {args[0]}: {e}") from e

    @staticmethod
    def _err(cp: subprocess.CompletedProcess) -> str:
        raw = cp.stderr or cp.stdout or b""
        text = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else str(raw)
        return _redact(text.strip())[-500:]

    @staticmethod
    def _out(cp: subprocess.CompletedProcess) -> str:
        raw = cp.stdout or b""
        return (
            raw.decode("utf-8", "replace") if isinstance(raw, bytes) else raw
        ).strip()

    def _git_env(self) -> dict[str, str]:
        """os.environ + C locale (stable messages) + bot identity if unconfigured."""
        return {**os.environ, "LC_ALL": "C", "LANGUAGE": "C", **(self._identity or {})}

    def _ensure_identity(self) -> None:
        if self._identity is not None:
            return
        extra: dict[str, str] = {}
        for key, fallback, envs in (
            ("user.name", BOT_NAME, ("GIT_AUTHOR_NAME", "GIT_COMMITTER_NAME")),
            ("user.email", BOT_EMAIL, ("GIT_AUTHOR_EMAIL", "GIT_COMMITTER_EMAIL")),
        ):
            cp = self._git(["config", "--get", key])
            if cp.returncode != 0 or not self._out(cp):
                for name in envs:
                    if not os.environ.get(name):
                        extra[name] = fallback
        self._identity = extra

    # ------------------------------------------------------------------ #
    def pull(self) -> bool:
        cp = self._git(
            [
                "fetch",
                "--no-tags",
                self.remote,
                f"+refs/heads/{self.branch}:{self._tracking_ref}",
            ]
        )
        if cp.returncode != 0:
            err = self._err(cp)
            if any(m in err.lower() for m in _MISSING_REF_MARKERS):
                log.info(
                    "state branch %r not on %r yet; starting fresh",
                    self.branch,
                    self.remote,
                )
                return False
            raise StateSyncError(f"git fetch {self.branch} failed: {err}")

        blob = self._git(["cat-file", "blob", f"FETCH_HEAD:{self.file_name}"])
        if blob.returncode != 0:
            log.warning(
                "state branch %r has no %r; starting fresh: %s",
                self.branch,
                self.file_name,
                self._err(blob),
            )
            return False
        data = blob.stdout or b""
        if not isinstance(data, bytes) or not data.startswith(SQLITE_MAGIC):
            raise StateSyncError(
                f"{self.branch}:{self.file_name} is not a SQLite database; refusing to restore"
            )
        self._install(data)
        log.info(
            "restored state snapshot from %s/%s (%d bytes)",
            self.remote,
            self.branch,
            len(data),
        )
        return True

    def _install(self, data: bytes) -> None:
        """Atomically replace db_path; keep one backup of any existing local DB."""
        db = self.db_path
        db.parent.mkdir(parents=True, exist_ok=True)
        tmp = db.with_name(db.name + ".sync-tmp")
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        try:
            sidecars = [db.with_name(db.name + s) for s in ("-wal", "-shm")]
            if db.exists():
                # One-generation safety net in case the remote snapshot is older.
                for src in (db, *sidecars):
                    if src.exists():
                        os.replace(src, src.with_name(src.name + ".pre-pull"))
            for side in sidecars:
                side.unlink(missing_ok=True)
            os.replace(tmp, db)
        finally:
            tmp.unlink(missing_ok=True)

    # ------------------------------------------------------------------ #
    def push(self, store: "Store", reason: str) -> None:
        self._ensure_identity()
        workdir = Path(tempfile.mkdtemp(prefix="state-sync-"))
        try:
            snap = workdir / self.file_name
            try:
                store.backup_to(snap)
            except Exception as e:  # sqlite3.Error, OSError
                raise StateSyncError(f"snapshot failed: {e}") from e
            commit = self._commit(snap, reason)
            self._push_commit(commit)
            log.info(
                "pushed state snapshot %s to %s/%s (%s, %d bytes)",
                commit[:12],
                self.remote,
                self.branch,
                reason,
                snap.stat().st_size,
            )
        finally:
            shutil.rmtree(workdir, ignore_errors=True)

    def _commit(self, snap: Path, reason: str) -> str:
        cp = self._git(["hash-object", "-w", "--no-filters", "--", str(snap)])
        if cp.returncode != 0:
            raise StateSyncError(f"git hash-object failed: {self._err(cp)}")
        blob = self._out(cp)

        entry = f"100644 blob {blob}\t{self.file_name}\n".encode("utf-8")
        cp = self._git(["mktree"], stdin=entry)
        if cp.returncode != 0:
            raise StateSyncError(f"git mktree failed: {self._err(cp)}")
        tree = self._out(cp)

        stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
        msg = f"{' '.join(reason.split()) or 'snapshot'} {stamp}"
        args = ["commit-tree", tree, "-m", msg]
        if self.keep_history:
            parent = self._git(
                ["rev-parse", "--verify", "--quiet", f"{self._tracking_ref}^{{commit}}"]
            )
            if parent.returncode == 0 and self._out(parent):
                args += ["-p", self._out(parent)]
        cp = self._git(args)
        if cp.returncode != 0:
            raise StateSyncError(f"git commit-tree failed: {self._err(cp)}")
        return self._out(cp)

    def _push_commit(self, commit: str) -> None:
        refspec = f"+{commit}:refs/heads/{self.branch}"
        last = ""
        for attempt in range(1, self._push_attempts + 1):
            cp = self._git(["push", "--quiet", self.remote, refspec])
            if cp.returncode == 0:
                # Keep the tracking ref current so keep_history chains correctly.
                self._git(["update-ref", self._tracking_ref, commit])
                return
            last = self._err(cp)
            log.warning(
                "state push attempt %d/%d failed: %s",
                attempt,
                self._push_attempts,
                last,
            )
            if attempt < self._push_attempts:
                self._sleep(self._backoff_s * attempt)
        raise StateSyncError(
            f"git push to {self.remote}/{self.branch} failed after "
            f"{self._push_attempts} attempts: {last}"
        )


def make_state_sync(
    cfg: "StateSyncConfig",
    db_path: Path,
    env: Mapping[str, str] | None = None,
) -> StateSync:
    """Build the configured backend. Env ``STATE_SYNC_BACKEND`` overrides YAML."""
    env = os.environ if env is None else env
    backend = env.get(BACKEND_ENV, "").strip().lower() or cfg.backend
    if backend == "none":
        return NoopStateSync()
    if backend == "git":
        return GitBranchStateSync(
            repo_dir=Path(cfg.repo_dir),
            db_path=Path(db_path),
            branch=cfg.git_branch,
            remote=cfg.git_remote,
        )
    raise ValueError(
        f"unknown state sync backend {backend!r} (expected 'none' or 'git')"
    )

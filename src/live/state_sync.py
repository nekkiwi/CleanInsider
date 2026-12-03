"""Persist the live SQLite store between ephemeral hosts (GitHub Actions).

On a VPS / local box the DB file simply lives on disk: :class:`NoopStateSync`.

On GitHub Actions every job starts on a fresh runner, so the daemon pulls the
last snapshot before opening the store and pushes a consistent snapshot every
``push_interval_min`` and on exit. :class:`GitBranchStateSync` stores that
snapshot as the single file ``live.db`` on an orphan branch (``live-state``),
written with git plumbing only -- the working tree and index are never touched.
By default each push is a parentless commit, so the branch never grows beyond
one snapshot.

Writes are compare-and-swap: every push uses
``--force-with-lease=refs/heads/<branch>:<sha pulled>``, so a snapshot only
replaces the exact commit this process restored (or creates the branch when it
did not exist). If another writer moved the branch in between, the push fails
with :class:`StateSyncConflict` instead of silently overwriting its state.

Error contract for the git backend (state loss is NOT a warning any more):

* :meth:`GitBranchStateSync.pull` returns ``False`` only when the branch does
  not exist yet. Anything else that prevents a faithful restore (fetch error,
  missing / unreadable ``live.db``, not a SQLite file) raises
  :class:`StateSyncError`; callers must abort rather than start from an empty
  store that would later be pushed over the real one.
* :meth:`GitBranchStateSync.push` refuses to run before a successful ``pull``
  and raises :class:`StateSyncConflict` when another writer owns the branch.

Encryption (the repo is PUBLIC): with a :class:`~src.live.state_crypto.StateCipher`
the snapshot is sealed with AES-256-GCM before it is committed and opened on
pull. :func:`make_state_sync` requires ``STATE_ENCRYPTION_KEY`` for the git
backend unless ``state_sync.require_encryption`` is false (private remotes
only): a missing key raises :class:`StateSyncKeyMissing` before anything is
pulled or pushed. An encrypted snapshot that cannot be decrypted (wrong key,
tampering) or an encrypted snapshot with no key configured raises
:class:`StateSyncError` -- never "start fresh". A legacy PLAINTEXT snapshot is
still restored (one-time migration); the next push replaces it encrypted.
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

from src.live.state_crypto import (
    StateCipher,
    StateCryptoError,
    cipher_from_env,
    is_encrypted,
)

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
_LEASE_MARKERS = ("stale info", "fetch first", "non-fast-forward")
_CRED_RE = re.compile(r"(\w+://)[^/@\s]+@")

# push outcomes (see _GitRepo.push_with_lease)
PUSH_OK = "ok"
PUSH_LEASE = "lease"  # remote moved: another writer won the race
PUSH_REFUSED = "refused"  # server hook / protection refused the ref; permanent
PUSH_TRANSPORT = "transport"  # network / auth / timeout; retryable


class StateSyncError(RuntimeError):
    """State could not be pulled or pushed."""


class StateSyncConflict(StateSyncError):
    """Another writer moved the state branch since our pull; nothing was written."""


class StateSyncKeyMissing(StateSyncError):
    """Git backend without ``STATE_ENCRYPTION_KEY`` while encryption is required."""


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


class _GitRepo:
    """Minimal, safe git plumbing runner shared by state sync and the control plane.

    No shell, ``cwd=repo_dir``, C locale (stable messages), 60 s timeout, bot
    identity via env when ``user.name`` / ``user.email`` are unset, credentials
    redacted from every error message. Failures raise ``error_cls``.
    """

    def __init__(
        self,
        repo_dir: Path,
        runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
        error_cls: type[Exception] = StateSyncError,
    ) -> None:
        self.repo_dir = Path(repo_dir)
        self._run = runner
        self._error_cls = error_cls
        self._identity: Optional[dict[str, str]] = None

    # -- low level -------------------------------------------------------- #
    def run(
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
                env=self._env(),
            )
        except subprocess.TimeoutExpired as e:
            raise self._error_cls(f"git {args[0]} timed out after {e.timeout}s") from e
        except OSError as e:  # git missing, bad cwd
            raise self._error_cls(f"cannot run git {args[0]}: {e}") from e

    @staticmethod
    def err(cp: subprocess.CompletedProcess) -> str:
        parts = []
        for raw in (cp.stderr, cp.stdout):
            if not raw:
                continue
            text = (
                raw.decode("utf-8", "replace") if isinstance(raw, bytes) else str(raw)
            )
            if text.strip():
                parts.append(text.strip())
        return _redact("\n".join(parts))[-500:]

    @staticmethod
    def out(cp: subprocess.CompletedProcess) -> str:
        raw = cp.stdout or b""
        return (
            raw.decode("utf-8", "replace") if isinstance(raw, bytes) else raw
        ).strip()

    def _env(self) -> dict[str, str]:
        return {**os.environ, "LC_ALL": "C", "LANGUAGE": "C", **(self._identity or {})}

    def ensure_identity(self) -> None:
        if self._identity is not None:
            return
        extra: dict[str, str] = {}
        for key, fallback, envs in (
            ("user.name", BOT_NAME, ("GIT_AUTHOR_NAME", "GIT_COMMITTER_NAME")),
            ("user.email", BOT_EMAIL, ("GIT_AUTHOR_EMAIL", "GIT_COMMITTER_EMAIL")),
        ):
            cp = self.run(["config", "--get", key])
            if cp.returncode != 0 or not self.out(cp):
                for name in envs:
                    if not os.environ.get(name):
                        extra[name] = fallback
        self._identity = extra

    # -- refs --------------------------------------------------------------- #
    def fetch_branch(self, remote: str, branch: str) -> Optional[str]:
        """Fetch ``branch`` into its tracking ref; return its tip sha.

        ``None`` means the branch does not exist on the remote. Any other fetch
        failure raises.
        """
        tracking = f"refs/remotes/{remote}/{branch}"
        cp = self.run(
            ["fetch", "--no-tags", remote, f"+refs/heads/{branch}:{tracking}"]
        )
        if cp.returncode != 0:
            err = self.err(cp)
            if any(m in err.lower() for m in _MISSING_REF_MARKERS):
                return None
            raise self._error_cls(f"git fetch {remote}/{branch} failed: {err}")
        # FETCH_HEAD/tracking ref may be rewritten by a concurrent fetch in the
        # same repo; resolve once and use this sha for both content and lease.
        cp = self.run(["rev-parse", "--verify", "--quiet", f"{tracking}^{{commit}}"])
        sha = self.out(cp)
        if cp.returncode != 0 or not sha:
            raise self._error_cls(
                f"fetched {remote}/{branch} but cannot resolve it: {self.err(cp)}"
            )
        return sha

    def read_blob(self, commit: str, file_name: str) -> bytes:
        cp = self.run(["cat-file", "blob", f"{commit}:{file_name}"])
        if cp.returncode != 0:
            raise self._error_cls(
                f"cannot read {file_name!r} from commit {commit[:12]}: {self.err(cp)}"
            )
        data = cp.stdout or b""
        if not isinstance(data, bytes):  # pragma: no cover - runner misuse
            data = str(data).encode("utf-8")
        return data

    def commit_file(
        self,
        file_name: str,
        content: bytes | Path,
        message: str,
        parent: Optional[str] = None,
    ) -> str:
        """Write a one-file tree + commit object; return the commit sha."""
        self.ensure_identity()
        if isinstance(content, Path):
            cp = self.run(["hash-object", "-w", "--no-filters", "--", str(content)])
        else:
            cp = self.run(
                ["hash-object", "-w", "--no-filters", "--stdin"], stdin=content
            )
        if cp.returncode != 0:
            raise self._error_cls(f"git hash-object failed: {self.err(cp)}")
        blob = self.out(cp)

        entry = f"100644 blob {blob}\t{file_name}\n".encode("utf-8")
        cp = self.run(["mktree"], stdin=entry)
        if cp.returncode != 0:
            raise self._error_cls(f"git mktree failed: {self.err(cp)}")
        tree = self.out(cp)

        args = ["commit-tree", tree, "-m", message]
        if parent:
            args += ["-p", parent]
        cp = self.run(args)
        if cp.returncode != 0:
            raise self._error_cls(f"git commit-tree failed: {self.err(cp)}")
        return self.out(cp)

    def push_with_lease(
        self, remote: str, branch: str, commit: str, expected: Optional[str]
    ) -> tuple[str, str]:
        """Compare-and-swap push (never ``+``); returns (outcome, error text).

        ``expected=None`` means the branch must not exist yet.
        """
        ref = f"refs/heads/{branch}"
        cp = self.run(
            [
                "push",
                "--quiet",
                f"--force-with-lease={ref}:{expected or ''}",
                remote,
                f"{commit}:{ref}",
            ]
        )
        if cp.returncode == 0:
            self.run(["update-ref", f"refs/remotes/{remote}/{branch}", commit])
            return PUSH_OK, ""
        err = self.err(cp)
        low = err.lower()
        if "remote rejected" in low:
            return PUSH_REFUSED, err
        if cp.returncode == 1 and (
            "[rejected]" in low or any(m in low for m in _LEASE_MARKERS)
        ):
            return PUSH_LEASE, err
        return PUSH_TRANSPORT, err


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
        cipher: Optional[StateCipher] = None,
        require_encryption: bool = False,
    ) -> None:
        if "/" in file_name or "\\" in file_name or not file_name:
            raise ValueError("file_name must be a plain file name")
        if require_encryption and cipher is None:
            raise StateSyncKeyMissing(
                "state encryption is required but no STATE_ENCRYPTION_KEY is set"
            )
        self.cipher = cipher
        self.require_encryption = require_encryption
        self.repo_dir = Path(repo_dir)
        self.db_path = Path(db_path)
        self.branch = branch
        self.remote = remote
        self.file_name = file_name
        self.keep_history = keep_history
        self._git_repo = _GitRepo(self.repo_dir, runner, StateSyncError)
        self._push_attempts = max(1, push_attempts)
        self._backoff_s = backoff_s
        self._sleep = sleep
        self._pulled = False
        self._base_sha: Optional[str] = None

    # ------------------------------------------------------------------ #
    @property
    def base_sha(self) -> Optional[str]:
        """Commit this process last pulled or pushed (None: branch absent)."""
        return self._base_sha

    def pull(self) -> bool:
        git = self._git_repo
        sha = git.fetch_branch(self.remote, self.branch)
        if sha is None:
            log.info(
                "state branch %r not on %r yet; starting fresh",
                self.branch,
                self.remote,
            )
            self._base_sha = None
            self._pulled = True
            return False

        data = self._open(git.read_blob(sha, self.file_name))
        if not data.startswith(SQLITE_MAGIC):
            raise StateSyncError(
                f"{self.branch}:{self.file_name} is not a SQLite database; refusing to restore"
            )
        self._install(data)
        self._base_sha = sha
        self._pulled = True
        log.info(
            "restored state snapshot %s from %s/%s (%d bytes)",
            sha[:12],
            self.remote,
            self.branch,
            len(data),
        )
        return True

    def _open(self, blob: bytes) -> bytes:
        """Decrypt an encrypted snapshot; pass a legacy plaintext one through."""
        if not is_encrypted(blob):
            if self.require_encryption:
                # a plaintext snapshot on a public branch is a downgrade path
                # for anyone who can push; never trust it
                raise StateSyncError(
                    f"{self.branch}:{self.file_name} is NOT encrypted but "
                    "encryption is required; refusing to start"
                )
            if self.cipher is not None and blob.startswith(SQLITE_MAGIC):
                log.warning(
                    "state snapshot on %s is PLAINTEXT; restoring it once, the "
                    "next push replaces it encrypted",
                    self.branch,
                )
            return blob
        if self.cipher is None:
            raise StateSyncError(
                f"{self.branch}:{self.file_name} is encrypted but no "
                "STATE_ENCRYPTION_KEY is configured; refusing to start fresh"
            )
        try:
            return self.cipher.decrypt(blob)
        except StateCryptoError as e:
            raise StateSyncError(
                f"cannot decrypt {self.branch}:{self.file_name}: {e}; refusing to "
                "start fresh"
            ) from None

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
        if not self._pulled:
            raise StateSyncError("push before pull")
        workdir = Path(tempfile.mkdtemp(prefix="state-sync-"))
        try:
            snap = workdir / self.file_name
            try:
                store.backup_to(snap)
            except Exception as e:  # sqlite3.Error, OSError
                raise StateSyncError(f"snapshot failed: {e}") from e
            payload: Path = snap
            if self.cipher is not None:
                payload = workdir / (self.file_name + ".enc")
                try:
                    self.cipher.encrypt_file(snap, payload)
                except (StateCryptoError, OSError) as e:
                    raise StateSyncError(f"snapshot encryption failed: {e}") from e
            stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
            msg = f"{' '.join(reason.split()) or 'snapshot'} {stamp}"
            parent = self._base_sha if self.keep_history else None
            commit = self._git_repo.commit_file(self.file_name, payload, msg, parent)
            self._push_commit(commit)
            log.info(
                "pushed state snapshot %s to %s/%s (%s, %d bytes, %s)",
                commit[:12],
                self.remote,
                self.branch,
                reason,
                payload.stat().st_size,
                "encrypted" if self.cipher is not None else "PLAINTEXT",
            )
        finally:
            shutil.rmtree(workdir, ignore_errors=True)

    def _push_commit(self, commit: str) -> None:
        git = self._git_repo
        last = ""
        for attempt in range(1, self._push_attempts + 1):
            outcome, err = git.push_with_lease(
                self.remote, self.branch, commit, self._base_sha
            )
            if outcome == PUSH_OK:
                self._base_sha = commit
                return
            if outcome == PUSH_REFUSED:
                raise StateSyncError(
                    f"remote refused state push to {self.remote}/{self.branch}: {err}"
                )
            if outcome == PUSH_LEASE:
                # Did an earlier attempt land after all (lost response)?
                tip = git.fetch_branch(self.remote, self.branch)
                if tip == commit:
                    log.info("state push %s had already landed", commit[:12])
                    self._base_sha = commit
                    return
                raise StateSyncConflict(
                    f"{self.remote}/{self.branch} moved to "
                    f"{(tip or 'deleted')[:12]} (expected "
                    f"{(self._base_sha or 'absent')[:12]}); another writer owns "
                    f"the state -- refusing to overwrite it: {err}"
                )
            last = err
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
    """Build the configured backend. Env ``STATE_SYNC_BACKEND`` overrides YAML.

    The git backend is encrypted with ``STATE_ENCRYPTION_KEY``; without a key it
    raises :class:`StateSyncKeyMissing` (fail closed) unless
    ``cfg.require_encryption`` is false. A malformed key raises
    :class:`StateSyncError`.
    """
    backend = resolve_backend(cfg, env)
    if backend == "none":
        return NoopStateSync()
    try:
        cipher = cipher_from_env(env)
    except StateCryptoError as e:
        raise StateSyncError(f"invalid state encryption key: {e}") from None
    require = getattr(cfg, "require_encryption", True)
    if cipher is None and not require:
        log.warning(
            "state sync to git WITHOUT encryption (require_encryption: false); "
            "only acceptable for a private remote"
        )
    return GitBranchStateSync(
        repo_dir=Path(cfg.repo_dir),
        db_path=Path(db_path),
        branch=cfg.git_branch,
        remote=cfg.git_remote,
        cipher=cipher,
        require_encryption=require,
    )


def resolve_backend(
    cfg: "StateSyncConfig", env: Mapping[str, str] | None = None
) -> str:
    """Effective backend name: env ``STATE_SYNC_BACKEND`` wins over ``cfg.backend``."""
    env = os.environ if env is None else env
    backend = env.get(BACKEND_ENV, "").strip().lower() or cfg.backend
    if backend not in ("none", "git"):
        raise ValueError(
            f"unknown state sync backend {backend!r} (expected 'none' or 'git')"
        )
    return backend


STATE_OK = ("absent", "encrypted")


def inspect_remote_state(
    cfg: "StateSyncConfig",
    env: Mapping[str, str] | None = None,
    runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
) -> str:
    """Watchdog check of the PUBLIC snapshot (read-only, no restore).

    Returns ``absent`` (no branch yet), ``encrypted`` (sealed and, if a key
    is configured, it decrypts), ``plaintext`` (readable by anyone),
    ``key_missing`` (sealed but no key here), ``key_mismatch`` (the configured
    key cannot open it -- the next daemon session would refuse to start) or
    ``error: <type>``.
    """
    git = _GitRepo(Path(cfg.repo_dir), runner, StateSyncError)
    try:
        sha = git.fetch_branch(cfg.git_remote, cfg.git_branch)
        if sha is None:
            return "absent"
        blob = git.read_blob(sha, "live.db")
    except StateSyncError as e:
        return f"error: {type(e).__name__}"
    if not is_encrypted(blob):
        return "plaintext"
    try:
        cipher = cipher_from_env(env)
    except StateCryptoError:
        return "key_mismatch"
    if cipher is None:
        return "key_missing"
    try:
        cipher.decrypt(blob)
    except StateCryptoError:
        return "key_mismatch"
    return "encrypted"

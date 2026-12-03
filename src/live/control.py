"""Control plane: kill switch, flatten requests and the instance lease.

These live OUTSIDE the synced SQLite store on purpose. The store is a per-host
copy (restored from / pushed to the ``live-state`` branch on GitHub Actions), so
an operator command run on another machine would edit a copy the running daemon
never sees, and a lease stored in it gives no cross-host exclusion.

Backends:

* :class:`FileControlPlane` -- Docker / VPS / local: ``control.json`` next to the
  DB on the shared volume; CLI and daemon serialise through a lock file.
* :class:`GitRefControlPlane` -- GitHub Actions / multi-host: one file
  ``control.json`` on the orphan branch ``live-control``, updated with
  compare-and-swap pushes (``--force-with-lease``).

All mutations go through :meth:`ControlPlane.update` with a pure function
``ControlState -> ControlState`` (``acquire_lease``, ``set_kill`` ...), which is
re-applied to the fresh state whenever a concurrent writer wins the race.
A control file that exists but cannot be parsed raises :class:`ControlError`:
never silently fall back to defaults (that would clear a tripped kill switch).

The ``live-control`` branch lives in a PUBLIC repo, so it only ever holds
non-sensitive fields: the kill flag with a short reason CODE
(:func:`reason_code`, e.g. ``max_drawdown``, ``prereg_stop_edge_N40``), sanitised
actor ids, the flatten request id, the lease holder id + expiry and
timestamps. Never equity, cash, symbols or amounts; commit messages are
generic.
"""

from __future__ import annotations

import json
import logging
import os
import random
import re
import subprocess
import time
import uuid
from dataclasses import dataclass, fields, replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Mapping, Optional, Protocol

from src.live.state_sync import (
    PUSH_LEASE,
    PUSH_OK,
    PUSH_REFUSED,
    _GitRepo,
    resolve_backend,
)

if TYPE_CHECKING:  # pragma: no cover
    from src.live.config import StateSyncConfig

log = logging.getLogger(__name__)

CONTROL_FILE = "control.json"
DEFAULT_CONTROL_BRANCH = "live-control"
SCHEMA_VERSION = 1
STALE_LOCK_S = 60.0


class ControlError(RuntimeError):
    """The control plane could not be read or written."""


class ControlConflict(ControlError):
    """Compare-and-swap kept losing to concurrent writers."""


class LeaseHeld(ControlError):
    """Another live instance holds an unexpired lease."""

    def __init__(self, holder: str, expires_at: datetime) -> None:
        super().__init__(
            f"lease held by {holder!r} until {expires_at.isoformat(timespec='seconds')}"
        )
        self.holder = holder
        self.expires_at = expires_at


# --------------------------------------------------------------------------- #
# State
# --------------------------------------------------------------------------- #
def _aware(dt: datetime, what: str = "now") -> datetime:
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError(f"{what} must be tz-aware")
    return dt.astimezone(timezone.utc)


def _dt_to_json(dt: Optional[datetime]) -> Optional[str]:
    return None if dt is None else _aware(dt, "datetime").isoformat()


def _dt_from_json(value: Any) -> Optional[datetime]:
    if value is None or value == "":
        return None
    text = str(value).strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:  # lenient: naive timestamps are UTC
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _opt_str(value: Any) -> Optional[str]:
    return None if value is None else str(value)


_UNSAFE_RE = re.compile(r"[^A-Za-z0-9_.:-]+")
MAX_CODE_LEN = 64


def reason_code(reason: Optional[str], default: str = "unspecified") -> str:
    """Collapse a free-text kill reason to a short public CODE: its first token
    (``"max_drawdown 15.2% >= 15%"`` -> ``"max_drawdown"``), restricted to
    ``[A-Za-z0-9_.:-]``. Idempotent. Callers put the cause in that first token;
    the detail stays in the local (encrypted) store and logs."""
    first = (reason or "").strip().split(maxsplit=1)
    code = _UNSAFE_RE.sub("", first[0]).strip(":") if first else ""
    return code[:MAX_CODE_LEN] or default


def safe_id(value: Optional[str], default: str = "unknown") -> str:
    """Actor ids (``--by``, holder ids) reduced to a short safe token."""
    text = _UNSAFE_RE.sub("_", (value or "").strip()).strip("_")
    return text[:MAX_CODE_LEN] or default


@dataclass(frozen=True)
class Lease:
    holder: str
    expires_at: datetime  # tz-aware UTC


@dataclass(frozen=True)
class ControlState:
    kill_switch: bool = False
    kill_reason: Optional[str] = None
    kill_set_at: Optional[datetime] = None
    kill_set_by: Optional[str] = None
    kill_reset_at: Optional[datetime] = None
    kill_reset_by: Optional[str] = None
    flatten_request_id: Optional[str] = None
    flatten_requested_at: Optional[datetime] = None
    flatten_requested_by: Optional[str] = None
    flatten_done_id: Optional[str] = None
    # flatten also sells the cash-sweep T-bill ETF (default: leave it)
    flatten_include_sweep: bool = False
    lease: Optional[Lease] = None
    # Set by release_lease(..., now=...): lets the watchdog tell a clean
    # session handoff from a daemon that died holding nothing.
    lease_released_at: Optional[datetime] = None

    @property
    def flatten_pending(self) -> bool:
        return (
            self.flatten_request_id is not None
            and self.flatten_request_id != self.flatten_done_id
        )

    def to_json(self) -> str:
        data: dict[str, Any] = {"version": SCHEMA_VERSION}
        for f in fields(self):
            value = getattr(self, f.name)
            if isinstance(value, Lease):
                value = {
                    "holder": value.holder,
                    "expires_at": _dt_to_json(value.expires_at),
                }
            elif isinstance(value, datetime):
                value = _dt_to_json(value)
            data[f.name] = value
        return json.dumps(data, indent=2, sort_keys=True) + "\n"

    @classmethod
    def from_json(cls, s: str) -> "ControlState":
        """Parse; tolerant of missing / unknown keys, strict about bad values."""
        try:
            raw = json.loads(s)
        except ValueError as e:
            raise ControlError(f"control state is not valid JSON: {e}") from e
        if not isinstance(raw, dict):
            raise ControlError("control state must be a JSON object")
        try:
            lease = None
            lraw = raw.get("lease")
            if isinstance(lraw, dict) and lraw.get("holder"):
                expires = _dt_from_json(lraw.get("expires_at"))
                if expires is None:
                    raise ValueError("lease.expires_at missing")
                lease = Lease(holder=str(lraw["holder"]), expires_at=expires)
            elif lraw is not None:
                raise ValueError(f"bad lease {lraw!r}")
            kill = raw.get("kill_switch", False)
            if not isinstance(kill, bool):
                raise ValueError(f"kill_switch must be a bool, got {kill!r}")
            return cls(
                kill_switch=kill,
                kill_reason=_opt_str(raw.get("kill_reason")),
                kill_set_at=_dt_from_json(raw.get("kill_set_at")),
                kill_set_by=_opt_str(raw.get("kill_set_by")),
                kill_reset_at=_dt_from_json(raw.get("kill_reset_at")),
                kill_reset_by=_opt_str(raw.get("kill_reset_by")),
                flatten_request_id=_opt_str(raw.get("flatten_request_id")),
                flatten_requested_at=_dt_from_json(raw.get("flatten_requested_at")),
                flatten_requested_by=_opt_str(raw.get("flatten_requested_by")),
                flatten_done_id=_opt_str(raw.get("flatten_done_id")),
                flatten_include_sweep=bool(raw.get("flatten_include_sweep", False)),
                lease=lease,
                lease_released_at=_dt_from_json(raw.get("lease_released_at")),
            )
        except (TypeError, ValueError) as e:
            raise ControlError(f"invalid control state: {e}") from e


# --------------------------------------------------------------------------- #
# Pure transitions
# --------------------------------------------------------------------------- #
def acquire_lease(
    state: ControlState, holder: str, ttl_s: float, now: datetime
) -> ControlState:
    """Take or renew the lease; :class:`LeaseHeld` if another holder's is live."""
    if not holder:
        raise ValueError("holder must be non-empty")
    now = _aware(now)
    cur = state.lease
    if cur is not None and cur.holder != holder and cur.expires_at > now:
        raise LeaseHeld(cur.holder, cur.expires_at)
    return replace(
        state, lease=Lease(holder=holder, expires_at=now + timedelta(seconds=ttl_s))
    )


def release_lease(
    state: ControlState, holder: str, now: Optional[datetime] = None
) -> ControlState:
    """Clear the lease only if ``holder`` owns it (no-op otherwise)."""
    if state.lease is None or state.lease.holder != holder:
        return state
    released = _aware(now) if now is not None else state.lease_released_at
    return replace(state, lease=None, lease_released_at=released)


def set_kill(state: ControlState, reason: str, by: str, now: datetime) -> ControlState:
    """Trip the kill switch. Already tripped: unchanged (keeps the first cause)."""
    if state.kill_switch:
        return state
    return replace(
        state,
        kill_switch=True,
        kill_reason=reason_code(reason),
        kill_set_at=_aware(now),
        kill_set_by=safe_id(by),
    )


def reset_kill(state: ControlState, by: str, now: datetime) -> ControlState:
    """Clear the kill switch; the last trip reason is kept for the audit trail.

    Always stamps the reset, even if the plane shows no kill: a trip the daemon
    made locally may not have been mirrored here yet, and the daemon resets
    any local trip older than ``kill_reset_at``.
    """
    return replace(
        state, kill_switch=False, kill_reset_at=_aware(now), kill_reset_by=safe_id(by)
    )


def request_flatten(
    state: ControlState, by: str, now: datetime, include_sweep: bool = False
) -> ControlState:
    """Ask the daemon to flatten all positions (new request id every call).
    ``include_sweep`` also sells the cash-sweep ETF."""
    return replace(
        state,
        flatten_request_id=uuid.uuid4().hex,
        flatten_requested_at=_aware(now),
        flatten_requested_by=safe_id(by),
        flatten_include_sweep=include_sweep,
    )


def mark_flatten_done(state: ControlState, request_id: str) -> ControlState:
    """Acknowledge ``request_id``; a newer request stays pending."""
    if request_id != state.flatten_request_id:
        return state
    return replace(state, flatten_done_id=request_id)


# --------------------------------------------------------------------------- #
# Backends
# --------------------------------------------------------------------------- #
class ControlPlane(Protocol):
    def read(self) -> ControlState: ...

    def update(
        self, fn: Callable[[ControlState], ControlState], reason: str
    ) -> ControlState: ...


class FileControlPlane:
    """``control.json`` on a shared filesystem, serialised by an O_EXCL lock file.

    A lock older than ``stale_lock_s`` (a crashed holder) is broken. Writes are
    atomic (temp file + ``os.replace``).
    """

    def __init__(
        self,
        path: Path,
        lock_timeout_s: float = 10.0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        *,
        stale_lock_s: float = STALE_LOCK_S,
    ) -> None:
        self.path = Path(path)
        self.lock_path = self.path.with_name(self.path.name + ".lock")
        self._lock_timeout_s = lock_timeout_s
        self._clock = clock
        self._sleep = sleep
        self._stale_lock_s = stale_lock_s

    # -- locking ------------------------------------------------------------ #
    def _acquire(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        deadline = self._clock() + self._lock_timeout_s
        while True:
            try:
                fd = os.open(
                    str(self.lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644
                )
            except FileExistsError:
                self._break_if_stale()
            except PermissionError:
                # Windows: the lock is being deleted by its holder right now.
                pass
            else:
                try:
                    os.write(fd, f"{os.getpid()} {time.time():.3f}\n".encode())
                finally:
                    os.close(fd)
                return
            if self._clock() >= deadline:
                raise ControlError(
                    f"timed out after {self._lock_timeout_s}s waiting for "
                    f"{self.lock_path}"
                )
            self._sleep(0.02)

    def _break_if_stale(self) -> None:
        try:
            age = time.time() - os.stat(self.lock_path).st_mtime
        except OSError:
            return  # released meanwhile
        if age > self._stale_lock_s:
            log.warning(
                "breaking stale control lock %s (%.0fs old)", self.lock_path, age
            )
            try:
                os.unlink(self.lock_path)
            except OSError:
                pass

    def _release(self) -> None:
        try:
            os.unlink(self.lock_path)
        except FileNotFoundError:
            pass

    # -- io ------------------------------------------------------------------ #
    def _load(self) -> ControlState:
        try:
            text = self.path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return ControlState()
        except OSError as e:
            raise ControlError(f"cannot read {self.path}: {e}") from e
        return ControlState.from_json(text)

    def _store(self, state: ControlState) -> None:
        tmp = self.path.with_name(f"{self.path.name}.{uuid.uuid4().hex[:8]}.tmp")
        try:
            with open(tmp, "w", encoding="utf-8", newline="\n") as f:
                f.write(state.to_json())
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.path)
        except OSError as e:
            raise ControlError(f"cannot write {self.path}: {e}") from e
        finally:
            try:
                tmp.unlink()
            except OSError:
                pass

    def read(self) -> ControlState:
        # Under the lock: on Windows os.replace fails while a reader holds the
        # target open, and readers never see a half-written file anyway.
        self._acquire()
        try:
            return self._load()
        finally:
            self._release()

    def update(
        self, fn: Callable[[ControlState], ControlState], reason: str
    ) -> ControlState:
        self._acquire()
        try:
            cur = self._load()
            new = fn(cur)
            if new != cur:
                self._store(new)
                log.debug("control state updated (%s)", reason)
            return new
        finally:
            self._release()


class GitRefControlPlane:
    """``control.json`` on an orphan branch; CAS via ``--force-with-lease``."""

    def __init__(
        self,
        repo_dir: Path,
        remote: str = "origin",
        branch: str = DEFAULT_CONTROL_BRANCH,
        runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
        file_name: str = CONTROL_FILE,
        attempts: int = 5,
        backoff_s: float = 1.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if "/" in file_name or "\\" in file_name or not file_name:
            raise ValueError("file_name must be a plain file name")
        self.repo_dir = Path(repo_dir)
        self.remote = remote
        self.branch = branch
        self.file_name = file_name
        self._attempts = max(1, attempts)
        self._backoff_s = backoff_s
        self._sleep = sleep
        self._git = _GitRepo(self.repo_dir, runner, ControlError)

    def _fetch(self) -> tuple[ControlState, Optional[str]]:
        sha = self._git.fetch_branch(self.remote, self.branch)
        if sha is None:
            return ControlState(), None
        return (
            ControlState.from_json(
                self._git.read_blob(sha, self.file_name).decode("utf-8")
            ),
            sha,
        )

    def read(self) -> ControlState:
        return self._fetch()[0]

    def update(
        self, fn: Callable[[ControlState], ControlState], reason: str
    ) -> ControlState:
        for attempt in range(1, self._attempts + 1):
            cur, base = self._fetch()
            new = fn(cur)  # LeaseHeld etc. propagate untouched
            if new == cur:
                return cur
            # public branch: generic message (the reason may name an operator).
            # The nonce keeps commits unique: two writers producing the same
            # tree in the same second must not collide on one commit sha (the
            # loser's push would then "succeed" and its update would be lost).
            stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
            msg = f"control update {stamp} {uuid.uuid4().hex[:12]}"
            commit = self._git.commit_file(
                self.file_name, new.to_json().encode("utf-8"), msg
            )
            outcome, err = self._git.push_with_lease(
                self.remote, self.branch, commit, base
            )
            if outcome == PUSH_OK:
                log.debug("control state updated (%s) -> %s", reason, commit[:12])
                return new
            if outcome == PUSH_REFUSED:
                raise ControlError(
                    f"remote refused control push to {self.remote}/{self.branch}: {err}"
                )
            if outcome != PUSH_LEASE:
                raise ControlError(
                    f"control push to {self.remote}/{self.branch} failed: {err}"
                )
            log.info(
                "control CAS lost to a concurrent writer (attempt %d/%d); retrying",
                attempt,
                self._attempts,
            )
            if attempt < self._attempts:
                self._sleep(self._backoff_s * attempt * random.uniform(0.5, 1.5))
        raise ControlConflict(
            f"control update {reason!r} lost {self._attempts} CAS races on "
            f"{self.remote}/{self.branch}"
        )


def make_control_plane(
    cfg: "StateSyncConfig",
    db_path: Path,
    env: Mapping[str, str] | None = None,
) -> ControlPlane:
    """Git backend (env ``STATE_SYNC_BACKEND`` overrides YAML) or a file next to the DB."""
    if resolve_backend(cfg, env) == "git":
        return GitRefControlPlane(
            repo_dir=Path(cfg.repo_dir),
            remote=cfg.git_remote,
            branch=getattr(cfg, "control_branch", DEFAULT_CONTROL_BRANCH),
        )
    return FileControlPlane(Path(db_path).parent / CONTROL_FILE)

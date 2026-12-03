"""Tests for src.live.state_sync -- real git against temporary LOCAL bare repos only."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.live.config import StateSyncConfig  # noqa: E402
from src.live.state_crypto import generate_key  # noqa: E402
from src.live.state_sync import (  # noqa: E402
    BOT_EMAIL,
    GitBranchStateSync,
    NoopStateSync,
    StateSyncConflict,
    StateSyncError,
    make_state_sync,
)
from src.live.store import Store  # noqa: E402

if shutil.which("git") is None:
    pytest.skip("git not on PATH", allow_module_level=True)

BRANCH = "live-state"


@pytest.fixture(autouse=True)
def _isolated_git_config(tmp_path, monkeypatch):
    """No global/system git config: exercises the bot-identity fallback and
    guarantees no user credential helpers / remotes leak into the tests."""
    empty = tmp_path / "empty.gitconfig"
    empty.write_text("", encoding="utf-8")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(empty))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    for var in (
        "GIT_AUTHOR_NAME",
        "GIT_AUTHOR_EMAIL",
        "GIT_COMMITTER_NAME",
        "GIT_COMMITTER_EMAIL",
        "GIT_DIR",
        "GIT_WORK_TREE",
    ):
        monkeypatch.delenv(var, raising=False)


def git(cwd: Path, *args: str, check: bool = True) -> str:
    cp = subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=False,
    )
    if check and cp.returncode != 0:
        raise AssertionError(f"git {args} failed: {cp.stderr}")
    return cp.stdout.strip()


@pytest.fixture
def origin(tmp_path) -> Path:
    bare = tmp_path / "origin.git"
    subprocess.run(
        ["git", "init", "--bare", "-q", "--initial-branch=main", str(bare)], check=True
    )
    # seed main with a commit so clones have a normal working tree
    seed = tmp_path / "seed"
    subprocess.run(["git", "clone", "-q", str(bare), str(seed)], check=True)
    (seed / "README.md").write_text("hello\n", encoding="utf-8")
    git(seed, "add", "README.md")
    git(seed, "commit", "-q", "-m", "init")
    git(seed, "push", "-q", "origin", "HEAD:refs/heads/main")
    return bare


def clone(origin: Path, dest: Path) -> Path:
    subprocess.run(["git", "clone", "-q", str(origin), str(dest)], check=True)
    return dest


def make_sync(repo: Path, db: Path, **kw) -> GitBranchStateSync:
    kw.setdefault("sleep", lambda s: None)
    return GitBranchStateSync(repo_dir=repo, db_path=db, branch=BRANCH, **kw)


def pulled_sync(repo: Path, db: Path, **kw) -> GitBranchStateSync:
    """A sync that has pulled (push requires it). Use before creating the store:
    if the branch exists the pull replaces db."""
    sync = make_sync(repo, db, **kw)
    sync.pull()
    return sync


def write_store(db: Path, key: str, value: str) -> Store:
    s = Store(db)
    s.kv_set(key, value)
    return s


# --------------------------------------------------------------------------- #
def test_roundtrip_to_fresh_clone(origin, tmp_path):
    runner1 = clone(origin, tmp_path / "runner1")
    db1 = tmp_path / "state1" / "live.db"
    sync1 = make_sync(runner1, db1)
    assert sync1.pull() is False  # branch absent -> empty lease
    store = write_store(db1, "last_seen", "0001-26-000123")
    try:
        sync1.push(store, "periodic")
    finally:
        store.close()

    # commit identity falls back to the bot when nothing is configured
    log = git(origin, "log", "-1", "--format=%ae|%ce|%s|%P", BRANCH)
    ae, ce, subject, parents = log.split("|")
    assert ae == ce == BOT_EMAIL
    assert subject.startswith("periodic ")
    assert parents == ""  # orphan / parentless
    assert git(origin, "ls-tree", "--name-only", BRANCH) == "live.db"

    # brand-new runner: clone, pull, open store
    runner2 = clone(origin, tmp_path / "runner2")
    db2 = tmp_path / "state2" / "live.db"
    assert make_sync(runner2, db2).pull() is True
    restored = Store(db2)
    try:
        assert restored.kv_get("last_seen") == "0001-26-000123"
    finally:
        restored.close()


def test_push_leaves_worktree_and_index_untouched(origin, tmp_path):
    repo = clone(origin, tmp_path / "repo")
    head_before = git(repo, "rev-parse", "HEAD")
    db = tmp_path / "state" / "live.db"  # outside the repo
    sync = pulled_sync(repo, db)
    store = write_store(db, "k", "v")
    try:
        sync.push(store, "exit")
    finally:
        store.close()
    assert git(repo, "status", "--porcelain") == ""
    assert git(repo, "rev-parse", "HEAD") == head_before
    assert git(repo, "rev-parse", "--abbrev-ref", "HEAD") != BRANCH


def test_missing_branch_returns_false(origin, tmp_path):
    repo = clone(origin, tmp_path / "repo")
    db = tmp_path / "state" / "live.db"
    assert make_sync(repo, db).pull() is False
    assert not db.exists()


def test_unreachable_remote_raises(tmp_path):
    repo = tmp_path / "repo"
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    git(repo, "remote", "add", "origin", str(tmp_path / "does-not-exist.git"))
    with pytest.raises(StateSyncError):
        make_sync(repo, tmp_path / "live.db").pull()


def _push_raw_blob(repo: Path, content: bytes, name: str = "live.db") -> None:
    blob_file = repo.parent / "blob.bin"
    blob_file.write_bytes(content)
    blob = git(repo, "hash-object", "-w", "--no-filters", str(blob_file))
    # bytes, not text=True: Windows text mode would turn "\n" into "\r\n"
    tree = (
        subprocess.run(
            ["git", "mktree"],
            cwd=str(repo),
            input=f"100644 blob {blob}\t{name}\n".encode(),
            capture_output=True,
            check=True,
        )
        .stdout.decode()
        .strip()
    )
    commit = git(repo, "commit-tree", tree, "-m", "manual")
    git(repo, "push", "-q", "origin", f"+{commit}:refs/heads/{BRANCH}")


def test_corrupt_blob_raises_and_keeps_local_file(origin, tmp_path):
    repo = clone(origin, tmp_path / "repo")
    _push_raw_blob(repo, b"definitely not a sqlite file")
    db = tmp_path / "state" / "live.db"
    with pytest.raises(StateSyncError, match="not a SQLite"):
        make_sync(repo, db).pull()
    assert not db.exists()


def test_branch_without_file_raises(origin, tmp_path):
    repo = clone(origin, tmp_path / "repo")
    _push_raw_blob(repo, b"x", name="other.txt")
    sync = make_sync(repo, tmp_path / "live.db")
    with pytest.raises(StateSyncError, match="cannot read 'live.db'"):
        sync.pull()
    # a failed pull never authorises a push over the remote state
    store = write_store(tmp_path / "other" / "live.db", "k", "v")
    try:
        with pytest.raises(StateSyncError, match="push before pull"):
            sync.push(store, "exit")
    finally:
        store.close()
    assert git(origin, "ls-tree", "--name-only", BRANCH) == "other.txt"


def test_pull_replaces_existing_db_and_backs_it_up(origin, tmp_path):
    repo = clone(origin, tmp_path / "repo")
    remote_db = tmp_path / "remote" / "live.db"
    sync = pulled_sync(repo, remote_db)
    store = write_store(remote_db, "who", "remote")
    try:
        sync.push(store, "periodic")
    finally:
        store.close()

    local_db = tmp_path / "local" / "live.db"
    s = write_store(local_db, "who", "local")
    s.close()
    stale_wal = local_db.with_name("live.db-wal")
    stale_wal.write_bytes(b"stale")

    assert make_sync(repo, local_db).pull() is True
    assert local_db.with_name("live.db.pre-pull").exists()
    assert not stale_wal.exists()
    assert not local_db.with_name("live.db.sync-tmp").exists()
    s = Store(local_db)
    try:
        assert s.kv_get("who") == "remote"
    finally:
        s.close()


def test_default_push_replaces_single_commit(origin, tmp_path):
    repo = clone(origin, tmp_path / "repo")
    db = tmp_path / "state" / "live.db"
    sync = pulled_sync(repo, db)
    store = write_store(db, "n", "1")
    try:
        sync.push(store, "periodic")
        store.kv_set("n", "2")
        sync.push(store, "exit")
    finally:
        store.close()
    assert git(origin, "rev-list", "--count", BRANCH) == "1"
    assert git(origin, "log", "-1", "--format=%s", BRANCH).startswith("exit ")


def test_keep_history_chains_commits(origin, tmp_path):
    repo = clone(origin, tmp_path / "repo")
    db = tmp_path / "state" / "live.db"
    sync = pulled_sync(repo, db, keep_history=True)
    store = write_store(db, "n", "1")
    try:
        sync.push(store, "first")
        store.kv_set("n", "2")
        sync.push(store, "second")
    finally:
        store.close()
    assert git(origin, "rev-list", "--count", BRANCH) == "2"

    fresh = clone(origin, tmp_path / "fresh")
    db2 = tmp_path / "fresh-state" / "live.db"
    assert make_sync(fresh, db2).pull() is True
    s = Store(db2)
    try:
        assert s.kv_get("n") == "2"
    finally:
        s.close()


def test_push_retries_then_raises_and_redacts(origin, tmp_path):
    repo = clone(origin, tmp_path / "repo")
    db = tmp_path / "state" / "live.db"
    pushes: list[list[str]] = []
    sleeps: list[float] = []

    def runner(cmd, **kw):
        if cmd[1] == "push":
            pushes.append(cmd)
            return subprocess.CompletedProcess(
                cmd,
                1,
                b"",
                b"fatal: unable to access 'https://x-access-token:SECRET123@github.com/o/r/'",
            )
        return subprocess.run(cmd, **kw)

    sync = pulled_sync(repo, db, runner=runner, sleep=sleeps.append)
    store = write_store(db, "k", "v")
    try:
        with pytest.raises(StateSyncError) as ei:
            sync.push(store, "periodic")
    finally:
        store.close()
    assert not isinstance(ei.value, StateSyncConflict)
    assert len(pushes) == 3
    assert len(sleeps) == 2
    assert "SECRET123" not in str(ei.value)
    assert "***@github.com" in str(ei.value)
    for c in pushes:
        assert not c[-1].startswith("+")  # never a blind force push
        assert c[-1].endswith(f":refs/heads/{BRANCH}")
        assert f"--force-with-lease=refs/heads/{BRANCH}:" in c


def test_push_recovers_after_transient_failure(origin, tmp_path):
    repo = clone(origin, tmp_path / "repo")
    db = tmp_path / "state" / "live.db"
    calls = {"push": 0}

    def runner(cmd, **kw):
        if cmd[1] == "push":
            calls["push"] += 1
            if calls["push"] == 1:
                return subprocess.CompletedProcess(cmd, 1, b"", b"transient")
        return subprocess.run(cmd, **kw)

    sync = pulled_sync(repo, db, runner=runner)
    store = write_store(db, "k", "v")
    try:
        sync.push(store, "periodic")
    finally:
        store.close()
    assert calls["push"] == 2
    assert git(origin, "ls-tree", "--name-only", BRANCH) == "live.db"


# --------------------------------------------------------------------------- #
# compare-and-swap (force-with-lease) semantics
# --------------------------------------------------------------------------- #
def test_push_before_pull_raises(origin, tmp_path):
    repo = clone(origin, tmp_path / "repo")
    db = tmp_path / "state" / "live.db"
    store = write_store(db, "k", "v")
    try:
        with pytest.raises(StateSyncError, match="push before pull"):
            make_sync(repo, db).push(store, "exit")
    finally:
        store.close()
    assert git(origin, "branch", "--list", BRANCH) == ""


def test_first_push_uses_empty_lease_and_records_base(origin, tmp_path):
    repo = clone(origin, tmp_path / "repo")
    db = tmp_path / "state" / "live.db"
    seen: list[list[str]] = []

    def runner(cmd, **kw):
        if cmd[1] == "push":
            seen.append(cmd)
        return subprocess.run(cmd, **kw)

    sync = pulled_sync(repo, db, runner=runner)
    assert sync.base_sha is None
    store = write_store(db, "k", "v")
    try:
        sync.push(store, "first")
        first = sync.base_sha
        assert first == git(origin, "rev-parse", BRANCH)
        sync.push(store, "second")
    finally:
        store.close()
    assert f"--force-with-lease=refs/heads/{BRANCH}:" in seen[0]
    assert f"--force-with-lease=refs/heads/{BRANCH}:{first}" in seen[1]
    assert sync.base_sha == git(origin, "rev-parse", BRANCH) != first


def test_concurrent_writer_raises_conflict_and_keeps_remote(origin, tmp_path):
    seed_repo = clone(origin, tmp_path / "seed-runner")
    seed_db = tmp_path / "seed" / "live.db"
    seed = pulled_sync(seed_repo, seed_db)
    s = write_store(seed_db, "who", "seed")
    try:
        seed.push(s, "seed")
    finally:
        s.close()

    # A and B both restore the same snapshot
    a_db, b_db = tmp_path / "a" / "live.db", tmp_path / "b" / "live.db"
    a = pulled_sync(clone(origin, tmp_path / "ra"), a_db)
    b = pulled_sync(clone(origin, tmp_path / "rb"), b_db)
    assert a.base_sha == b.base_sha

    sb = Store(b_db)
    try:
        sb.kv_set("who", "B")
        b.push(sb, "b-wins")
    finally:
        sb.close()
    b_tip = git(origin, "rev-parse", BRANCH)

    sa = Store(a_db)
    try:
        sa.kv_set("who", "A")
        with pytest.raises(StateSyncConflict, match="another writer"):
            a.push(sa, "a-loses")
    finally:
        sa.close()

    assert git(origin, "rev-parse", BRANCH) == b_tip
    check = pulled_sync(clone(origin, tmp_path / "rc"), tmp_path / "c" / "live.db")
    assert check.base_sha == b_tip
    sc = Store(tmp_path / "c" / "live.db")
    try:
        assert sc.kv_get("who") == "B"
    finally:
        sc.close()


def test_conflict_is_not_retried(origin, tmp_path):
    repo = clone(origin, tmp_path / "repo")
    db = tmp_path / "state" / "live.db"
    pushes = {"n": 0}

    def runner(cmd, **kw):
        if cmd[1] == "push":
            pushes["n"] += 1
        return subprocess.run(cmd, **kw)

    sync = pulled_sync(repo, db, runner=runner)
    # someone else creates the branch after our (empty) pull
    _push_raw_blob(clone(origin, tmp_path / "other"), b"SQLite format 3\x00other")
    store = write_store(db, "k", "v")
    try:
        with pytest.raises(StateSyncConflict):
            sync.push(store, "exit")
    finally:
        store.close()
    assert pushes["n"] == 1


def test_lost_push_response_is_success(origin, tmp_path):
    """Push landed but the client saw a transport error: the retry is rejected by
    the lease, the re-fetch shows our own commit on the remote -> success."""
    repo = clone(origin, tmp_path / "repo")
    db = tmp_path / "state" / "live.db"
    calls = {"push": 0}

    def runner(cmd, **kw):
        if cmd[1] == "push":
            calls["push"] += 1
            if calls["push"] == 1:
                real = subprocess.run(cmd, **kw)
                assert real.returncode == 0
                return subprocess.CompletedProcess(
                    cmd, 128, b"", b"fatal: the remote end hung up unexpectedly"
                )
        return subprocess.run(cmd, **kw)

    sync = pulled_sync(repo, db, runner=runner)
    store = write_store(db, "k", "v")
    try:
        sync.push(store, "periodic")
        landed = git(origin, "rev-parse", BRANCH)
        assert sync.base_sha == landed
        # and the next push chains from it without a conflict
        store.kv_set("k", "w")
        sync.push(store, "exit")
    finally:
        store.close()
    assert calls["push"] >= 3
    assert git(origin, "rev-parse", BRANCH) == sync.base_sha != landed


def test_remote_hook_rejection_is_not_a_conflict(origin, tmp_path):
    repo = clone(origin, tmp_path / "repo")
    db = tmp_path / "state" / "live.db"

    def runner(cmd, **kw):
        if cmd[1] == "push":
            return subprocess.CompletedProcess(
                cmd,
                1,
                b"",
                b" ! [remote rejected] abc -> live-state (protected branch hook declined)",
            )
        return subprocess.run(cmd, **kw)

    sync = pulled_sync(repo, db, runner=runner)
    store = write_store(db, "k", "v")
    try:
        with pytest.raises(StateSyncError, match="refused") as ei:
            sync.push(store, "exit")
    finally:
        store.close()
    assert not isinstance(ei.value, StateSyncConflict)


def test_git_commands_use_safe_subprocess_options(tmp_path):
    seen: list[dict] = []

    def runner(cmd, **kw):
        seen.append(kw)
        return subprocess.CompletedProcess(
            cmd, 128, b"", b"fatal: couldn't find remote ref live-state"
        )

    assert make_sync(tmp_path, tmp_path / "live.db", runner=runner).pull() is False
    kw = seen[0]
    assert kw["check"] is False and kw["timeout"] == 60
    assert kw["cwd"] == str(tmp_path) and kw["capture_output"] is True
    assert "shell" not in kw


def test_timeout_becomes_state_sync_error(tmp_path):
    def runner(cmd, **kw):
        raise subprocess.TimeoutExpired(cmd, kw["timeout"])

    with pytest.raises(StateSyncError, match="timed out"):
        make_sync(tmp_path, tmp_path / "live.db", runner=runner).pull()


# --------------------------------------------------------------------------- #
def test_noop_backend(tmp_path):
    sync = NoopStateSync()
    assert sync.pull() is False
    store = Store(tmp_path / "live.db")
    try:
        sync.push(store, "exit")  # no-op, no error
    finally:
        store.close()


def test_make_state_sync(tmp_path):
    db = tmp_path / "live.db"
    assert isinstance(make_state_sync(StateSyncConfig(), db, env={}), NoopStateSync)
    cfg = StateSyncConfig(
        backend="git", git_branch="b", git_remote="r", repo_dir=tmp_path
    )
    key = {"STATE_ENCRYPTION_KEY": generate_key()}
    s = make_state_sync(cfg, db, env=key)
    assert isinstance(s, GitBranchStateSync)
    assert (s.branch, s.remote, s.repo_dir, s.db_path) == ("b", "r", tmp_path, db)
    # env override (used by the GitHub Actions workflow)
    assert isinstance(
        make_state_sync(
            StateSyncConfig(), db, env={"STATE_SYNC_BACKEND": "git", **key}
        ),
        GitBranchStateSync,
    )
    assert isinstance(
        make_state_sync(cfg, db, env={"STATE_SYNC_BACKEND": "none"}), NoopStateSync
    )
    with pytest.raises(ValueError):
        make_state_sync(cfg, db, env={"STATE_SYNC_BACKEND": "s3"})

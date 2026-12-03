"""State encryption for the public live-state branch (src/live/state_crypto.py).

Real git against temporary LOCAL bare repos only; no network.
"""

# ruff: noqa: F811  (pytest fixtures imported from test_state_sync)

from __future__ import annotations

import argparse
import base64
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.live.config import LiveConfig, StateSyncConfig  # noqa: E402
from src.live.control import FileControlPlane  # noqa: E402
from src.live.state_crypto import (  # noqa: E402
    KEY_ENV,
    MAGIC,
    StateCipher,
    StateDecryptError,
    StateKeyError,
    cipher_from_env,
    generate_key,
    is_encrypted,
)
from src.live.state_sync import (  # noqa: E402
    SQLITE_MAGIC,
    GitBranchStateSync,
    StateSyncError,
    StateSyncKeyMissing,
    make_state_sync,
)
from src.live.store import Store  # noqa: E402
from tests.live.fakes import RecordingNotifier  # noqa: E402
from tests.live.test_state_sync import (  # noqa: E402,F401
    BRANCH,
    _isolated_git_config,
    _push_raw_blob,
    clone,
    git,
    origin,
)


# --------------------------------------------------------------------------- #
# cipher
# --------------------------------------------------------------------------- #
def test_generated_key_is_32_bytes_urlsafe_and_unique():
    k1, k2 = generate_key(), generate_key()
    assert k1 != k2
    assert len(base64.urlsafe_b64decode(k1)) == 32


def test_roundtrip_and_fresh_nonce():
    c = StateCipher(generate_key())
    blob1, blob2 = c.encrypt(b"secret state"), c.encrypt(b"secret state")
    assert blob1 != blob2  # random nonce
    assert is_encrypted(blob1) and blob1.startswith(MAGIC)
    assert b"secret state" not in blob1
    assert c.decrypt(blob1) == b"secret state"


def test_wrong_key_fails_and_never_leaks_key():
    key = generate_key()
    blob = StateCipher(generate_key()).encrypt(b"x" * 100)
    with pytest.raises(StateDecryptError) as e:
        StateCipher(key).decrypt(blob)
    assert key not in str(e.value) and key not in repr(StateCipher(key))


def test_tampered_blob_fails():
    c = StateCipher(generate_key())
    blob = bytearray(c.encrypt(b"payload"))
    blob[-1] ^= 1
    with pytest.raises(StateDecryptError):
        c.decrypt(bytes(blob))
    with pytest.raises(StateDecryptError):
        c.decrypt(MAGIC + b"short")
    with pytest.raises(StateDecryptError):
        c.decrypt(b"SQLite format 3\x00plain")


@pytest.mark.parametrize("bad", ["", "   ", "not base64 !!", "c2hvcnQ="])
def test_malformed_keys_rejected(bad):
    with pytest.raises(StateKeyError):
        StateCipher(bad)


def test_cipher_from_env():
    assert cipher_from_env({}) is None
    assert cipher_from_env({KEY_ENV: "  "}) is None
    assert isinstance(cipher_from_env({KEY_ENV: generate_key()}), StateCipher)
    with pytest.raises(StateKeyError):
        cipher_from_env({KEY_ENV: "abc"})


# --------------------------------------------------------------------------- #
# git state sync
# --------------------------------------------------------------------------- #
def _sync(repo: Path, db: Path, key: str | None, **kw) -> GitBranchStateSync:
    return GitBranchStateSync(
        repo_dir=repo,
        db_path=db,
        branch=BRANCH,
        sleep=lambda s: None,
        cipher=StateCipher(key) if key else None,
        **kw,
    )


def _remote_blob(origin_: Path) -> bytes:
    return subprocess.run(
        ["git", "cat-file", "blob", f"{BRANCH}:live.db"],
        cwd=str(origin_),
        capture_output=True,
        check=True,
    ).stdout


def _push_state(origin_: Path, tmp_path: Path, key: str | None) -> None:
    repo = clone(origin_, tmp_path / "writer")
    db = tmp_path / "writer-state" / "live.db"
    sync = _sync(repo, db, key)
    sync.pull()
    store = Store(db)
    try:
        store.kv_set("equity_marker", "123456.78")
        sync.push(store, "periodic")
    finally:
        store.close()


def test_encrypted_push_roundtrip(origin, tmp_path):
    key = generate_key()
    _push_state(origin, tmp_path, key)
    blob = _remote_blob(origin)
    assert is_encrypted(blob) and not blob.startswith(SQLITE_MAGIC)
    assert b"equity_marker" not in blob and b"123456.78" not in blob

    db2 = tmp_path / "reader" / "live.db"
    assert _sync(clone(origin, tmp_path / "r2"), db2, key).pull() is True
    s = Store(db2)
    try:
        assert s.kv_get("equity_marker") == "123456.78"
    finally:
        s.close()


def test_wrong_key_aborts_pull_and_keeps_local_db(origin, tmp_path):
    _push_state(origin, tmp_path, generate_key())
    db = tmp_path / "reader" / "live.db"
    db.parent.mkdir(parents=True)
    db.write_bytes(b"local copy")
    sync = _sync(clone(origin, tmp_path / "r2"), db, generate_key())
    with pytest.raises(StateSyncError, match="refusing to start fresh"):
        sync.pull()
    assert db.read_bytes() == b"local copy"
    with pytest.raises(StateSyncError, match="push before pull"):
        sync.push(None, "x")  # type: ignore[arg-type]


def test_encrypted_remote_without_key_aborts(origin, tmp_path):
    _push_state(origin, tmp_path, generate_key())
    sync = _sync(clone(origin, tmp_path / "r2"), tmp_path / "x" / "live.db", None)
    with pytest.raises(StateSyncError, match="no STATE_ENCRYPTION_KEY"):
        sync.pull()


def test_legacy_plaintext_snapshot_is_migrated(origin, tmp_path):
    _push_state(origin, tmp_path, None)  # old plaintext snapshot
    assert _remote_blob(origin).startswith(SQLITE_MAGIC)
    key = generate_key()
    db = tmp_path / "reader" / "live.db"
    sync = _sync(clone(origin, tmp_path / "r2"), db, key)
    assert sync.pull() is True
    store = Store(db)
    try:
        sync.push(store, "periodic")
    finally:
        store.close()
    assert is_encrypted(_remote_blob(origin))


def test_corrupt_encrypted_blob_aborts(origin, tmp_path):
    key = generate_key()
    repo = clone(origin, tmp_path / "w")
    _push_raw_blob(repo, MAGIC + b"\x00" * 40)
    with pytest.raises(StateSyncError):
        _sync(clone(origin, tmp_path / "r"), tmp_path / "s" / "live.db", key).pull()


def test_required_encryption_without_cipher_refuses():
    with pytest.raises(StateSyncKeyMissing):
        GitBranchStateSync(Path("."), Path("x.db"), require_encryption=True)


def test_make_state_sync_fails_closed_without_key(tmp_path):
    cfg = StateSyncConfig(backend="git", repo_dir=tmp_path)
    assert cfg.require_encryption is True  # default for the public repo
    with pytest.raises(StateSyncKeyMissing):
        make_state_sync(cfg, tmp_path / "live.db", env={})
    with pytest.raises(StateSyncError, match="invalid state encryption key"):
        make_state_sync(cfg, tmp_path / "live.db", env={KEY_ENV: "nope"})
    s = make_state_sync(cfg, tmp_path / "live.db", env={KEY_ENV: generate_key()})
    assert isinstance(s, GitBranchStateSync) and s.cipher is not None
    # explicit opt-out (private remote only)
    s = make_state_sync(
        cfg.model_copy(update={"require_encryption": False}),
        tmp_path / "live.db",
        env={},
    )
    assert s.cipher is None


# --------------------------------------------------------------------------- #
# startup (run_live)
# --------------------------------------------------------------------------- #
def _run(tmp_path, monkeypatch, origin_, env_key: str | None):
    import run_live

    repo = clone(origin_, tmp_path / "runner")
    db = tmp_path / "state" / "live.db"
    monkeypatch.setenv("STATE_SYNC_BACKEND", "none")  # control plane: file
    if env_key is None:
        monkeypatch.delenv(KEY_ENV, raising=False)
    else:
        monkeypatch.setenv(KEY_ENV, env_key)
    sent = RecordingNotifier()
    monkeypatch.setattr(run_live, "notifier_from_env", lambda: sent)
    cfg = LiveConfig().model_copy(
        update={
            "storage": LiveConfig().storage.model_copy(update={"db_path": db}),
            "state_sync": StateSyncConfig(
                backend="git", git_branch=BRANCH, repo_dir=repo
            ),
        }
    )
    real = run_live.make_state_sync
    # control plane stays file-based; the state sync uses the git backend
    monkeypatch.setattr(
        run_live,
        "make_state_sync",
        lambda c, p: real(c, p, env={KEY_ENV: env_key} if env_key else {}),
    )
    args = argparse.Namespace(max_runtime=None, exit_when_done=False)
    rc = run_live.cmd_run(cfg, args)
    return rc, db, sent


def test_startup_aborts_on_wrong_key(origin, tmp_path, monkeypatch):
    _push_state(origin, tmp_path, generate_key())
    rc, db, sent = _run(tmp_path, monkeypatch, origin, generate_key())
    assert rc == 4
    assert not db.exists()  # did NOT start fresh
    assert FileControlPlane(db.parent / "control.json").read().lease is None
    crit = [a for a in sent.alerts if a.severity.value == "critical"]
    assert crit and "state pull failed" in crit[0].title


def test_startup_aborts_without_key(origin, tmp_path, monkeypatch):
    rc, db, sent = _run(tmp_path, monkeypatch, origin, None)
    assert rc == 4 and not db.exists()
    assert any(
        a.severity.value == "critical" and "STATE_ENCRYPTION_KEY" in a.body
        for a in sent.alerts
    )


def test_gen_state_key_cli(capsys):
    import run_live

    assert run_live.main(["gen-state-key"]) == 0
    # on GitHub Actions the CLI first emits ::add-mask:: workflow commands
    lines = capsys.readouterr().out.strip().splitlines()
    key = [ln for ln in lines if not ln.startswith("::")][-1].strip()
    assert isinstance(StateCipher(key), StateCipher)


def test_seal_logs_and_decrypt_cli(tmp_path, monkeypatch, capsys):
    import io
    import tarfile

    import run_live

    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "live.jsonl").write_text('{"equity": 1}\n', encoding="utf-8")
    out = tmp_path / "bundle.enc"
    monkeypatch.delenv(KEY_ENV, raising=False)
    args = argparse.Namespace(out=str(out), log_dir=str(logs))
    assert run_live.cmd_seal_logs(LiveConfig(), args) == 2 and not out.exists()
    key = generate_key()
    monkeypatch.setenv(KEY_ENV, key)
    assert run_live.cmd_seal_logs(LiveConfig(), args) == 0
    assert b"equity" not in out.read_bytes()
    plain = tmp_path / "bundle.tgz"
    dargs = argparse.Namespace(src=str(out), dst=str(plain))
    assert run_live.cmd_decrypt(LiveConfig(), dargs) == 0
    with tarfile.open(fileobj=io.BytesIO(plain.read_bytes())) as tar:
        assert "logs/live.jsonl" in tar.getnames()
    monkeypatch.setenv(KEY_ENV, generate_key())
    assert run_live.cmd_decrypt(LiveConfig(), dargs) == 1


# --------------------------------------------------------------------------- #
# watchdog inspection of the public snapshot
# --------------------------------------------------------------------------- #
def test_inspect_remote_state(origin, tmp_path):
    from src.live.state_sync import inspect_remote_state

    cfg = StateSyncConfig(
        backend="git", git_branch=BRANCH, repo_dir=clone(origin, tmp_path / "wd")
    )
    assert inspect_remote_state(cfg, env={}) == "absent"
    _push_state(origin, tmp_path / "p1", None)
    assert inspect_remote_state(cfg, env={}) == "plaintext"
    key = generate_key()
    _push_state(origin, tmp_path / "p2", key)
    assert inspect_remote_state(cfg, env={KEY_ENV: key}) == "encrypted"
    assert inspect_remote_state(cfg, env={}) == "key_missing"
    assert inspect_remote_state(cfg, env={KEY_ENV: generate_key()}) == "key_mismatch"
    bad = cfg.model_copy(update={"repo_dir": tmp_path / "nope"})
    assert inspect_remote_state(bad, env={}).startswith("error")

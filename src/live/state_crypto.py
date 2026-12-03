"""Authenticated encryption for everything the daemon ships to a PUBLIC repo.

The GitHub repository is public, so the ``live-state`` branch (the SQLite
store: positions, orders, equity history) and the uploaded log artifact are
world-readable. Both are sealed with AES-256-GCM under the key in the secret
env var ``STATE_ENCRYPTION_KEY`` (url-safe base64 of 32 random bytes; create
one with ``python run_live.py gen-state-key``).

Blob format: ``MAGIC (8 bytes) | nonce (12 bytes) | ciphertext+tag``. The magic
doubles as associated data, so a truncated / altered header fails
authentication like any other tampering. A wrong key raises
:class:`StateDecryptError` -- callers must abort, never "start fresh".
Key material is never included in exception messages or logs.
"""

from __future__ import annotations

import base64
import binascii
import os
from pathlib import Path
from typing import Mapping, Optional

KEY_ENV = "STATE_ENCRYPTION_KEY"
MAGIC = b"CIENC1\x00\x00"  # 8 bytes; version 1
NONCE_LEN = 12
KEY_LEN = 32


class StateCryptoError(RuntimeError):
    """Base class for encryption problems (never carries key material)."""


class StateKeyError(StateCryptoError):
    """The configured key is missing or malformed."""


class StateDecryptError(StateCryptoError):
    """Ciphertext could not be authenticated: wrong key or tampered data."""


def generate_key() -> str:
    """A fresh random key in the env-var format (url-safe base64, 44 chars)."""
    return base64.urlsafe_b64encode(os.urandom(KEY_LEN)).decode("ascii")


def is_encrypted(blob: bytes) -> bool:
    return blob[: len(MAGIC)] == MAGIC


def _parse_key(text: str) -> bytes:
    raw = (text or "").strip()
    if not raw:
        raise StateKeyError(f"{KEY_ENV} is empty")
    try:
        key = base64.urlsafe_b64decode(raw + "=" * (-len(raw) % 4))
    except (binascii.Error, ValueError):
        raise StateKeyError(f"{KEY_ENV} is not valid url-safe base64") from None
    if len(key) != KEY_LEN:
        raise StateKeyError(
            f"{KEY_ENV} must decode to {KEY_LEN} bytes (got {len(key)}); "
            "generate one with `python run_live.py gen-state-key`"
        )
    return key


class StateCipher:
    """AES-256-GCM sealer/opener for state snapshots and log bundles."""

    def __init__(self, key: str) -> None:
        try:
            from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        except ImportError as e:  # pragma: no cover - dependency guard
            raise StateCryptoError(
                "the 'cryptography' package is required for state encryption"
            ) from e
        self._aead = AESGCM(_parse_key(key))

    def __repr__(self) -> str:  # never show the key
        return "StateCipher(<redacted>)"

    def encrypt(self, data: bytes) -> bytes:
        nonce = os.urandom(NONCE_LEN)
        return MAGIC + nonce + self._aead.encrypt(nonce, bytes(data), MAGIC)

    def decrypt(self, blob: bytes) -> bytes:
        from cryptography.exceptions import InvalidTag

        if not is_encrypted(blob):
            raise StateDecryptError("data is not an encrypted state blob")
        body = blob[len(MAGIC) :]
        if len(body) < NONCE_LEN + 16:
            raise StateDecryptError("encrypted state blob is truncated")
        nonce, ct = body[:NONCE_LEN], body[NONCE_LEN:]
        try:
            return self._aead.decrypt(nonce, ct, MAGIC)
        except InvalidTag:
            raise StateDecryptError(
                f"cannot decrypt: wrong {KEY_ENV} or corrupted/tampered data"
            ) from None

    def encrypt_file(self, src: Path, dst: Path) -> None:
        Path(dst).write_bytes(self.encrypt(Path(src).read_bytes()))

    def decrypt_file(self, src: Path, dst: Path) -> None:
        Path(dst).write_bytes(self.decrypt(Path(src).read_bytes()))


def cipher_from_env(env: Mapping[str, str] | None = None) -> Optional[StateCipher]:
    """The cipher for ``STATE_ENCRYPTION_KEY``; None when unset/empty.

    A set-but-malformed key raises :class:`StateKeyError` (fail closed).
    """
    env = os.environ if env is None else env
    raw = env.get(KEY_ENV, "")
    if not raw.strip():
        return None
    return StateCipher(raw)


__all__ = [
    "KEY_ENV",
    "MAGIC",
    "StateCipher",
    "StateCryptoError",
    "StateDecryptError",
    "StateKeyError",
    "cipher_from_env",
    "generate_key",
    "is_encrypted",
]

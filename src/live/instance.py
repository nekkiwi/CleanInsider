"""Multi-instance support: credentials per variant and the startup isolation check.

Variants (A = the original pre-registered test, B = the TP/SL A/B variant) run
as independent daemons, each with its OWN Alpaca paper account, state/control
branches, DB and client-order-id prefix. This module

* resolves an instance's Alpaca keys from the env var NAMES in its config
  (``alpaca.api_key_env`` / ``secret_key_env``) -- there is deliberately no
  fallback to the unsuffixed names, so B can never silently trade with A's keys;
* refuses to start a variant whose account is the same as its peer's
  (``alpaca.peer_*_env``): identical keys, or identical Alpaca account ids.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from typing import Callable, Mapping, Optional

from src.live.config import LiveConfig

log = logging.getLogger(__name__)

ACCOUNT_ID_ATTEMPTS = 3
ACCOUNT_ID_BACKOFF_S = 5.0

#: (api_key, secret_key) -> Alpaca account id
AccountIdFn = Callable[[str, str], str]


class InstanceConfigError(RuntimeError):
    """This instance must not start (missing keys / shared account)."""


@dataclass(frozen=True)
class Credentials:
    api_key: str
    secret_key: str


def _read(env: Mapping[str, str], key_env: str, secret_env: str) -> Credentials:
    return Credentials(env.get(key_env, "").strip(), env.get(secret_env, "").strip())


def credentials(cfg: LiveConfig, env: Mapping[str, str] | None = None) -> Credentials:
    """This instance's keys, from ITS configured env names only."""
    env = os.environ if env is None else env
    a = cfg.alpaca
    c = _read(env, a.api_key_env, a.secret_key_env)
    if not c.api_key or not c.secret_key:
        raise InstanceConfigError(
            f"variant {cfg.variant}: {a.api_key_env} / {a.secret_key_env} must be "
            "set (env or .env)"
        )
    return c


def peer_credentials(
    cfg: LiveConfig, env: Mapping[str, str] | None = None
) -> Optional[Credentials]:
    """The peer instance's keys, or None when not configured / not in the env."""
    env = os.environ if env is None else env
    a = cfg.alpaca
    if not a.peer_check_enabled:
        return None
    c = _read(env, a.peer_api_key_env or "", a.peer_secret_key_env or "")
    return c if c.api_key and c.secret_key else None


def _account_id(fn: AccountIdFn, c: Credentials, sleep: Callable[[float], None]) -> str:
    last: Exception | None = None
    for attempt in range(ACCOUNT_ID_ATTEMPTS):
        try:
            acct = fn(c.api_key, c.secret_key)
            if acct:
                return acct
            last = InstanceConfigError("empty account id")
        except Exception as e:  # noqa: BLE001 - retried, then fail closed
            last = e
        if attempt + 1 < ACCOUNT_ID_ATTEMPTS:
            sleep(ACCOUNT_ID_BACKOFF_S)
    raise InstanceConfigError(
        f"cannot read an Alpaca account id ({type(last).__name__})"
    )


def check_instance_isolation(
    cfg: LiveConfig,
    account_id: AccountIdFn,
    env: Mapping[str, str] | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> Optional[str]:
    """Startup safety check for a variant with a configured peer.

    Returns None when no peer check is configured (variant A: unchanged
    behaviour), else "isolated" / "peer_absent". Raises
    :class:`InstanceConfigError` when this instance's keys are missing, equal
    the peer's, or resolve to the same Alpaca account (fail closed: an account
    id that cannot be read also refuses).
    """
    if not cfg.alpaca.peer_check_enabled:
        return None
    own = credentials(cfg, env)
    peer = peer_credentials(cfg, env)
    if peer is None:
        log.warning(
            "peer credentials absent; account isolation check skipped",
            extra={"variant": cfg.variant},
        )
        return "peer_absent"
    if own.api_key == peer.api_key:
        raise InstanceConfigError(
            f"variant {cfg.variant} uses the SAME Alpaca API key as its peer "
            f"({cfg.alpaca.api_key_env} == {cfg.alpaca.peer_api_key_env})"
        )
    mine = _account_id(account_id, own, sleep)
    theirs = _account_id(account_id, peer, sleep)
    if mine == theirs:
        raise InstanceConfigError(
            f"variant {cfg.variant} keys open the SAME Alpaca account as its peer; "
            "each variant needs its own paper account"
        )
    return "isolated"


def alpaca_account_id(api_key: str, secret_key: str, paper: bool = True) -> str:
    """Account id via alpaca-py (read-only GET /v2/account)."""
    from alpaca.trading.client import TradingClient

    acct = TradingClient(api_key, secret_key, paper=paper).get_account()
    return str(acct.id)


__all__ = [
    "Credentials",
    "InstanceConfigError",
    "alpaca_account_id",
    "check_instance_isolation",
    "credentials",
    "peer_credentials",
]

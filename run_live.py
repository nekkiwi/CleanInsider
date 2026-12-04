"""CleanInsider v2 live daemon CLI.

  python run_live.py run [--config config/live.yaml] [--max-runtime 5h45m]
  python run_live.py status
  python run_live.py reset-kill-switch --by "<your name>"
  python run_live.py replay --from 2026-11-01 --to 2026-12-01 [--output out.jsonl]
  python run_live.py flatten --yes-i-really-mean-it [--include-sweep]
  python run_live.py prereg-report [--enforce] [--trades]
  python run_live.py ab-report --a-db a.plain.db --b-db b.plain.db [--json]
  python run_live.py shadow-report [--db live.plain.db] [--variants B,C] [--json]
  python run_live.py dashboard-snapshot [--db live.plain.db] [--out f.json] [--push]
  python run_live.py monitoring-report [--db live.plain.db] [--days 20] [--json]
  python run_live.py monitoring-run [--db live.plain.db] [--max-steps 500]
  python run_live.py gen-state-key
  python run_live.py seal-logs --out live-logs.tar.gz.enc
  python run_live.py decrypt --in live.db --out live.plain.db

Paper by default. Live needs ``paper: false`` in YAML AND env
``LIVE_TRADING_CONFIRMED=yes``. Secrets come from env / .env (never YAML).
Variant B: ``--config config/live_b.yaml`` (own account via ALPACA_*_B keys).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import sys
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

from src.live.config import LiveConfig, assert_trading_mode_allowed, load_config
from src.live.control import (
    ControlError,
    ControlState,
    make_control_plane,
    request_flatten,
    reset_kill,
)
from src.live.instance import (
    InstanceConfigError,
    check_instance_isolation,
    credentials,
)
from src.live.logging_setup import gh_add_mask, is_public_console, setup_logging
from src.live.market_calendar import ET, MarketCalendar, SystemClock
from src.live.notify import (
    Alert,
    PrefixingNotifier,
    RateLimitedNotifier,
    RedactingNotifier,
    Severity,
    alert_error,
    notifier_from_env,
)
from src.live.state_sync import StateSyncError, make_state_sync
from src.live.store import Store

log = logging.getLogger("run_live")


def _load_env() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(override=False)


def _keys(cfg: LiveConfig) -> tuple[str, str]:
    """This instance's Alpaca keys from ITS env names (``alpaca.*_env``):
    ALPACA_API_KEY / ALPACA_SECRET_KEY for variant A, *_B for variant B."""
    try:
        c = credentials(cfg)
    except InstanceConfigError as e:
        raise SystemExit(str(e)) from None
    return c.api_key, c.secret_key


def account_id_for(api_key: str, secret_key: str, paper: bool = True) -> str:
    """Read-only account id lookup (module-level so tests can replace it)."""
    from src.live.instance import alpaca_account_id

    return alpaca_account_id(api_key, secret_key, paper=paper)


def _notifier(cfg: LiveConfig):
    """Rate-limited env notifier; amounts redacted unless
    ``alerts.redact_amounts`` is false (ntfy topics are public-by-name); every
    title carries the instance tag (``[A]`` / ``[B]``)."""
    n = RateLimitedNotifier(notifier_from_env())
    n = RedactingNotifier(n) if cfg.alerts.redact_amounts else n
    return PrefixingNotifier(n, cfg.alert_prefix)


def _broker(cfg: LiveConfig):
    from src.live.broker import AlpacaBroker

    k, s = _keys(cfg)
    return AlpacaBroker(k, s, paper=cfg.paper)


def cmd_run(cfg: LiveConfig, args: argparse.Namespace) -> int:
    from src.live.daemon import (
        LiveDaemon,
        acquire_control_lease,
        default_holder_id,
        parse_duration,
    )
    from src.live.edgar_feed import EdgarClient, EdgarPoller
    from src.live.market_data import AlpacaMarketData

    assert_trading_mode_allowed(cfg)
    max_rt = parse_duration(args.max_runtime) if args.max_runtime else None
    notifier = _notifier(cfg)
    # variant B: own keys present and a DIFFERENT account than variant A
    # (no-op for A). Before the lease: a refused instance touches nothing.
    try:
        isolation = check_instance_isolation(
            cfg, lambda k, s: account_id_for(k, s, paper=cfg.paper)
        )
    except InstanceConfigError as e:
        log.critical(
            "instance check failed; refusing to start", extra={"error": str(e)}
        )
        notifier.send(
            Alert(
                f"Variant {cfg.variant} NOT started",
                f"{e}. Fix the Alpaca secrets for this variant; nothing was traded.",
                Severity.CRITICAL,
                ("startup", "config"),
            )
        )
        return 5
    if isolation is not None:
        log.info("instance check", extra={"variant": cfg.variant, "result": isolation})
    clock = SystemClock()
    control = make_control_plane(cfg.state_sync, cfg.storage.db_path)
    holder = default_holder_id()
    # 1) lease FIRST (cross-host, outside the DB), 2) then pull state: the
    # previous holder pushes its final snapshot before releasing the lease.
    if (
        acquire_control_lease(
            control,
            holder,
            cfg.state_sync.lease_ttl_s,
            cfg.state_sync.lease_wait_s,
            clock,
            _sleep,
            notifier,
        )
        is None
    ):
        return 3
    try:
        # git backend: fails closed without STATE_ENCRYPTION_KEY (public repo)
        sync = make_state_sync(cfg.state_sync, cfg.storage.db_path)
        restored = sync.pull()  # False only when the state branch does not exist
        log.info("state pull", extra={"restored": restored})
    except StateSyncError as e:
        # never trade on (and later push over) a state we could not read
        log.critical("state pull failed; aborting startup", extra={"error": str(e)})
        notifier.send(
            alert_error("state pull failed; daemon NOT started", e, Severity.CRITICAL)
        )
        _release(control, holder)
        return 4
    store = Store(cfg.storage.db_path)
    k, s = _keys(cfg)
    client = EdgarClient(cfg.sec.user_agent, max_per_second=cfg.sec.max_requests_per_s)
    poller = EdgarPoller(
        client, is_known=store.has_filing, feed_url=cfg.sec.feed_url, now=clock.now
    )
    daemon = LiveDaemon(
        cfg,
        store,
        _broker(cfg),
        AlpacaMarketData(k, s),
        poller,
        notifier,
        clock,
        MarketCalendar(),
        state_sync=sync,
        holder_id=holder,
        max_runtime=max_rt,
        exit_when_done=args.exit_when_done,
        control=control,
        lease_held=True,
        edgar_client=client,
    )
    signal.signal(signal.SIGINT, daemon.request_stop)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, daemon.request_stop)
    try:
        return daemon.run()
    finally:
        store.close()


def _sleep(seconds: float) -> None:
    import time as _time

    _time.sleep(seconds)


def _release(control, holder: str) -> None:
    from src.live.control import release_lease

    try:
        control.update(lambda st: release_lease(st, holder), "lease release")
    except ControlError as e:
        log.error("lease release failed", extra={"error": str(e)})


def _control_json(st: ControlState) -> dict:
    return json.loads(st.to_json())


def cmd_status(cfg: LiveConfig, args: argparse.Namespace) -> int:
    store = Store(cfg.storage.db_path)
    now = datetime.now(timezone.utc)
    hb = store.last_heartbeat("daemon")
    ks = store.kill_switch()
    out = {
        "mode": "paper" if cfg.paper else "LIVE",
        "db": str(cfg.storage.db_path),
        "heartbeat_age_s": round((now - hb).total_seconds(), 1) if hb else None,
        "kill_switch": {
            "active": ks.active,
            "reason": ks.reason,
            "tripped_at": ks.tripped_at.isoformat() if ks.tripped_at else None,
        },
        "control": _control_json(
            make_control_plane(cfg.state_sync, cfg.storage.db_path).read()
        ),
        "pending_signals": [s.ticker for s in store.pending_signals()],
        "open_orders": [(o.symbol, o.purpose, o.status) for o in store.open_orders()],
        "positions": [
            {
                "symbol": p.symbol,
                "qty": p.qty,
                "entry": p.entry_price,
                "planned_exit": p.planned_exit_date.isoformat(),
                "status": p.status,
            }
            for p in store.active_positions()
        ],
    }
    if args.broker:
        acct = _broker(cfg).get_account()
        out["account"] = {
            "equity": acct.equity,
            "cash": acct.cash,
            "status": acct.status,
        }
    print(json.dumps(out, indent=2, default=str))
    store.close()
    return 0


def cmd_reset_kill_switch(cfg: LiveConfig, args: argparse.Namespace) -> int:
    """Reset via the CONTROL PLANE (not a DB copy): the running daemon applies
    it on its next control poll and rebases the drawdown high-water mark."""
    control = make_control_plane(cfg.state_sync, cfg.storage.db_path)
    now = datetime.now(timezone.utc)
    before = control.read()
    after = control.update(
        lambda st: reset_kill(st, args.by, now), f"reset-kill-switch by {args.by}"
    )
    print(
        json.dumps(
            {
                "was_active": before.kill_switch,
                "reason": before.kill_reason,
                "reset_by": args.by,
                "reset_at": after.kill_reset_at,
            },
            default=str,
        )
    )
    return 0


def cmd_replay(cfg: LiveConfig, args: argparse.Namespace) -> int:
    from src.live.market_data import AlpacaMarketData
    from src.live.signal import replay_events

    store = Store(cfg.storage.db_path)
    start = datetime.combine(date.fromisoformat(args.date_from), time(0), ET)
    end = datetime.combine(date.fromisoformat(args.date_to), time(0), ET) + timedelta(
        days=1
    )
    events = store.events_between(start, end)
    k, s = _keys(cfg)
    md = AlpacaMarketData(k, s)
    decisions = replay_events(
        events,
        md.daily_bars,
        cfg.strategy,
        MarketCalendar(),
        latency=timedelta(seconds=args.latency_s),
    )
    sink = open(args.output, "w", encoding="utf-8") if args.output else sys.stdout
    try:
        for d in decisions:
            sink.write(
                json.dumps(
                    {
                        "accession": d.accession,
                        "ticker": d.ticker,
                        "accepted": d.accepted,
                        "reasons": list(d.reasons),
                        "session": d.plan.session if d.plan else None,
                        "entry_not_before": (
                            d.plan.not_before.isoformat() if d.plan else None
                        ),
                        **d.metrics,
                    },
                    default=str,
                )
                + "\n"
            )
    finally:
        if args.output:
            sink.close()
    print(
        f"replayed {len(events)} events, {sum(d.accepted for d in decisions)} accepted",
        file=sys.stderr,
    )
    store.close()
    return 0


def cmd_flatten(cfg: LiveConfig, args: argparse.Namespace) -> int:
    """Request a flatten through the control plane. The running daemon (the
    only process with fresh order state) trips the kill switch, market-sells
    every bot position in regular hours and marks the request done only once
    every position has a working exit."""
    if not args.yes_i_really_mean_it:
        print(
            "refusing: pass --yes-i-really-mean-it to market-sell every bot position",
            file=sys.stderr,
        )
        return 2
    control = make_control_plane(cfg.state_sync, cfg.storage.db_path)
    now = datetime.now(timezone.utc)
    st = control.update(
        lambda c: request_flatten(c, "cli", now, include_sweep=args.include_sweep),
        "flatten request",
    )
    holder = st.lease.holder if st.lease and st.lease.expires_at > now else None
    print(
        json.dumps(
            {
                "flatten_request_id": st.flatten_request_id,
                "kill_switch": st.kill_switch,
                "daemon_lease_holder": holder,
                "note": "applied by the running daemon on its next control poll"
                + ("" if holder else "; NO daemon currently holds the lease"),
            }
        )
    )
    return 0


def cmd_prereg_report(cfg: LiveConfig, args: argparse.Namespace) -> int:
    """Pre-registered forward-test monitoring (docs/PREREGISTRATION.md) from the
    local store + historical SIP minute bars. ``--enforce`` trips the kill
    switch through the control plane if a stop boundary is crossed (the
    running daemon also does this with every daily report)."""
    from src.live.market_data import AlpacaMarketData
    from src.live.prereg import PreregTracker, enforce_stop, prereg_spec

    store = Store(cfg.storage.db_path)
    k, s = _keys(cfg)
    now = datetime.now(timezone.utc)
    rep = PreregTracker(
        store, AlpacaMarketData(k, s).minute_bars, prereg_spec(cfg.variant)
    ).report(now)
    out = rep.to_dict()
    if not args.trades:
        out.pop("trades", None)
    out["summary"] = rep.lines()
    if args.enforce and rep.stop_reason:
        out["enforced"] = enforce_stop(
            rep,
            store=store,
            control=make_control_plane(cfg.state_sync, cfg.storage.db_path),
            notifier=_notifier(cfg),
            now=now,
            by="cli-prereg",
        )
    print(json.dumps(out, indent=2, default=str))
    store.close()
    return 1 if rep.stop_reason else 0


def cmd_ab_report(cfg: LiveConfig, args: argparse.Namespace) -> int:
    """Pre-registered A-vs-B paired comparison (docs/PREREGISTRATION_B.md) from
    two DECRYPTED local stores (``decrypt`` each variant's live-state snapshot
    with its own key first). Offline: uses the per-trade records the daemons
    cache with their daily reports; no broker or market-data access."""
    from src.live.ab_compare import ab_report

    for p in (args.a_db, args.b_db):
        if not Path(p).is_file():
            print(f"ab-report: no such store {p}", file=sys.stderr)
            return 2
    sa, sb = Store(args.a_db), Store(args.b_db)
    try:
        rep = ab_report(sa, sb)
    finally:
        sa.close()
        sb.close()
    out = rep.to_dict()
    out["summary"] = rep.lines()
    if args.json:
        print(json.dumps(out, indent=2, default=str))
    else:
        print("\n".join(rep.lines()))
    return 0


def cmd_shadow_report(cfg: LiveConfig, args: argparse.Namespace) -> int:
    """Shadow variants B / C evaluated on variant A's realised fills
    (docs/PREREGISTRATION_B.md, docs/PREREGISTRATION_C.md, src/live/shadow.py).
    Recomputed from scratch from A's store (read-only) + historical SIP minute
    bars fetched with A's keys; the calibration (model at A's own +-5% vs A's
    actual trades) is always reported alongside."""
    from src.live.market_data import AlpacaMarketData
    from src.live.prereg import PREREG_SPECS
    from src.live.shadow import CALIBRATION, shadow_report

    if cfg.variant != "A":
        print("shadow-report: run with variant A's config", file=sys.stderr)
        return 2
    names = [v.strip().upper() for v in args.variants.split(",") if v.strip()]
    bad = [v for v in names if v not in PREREG_SPECS or v == CALIBRATION]
    if not names or bad:
        print(f"shadow-report: unknown variants {bad or names}", file=sys.stderr)
        return 2
    db = Path(args.db) if args.db else Path(cfg.storage.db_path)
    if not db.is_file():
        print(f"shadow-report: no such store {db}", file=sys.stderr)
        return 2
    k, s = _keys(cfg)
    store = Store(db)
    try:
        rep = shadow_report(
            store,
            AlpacaMarketData(k, s).minute_bars,
            MarketCalendar(),
            datetime.now(timezone.utc),
            variants=names,
            exit_minutes_before_close=cfg.execution.exit_minutes_before_close,
            include_trades=args.trades,
        )
    finally:
        store.close()
    if args.json:
        print(json.dumps(rep.to_dict(), indent=2, default=str))
    else:
        print("\n".join(rep.lines()))
    return 0


def cmd_dashboard_snapshot(cfg: LiveConfig, args: argparse.Namespace) -> int:
    """Build the private-dashboard snapshot from the local (decrypted) store,
    exactly as the daemon does, and print / save it; ``--push`` also PUTs it
    to Cloudflare KV (env CLOUDFLARE_API_TOKEN / _ACCOUNT_ID /
    _KV_NAMESPACE_ID). Never fetches market data. ``--broker`` adds the live
    account / positions (read-only, Alpaca keys from env)."""
    from src.live.dashboard import KVPusher, build_snapshot

    db = Path(args.db) if args.db else Path(cfg.storage.db_path)
    if not db.is_file():
        print(f"dashboard-snapshot: no such store {db}", file=sys.stderr)
        return 2
    store = Store(db)
    try:
        snap = build_snapshot(
            cfg,
            store,
            MarketCalendar(),
            datetime.now(timezone.utc),
            broker=_broker(cfg) if args.broker else None,
            status={"running": False, "holder": "cli"},
            push_reason="cli",
        )
    finally:
        store.close()
    text = json.dumps(snap, indent=2)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"wrote {args.out}", file=sys.stderr)
    else:
        print(text)
    if args.push:
        pusher = KVPusher.from_env(timeout_s=cfg.dashboard.timeout_s)
        if not pusher.enabled:
            print("dashboard-snapshot: CLOUDFLARE_* env not set", file=sys.stderr)
            return 2
        key = f"{cfg.dashboard.key_prefix}:{cfg.variant}"
        try:
            pusher.put(key, json.dumps(snap, separators=(",", ":")).encode())
        except Exception as e:  # noqa: BLE001 - message holds no URL / token
            print(f"dashboard-snapshot: push failed: {e}", file=sys.stderr)
            return 1
        print(f"pushed {key}", file=sys.stderr)
    return 0


def cmd_monitoring_report(cfg: LiveConfig, args: argparse.Namespace) -> int:
    """Detection latency, missed-filing audit and SIP fill check from a local
    (decrypted) store. Read-only, no network."""
    from src.live.coverage import coverage_lines, coverage_snapshot
    from src.live.fill_audit import fill_audit_report
    from src.live.latency import latency_report

    store = Store(Path(args.db) if args.db else cfg.storage.db_path)
    now = datetime.now(timezone.utc)
    today = now.astimezone(ET).date()
    since = today - timedelta(days=args.days)
    start = datetime.combine(since, time(0), ET)
    lat = latency_report(
        store,
        MarketCalendar(),
        start,
        now,
        entry_window_min=cfg.execution.cancel_unfilled_after_min,
        last_before_close_min=cfg.strategy.last_acceptance_before_close_min,
    )
    fills = fill_audit_report(store, start)
    lines = lat.lines() + coverage_lines(store, since) + fills.lines()
    if args.json:
        out = {
            "since": since.isoformat(),
            "latency": lat.to_dict(),
            "coverage": coverage_snapshot(store, since),
            "fill_audit": fills.to_dict(),
            "summary": lines,
        }
        print(json.dumps(out, indent=2, default=str))
    else:
        print("\n".join(lines))
    store.close()
    return 0


def cmd_monitoring_run(cfg: LiveConfig, args: argparse.Namespace) -> int:
    """Run the missed-filing audit (SEC daily index, outside regular hours
    only) and the SIP fill check now, against a local store. Network: SEC +
    Alpaca market data. Never places or changes orders."""
    from src.live.coverage import CoverageAuditor
    from src.live.edgar_feed import EdgarClient
    from src.live.fill_audit import FillAuditor
    from src.live.market_data import AlpacaMarketData

    store = Store(Path(args.db) if args.db else cfg.storage.db_path)
    k, s = _keys(cfg)
    md = AlpacaMarketData(k, s)
    clock = SystemClock()
    client = EdgarClient(cfg.sec.user_agent, max_per_second=cfg.sec.max_requests_per_s)
    auditor = CoverageAuditor(
        cfg, store, client, md, MarketCalendar(), _notifier(cfg), clock
    )
    steps = 0
    while steps < args.max_steps and auditor.step():
        steps += 1
    audited = FillAuditor(cfg, store, md, clock).run()
    print(json.dumps({"coverage_steps": steps, "fill_audits": audited}))
    store.close()
    return 0


def cmd_gen_state_key(cfg: LiveConfig, args: argparse.Namespace) -> int:
    """Print a new STATE_ENCRYPTION_KEY. Store it as a repo secret AND in a
    password manager: without it the live-state snapshot cannot be restored."""
    from src.live.state_crypto import generate_key

    print(generate_key())
    return 0


def cmd_seal_logs(cfg: LiveConfig, args: argparse.Namespace) -> int:
    """tar.gz the log dir and encrypt it with STATE_ENCRYPTION_KEY (public
    GitHub artifacts). Refuses (exit 2) without a key: never ship plaintext."""
    import io
    import tarfile

    from src.live.state_crypto import StateCryptoError, cipher_from_env

    try:
        cipher = cipher_from_env()
    except StateCryptoError as e:
        print(f"seal-logs: {e}", file=sys.stderr)
        return 2
    if cipher is None:
        print("seal-logs: STATE_ENCRYPTION_KEY not set; refusing", file=sys.stderr)
        return 2
    log_dir = Path(args.log_dir or cfg.storage.log_dir)
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        if log_dir.exists():
            tar.add(str(log_dir), arcname=log_dir.name)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(cipher.encrypt(buf.getvalue()))
    print(f"sealed {log_dir.name} -> {out.name}")
    return 0


def cmd_decrypt(cfg: LiveConfig, args: argparse.Namespace) -> int:
    """Decrypt a sealed state snapshot (``git show origin/live-state:live.db``)
    or log bundle with STATE_ENCRYPTION_KEY, for local inspection."""
    from src.live.state_crypto import StateCryptoError, cipher_from_env

    try:
        cipher = cipher_from_env()
        if cipher is None:
            print("decrypt: STATE_ENCRYPTION_KEY not set", file=sys.stderr)
            return 2
        cipher.decrypt_file(Path(args.src), Path(args.dst))
    except StateCryptoError as e:
        print(f"decrypt: {e}", file=sys.stderr)
        return 1
    return 0


def cmd_chain_due(cfg: LiveConfig, args: argparse.Namespace) -> int:
    """Exit 0 if this session should dispatch its successor, 10 otherwise."""
    from datetime import datetime, timezone

    from src.live.chain import chain_due

    now = datetime.now(timezone.utc)
    started = datetime.fromtimestamp(args.started, tz=timezone.utc)
    due, reason = chain_due(now, started, MarketCalendar(), cfg.schedule.daily_report)
    print(f"chain: {'dispatch' if due else 'skip'} ({reason})")
    return 0 if due else 10


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="run_live.py",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--config", default="config/live.yaml")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run the always-on daemon")
    r.add_argument("--max-runtime", default=None, help="e.g. 5h45m (GitHub Actions)")
    r.add_argument(
        "--exit-when-done",
        action="store_true",
        help="exit after the daily report once the market is closed (GitHub Actions)",
    )
    st = sub.add_parser("status", help="print local state as JSON")
    st.add_argument("--broker", action="store_true", help="also query the account")
    k = sub.add_parser("reset-kill-switch", help="clear the persisted kill switch")
    k.add_argument("--by", required=True, help="operator name (audit trail)")
    rp = sub.add_parser("replay", help="dry replay of stored events through the rule")
    rp.add_argument("--from", dest="date_from", required=True)
    rp.add_argument("--to", dest="date_to", required=True)
    rp.add_argument("--latency-s", type=float, default=60.0)
    rp.add_argument("--output", default=None)
    f = sub.add_parser(
        "flatten", help="market-sell all bot positions + trip kill switch"
    )
    f.add_argument("--yes-i-really-mean-it", action="store_true")
    f.add_argument(
        "--include-sweep",
        action="store_true",
        help="also sell the cash-sweep T-bill ETF (default: leave it)",
    )
    pr = sub.add_parser(
        "prereg-report", help="pre-registered forward-test stats and stop status"
    )
    pr.add_argument(
        "--enforce",
        action="store_true",
        help="trip the kill switch (control plane) if a stop boundary is crossed",
    )
    pr.add_argument("--trades", action="store_true", help="include per-trade rows")
    ab = sub.add_parser(
        "ab-report", help="pre-registered A-vs-B paired comparison (two local stores)"
    )
    ab.add_argument("--a-db", required=True, help="decrypted variant A live.db")
    ab.add_argument("--b-db", required=True, help="decrypted variant B live.db")
    ab.add_argument("--json", action="store_true", help="full JSON output")
    sh = sub.add_parser(
        "shadow-report",
        help="shadow variants B/C on variant A's fills (pre-registered evaluation)",
    )
    sh.add_argument("--db", default=None, help="A's (decrypted) live.db")
    sh.add_argument("--variants", default="B,C", help="comma list, default B,C")
    sh.add_argument("--json", action="store_true", help="full JSON output")
    sh.add_argument("--trades", action="store_true", help="include per-trade rows")
    ds = sub.add_parser(
        "dashboard-snapshot",
        help="build the private-dashboard snapshot JSON (optionally push to KV)",
    )
    ds.add_argument("--db", default=None, help="(decrypted) live.db")
    ds.add_argument("--out", default=None, help="write JSON here (default stdout)")
    ds.add_argument("--push", action="store_true", help="PUT it to Cloudflare KV")
    ds.add_argument(
        "--broker", action="store_true", help="include live account/positions"
    )
    mr = sub.add_parser(
        "monitoring-report",
        help="detection latency, missed-filing audit, SIP fill check (read-only)",
    )
    mr.add_argument("--db", default=None, help="(decrypted) live.db")
    mr.add_argument("--days", type=int, default=20, help="look back N days")
    mr.add_argument("--json", action="store_true", help="full JSON output")
    mu = sub.add_parser(
        "monitoring-run",
        help="run the missed-filing audit + SIP fill check now (local store)",
    )
    mu.add_argument("--db", default=None, help="(decrypted) live.db")
    mu.add_argument("--max-steps", type=int, default=500)
    gk = sub.add_parser(
        "gen-state-key", help="print a new STATE_ENCRYPTION_KEY (AES-256-GCM)"
    )
    sl = sub.add_parser(
        "seal-logs", help="tar + encrypt the log dir (STATE_ENCRYPTION_KEY)"
    )
    sl.add_argument("--out", required=True)
    sl.add_argument("--log-dir", default=None, help="default: storage.log_dir")
    dc = sub.add_parser("decrypt", help="decrypt a sealed state snapshot / log bundle")
    dc.add_argument("--in", dest="src", required=True)
    dc.add_argument("--out", dest="dst", required=True)
    ch = sub.add_parser(
        "chain-due",
        help="exit 0 if this Actions session should dispatch its successor",
    )
    ch.add_argument(
        "--started", type=int, required=True, help="session start, unix epoch s"
    )
    # allow --config after the subcommand too
    for sp in (r, st, k, rp, f, pr, ab, sh, ds, mr, mu, gk, sl, dc, ch):
        sp.add_argument("--config", default=argparse.SUPPRESS)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _load_env()
    cfg = load_config(Path(args.config))
    public = is_public_console()
    if public:
        # Public GitHub Actions log: repo secrets are masked by GitHub already;
        # also mask values that may be set outside secrets (YAML UA, server).
        for value in (
            cfg.sec.user_agent,
            os.environ.get("SEC_USER_AGENT"),
            os.environ.get("NTFY_SERVER"),
            os.environ.get("NTFY_TOPIC"),
        ):
            gh_add_mask(value)
    setup_logging(cfg.storage.log_dir, console=args.cmd == "run", public=public)
    handlers = {
        "run": cmd_run,
        "status": cmd_status,
        "reset-kill-switch": cmd_reset_kill_switch,
        "replay": cmd_replay,
        "flatten": cmd_flatten,
        "prereg-report": cmd_prereg_report,
        "ab-report": cmd_ab_report,
        "shadow-report": cmd_shadow_report,
        "dashboard-snapshot": cmd_dashboard_snapshot,
        "monitoring-report": cmd_monitoring_report,
        "monitoring-run": cmd_monitoring_run,
        "gen-state-key": cmd_gen_state_key,
        "seal-logs": cmd_seal_logs,
        "decrypt": cmd_decrypt,
        "chain-due": cmd_chain_due,
    }
    return handlers[args.cmd](cfg, args)


if __name__ == "__main__":
    sys.exit(main())

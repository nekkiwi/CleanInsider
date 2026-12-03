"""CleanInsider v2 live daemon CLI.

  python run_live.py run [--config config/live.yaml] [--max-runtime 5h45m]
  python run_live.py status
  python run_live.py reset-kill-switch --by "<your name>"
  python run_live.py replay --from 2026-11-01 --to 2026-12-01 [--output out.jsonl]
  python run_live.py flatten --yes-i-really-mean-it

Paper by default. Live needs ``paper: false`` in YAML AND env
``LIVE_TRADING_CONFIRMED=yes``. Secrets come from env / .env (never YAML).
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
from src.live.logging_setup import setup_logging
from src.live.market_calendar import ET, MarketCalendar, SystemClock
from src.live.notify import RateLimitedNotifier, notifier_from_env
from src.live.state_sync import make_state_sync
from src.live.store import Store

log = logging.getLogger("run_live")


def _load_env() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:
        return
    load_dotenv(override=False)


def _keys() -> tuple[str, str]:
    k, s = os.environ.get("ALPACA_API_KEY", ""), os.environ.get("ALPACA_SECRET_KEY", "")
    if not k or not s:
        raise SystemExit("ALPACA_API_KEY / ALPACA_SECRET_KEY must be set (env or .env)")
    return k, s


def _broker(cfg: LiveConfig):
    from src.live.broker import AlpacaBroker

    k, s = _keys()
    return AlpacaBroker(k, s, paper=cfg.paper)


def cmd_run(cfg: LiveConfig, args: argparse.Namespace) -> int:
    from src.live.daemon import LiveDaemon, parse_duration
    from src.live.edgar_feed import EdgarClient, EdgarPoller
    from src.live.market_data import AlpacaMarketData

    assert_trading_mode_allowed(cfg)
    max_rt = parse_duration(args.max_runtime) if args.max_runtime else None
    sync = make_state_sync(cfg.state_sync, cfg.storage.db_path)
    try:
        restored = sync.pull()
        log.info("state pull", extra={"restored": restored})
    except Exception as e:  # noqa: BLE001 - lost state is recoverable via reconcile
        log.error(
            "state pull failed; starting from local/empty state",
            extra={"error": str(e)},
        )
    store = Store(cfg.storage.db_path)
    notifier = RateLimitedNotifier(notifier_from_env())
    k, s = _keys()
    client = EdgarClient(cfg.sec.user_agent, max_per_second=cfg.sec.max_requests_per_s)
    poller = EdgarPoller(client, is_known=store.has_filing, feed_url=cfg.sec.feed_url)
    daemon = LiveDaemon(
        cfg,
        store,
        _broker(cfg),
        AlpacaMarketData(k, s),
        poller,
        notifier,
        SystemClock(),
        MarketCalendar(),
        state_sync=sync,
        max_runtime=max_rt,
        exit_when_done=args.exit_when_done,
    )
    signal.signal(signal.SIGINT, daemon.request_stop)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, daemon.request_stop)
    try:
        return daemon.run()
    finally:
        store.close()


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
        "lease_holder": store.lease_holder("trader", now),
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
    sync = make_state_sync(cfg.state_sync, cfg.storage.db_path)
    sync.pull()
    store = Store(cfg.storage.db_path)
    before = store.kill_switch()
    store.reset_kill_switch(args.by, datetime.now(timezone.utc))
    sync.push(store, f"reset-kill-switch by {args.by}")
    store.close()
    print(
        json.dumps(
            {"was_active": before.active, "reason": before.reason, "reset_by": args.by}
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
    k, s = _keys()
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
    if not args.yes_i_really_mean_it:
        print(
            "refusing: pass --yes-i-really-mean-it to market-sell every bot position",
            file=sys.stderr,
        )
        return 2
    from src.live.position_manager import PositionManager
    from src.live.risk import RiskManager

    assert_trading_mode_allowed(cfg)
    sync = make_state_sync(cfg.state_sync, cfg.storage.db_path)
    sync.pull()
    store = Store(cfg.storage.db_path)
    clock, notifier = SystemClock(), notifier_from_env()
    risk = RiskManager(store, cfg.risk, notifier, clock)
    pm = PositionManager(
        _broker(cfg), store, MarketCalendar(), cfg, notifier, risk, clock
    )
    pm.reconcile()
    n = pm.flatten_all()
    risk.trip_kill_switch("operator flatten")
    sync.push(store, "flatten")
    store.close()
    print(json.dumps({"exits_submitted": n, "kill_switch": "tripped"}))
    return 0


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
    # allow --config after the subcommand too
    for sp in (r, st, k, rp, f):
        sp.add_argument("--config", default=argparse.SUPPRESS)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _load_env()
    cfg = load_config(Path(args.config))
    setup_logging(cfg.storage.log_dir, console=args.cmd == "run")
    handlers = {
        "run": cmd_run,
        "status": cmd_status,
        "reset-kill-switch": cmd_reset_kill_switch,
        "replay": cmd_replay,
        "flatten": cmd_flatten,
    }
    return handlers[args.cmd](cfg, args)


if __name__ == "__main__":
    sys.exit(main())

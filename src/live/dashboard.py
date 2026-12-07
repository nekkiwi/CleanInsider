"""Private web dashboard feed: a JSON snapshot of the live daemon, pushed to
Cloudflare Workers KV and served by the Pages app in ``dashboard/``.

Nothing here can affect trading:

* :func:`build_snapshot` never writes trading state (its only write is its
  own ``dashboard:alerts`` kv row). It never fetches market
  data: the pre-registered report and the shadow B/C report are rebuilt from
  the per-trade records the daemon's daily report already cached in kv
  (``prereg:trade:*``, ``shadow:v<N>:*``); trades not cached yet count as
  "awaiting data". The only network reads are ``broker.get_account()`` and
  ``broker.list_positions()`` (read-only; failures just mark the account
  section unavailable and never count toward the circuit breaker).
* :class:`DashboardPublisher` does the HTTP PUT in a background thread with
  a short timeout; at most one push is in flight, a busy publisher defers
  the push to a later tick, and shutdown waits a bounded time. Failures are
  logged as static templates (public Actions console) and alerted at most
  once per ET day.
* The push is a silent no-op (one info log) unless ``CLOUDFLARE_API_TOKEN``,
  ``CLOUDFLARE_ACCOUNT_ID`` and ``CLOUDFLARE_KV_NAMESPACE_ID`` are all set.

The snapshot holds account data (equity, positions, trades) and therefore
goes ONLY to the private KV namespace behind Cloudflare Access - never to the
public repo, the Actions log or artifacts. It never contains credentials:
API keys, tokens, the ntfy topic, the state key or the SEC user agent are
not read into it, and :func:`scrub` replaces any such env value that could
still appear in a free-text field (alert titles) as defence in depth.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections import Counter, deque
from dataclasses import asdict
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Callable, Mapping, Optional
from urllib.parse import quote

from src.live.control import reason_code
from src.live.market_calendar import ET, MarketCalendar, to_et
from src.live.notify import Alert, Notifier, Severity
from src.live.store import TERMINAL_ORDER_STATUSES, Store

log = logging.getLogger(__name__)

SCHEMA_VERSION = 1
KV_API = "https://api.cloudflare.com/client/v4"
ENV_TOKEN = "CLOUDFLARE_API_TOKEN"
ENV_ACCOUNT = "CLOUDFLARE_ACCOUNT_ID"
ENV_NAMESPACE = "CLOUDFLARE_KV_NAMESPACE_ID"
KV_ALERTED_DAY = "dashboard:push_alerted_day"
KV_ALERTS = "dashboard:alerts"
KV_CLOCK_ALERTED_DAY = "dashboard:clock_alerted_day"
# Daemon clock vs Cloudflare's HTTP ``Date`` header (1 s resolution, so the
# measurement is only good to about +-1 s): warn on the dashboard above
# CLOCK_WARN_S, ntfy once per ET day above CLOCK_ALERT_S. The trading clock
# matters: entry window 09:30-15:49 ET, cancel at acceptance + 10 min.
CLOCK_WARN_S = 2.0
CLOCK_ALERT_S = 5.0
MAX_ALERTS = 50
EPOCH = datetime(2000, 1, 1, tzinfo=timezone.utc)

#: env vars whose VALUES must never appear in a snapshot (scrubbed if found)
SECRET_ENV_NAMES = (
    "ALPACA_API_KEY",
    "ALPACA_SECRET_KEY",
    "ALPACA_API_KEY_B",
    "ALPACA_SECRET_KEY_B",
    "NTFY_TOPIC",
    "NTFY_TOKEN",
    "NTFY_SERVER",
    "SEC_USER_AGENT",
    "STATE_ENCRYPTION_KEY",
    "TELEGRAM_BOT_TOKEN",
    "TELEGRAM_CHAT_ID",
    "SMTP_PASSWORD",
    "SMTP_USER",
    "SMTP_HOST",
    "SMTP_TO",
    "SMTP_FROM",
    "GITHUB_TOKEN",
    "GH_TOKEN",
    ENV_TOKEN,
    ENV_ACCOUNT,
    ENV_NAMESPACE,
)
_REDACTED = "***"
_MIN_SECRET_LEN = 6  # shorter values would garble ordinary text


# --------------------------------------------------------------------------- #
# Recent alerts (titles only: bodies can embed raw broker responses)
# --------------------------------------------------------------------------- #
class AlertLog:
    """Thread-safe ring buffer of the most recent alert titles."""

    def __init__(self, maxlen: int = MAX_ALERTS) -> None:
        self._buf: deque[dict] = deque(maxlen=maxlen)
        self._lock = threading.Lock()

    def record(self, alert: Alert, now: datetime) -> None:
        sev = alert.severity.value if isinstance(alert.severity, Severity) else ""
        item = {
            "ts": now.astimezone(timezone.utc).isoformat(),
            "severity": str(sev),
            "title": str(alert.title)[:200],
            "tags": [str(t) for t in alert.tags][:6],
        }
        with self._lock:
            self._buf.append(item)

    def items(self) -> list[dict]:
        with self._lock:
            return list(self._buf)


class AlertRecordingNotifier:
    """Notifier wrapper that remembers each alert's title for the dashboard,
    then forwards it unchanged. Recording can never stop the alert."""

    def __init__(
        self,
        inner: Notifier,
        alert_log: AlertLog,
        now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ) -> None:
        self.inner = inner
        self.alert_log = alert_log
        self._now = now

    def send(self, alert: Alert) -> None:
        try:
            self.alert_log.record(alert, self._now())
        except Exception:  # noqa: BLE001 - informational only
            log.debug("alert log record failed", exc_info=True)
        self.inner.send(alert)


# --------------------------------------------------------------------------- #
# Secret scrubbing (defence in depth)
# --------------------------------------------------------------------------- #
def secret_values(
    env: Mapping[str, str] | None = None, extra: tuple[Optional[str], ...] = ()
) -> list[str]:
    """Values that must never be published; longest first."""
    env = os.environ if env is None else env
    vals = {str(env.get(n, "") or "").strip() for n in SECRET_ENV_NAMES}
    for v in extra:
        if v:
            vals.add(str(v).strip())
            # e-mail address inside e.g. the SEC user agent
            vals.update(w for w in str(v).split() if "@" in w)
    return sorted((v for v in vals if len(v) >= _MIN_SECRET_LEN), key=len, reverse=True)


def scrub(obj: Any, secrets: list[str]) -> Any:
    """Replace every secret value inside any string of ``obj`` (recursive)."""
    if not secrets:
        return obj
    if isinstance(obj, str):
        for s in secrets:
            if s in obj:
                obj = obj.replace(s, _REDACTED)
        return obj
    if isinstance(obj, dict):
        return {scrub(k, secrets): scrub(v, secrets) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [scrub(v, secrets) for v in obj]
    return obj


# --------------------------------------------------------------------------- #
# Snapshot builder (read-only)
# --------------------------------------------------------------------------- #
def _iso(dt: Optional[datetime]) -> Optional[str]:
    return dt.astimezone(timezone.utc).isoformat() if dt is not None else None


def _num(v: Any) -> Optional[float]:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if f == f and f not in (float("inf"), float("-inf")) else None


def _day_start(d: date) -> datetime:
    return datetime.combine(d, datetime.min.time(), ET)


def _no_bars(symbol: str, start: datetime, end: datetime) -> list:  # noqa: ARG001
    """Minute-bar source of the cache-only reports: never fetches."""
    return []


def _status(
    cfg, store: Store, cal: MarketCalendar, now: datetime, extra: dict
) -> dict:  # noqa: ANN001
    et = to_et(now)
    today = et.date()
    trading_day = cal.is_trading_day(today)
    sched = cfg.schedule
    ks = store.kill_switch()
    hb = store.last_heartbeat("daemon")
    hb_detail = store.last_heartbeat_detail("daemon")
    sha = (os.environ.get("GITHUB_SHA") or "").strip()
    out = {
        "mode": "paper" if cfg.paper else "LIVE",
        "paper": bool(cfg.paper),
        "running": extra.get("running", True),
        "holder": extra.get("holder"),
        "started_at": _iso(extra.get("started_at")),
        "last_heartbeat": _iso(hb),
        "heartbeat_detail": hb_detail,
        "version": sha[:12] or None,
        "poll_window": {
            "active": bool(
                trading_day and sched.poll_start <= et.time() < sched.poll_end
            ),
            "start": sched.poll_start.strftime("%H:%M"),
            "end": sched.poll_end.strftime("%H:%M"),
        },
        "market": {
            "trading_day": trading_day,
            "regular_hours": cal.is_regular_hours(now),
            "extended_hours": cal.is_extended_hours(now),
            "session_open": _iso(cal.session_open(today)) if trading_day else None,
            "session_close": _iso(cal.session_close(today)) if trading_day else None,
            "next_open": _iso(cal.next_open_after(now)),
        },
        "kill_switch": {
            "active": ks.active,
            "reason_code": reason_code(ks.reason) if ks.active else None,
            "tripped_at": _iso(ks.tripped_at) if ks.active else None,
        },
        "circuit_breaker_open": bool(extra.get("breaker_open", False)),
        "lease": {
            "holder": extra.get("holder") if extra.get("lease_until") else None,
            "expires_at": _iso(extra.get("lease_until")),
        },
        "last_state_push": _iso(extra.get("last_state_push")),
        "last_daily_report": store.kv_get("last_daily_report"),
        "dashboard_push_interval_s": cfg.dashboard.push_interval_s,
    }
    return out


def _account(
    store: Store, broker, now: datetime, cal: Optional[MarketCalendar] = None
) -> tuple[dict, dict[str, Any]]:  # noqa: ANN001
    history = store.equity_history()
    if cal is not None:
        # A session started on a weekend / holiday (mis-timed trigger) still
        # records an equity row for the risk checks. It is not an end-of-day
        # point: keep it out of the chart and the "since" date. Display only;
        # the store and the high-water mark are untouched.
        history = [
            h for h in history if cal.is_trading_day(date.fromisoformat(h["day"]))
        ]
    start = history[0] if history else None
    acct, positions = None, {}
    if broker is not None:
        try:
            acct = broker.get_account()
            positions = {p.symbol: p for p in broker.list_positions()}
        except Exception as e:  # noqa: BLE001 - informational only
            log.warning("dashboard: broker read failed [%s]", type(e).__name__)
            acct, positions = None, {}
    hw = store.high_water()
    out: dict[str, Any] = {
        "available": acct is not None,
        "as_of": _iso(now),
        "equity": None,
        "cash": None,
        "buying_power": None,
        "last_equity": None,
        "day_pnl": None,
        "day_pnl_pct": None,
        "start_date": start["day"] if start else None,
        "start_equity": start["start"] if start else None,
        "total_pnl": None,
        "total_pnl_pct": None,
        "high_water": hw,
        "drawdown_pct": None,
        "equity_history": history,
        "vs_spy": {
            "basis": "per closed trade, SPY over the identical holding window "
            "(pre-registered scoring)",
            "points": [],
        },
    }
    if acct is not None:
        eq = float(acct.equity)
        last = float(acct.last_equity or eq)
        out.update(
            equity=eq,
            cash=float(acct.cash),
            buying_power=float(acct.buying_power),
            last_equity=last,
            day_pnl=eq - last,
            day_pnl_pct=(eq / last - 1.0) if last else None,
        )
        if start and start["start"]:
            out["total_pnl"] = eq - start["start"]
            out["total_pnl_pct"] = eq / start["start"] - 1.0
        if hw:
            out["drawdown_pct"] = min(0.0, eq / hw - 1.0)
    return out, positions


def _positions(
    cfg, store: Store, cal: MarketCalendar, now: datetime, broker_pos: dict
) -> list[dict]:  # noqa: ANN001,E501
    today = to_et(now).date()
    protection_on = (
        cfg.strategy.protection_enabled and cfg.execution.exit_protection != "none"
    )
    out = []
    for p in store.active_positions():
        if p.status == "closing":
            prot = "exiting"
        elif not protection_on:
            prot = "none"
        else:
            prot = "unprotected"
            coids = [p.protect_client_order_id] if p.protect_client_order_id else []
            if cfg.execution.exit_protection == "bracket":
                coids.append(p.entry_client_order_id)
            for c in coids:
                o = store.get_order(c)
                if o is None:
                    continue
                if o.purpose == "entry":  # bracket: legs live on the entry
                    ok = bool(o.tp_leg_id or o.sl_leg_id)
                else:
                    ok = not o.is_terminal
                if ok:
                    prot = "protected"
        bp = broker_pos.get(p.symbol)
        cur = _num(bp.current_price) if bp is not None else None
        entry_d = to_et(p.entry_time).date()
        try:
            t_exit = cal.time_exit_at(
                p.planned_exit_date, cfg.execution.exit_minutes_before_close
            )
        except Exception:  # noqa: BLE001 - calendar range
            t_exit = None
        out.append(
            {
                "symbol": p.symbol,
                "qty": p.qty,
                "entry_price": p.entry_price,
                "entry_time": _iso(p.entry_time),
                "planned_exit_date": p.planned_exit_date.isoformat(),
                "time_exit_at": _iso(t_exit),
                "tp_price": p.tp_price,
                "sl_price": p.sl_price,
                "status": p.status,
                "protection": prot,
                "current_price": cur,
                "market_value": (cur * p.qty) if cur is not None else None,
                "unrealized_pnl": (
                    (cur - p.entry_price) * p.qty if cur is not None else None
                ),
                "unrealized_pct": (
                    cur / p.entry_price - 1.0
                    if cur is not None and p.entry_price
                    else None
                ),
                "days_held": cal.trading_days_between(entry_d, today),
                "days_left": cal.trading_days_between(today, p.planned_exit_date),
            }
        )
    return out


def _open_orders(store: Store) -> list[dict]:
    return [
        {
            "client_order_id": o.client_order_id,
            "symbol": o.symbol,
            "side": o.side,
            "purpose": o.purpose,
            "qty": o.qty,
            "limit_price": o.limit_price,
            "status": o.status,
            "filled_qty": o.filled_qty,
            "submitted_at": _iso(o.submitted_at),
            "created_at": _iso(o.created_at),
        }
        for o in sorted(
            store.open_orders(), key=lambda o: o.created_at or EPOCH, reverse=True
        )
    ]


def _closed_trades(store: Store, now: datetime, limit: int) -> list[dict]:
    closed = store.positions_closed_between(EPOCH, now + timedelta(days=1))
    out = []
    for p in reversed(closed[-limit:]):
        excess = None
        raw = store.kv_get("prereg:trade:" + p.entry_client_order_id)
        if raw:
            try:
                excess = float(json.loads(raw)["excess"]) * 1e4
            except (ValueError, KeyError, TypeError):
                excess = None
        out.append(
            {
                "symbol": p.symbol,
                "qty": p.qty,
                "entry_time": _iso(p.entry_time),
                "entry_price": p.entry_price,
                "exit_time": _iso(p.exit_time),
                "exit_price": p.exit_price,
                "exit_reason": p.exit_reason,
                "realized_pnl": p.realized_pnl,
                "return_pct": (
                    p.exit_price / p.entry_price - 1.0
                    if p.exit_price and p.entry_price
                    else None
                ),
                "excess_bps": excess,
            }
        )
    return out


def _prereg(
    cfg, store: Store, now: datetime
) -> tuple[dict, list[dict]]:  # noqa: ANN001
    from src.live.prereg import (
        IMPL_MAX_MEDIAN_SHORTFALL_BPS,
        IMPL_MIN_FILL_RATE,
        IMPL_MIN_TRADES,
        PreregTracker,
        prereg_spec,
    )

    try:
        spec = prereg_spec(cfg.variant)
    except ValueError:
        return {"available": False}, []
    rep = PreregTracker(store, _no_bars, spec).report(now)
    s, i = rep.sequential, rep.implementation
    if s.stopped_at is not None:
        status = "stopped"
    elif s.passed is not None:
        status = "passed" if s.passed else "no_pass"
    else:
        status = "continue"
    bounds = dict(spec.looks)
    cum, total = [], 0.0
    for k, t in enumerate(rep.trades, start=1):
        total += float(t["excess"])
        cum.append({"n": k, "mean_bps": total / k * 1e4})
    out = {
        "available": True,
        "cache_only": True,
        "doc": spec.doc,
        "target_n": spec.looks[-1][0],
        "n_closed": rep.n_closed,
        "n_scored": rep.n_scored,
        "pending_data": rep.pending_data,
        "mean_bps": rep.mean_bps,
        "sd_bps": rep.sd_bps,
        "t": rep.t,
        "status": status,
        "next_look": s.next_look,
        "next_boundary_bps": bounds.get(s.next_look) if s.next_look else None,
        "stopped_at": s.stopped_at,
        "passed": s.passed,
        "stop_reason": rep.stop_reason,
        "looks": [{"n": n, "boundary_bps": b} for n, b in spec.looks],
        "cum_mean_bps": cum,
        "signals_eligible": rep.signals_eligible,
        "signals_filled": rep.signals_filled,
        "n_shortfall": rep.n_shortfall,
        "implementation": {
            "n_trades": i.n_trades,
            "active": i.active,
            "min_trades": IMPL_MIN_TRADES,
            "fill_rate": i.fill_rate,
            "min_fill_rate": IMPL_MIN_FILL_RATE,
            "median_shortfall_bps": i.median_shortfall_bps,
            "max_median_shortfall_bps": IMPL_MAX_MEDIAN_SHORTFALL_BPS,
            "halt": i.halt,
            "reasons": list(i.reasons),
        },
        "summary": rep.lines(),
    }
    return out, rep.trades


def _vs_spy(trades: list[dict]) -> list[dict]:
    pts, raw, spy, exc = [], 0.0, 0.0, 0.0
    for k, t in enumerate(trades, start=1):
        try:
            raw += float(t["raw"])
            spy += float(t["spy_exit"]) / float(t["spy_entry"]) - 1.0
            exc += float(t["excess"])
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            continue
        pts.append(
            {
                "n": k,
                "exit_time": t.get("exit_time"),
                "symbol": t.get("symbol"),
                "cum_raw_bps": raw * 1e4,
                "cum_spy_bps": spy * 1e4,
                "cum_excess_bps": exc * 1e4,
            }
        )
    return pts


def _shadow(cfg, store: Store, now: datetime) -> dict:  # noqa: ANN001
    """B / C from the daily report's kv cache only (never fetches bars)."""
    if cfg.variant != "A":
        return {"available": False}
    from src.live.shadow import (
        BIAS_MAX_BPS,
        BIAS_MIN_TRADES,
        CALIBRATION,
        DEFAULT_VARIANTS,
        KV_SHADOW,
        TradeEval,
        build_report,
        load_a_trades,
        shadow_variant,
    )

    variants = [shadow_variant(n) for n in DEFAULT_VARIANTS]
    need = {CALIBRATION, *DEFAULT_VARIANTS}
    trades, a_open, unpriced = load_a_trades(store)
    evals = []
    for t in trades:
        raw = store.kv_get(KV_SHADOW + t.coid)
        if not raw:
            continue
        try:
            e = TradeEval.from_json(raw)
        except Exception:  # noqa: BLE001 - stale/odd cache row: skip it
            continue
        if need <= set(e.legs):
            evals.append(e)
    rep = build_report(
        evals,
        variants,
        now=now,
        n_a_closed=len(trades),
        pending=len(trades) - len(evals),
        a_open=a_open,
        a_unpriced=unpriced,
    )
    d = rep.to_dict()
    d.pop("trades", None)
    d.pop("as_of", None)
    d["calibration"] = {
        **asdict(rep.calibration),
        "min_trades": BIAS_MIN_TRADES,
        "max_bias_bps": BIAS_MAX_BPS,
    }
    return {"available": True, "cache_only": True, **d}


def _skip_code(reason: str) -> str:
    head, _, rest = str(reason).partition(":")
    return f"gate:{rest.split(':')[0]}" if head == "gate" and rest else head


def _funnel_day(store: Store, start: datetime, end: datetime, label: str) -> dict:
    fs = store.filing_status_counts(start, end)
    sigs = store.signals_between(start, end)
    entries = store.orders_created_between(start, end, "entry")
    skips: Counter[str] = Counter()
    for s in sigs:
        if not s.accepted:
            skips.update({_skip_code(r) for r in s.reasons} or {"unknown"})
    return {
        "day": label,
        "filings_seen": sum(fs.values()),
        "filings_ignored": fs.get("ignored", 0),
        "parse_errors": fs.get("parse_error", 0) + fs.get("error", 0),
        "form4_purchases": len(store.events_between(start, end)),
        "rule_passes": sum(1 for s in sigs if s.accepted),
        "skipped": sum(1 for s in sigs if not s.accepted),
        "entries_submitted": sum(
            1 for o in entries if o.submitted_at or o.broker_order_id
        ),
        "entries_filled": sum(1 for o in entries if o.filled_qty > 0),
        "entries_cancelled": sum(
            1
            for o in entries
            if o.filled_qty <= 0 and o.status in TERMINAL_ORDER_STATUSES
        ),
        "skip_reasons": dict(skips.most_common()),
    }


def _funnel(store: Store, now: datetime) -> dict:
    today = to_et(now).date()
    days = [
        _funnel_day(
            store,
            _day_start(d),
            _day_start(d + timedelta(days=1)),
            d.isoformat(),
        )
        for d in (today - timedelta(days=k) for k in range(6, -1, -1))
    ]
    week = _funnel_day(
        store,
        _day_start(today - timedelta(days=6)),
        _day_start(today + timedelta(days=1)),
        "7d",
    )
    return {"today": days[-1], "days": days, "week": week}


def _events(store: Store, now: datetime, limit: int) -> list[dict]:
    sigs = store.signals_between(now - timedelta(days=7), now + timedelta(minutes=1))
    out = []
    for s in reversed(sigs[-limit:]):
        ev = store.get_event(s.accession)
        det = s.detail or {}
        out.append(
            {
                "accession": s.accession,
                "ticker": s.ticker,
                "owner": (ev.owner_name if ev else det.get("owner")) or None,
                "roles": list(ev.roles) if ev else list(det.get("roles") or []),
                "value": ev.value if ev else _num(det.get("value")),
                "accepted_at": (_iso(ev.accepted_at) if ev else det.get("accepted_at")),
                "decided_at": _iso(s.decided_at),
                "accepted": s.accepted,
                "status": s.status,
                "reasons": list(s.reasons),
                "cluster": det.get("cluster"),
            }
        )
    return out


def _alerts(store: Store, alert_log: Optional[AlertLog]) -> list[dict]:
    """This session's alerts merged with earlier sessions' (kv, synced with
    the encrypted state), newest first, capped."""
    prev: list[dict] = []
    raw = store.kv_get(KV_ALERTS)
    if raw:
        try:
            prev = [a for a in json.loads(raw) if isinstance(a, dict)]
        except ValueError:
            prev = []
    cur = alert_log.items() if alert_log is not None else []
    seen, merged = set(), []
    for a in prev + cur:
        k = (a.get("ts"), a.get("title"))
        if k in seen:
            continue
        seen.add(k)
        merged.append(a)
    merged.sort(key=lambda a: str(a.get("ts") or ""))
    merged = merged[-MAX_ALERTS:]
    if cur:
        store.kv_set(KV_ALERTS, json.dumps(merged))
    return list(reversed(merged))


def _section(name: str, fn: Callable[[], Any], default: Any) -> Any:
    try:
        return fn()
    except Exception as e:  # noqa: BLE001 - one broken section never kills the rest
        log.warning("dashboard section failed [%s] [%s]", name, type(e).__name__)
        return default


def _monitoring(
    cfg, store: Store, cal: MarketCalendar, now: datetime
) -> dict:  # noqa: ANN001
    """Data quality: detection latency (today, ET), missed-filing audit and
    SIP fill check (last ``monitoring.report_days``). Store reads only."""
    from src.live.coverage import coverage_snapshot
    from src.live.fill_audit import fill_audit_report
    from src.live.latency import latency_report

    day = to_et(now).date()
    start = datetime.combine(day, datetime.min.time(), ET)
    since = day - timedelta(days=cfg.monitoring.report_days)
    lat = latency_report(
        store,
        cal,
        start,
        start + timedelta(days=1),
        entry_window_min=cfg.execution.cancel_unfilled_after_min,
        last_before_close_min=cfg.strategy.last_acceptance_before_close_min,
    ).to_dict()
    lat.pop("worst", None)  # accession ids stay in the CLI report
    return {
        "available": True,
        "report_days": cfg.monitoring.report_days,
        "latency_today": lat,
        "coverage": coverage_snapshot(store, since),
        "fill_audit": fill_audit_report(
            store, datetime.combine(since, datetime.min.time(), ET)
        ).to_dict(),
    }


def build_snapshot(
    cfg,  # noqa: ANN001 - LiveConfig
    store: Store,
    cal: MarketCalendar,
    now: datetime,
    *,
    broker=None,  # noqa: ANN001 - read-only account / positions, optional
    status: Optional[dict] = None,
    alert_log: Optional[AlertLog] = None,
    push_reason: str = "periodic",
    push_state: Optional[dict] = None,
    env: Mapping[str, str] | None = None,
) -> dict:
    """JSON-serialisable snapshot (schema ``SCHEMA_VERSION``; contract:
    ``dashboard/sample/snapshot.json``). Read-only; never fetches bars."""
    dcfg = cfg.dashboard
    account, broker_pos = _section(
        "account",
        lambda: _account(store, broker, now, cal),
        ({"available": False}, {}),
    )
    prereg, trades = _section(
        "prereg", lambda: _prereg(cfg, store, now), ({"available": False}, [])
    )
    if isinstance(account.get("vs_spy"), dict):
        account["vs_spy"]["points"] = _section("vs_spy", lambda: _vs_spy(trades), [])
    snap = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": _iso(now),
        "variant": cfg.variant,
        "push_reason": push_reason,
        "status": _section(
            "status", lambda: _status(cfg, store, cal, now, status or {}), {}
        ),
        "account": account,
        "positions": _section(
            "positions", lambda: _positions(cfg, store, cal, now, broker_pos), []
        ),
        "open_orders": _section("open_orders", lambda: _open_orders(store), []),
        "closed_trades": _section(
            "closed_trades",
            lambda: _closed_trades(store, now, dcfg.max_closed_trades),
            [],
        ),
        "prereg": prereg,
        "shadow": _section(
            "shadow", lambda: _shadow(cfg, store, now), {"available": False}
        ),
        "funnel": _section("funnel", lambda: _funnel(store, now), {}),
        "monitoring": _section(
            "monitoring",
            lambda: _monitoring(cfg, store, cal, now),
            {"available": False},
        ),
        "events": _section("events", lambda: _events(store, now, dcfg.max_events), []),
        "alerts": _section("alerts", lambda: _alerts(store, alert_log), []),
        "dashboard": {
            "last_push_ok": None,
            "consecutive_failures": 0,
            "clock_skew_s": None,
            "clock_warn_s": CLOCK_WARN_S,
            **(push_state or {}),
        },
    }
    return scrub(jsonable(snap), secret_values(env, (cfg.sec.user_agent,)))


def jsonable(obj: Any) -> Any:
    """Plain JSON types only: datetimes -> ISO, NaN/inf -> None, rest -> str."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return _num(obj)
    if isinstance(obj, datetime):
        return _iso(obj) if obj.tzinfo else obj.isoformat()
    if isinstance(obj, date):
        return obj.isoformat()
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [jsonable(v) for v in obj]
    return str(obj)


# --------------------------------------------------------------------------- #
# Cloudflare Workers KV REST push
# --------------------------------------------------------------------------- #
class KVPushError(RuntimeError):
    """A KV write failed; the message holds no URL, ids or token."""


def clock_skew_s(
    headers: Optional[Mapping[str, str]], t_send: float, t_recv: float
) -> Optional[float]:
    """Local clock minus the server's, from an HTTP ``Date`` header. The header
    is truncated to whole seconds, so its midpoint (+0.5 s) is compared with
    the midpoint of the request. None if the header is missing or unparsable."""
    try:
        raw = headers.get("Date") if headers is not None else None
        if not raw:
            return None
        server = parsedate_to_datetime(str(raw))
        if server.tzinfo is None:
            return None
        return round((t_send + t_recv) / 2.0 - (server.timestamp() + 0.5), 2)
    except Exception:  # noqa: BLE001 - informational only
        return None


class KVPusher:
    """``PUT accounts/{id}/storage/kv/namespaces/{ns}/values/{key}`` with a
    Bearer API token (scope: Workers KV Storage Edit), raw body."""

    def __init__(
        self,
        token: Optional[str],
        account_id: Optional[str],
        namespace_id: Optional[str],
        timeout_s: float = 10.0,
        session: Any = None,
    ) -> None:
        self._token = (token or "").strip()
        self._account = (account_id or "").strip()
        self._ns = (namespace_id or "").strip()
        self.timeout_s = timeout_s
        self._session = session
        # local clock minus Cloudflare's clock, from the last successful PUT
        self.clock_skew_s: Optional[float] = None

    @classmethod
    def from_env(
        cls, env: Mapping[str, str] | None = None, timeout_s: float = 10.0
    ) -> "KVPusher":
        env = os.environ if env is None else env
        return cls(
            env.get(ENV_TOKEN), env.get(ENV_ACCOUNT), env.get(ENV_NAMESPACE), timeout_s
        )

    @property
    def enabled(self) -> bool:
        return bool(self._token and self._account and self._ns)

    def url(self, key: str) -> str:
        return (
            f"{KV_API}/accounts/{quote(self._account, safe='')}/storage/kv/"
            f"namespaces/{quote(self._ns, safe='')}/values/{quote(key, safe='')}"
        )

    def put(self, key: str, body: bytes) -> None:
        if not self.enabled:
            raise KVPushError("not configured")
        session = self._session
        if session is None:
            import requests

            session = requests
        t_send = time.time()
        try:
            resp = session.put(
                self.url(key),
                data=body,
                headers={
                    "Authorization": f"Bearer {self._token}",
                    "Content-Type": "application/octet-stream",
                },
                timeout=self.timeout_s,
            )
        except Exception as e:  # noqa: BLE001 - re-raised without URL / token
            raise KVPushError(type(e).__name__) from None
        t_recv = time.time()
        code = int(getattr(resp, "status_code", 0) or 0)
        if not 200 <= code < 300:
            raise KVPushError(f"HTTP {code}")
        try:
            ok = bool(resp.json().get("success", True))
        except Exception:  # noqa: BLE001 - 2xx without JSON body: accept
            ok = True
        if not ok:
            raise KVPushError(f"HTTP {code} success=false")
        skew = clock_skew_s(getattr(resp, "headers", None), t_send, t_recv)
        if skew is not None:
            self.clock_skew_s = skew

    def __repr__(self) -> str:  # never print the token / ids
        return f"KVPusher(enabled={self.enabled})"


class DashboardPublisher:
    """Builds snapshots on the calling (daemon) thread and PUTs them from a
    background thread; at most one push in flight. Never raises."""

    def __init__(
        self,
        cfg,  # noqa: ANN001 - LiveConfig
        build: Callable[[str, dict], dict],
        notifier: Notifier,
        store: Store,
        clock,  # noqa: ANN001
        pusher: Optional[KVPusher] = None,
    ) -> None:
        self.dcfg = cfg.dashboard
        self.key = f"{self.dcfg.key_prefix}:{cfg.variant}"
        self._build = build
        self.notifier = notifier
        self.store = store
        self.clock = clock
        self.pusher = pusher or KVPusher.from_env(timeout_s=self.dcfg.timeout_s)
        self.enabled = bool(self.dcfg.enabled and self.pusher.enabled)
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._pending: Optional[str] = None
        self._failures = 0
        self._last_error: Optional[str] = None
        self._last_ok: Optional[datetime] = None
        self.pushes = 0
        if not self.enabled:
            log.info("dashboard push disabled (no Cloudflare KV env or config off)")

    # -- state -------------------------------------------------------------- #
    @property
    def busy(self) -> bool:
        th = self._thread
        return th is not None and th.is_alive()

    def state(self) -> dict:
        skew = getattr(self.pusher, "clock_skew_s", None)
        with self._lock:
            return {
                "last_push_ok": _iso(self._last_ok),
                "consecutive_failures": self._failures,
                # daemon clock minus Cloudflare's (s, +-1 s); None until a push
                "clock_skew_s": skew if isinstance(skew, (int, float)) else None,
                "clock_warn_s": CLOCK_WARN_S,
            }

    # -- worker ------------------------------------------------------------- #
    def _work(self, body: bytes) -> None:
        try:
            self.pusher.put(self.key, body)
        except Exception as e:  # noqa: BLE001 - counted + alerted from main thread
            err = str(e) if isinstance(e, KVPushError) else type(e).__name__
            with self._lock:
                self._failures += 1
                self._last_error = err[:60]
            log.warning("dashboard push failed [%s]", err[:60])
            return
        with self._lock:
            self._failures = 0
            self._last_error = None
            self._last_ok = datetime.now(timezone.utc)

    def _maybe_alert_clock(self) -> None:
        skew = getattr(self.pusher, "clock_skew_s", None)
        if not isinstance(skew, (int, float)) or abs(skew) <= CLOCK_ALERT_S:
            return
        day = to_et(self.clock.now()).date().isoformat()
        if self.store.kv_get(KV_CLOCK_ALERTED_DAY) == day:
            return
        self.store.kv_set(KV_CLOCK_ALERTED_DAY, day)
        log.warning("daemon clock differs from Cloudflare by %.1f s", skew)
        self.notifier.send(
            Alert(
                "Daemon clock off",
                f"Daemon clock differs from Cloudflare's by {skew:+.1f} s "
                f"(limit {CLOCK_ALERT_S:.0f} s). Entry window and order "
                "cancel times use this clock; check the host's NTP sync.",
                Severity.WARNING,
                ("dashboard", "clock"),
            )
        )

    def _maybe_alert(self) -> None:
        self._maybe_alert_clock()
        with self._lock:
            n, err = self._failures, self._last_error
        if n < self.dcfg.alert_after_failures:
            return
        day = to_et(self.clock.now()).date().isoformat()
        if self.store.kv_get(KV_ALERTED_DAY) == day:
            return
        self.store.kv_set(KV_ALERTED_DAY, day)
        self.notifier.send(
            Alert(
                "Dashboard push failing",
                f"{n} consecutive Cloudflare KV pushes failed ({err}); "
                "trading is unaffected. Check the CLOUDFLARE_* secrets / token.",
                Severity.WARNING,
                ("dashboard",),
            )
        )

    # -- API ---------------------------------------------------------------- #
    def push(self, reason: str) -> bool:
        """Start one push now, or defer it if one is in flight. Never raises."""
        if not self.enabled:
            return False
        try:
            self._maybe_alert()
            if self.busy:
                self._pending = reason
                return False
            self._pending = None
            snap = self._build(reason, self.state())
            body = json.dumps(snap, separators=(",", ":"), allow_nan=False).encode()
            th = threading.Thread(
                target=self._work, args=(body,), name="dashboard-push", daemon=True
            )
            self._thread = th
            th.start()
            self.pushes += 1
            return True
        except Exception as e:  # noqa: BLE001 - must never affect the daemon
            log.warning("dashboard snapshot failed [%s]", type(e).__name__)
            return False

    def poll(self) -> None:
        """Run a deferred push once the previous one finished."""
        if self._pending and not self.busy:
            self.push(self._pending)

    def wait(self, timeout_s: float) -> bool:
        th = self._thread
        if th is not None:
            th.join(max(0.0, timeout_s))
        return not self.busy

    def flush(self, reason: str) -> None:
        """Shutdown: final push, bounded by ~2 x timeout_s in total."""
        if not self.enabled:
            return
        t = self.dcfg.timeout_s + 1.0
        self.wait(t)
        if self.push(reason):
            self.wait(t)


__all__ = [
    "AlertLog",
    "AlertRecordingNotifier",
    "DashboardPublisher",
    "KVPushError",
    "KVPusher",
    "clock_skew_s",
    "SCHEMA_VERSION",
    "build_snapshot",
    "scrub",
    "secret_values",
]

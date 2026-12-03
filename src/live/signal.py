"""Filings -> tradable signals. Pure functions + a thin context builder.

Rule (all parameters in ``StrategyConfig``):
  * open-market purchase (code P / acquired A), not 10b5-1 (configurable)
  * filer holds one of ``roles`` (default CEO/CFO)
  * purchase value >= ``min_transaction_value``
  * cluster: distinct insiders who bought the same issuer in the
    ``cluster_window_days`` calendar days up to and INCLUDING this filing's
    acceptance time (point-in-time: later filings never count) >= min
  * universe: last daily close >= min_price and median $-volume over
    ``adv_lookback_days`` bars BEFORE today >= min (no look-ahead)
  * not already held / no open entry; issuer cooldown in trading days

``replay_events`` runs the same code over historical events for research parity.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Callable, Iterable, Literal, Optional, Sequence

from src.live.config import StrategyConfig
from src.live.form4 import Form4Filing, ReportingOwner
from src.live.market_calendar import MarketCalendar, to_et
from src.live.market_data import DailyBar, UniverseStats, universe_stats
from src.live.store import EventRow

_CEO = re.compile(r"\bC\.?E\.?O\b|chief\s+executive|principal\s+executive", re.I)
_CFO = re.compile(r"\bC\.?F\.?O\b|chief\s+financial|principal\s+financial", re.I)
_COO = re.compile(r"\bC\.?O\.?O\b|chief\s+operating", re.I)
_PRES = re.compile(r"\bpresident\b", re.I)
_VICE_PRES = re.compile(r"vice[\s-]*president|\bV\.?P\b|\bEVP\b|\bSVP\b", re.I)


def classify_roles(owner: ReportingOwner) -> frozenset[str]:
    """Map a reporting owner's flags + free-text title to role codes."""
    title = owner.officer_title or ""
    roles: set[str] = set()
    if _CEO.search(title):
        roles.add("CEO")
    if _CFO.search(title):
        roles.add("CFO")
    if _COO.search(title):
        roles.add("COO")
    # "President" counts only if it isn't purely a vice-president title.
    if _PRES.search(title) and not (
        _VICE_PRES.search(title) and len(_PRES.findall(title)) == 1
    ):
        roles.add("PRES")
    if owner.is_officer or roles:
        roles.add("OFFICER")
    if owner.is_director:
        roles.add("DIR")
    if owner.is_ten_percent_owner:
        roles.add("TENPCT")
    return frozenset(roles)


def event_from_filing(filing: Form4Filing) -> Optional[EventRow]:
    """One purchase event per filing (joint filers collapse to the primary owner)."""
    if not filing.document_type.startswith("4") or filing.document_type.startswith(
        "4/A"
    ):
        return None
    buys = filing.purchases()
    owner = filing.primary_owner
    if not buys or owner is None or not filing.ticker or filing.accepted_at is None:
        return None
    roles: set[str] = set()
    for o in filing.owners:
        roles |= classify_roles(o)
    shares = sum(t.shares for t in buys if t.shares is not None) or None
    value = filing.purchase_value
    avg_price = (value / shares) if (value and shares) else None
    tdates = [t.transaction_date for t in buys if t.transaction_date]
    return EventRow(
        accession=filing.accession,
        issuer_cik=filing.issuer_cik.lstrip("0") or filing.issuer_cik,
        ticker=filing.ticker,
        owner_key=(owner.cik.lstrip("0") or owner.name.upper()),
        owner_name=owner.name,
        roles=tuple(sorted(roles)),
        officer_title=" / ".join(
            o.officer_title for o in filing.owners if o.officer_title
        ),
        accepted_at=filing.accepted_at,
        transaction_date=min(tdates) if tdates else None,
        shares=shares,
        avg_price=avg_price,
        value=value,
        is_10b5_1=filing.is_10b5_1,
    )


def count_cluster(
    event: EventRow, history: Iterable[EventRow], window_days: int
) -> int:
    """Distinct insiders buying ``event``'s issuer in [t - window, t], incl. event."""
    start = event.accepted_at - timedelta(days=window_days)
    owners = {event.owner_key}
    for e in history:
        if (
            e.issuer_cik == event.issuer_cik
            and start <= e.accepted_at <= event.accepted_at
        ):
            owners.add(e.owner_key)
    return len(owners)


@dataclass(frozen=True)
class SignalContext:
    cluster_count: int
    stats: Optional[UniverseStats]
    trading_days_since_last_entry: Optional[int]
    already_held: bool


@dataclass(frozen=True)
class EntryPlan:
    session: Literal["rth", "ext", "next_open"]
    not_before: datetime
    deadline: datetime


@dataclass(frozen=True)
class SignalDecision:
    accession: str
    ticker: str
    accepted: bool
    reasons: tuple[str, ...]
    plan: Optional[EntryPlan] = None
    metrics: dict = field(default_factory=dict)


def evaluate(
    event: EventRow, ctx: SignalContext, cfg: StrategyConfig
) -> tuple[bool, tuple[str, ...]]:
    """Apply every filter; return (accepted, failing reasons)."""
    reasons: list[str] = []
    if cfg.exclude_10b5_1 and event.is_10b5_1:
        reasons.append("10b5_1")
    if cfg.roles and not (set(cfg.roles) & set(event.roles)):
        reasons.append(f"role:{','.join(event.roles) or 'none'}")
    if (event.value or 0.0) < cfg.min_transaction_value:
        reasons.append(f"value:{event.value or 0:.0f}<{cfg.min_transaction_value:.0f}")
    if ctx.cluster_count < cfg.min_cluster_insiders:
        reasons.append(f"cluster:{ctx.cluster_count}<{cfg.min_cluster_insiders}")
    u = cfg.universe
    if ctx.stats is None:
        reasons.append("no_daily_bars")
    else:
        if ctx.stats.last_close < u.min_price:
            reasons.append(f"price:{ctx.stats.last_close:.2f}<{u.min_price}")
        if ctx.stats.median_dollar_volume < u.min_median_dollar_volume:
            reasons.append(f"adv:{ctx.stats.median_dollar_volume:.0f}")
    if (
        ctx.trading_days_since_last_entry is not None
        and ctx.trading_days_since_last_entry < cfg.cooldown_days
    ):
        reasons.append(f"cooldown:{ctx.trading_days_since_last_entry}d")
    if ctx.already_held:
        reasons.append("already_held")
    return (not reasons, tuple(reasons))


def plan_entry(
    accepted_at: datetime,
    now: datetime,
    cfg: StrategyConfig,
    cal: MarketCalendar,
    quote_wait_s: float,
) -> tuple[Optional[EntryPlan], Optional[str]]:
    """Decide WHEN to enter. Returns (plan, None) or (None, skip_reason)."""
    max_delay = timedelta(minutes=cfg.max_entry_delay_minutes)
    if cfg.entry_mode == "immediate":
        tradable_now = cal.is_regular_hours(now) or (
            cfg.allow_extended_hours and cal.is_extended_hours(now)
        )
        if tradable_now:
            if now - accepted_at > max_delay:
                return None, "stale"
            session = "rth" if cal.is_regular_hours(now) else "ext"
            return EntryPlan(session, now, now + timedelta(seconds=quote_wait_s)), None
        target = cal.next_open_after(now)
    else:
        target = cal.next_open_after(accepted_at)
    deadline = target + max_delay
    if now > deadline:
        return None, "stale"
    return EntryPlan("next_open", target, deadline), None


# --------------------------------------------------------------------------- #
# Context building (impure; tiny so the pure core stays testable)
# --------------------------------------------------------------------------- #
def build_context(
    event: EventRow,
    *,
    history: Sequence[EventRow],
    bars: Sequence[DailyBar],
    cfg: StrategyConfig,
    cal: MarketCalendar,
    last_entry_at: Optional[datetime],
    held_symbols: set[str],
) -> SignalContext:
    stats = universe_stats(list(bars), cfg.universe.adv_lookback_days)
    since: Optional[int] = None
    if last_entry_at is not None:
        since = cal.trading_days_between(
            to_et(last_entry_at).date(), to_et(event.accepted_at).date()
        )
    return SignalContext(
        cluster_count=count_cluster(event, history, cfg.cluster_window_days),
        stats=stats,
        trading_days_since_last_entry=since,
        already_held=event.ticker in held_symbols,
    )


def replay_events(
    events: Sequence[EventRow],
    bars_fn: Callable[[str, date, int], list[DailyBar]],
    cfg: StrategyConfig,
    cal: MarketCalendar,
    latency: timedelta = timedelta(0),
) -> list[SignalDecision]:
    """Deterministic replay for research parity.

    Processes events in acceptance order, as if each were seen ``latency`` after
    acceptance. Cluster counts use only earlier events; cooldown uses earlier
    ACCEPTED decisions; holdings are not simulated (``already_held`` = False).
    """
    ordered = sorted(events, key=lambda e: e.accepted_at)
    seen: list[EventRow] = []
    last_entry: dict[str, datetime] = {}
    out: list[SignalDecision] = []
    for ev in ordered:
        now = ev.accepted_at + latency
        bars = bars_fn(ev.ticker, to_et(now).date(), cfg.universe.adv_lookback_days)
        ctx = build_context(
            ev,
            history=seen,
            bars=bars,
            cfg=cfg,
            cal=cal,
            last_entry_at=last_entry.get(ev.ticker),
            held_symbols=set(),
        )
        ok, reasons = evaluate(ev, ctx, cfg)
        plan = None
        if ok:
            plan, skip = plan_entry(ev.accepted_at, now, cfg, cal, quote_wait_s=0)
            if skip:
                ok, reasons = False, (skip,)
            else:
                last_entry[ev.ticker] = now
        out.append(
            SignalDecision(
                ev.accession,
                ev.ticker,
                ok,
                reasons,
                plan,
                {
                    "cluster": ctx.cluster_count,
                    "last_close": ctx.stats.last_close if ctx.stats else None,
                    "median_dollar_volume": (
                        ctx.stats.median_dollar_volume if ctx.stats else None
                    ),
                    "roles": ev.roles,
                    "value": ev.value,
                },
            )
        )
        seen.append(ev)
    return out

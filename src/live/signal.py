"""Filings -> tradable signals. Pure functions + a thin context builder.

Rule (all parameters in ``StrategyConfig``; pre-registered values in
``config/live.yaml`` / ``docs/PREREGISTRATION.md``):
  * original Form 4 with >= 1 open-market purchase (code P); 10b5-1 exclusion
    configurable
  * the FILER (primary reporting owner, as on OpenInsider) holds one of
    ``roles``; CEO/CFO use the regexes shared with research
    (``src.common.insider_roles``)
  * total purchase value of the filing >= ``min_transaction_value``
  * cluster: distinct insiders who bought the same issuer in the
    ``cluster_window_days`` calendar days up to and INCLUDING this filing's
    acceptance time (point-in-time: later filings never count) >= min
  * universe: last RAW daily close >= min_price and median $-volume over the
    ``adv_lookback_days`` sessions BEFORE the acceptance date >= min
  * issuer cooldown in trading days, anchored on the last QUALIFYING filing
    (research ``dedupe_trading_days``); not already held / no open entry
  * entry_mode ``on_detection``: only filings accepted inside the regular
    session window are traded (others are recorded as skipped ``session:*``)

``replay_events`` runs the same code over historical events for research parity.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Callable, Literal, Optional, Sequence

from src.common.insider_roles import is_ceo, is_cfo, is_pres
from src.live.config import StrategyConfig
from src.live.form4 import Form4Filing, ReportingOwner
from src.live.market_calendar import MarketCalendar, to_et
from src.live.market_data import DailyBar, UniverseStats, universe_stats
from src.live.store import EventRow

_COO = re.compile(r"\bC\.?O\.?O\b|chief\s+operating", re.I)

# Reasons that do NOT stop a filing from being "qualifying" (it still anchors
# the issuer cooldown, exactly like a research event that was kept but never
# filled): execution/portfolio/session outcomes, not rule outcomes.
NON_RULE_REASON_PREFIXES = ("already_held", "session:", "stale", "gate:")


def classify_roles(owner: ReportingOwner) -> frozenset[str]:
    """Map a reporting owner's flags + free-text title to role codes.

    CEO / CFO / PRES come from the research regexes (bit-identical logic)."""
    title = owner.officer_title or ""
    roles: set[str] = set()
    if is_ceo(title):
        roles.add("CEO")
    if is_cfo(title):
        roles.add("CFO")
    if _COO.search(title):
        roles.add("COO")
    if is_pres(title):
        roles.add("PRES")
    if owner.is_officer or roles:
        roles.add("OFFICER")
    if owner.is_director:
        roles.add("DIR")
    if owner.is_ten_percent_owner:
        roles.add("TENPCT")
    return frozenset(roles)


def event_from_filing(filing: Form4Filing) -> Optional[EventRow]:
    """One purchase event per filing, attributed to the PRIMARY reporting owner.

    OpenInsider (and so the research backtest) lists a joint filing under its
    first reporting owner with that owner's title; the role test uses the same
    owner (source-parity sample: research insider == owners[0] in 19/19 joint
    filings)."""
    if not filing.document_type.startswith("4") or filing.document_type.startswith(
        "4/A"
    ):
        return None
    buys = filing.purchases()
    owner = filing.primary_owner
    if not buys or owner is None or not filing.ticker or filing.accepted_at is None:
        return None
    roles = classify_roles(owner)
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
        officer_title=owner.officer_title,
        accepted_at=filing.accepted_at,
        transaction_date=min(tdates) if tdates else None,
        shares=shares,
        avg_price=avg_price,
        value=value,
        is_10b5_1=filing.is_10b5_1,
    )


def count_cluster(
    event: EventRow, history: Sequence[EventRow], window_days: int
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
    # trading days from the issuer's last cooldown anchor (qualifying filing)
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
    cooldown_anchor: bool = False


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


def is_cooldown_anchor(reasons: Sequence[str]) -> bool:
    """A filing anchors the issuer cooldown iff it passed every RULE filter
    (and was itself not in cooldown); execution outcomes don't matter."""
    return all(r.startswith(NON_RULE_REASON_PREFIXES) for r in reasons)


def acceptance_session(
    accepted_at: datetime, cal: MarketCalendar, last_before_close_min: int
) -> str:
    """'rth' if accepted in [open, close - last_before_close_min) of a trading
    day, else 'pre' / 'rth_late' / 'ah' / 'nontrading' (calendar-aware)."""
    et = to_et(accepted_at)
    d = et.date()
    if not cal.is_trading_day(d):
        return "nontrading"
    open_, close = cal.session_open(d), cal.session_close(d)
    if et < open_:
        return "pre"
    if et >= close:
        return "ah"
    if et >= close - timedelta(minutes=last_before_close_min):
        return "rth_late"
    return "rth"


def plan_entry(
    accepted_at: datetime,
    now: datetime,
    cfg: StrategyConfig,
    cal: MarketCalendar,
    quote_wait_s: float,
    entry_window: Optional[timedelta] = None,
) -> tuple[Optional[EntryPlan], Optional[str]]:
    """Decide WHEN to enter. Returns (plan, None) or (None, skip_reason).

    ``entry_window`` (on_detection): the entry may only be worked until
    acceptance + window (= the pre-registered cancel time)."""
    if cfg.entry_mode == "on_detection":
        sess = acceptance_session(
            accepted_at, cal, cfg.last_acceptance_before_close_min
        )
        if sess != "rth":
            return None, f"session:{sess}"
        deadline = accepted_at + (entry_window or timedelta(minutes=10))
        if now >= deadline or not cal.is_regular_hours(now):
            return None, "stale"
        return EntryPlan("rth", now, deadline), None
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
def cooldown_gap(cal: MarketCalendar, anchor_at: datetime, at: datetime) -> int:
    """Trading days between two acceptance times, each mapped to its trading
    day (a non-trading date rolls forward) = research ``td_idx`` difference."""
    a = cal.on_or_after(to_et(anchor_at).date())
    b = cal.on_or_after(to_et(at).date())
    return cal.trading_days_between(a, b)


def universe_for(
    bars: Sequence[DailyBar],
    accepted_at: datetime,
    cfg: StrategyConfig,
    cal: MarketCalendar,
) -> Optional[UniverseStats]:
    """Universe stats from bars strictly before the acceptance DATE, aligned to
    the last ``adv_lookback_days`` exchange sessions before it."""
    u = cfg.universe
    d = to_et(accepted_at).date()
    return universe_stats(
        list(bars),
        u.adv_lookback_days,
        sessions=cal.sessions_before(d, u.adv_lookback_days),
        min_valid=u.min_valid_bars,
        require_last=u.require_prior_session_bar,
        price=u.dollar_volume_price,
    )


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
    """``last_entry_at``: acceptance time of the issuer's last cooldown anchor."""
    stats = universe_for(bars, event.accepted_at, cfg, cal) if bars else None
    since: Optional[int] = None
    if last_entry_at is not None:
        since = cooldown_gap(cal, last_entry_at, event.accepted_at)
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
    entry_window: Optional[timedelta] = None,
) -> list[SignalDecision]:
    """Deterministic replay for research parity.

    Processes events in acceptance order, as if each were seen ``latency`` after
    acceptance. Cluster counts use only earlier events; the cooldown uses the
    same anchor rule as the daemon (last qualifying filing per ticker);
    holdings are not simulated (``already_held`` = False). ``bars_fn(ticker,
    acceptance_date, n)`` must return daily bars strictly before that date.
    """
    ordered = sorted(events, key=lambda e: e.accepted_at)
    seen: list[EventRow] = []
    anchor: dict[str, datetime] = {}
    out: list[SignalDecision] = []
    lookback = cfg.universe.adv_lookback_days
    for ev in ordered:
        now = ev.accepted_at + latency
        bars = bars_fn(ev.ticker, to_et(ev.accepted_at).date(), lookback)
        ctx = build_context(
            ev,
            history=seen,
            bars=bars,
            cfg=cfg,
            cal=cal,
            last_entry_at=anchor.get(ev.ticker),
            held_symbols=set(),
        )
        ok, reasons = evaluate(ev, ctx, cfg)
        plan = None
        if ok:
            plan, skip = plan_entry(
                ev.accepted_at, now, cfg, cal, quote_wait_s=0, entry_window=entry_window
            )
            if skip:
                ok, reasons = False, (skip,)
        is_anchor = is_cooldown_anchor(reasons)
        if is_anchor:
            anchor[ev.ticker] = ev.accepted_at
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
                is_anchor,
            )
        )
        seen.append(ev)
    return out

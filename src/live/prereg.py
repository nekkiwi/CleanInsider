"""Pre-registered forward-test monitoring (docs/PREREGISTRATION.md).

Computed from the store + historical 1-minute SIP bars (only data >= 16 min
old, allowed on the free plan):

* N closed strategy trades; per trade the net excess return vs SPY over the
  IDENTICAL holding window: (exit fill / entry fill - 1) - (SPY at exit fill
  time / SPY at entry fill time - 1). Alpaca charges no commission, so fills
  are already net. SPY "at t" = VWAP (else close) of the SPY 1-min bar that
  contains t (bars are labelled by their start).
* mean / SD / t of those excess returns.
* fill rate of qualifying signals: entry filled (any qty) / signals that were
  accepted and reached execution (capacity skips - already held, risk limits,
  zero size - are excluded: they are not implementation failures).
* entry shortfall = fill / VWAP - 1 in bps, VWAP of the SIP 1-min bars
  starting in [ceil(acceptance + 5 min), +5 min) (the backtest's d5 fill).
* sequential edge test at N = 40/80/120/160/200 closed trades (in exit
  order): stop if the mean of the first N is below -41/-18/-9/-3/+1 bps;
  pass at N = 200 if t >= 1.645.
* implementation check once >= 30 trades: halt if median shortfall > 15 bps
  or fill rate < 70 %.

A crossed stop boundary trips the kill switch through the CONTROL PLANE (so
every host and the CLI see it) and sends a CRITICAL alert, once per cause.
"""

from __future__ import annotations

import json
import logging
import math
import statistics
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Callable, Optional, Sequence

from src.live.control import ControlError, ControlPlane, set_kill
from src.live.market_data import IntradayBar
from src.live.notify import Alert, Notifier, Severity
from src.live.store import Store

log = logging.getLogger(__name__)

#: (N, stop if mean net excess < boundary in bps) -- variant A,
#: docs/PREREGISTRATION.md: 35 - 1.2816 * 373 / sqrt(N), rounded
SEQUENTIAL_LOOKS: tuple[tuple[int, float], ...] = (
    (40, -41.0),
    (80, -18.0),
    (120, -9.0),
    (160, -3.0),
    (200, 1.0),
)
#: variant B (TP +4% / SL -4%), docs/PREREGISTRATION_B.md: same derivation,
#: 35 - 1.2816 * 319 / sqrt(N), rounded
SEQUENTIAL_LOOKS_B: tuple[tuple[int, float], ...] = (
    (40, -30.0),
    (80, -11.0),
    (120, -2.0),
    (160, 3.0),
    (200, 6.0),
)
#: variant C (TP +4% / SL -3%, shadow only), docs/PREREGISTRATION_C.md: same
#: derivation with C's IS SD under the shadow evaluator's conventions,
#: 35 - 1.2816 * 295 / sqrt(N), rounded
SEQUENTIAL_LOOKS_C: tuple[tuple[int, float], ...] = (
    (40, -25.0),
    (80, -7.0),
    (120, 1.0),
    (160, 5.0),
    (200, 8.0),
)


@dataclass(frozen=True)
class PreregSpec:
    """Frozen per-variant forward-test parameters."""

    variant: str
    doc: str
    looks: tuple[tuple[int, float], ...]
    take_profit: float
    stop_loss: float


PREREG_SPECS: dict[str, PreregSpec] = {
    "A": PreregSpec("A", "docs/PREREGISTRATION.md", SEQUENTIAL_LOOKS, 0.05, -0.05),
    "B": PreregSpec("B", "docs/PREREGISTRATION_B.md", SEQUENTIAL_LOOKS_B, 0.04, -0.04),
    # evaluated only as a shadow on A's fills (src/live/shadow.py)
    "C": PreregSpec("C", "docs/PREREGISTRATION_C.md", SEQUENTIAL_LOOKS_C, 0.04, -0.03),
}


def prereg_spec(variant: str) -> PreregSpec:
    try:
        return PREREG_SPECS[variant]
    except KeyError:
        raise ValueError(f"no pre-registration for variant {variant!r}") from None


PASS_T = 1.645
IMPL_MIN_TRADES = 30
IMPL_MAX_MEDIAN_SHORTFALL_BPS = 15.0
IMPL_MIN_FILL_RATE = 0.70
BENCH_DELAY_MIN = 5
BENCH_WINDOW_MIN = 5
DATA_DELAY = timedelta(minutes=16)  # free plan: SIP only for data >= 15 min old
SPY = "SPY"
CAPACITY_REASONS = ("already_held", "size_zero", "risk:", "gate:")
KV_TRADE = "prereg:trade:"
KV_SHORTFALL = "prereg:shortfall:"
KV_ENFORCED = "prereg:enforced"

MinuteBarsFn = Callable[[str, datetime, datetime], list[IntradayBar]]


# --------------------------------------------------------------------------- #
# Pure calculations
# --------------------------------------------------------------------------- #
def ceil_minute(t: datetime) -> datetime:
    f = t.replace(second=0, microsecond=0)
    return f if f == t else f + timedelta(minutes=1)


def floor_minute(t: datetime) -> datetime:
    return t.replace(second=0, microsecond=0)


def bar_price(b: IntradayBar) -> float:
    return b.vwap if b.vwap is not None and b.vwap > 0 else b.close


def price_at(bars: Sequence[IntradayBar], t: datetime) -> Optional[float]:
    """Price of the 1-min bar containing ``t`` (else the last bar before t)."""
    start = floor_minute(t)
    best: Optional[IntradayBar] = None
    for b in bars:
        if b.ts <= start and (best is None or b.ts > best.ts):
            best = b
    return bar_price(best) if best is not None else None


def window_vwap(
    bars: Sequence[IntradayBar], start: datetime, minutes: int
) -> Optional[float]:
    """Volume-weighted price of bars STARTING in [start, start + minutes)."""
    end = start + timedelta(minutes=minutes)
    num = den = 0.0
    for b in bars:
        if start <= b.ts < end and b.volume > 0:
            num += bar_price(b) * b.volume
            den += b.volume
    return num / den if den > 0 else None


def benchmark_start(accepted_at: datetime) -> datetime:
    return ceil_minute(accepted_at + timedelta(minutes=BENCH_DELAY_MIN))


def excess_return(
    entry: float, exit_: float, spy_entry: float, spy_exit: float
) -> float:
    return (exit_ / entry - 1.0) - (spy_exit / spy_entry - 1.0)


def trade_excess(
    minute_bars: "MinuteBarsFn",
    entry_time: datetime,
    entry: float,
    exit_time: datetime,
    exit_: float,
) -> Optional[tuple[float, float, float]]:
    """``(spy_entry, spy_exit, net excess)`` of one trade, exactly as the
    tracker scores it: SPY at each fill time = price of the SPY 1-min bar
    containing it, fetched from [floor - 5 min, floor + 1 min). None if SPY
    data is missing. Shared by the shadow evaluator (src/live/shadow.py)."""
    e_bars = minute_bars(
        SPY,
        floor_minute(entry_time) - timedelta(minutes=5),
        floor_minute(entry_time) + timedelta(minutes=1),
    )
    x_bars = minute_bars(
        SPY,
        floor_minute(exit_time) - timedelta(minutes=5),
        floor_minute(exit_time) + timedelta(minutes=1),
    )
    se, sx = price_at(e_bars, entry_time), price_at(x_bars, exit_time)
    if se is None or sx is None:
        return None
    return se, sx, excess_return(entry, exit_, se, sx)


def shortfall_bps(fill: float, benchmark: float) -> float:
    """Positive = paid more than the benchmark VWAP (buy)."""
    return (fill / benchmark - 1.0) * 1e4


def mean_sd_t(
    xs: Sequence[float],
) -> tuple[Optional[float], Optional[float], Optional[float]]:
    n = len(xs)
    if n == 0:
        return None, None, None
    m = statistics.fmean(xs)
    if n < 2:
        return m, None, None
    sd = statistics.stdev(xs)
    t = m / (sd / math.sqrt(n)) if sd > 0 else None
    return m, sd, t


@dataclass(frozen=True)
class SequentialStatus:
    n: int
    next_look: Optional[int]
    stopped_at: Optional[int]  # look N where the boundary was crossed
    mean_at_stop_bps: Optional[float]
    boundary_bps: Optional[float]
    passed: Optional[bool]  # set once N >= 200 and not stopped
    t_at_200: Optional[float]


def sequential_status(
    excess: Sequence[float],
    looks: Sequence[tuple[int, float]] = SEQUENTIAL_LOOKS,
) -> SequentialStatus:
    """``excess``: per-trade net excess returns in EXIT order (fractions)."""
    n = len(excess)
    for look, bound in looks:
        if n < look:
            return SequentialStatus(n, look, None, None, None, None, None)
        # rounded: a mean exactly on the boundary must not stop on fp noise
        m = round(statistics.fmean(excess[:look]) * 1e4, 9)
        if m < bound:
            return SequentialStatus(n, None, look, m, bound, False, None)
    _, _, t = mean_sd_t(list(excess[: looks[-1][0]]))
    return SequentialStatus(
        n, None, None, None, None, bool(t is not None and t >= PASS_T), t
    )


@dataclass(frozen=True)
class ImplementationStatus:
    n_trades: int
    fill_rate: Optional[float]
    median_shortfall_bps: Optional[float]
    active: bool  # >= IMPL_MIN_TRADES
    halt: bool
    reasons: tuple[str, ...]


def implementation_status(
    n_trades: int, filled: int, eligible_signals: int, shortfalls_bps: Sequence[float]
) -> ImplementationStatus:
    fr = filled / eligible_signals if eligible_signals else None
    med = statistics.median(shortfalls_bps) if shortfalls_bps else None
    active = n_trades >= IMPL_MIN_TRADES
    reasons: list[str] = []
    if active and med is not None and med > IMPL_MAX_MEDIAN_SHORTFALL_BPS:
        reasons.append("impl_shortfall")
    if active and fr is not None and fr < IMPL_MIN_FILL_RATE:
        reasons.append("impl_fill_rate")
    return ImplementationStatus(
        n_trades, fr, med, active, bool(reasons), tuple(reasons)
    )


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
@dataclass
class PreregReport:
    as_of: datetime
    n_closed: int
    n_scored: int  # closed trades with an excess return (data available)
    mean_bps: Optional[float]
    sd_bps: Optional[float]
    t: Optional[float]
    signals_eligible: int
    signals_filled: int
    n_shortfall: int
    sequential: SequentialStatus
    implementation: ImplementationStatus
    pending_data: int = 0
    trades: list[dict] = field(default_factory=list)
    doc: str = "docs/PREREGISTRATION.md"

    @property
    def stop_reason(self) -> Optional[str]:
        s = self.sequential
        if s.stopped_at is not None:
            return f"prereg_stop_edge_N{s.stopped_at}"
        if self.implementation.halt:
            return "prereg_stop_" + "+".join(self.implementation.reasons)
        return None

    def lines(self) -> list[str]:
        f = lambda v, spec: "n/a" if v is None else format(v, spec)  # noqa: E731
        s, i = self.sequential, self.implementation
        if s.stopped_at is not None:
            seq = (
                f"STOP at N={s.stopped_at} (mean {s.mean_at_stop_bps:+.1f} < "
                f"{s.boundary_bps:+.0f} bps)"
            )
        elif s.passed is not None:
            seq = f"N=200 reached: {'PASS' if s.passed else 'no pass'} (t={f(s.t_at_200, '.2f')})"
        else:
            seq = f"continue; next look N={s.next_look}"
        impl = (
            "HALT " + ",".join(i.reasons)
            if i.halt
            else ("ok" if i.active else f"inactive until {IMPL_MIN_TRADES} trades")
        )
        return [
            f"prereg: N={self.n_scored} closed ({self.pending_data} awaiting data) "
            f"mean {f(self.mean_bps, '+.1f')} bps sd {f(self.sd_bps, '.1f')} "
            f"t {f(self.t, '.2f')}",
            f"prereg fill rate: {f(i.fill_rate, '.0%')} "
            f"({self.signals_filled}/{self.signals_eligible}); median shortfall "
            f"{f(i.median_shortfall_bps, '+.1f')} bps (n={self.n_shortfall})",
            f"prereg sequential: {seq}; implementation: {impl}",
        ]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["as_of"] = self.as_of.isoformat()
        d["stop_reason"] = self.stop_reason
        return d


def _signal_eligible(reasons: Sequence[str]) -> bool:
    return not any(r.startswith(CAPACITY_REASONS) for r in reasons)


class PreregTracker:
    """Builds the report from the store, caching per-trade market data in kv."""

    def __init__(
        self,
        store: Store,
        minute_bars: MinuteBarsFn,
        spec: PreregSpec = PREREG_SPECS["A"],
    ) -> None:
        self.store = store
        self.minute_bars = minute_bars
        self.spec = spec

    # -- per-trade pieces (cached; computed only once data is >= 16 min old) --
    def _trade_excess(self, pos, now: datetime) -> Optional[dict]:  # noqa: ANN001
        key = KV_TRADE + pos.entry_client_order_id
        cached = self.store.kv_get(key)
        if cached:
            return json.loads(cached)
        if pos.exit_time is None or pos.exit_price is None:
            return None
        if now - pos.exit_time < DATA_DELAY:
            return None
        a, b = pos.entry_time, pos.exit_time
        scored = trade_excess(self.minute_bars, a, pos.entry_price, b, pos.exit_price)
        if scored is None:
            return None
        se, sx, excess = scored
        rec = {
            "symbol": pos.symbol,
            "entry_time": a.isoformat(),
            "exit_time": b.isoformat(),
            "entry": pos.entry_price,
            "exit": pos.exit_price,
            "spy_entry": se,
            "spy_exit": sx,
            "raw": pos.exit_price / pos.entry_price - 1.0,
            "excess": excess,
            "reason": pos.exit_reason,
        }
        self.store.kv_set(key, json.dumps(rec))
        return rec

    def _shortfall(
        self, coid: str, symbol: str, fill: float, accepted_at: datetime, now: datetime
    ) -> Optional[float]:
        key = KV_SHORTFALL + coid
        cached = self.store.kv_get(key)
        if cached:
            return float(cached)
        start = benchmark_start(accepted_at)
        end = start + timedelta(minutes=BENCH_WINDOW_MIN)
        if now - end < DATA_DELAY:
            return None
        v = window_vwap(self.minute_bars(symbol, start, end), start, BENCH_WINDOW_MIN)
        if v is None:
            return None
        sf = shortfall_bps(fill, v)
        self.store.kv_set(key, repr(sf))
        return sf

    # -- report ------------------------------------------------------------- #
    def report(self, now: Optional[datetime] = None) -> PreregReport:
        now = now or datetime.now(timezone.utc)
        epoch = datetime(2000, 1, 1, tzinfo=timezone.utc)
        closed = sorted(
            (
                p
                for p in self.store.positions_closed_between(epoch, now)
                if p.exit_time is not None and p.exit_price
            ),
            key=lambda p: p.exit_time,
        )
        trades, pending = [], 0
        for p in closed:
            rec = self._trade_excess(p, now)
            if rec is None:
                pending += 1
                continue
            trades.append(rec)
        excess = [t["excess"] for t in trades]
        m, sd, t = mean_sd_t(excess)

        eligible = filled = 0
        shortfalls: list[float] = []
        for sig in self.store.signals_between(epoch, now):
            if not sig.accepted or sig.status == "pending":
                continue
            if not _signal_eligible(sig.reasons):
                continue
            eligible += 1
            orders = [
                o
                for o in self.store.orders_for(sig.accession, "entry")
                if o.filled_qty > 0 and o.filled_avg_price
            ]
            if not orders:
                continue
            filled += 1
            ev = self.store.get_event(sig.accession)
            if ev is None:
                continue
            o = orders[0]
            sf = self._shortfall(
                o.client_order_id,
                o.symbol,
                float(o.filled_avg_price),
                ev.accepted_at,
                now,
            )
            if sf is not None:
                shortfalls.append(sf)
        # "after 30 trades" = 30 executed (filled) entries
        impl = implementation_status(filled, filled, eligible, shortfalls)
        return PreregReport(
            as_of=now,
            n_closed=len(closed),
            n_scored=len(trades),
            mean_bps=None if m is None else m * 1e4,
            sd_bps=None if sd is None else sd * 1e4,
            t=t,
            signals_eligible=eligible,
            signals_filled=filled,
            n_shortfall=len(shortfalls),
            sequential=sequential_status(excess, self.spec.looks),
            implementation=impl,
            pending_data=pending,
            trades=trades,
            doc=self.spec.doc,
        )


def enforce_stop(
    report: PreregReport,
    *,
    store: Store,
    control: ControlPlane,
    notifier: Notifier,
    now: datetime,
    by: str = "prereg",
    trip_local: Optional[Callable[[str], None]] = None,
) -> bool:
    """Trip the kill switch (control plane + local) once per stop cause and
    send a CRITICAL alert. Returns True if it acted on a NEW stop."""
    reason = report.stop_reason
    if reason is None or store.kv_get(KV_ENFORCED) == reason:
        return False
    try:
        control.update(lambda s: set_kill(s, reason, by, now), f"prereg stop {reason}")
    except ControlError as e:
        log.error("prereg: control plane kill failed", extra={"error": str(e)})
    if trip_local is not None:
        trip_local(reason)
    notifier.send(
        Alert(
            "PRE-REGISTERED STOP: kill switch tripped",
            f"{reason}. "
            + " | ".join(report.lines())
            + " New entries are blocked; open positions keep their exits. "
            f"Per {report.doc} this ends the forward test.",
            Severity.CRITICAL,
            ("prereg", "kill_switch"),
        )
    )
    store.kv_set(KV_ENFORCED, reason)
    return True

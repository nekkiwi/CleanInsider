"""Shadow variants evaluated on variant A's REALISED fills.

Variants B (TP +4% / SL -4%, docs/PREREGISTRATION_B.md) and C (TP +4% /
SL -3%, docs/PREREGISTRATION_C.md) are not traded. For every closed A trade
the evaluator replays what the variant's OCO would have done from A's actual
entry fill, on historical 1-minute SIP bars (only data >= 16 min old: free
plan). Pure and deterministic: a function of A's store rows + bars + the
exchange calendar. Nothing here places orders or writes A's trading state.

Fill model (conservative, consistent with backtest_v2.tpsl_exit):

* entry = A's actual fill (price + time); unfilled / cancelled A entries
  never produce a position row, so they have no shadow either.
* levels = round(entry * (1 + tp|sl), 2), exactly as PositionManager._tp_sl.
* only REGULAR-HOURS bars starting at/after ceil_minute(entry fill) trigger
  (Alpaca OCO legs do not execute in extended hours). Per bar, in order:
  low <= stop -> stop fill = min(stop, bar open) * (1 - EXIT_COST)
  (an open through the stop - e.g. the overnight gap at the first RTH bar -
  fills at the open); else high >= TP -> TP fill AT THE LIMIT (also when the
  bar opened above it: conservative). A bar touching both -> stop first.
* time exit at A's time-exit moment (session close - exit_minutes_before_close
  on A's planned exit session; half days via the calendar). If A itself
  time-exited on that session the shadow uses A's ACTUAL exit fill and time
  (parity); otherwise the open of the first RTH bar at/after that moment
  * (1 - EXIT_COST).
* A exits that are not TP/SL/time (operator flatten etc.) also close a
  still-open shadow at A's actual fill ("forced"): the same daemon would have
  flattened the variant too.
* net excess vs SPY = prereg.trade_excess, i.e. exactly how A's own
  pre-registered tracker scores a trade.

A shadow trade is complete once A's trade is closed, the shadow window has
ended and every bar it uses is >= 16 minutes old.

Calibration: the same evaluator at A's own +-5% must reproduce A's realised
trades. Its mean signed difference (model - actual net excess) is the shadow
model's fill bias and is reported with every shadow number; per the
pre-registrations the shadow results are flagged UNRELIABLE once
|bias| > 15 bps after >= 30 calibration trades.
"""

from __future__ import annotations

import json
import logging
import statistics
import threading
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta, timezone
from typing import Callable, Iterable, Optional, Sequence

from src.live.ab_compare import LookResult, paired_decision
from src.live.market_calendar import MarketCalendar, to_et
from src.live.market_data import IntradayBar
from src.live.prereg import (
    DATA_DELAY,
    PREREG_SPECS,
    SPY,
    MinuteBarsFn,
    ceil_minute,
    floor_minute,
    mean_sd_t,
    sequential_status,
    trade_excess,
)

log = logging.getLogger(__name__)

#: one-way exit cost on modelled stop / time fills; equals the backtest's
#: RTH cost (src/research/backtest_v2.RTH_COST, pinned by a test). TP limit
#: fills carry none (the limit price is the fill).
EXIT_COST = 0.0007
#: bump when the fill model changes: invalidates cached shadow records
MODEL_VERSION = 1
KV_SHADOW = f"shadow:v{MODEL_VERSION}:"
#: pre-registered reliability rule (docs/PREREGISTRATION_B.md / _C.md)
BIAS_MIN_TRADES = 30
BIAS_MAX_BPS = 15.0
#: daemon daily-report hook: hard wall-clock budget
DAILY_TIMEOUT_S = 60.0
#: A's natural exits; anything else (flatten, ...) forces the shadow out
NATURAL_EXITS = ("tp", "sl", "time", "tp_sl")
CALIBRATION = "A"
DEFAULT_VARIANTS = ("B", "C")


@dataclass(frozen=True)
class ShadowVariant:
    name: str
    take_profit: float
    stop_loss: float
    looks: tuple[tuple[int, float], ...]
    doc: str


def shadow_variant(name: str) -> ShadowVariant:
    s = PREREG_SPECS[name]
    return ShadowVariant(s.variant, s.take_profit, s.stop_loss, s.looks, s.doc)


# --------------------------------------------------------------------------- #
# Inputs
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ATrade:
    """One realised variant-A round trip (from A's store)."""

    coid: str
    accession: Optional[str]
    symbol: str
    qty: float
    entry_price: float
    entry_time: datetime
    planned_exit_date: date
    exit_price: float
    exit_time: datetime
    exit_reason: Optional[str]


def load_a_trades(store) -> tuple[list[ATrade], int, int]:  # noqa: ANN001
    """(closed A trades with a real exit fill, in exit order; number still
    open; number closed WITHOUT an exit price - never scored, as in A's
    tracker). Read-only."""
    epoch = datetime(2000, 1, 1, tzinfo=timezone.utc)
    far = datetime(2100, 1, 1, tzinfo=timezone.utc)
    out: list[ATrade] = []
    unpriced = 0
    for p in store.positions_closed_between(epoch, far):
        if p.exit_time is None or not p.exit_price or not p.entry_price:
            unpriced += 1
            continue
        out.append(
            ATrade(
                p.entry_client_order_id,
                p.accession,
                p.symbol,
                p.qty,
                float(p.entry_price),
                p.entry_time,
                p.planned_exit_date,
                float(p.exit_price),
                p.exit_time,
                p.exit_reason,
            )
        )
    out.sort(key=lambda t: (t.exit_time, t.coid))
    return out, len(store.active_positions()), unpriced


# --------------------------------------------------------------------------- #
# Pure fill model
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ShadowExit:
    time: datetime
    price: float
    reason: str  # tp | sl | time | forced
    gap: bool = False  # stop filled at an open through the level
    parity: bool = False  # A's actual time-exit fill reused


class _Sessions:
    """Per-date RTH open/close from the exchange calendar (cached)."""

    def __init__(self, cal: MarketCalendar) -> None:
        self.cal = cal
        self._c: dict[date, Optional[tuple[datetime, datetime]]] = {}

    def window(self, d: date) -> Optional[tuple[datetime, datetime]]:
        if d not in self._c:
            self._c[d] = (
                (self.cal.session_open(d), self.cal.session_close(d))
                if self.cal.is_trading_day(d)
                else None
            )
        return self._c[d]

    def is_rth(self, ts: datetime) -> bool:
        w = self.window(to_et(ts).date())
        return w is not None and w[0] <= ts < w[1]


def levels(entry: float, tp: float, sl: float) -> tuple[float, float]:
    """(take-profit, stop) prices exactly as PositionManager._tp_sl."""
    return round(entry * (1 + tp), 2), round(entry * (1 + sl), 2)


def time_exit_moment(
    cal: MarketCalendar, planned_exit_date: date, exit_minutes_before_close: int
) -> datetime:
    return cal.time_exit_at(planned_exit_date, exit_minutes_before_close)


def a_time_exit_parity(trade: ATrade) -> bool:
    """A time-exited on its planned exit session (its actual fill is the
    time-exit fill every variant still open then would have got)."""
    return (
        trade.exit_reason == "time"
        and to_et(trade.exit_time).date() == trade.planned_exit_date
    )


def shadow_exit(
    trade: ATrade,
    bars: Sequence[IntradayBar],
    take_profit: float,
    stop_loss: float,
    cal: MarketCalendar,
    *,
    exit_minutes_before_close: int,
    data_until: datetime,
    sessions: Optional[_Sessions] = None,
) -> Optional[ShadowExit]:
    """The variant's exit for A's entry, or None while incomplete (window not
    over / bars younger than ``data_until``) or if the time-exit bar is
    missing. ``bars``: the symbol's 1-min bars (any hours, any order)."""
    sess = sessions or _Sessions(cal)
    tp_px, sl_px = levels(trade.entry_price, take_profit, stop_loss)
    t_exit = time_exit_moment(cal, trade.planned_exit_date, exit_minutes_before_close)
    forced_at: Optional[datetime] = None
    if trade.exit_reason not in NATURAL_EXITS and trade.exit_time < t_exit:
        forced_at = trade.exit_time
    end = forced_at if forced_at is not None else t_exit
    start = ceil_minute(trade.entry_time)
    ordered = sorted(bars, key=lambda b: b.ts)
    for b in ordered:
        if b.ts < start or not sess.is_rth(b.ts):
            continue
        if b.ts >= end:
            break
        if b.ts + timedelta(minutes=1) > data_until:
            return None  # this bar is not final yet: window still running
        if b.low <= sl_px:
            gap = b.open <= sl_px
            px = min(sl_px, b.open) * (1.0 - EXIT_COST)
            return ShadowExit(b.ts, px, "sl", gap=gap)
        if b.high >= tp_px:
            return ShadowExit(b.ts, tp_px, "tp")
    if forced_at is not None:
        if forced_at > data_until:
            return None
        return ShadowExit(forced_at, trade.exit_price, "forced")
    if a_time_exit_parity(trade):
        if trade.exit_time > data_until:
            return None
        return ShadowExit(trade.exit_time, trade.exit_price, "time", parity=True)
    if t_exit + timedelta(minutes=1) > data_until:
        return None
    close = sess.window(trade.planned_exit_date)
    lo = floor_minute(t_exit)
    for b in ordered:
        if b.ts >= lo and close is not None and b.ts < close[1]:
            return ShadowExit(t_exit, b.open * (1.0 - EXIT_COST), "time")
    before = [b for b in ordered if b.ts < lo and sess.is_rth(b.ts)]
    if before:  # no print at/after the moment: last RTH close before it
        return ShadowExit(t_exit, before[-1].close * (1.0 - EXIT_COST), "time")
    return None


# --------------------------------------------------------------------------- #
# Per-trade evaluation
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ShadowLeg:
    exit_time: datetime
    exit_price: float
    reason: str
    gap: bool
    parity: bool
    excess: float  # net excess vs SPY (fraction)


@dataclass(frozen=True)
class TradeEval:
    coid: str
    accession: Optional[str]
    symbol: str
    entry_time: datetime
    entry_price: float
    a_exit_time: datetime
    a_exit_price: float
    a_reason: Optional[str]
    a_excess: float
    legs: dict[str, ShadowLeg]

    def to_json(self) -> str:
        d = asdict(self)
        for k in ("entry_time", "a_exit_time"):
            d[k] = d[k].isoformat()
        for leg in d["legs"].values():
            leg["exit_time"] = leg["exit_time"].isoformat()
        return json.dumps(d)

    @staticmethod
    def from_json(s: str) -> "TradeEval":
        d = json.loads(s)
        legs = {
            k: ShadowLeg(**{**v, "exit_time": datetime.fromisoformat(v["exit_time"])})
            for k, v in d.pop("legs").items()
        }
        for k in ("entry_time", "a_exit_time"):
            d[k] = datetime.fromisoformat(d[k])
        return TradeEval(**d, legs=legs)


class SlicedBars:
    """``minute_bars`` that serves requests inside a prefetched [start, end)
    range of one symbol by slicing (one API call per trade instead of one per
    lookup); anything else goes to the real fetcher."""

    def __init__(self, fetch: MinuteBarsFn) -> None:
        self.fetch = fetch
        self._have: dict[str, tuple[datetime, datetime, list[IntradayBar]]] = {}

    def prefetch(self, symbol: str, start: datetime, end: datetime) -> None:
        self._have[symbol] = (start, end, self.fetch(symbol, start, end))

    def __call__(
        self, symbol: str, start: datetime, end: datetime
    ) -> list[IntradayBar]:
        got = self._have.get(symbol)
        if got is not None and got[0] <= start and end <= got[1]:
            return [b for b in got[2] if start <= b.ts < end]
        return self.fetch(symbol, start, end)


def evaluate_trade(
    trade: ATrade,
    variants: Sequence[ShadowVariant],
    minute_bars: MinuteBarsFn,
    cal: MarketCalendar,
    now: datetime,
    *,
    exit_minutes_before_close: int,
    sessions: Optional[_Sessions] = None,
) -> Optional[TradeEval]:
    """All ``variants`` (plus nothing else) for one A trade; None until every
    leg is complete and SPY data exists. Two bar requests per trade."""
    data_until = now - DATA_DELAY
    if trade.exit_time > data_until:
        return None
    sess = sessions or _Sessions(cal)
    t_exit = time_exit_moment(cal, trade.planned_exit_date, exit_minutes_before_close)
    path_start = floor_minute(trade.entry_time)
    path_end = min(
        floor_minute(t_exit) + timedelta(minutes=2), floor_minute(data_until)
    )
    if path_end <= path_start:
        return None
    path = minute_bars(trade.symbol, path_start, path_end)
    exits: dict[str, ShadowExit] = {}
    for v in variants:
        x = shadow_exit(
            trade,
            path,
            v.take_profit,
            v.stop_loss,
            cal,
            exit_minutes_before_close=exit_minutes_before_close,
            data_until=data_until,
            sessions=sess,
        )
        if x is None:
            return None
        exits[v.name] = x
    last = max([trade.exit_time] + [x.time for x in exits.values()])
    spy = SlicedBars(minute_bars)
    spy.prefetch(
        SPY,
        floor_minute(trade.entry_time) - timedelta(minutes=5),
        floor_minute(last) + timedelta(minutes=1),
    )
    a = trade_excess(
        spy, trade.entry_time, trade.entry_price, trade.exit_time, trade.exit_price
    )
    if a is None:
        return None
    legs: dict[str, ShadowLeg] = {}
    for name, x in exits.items():
        sc = trade_excess(spy, trade.entry_time, trade.entry_price, x.time, x.price)
        if sc is None:
            return None
        legs[name] = ShadowLeg(x.time, x.price, x.reason, x.gap, x.parity, sc[2])
    return TradeEval(
        trade.coid,
        trade.accession,
        trade.symbol,
        trade.entry_time,
        trade.entry_price,
        trade.exit_time,
        trade.exit_price,
        trade.exit_reason,
        a[2],
        legs,
    )


# --------------------------------------------------------------------------- #
# Calibration + report
# --------------------------------------------------------------------------- #
def _a_reason(e: TradeEval) -> Optional[str]:
    """A's exit reason on the shadow's scale (reconcile's 'tp_sl' by price)."""
    if e.a_reason == "tp_sl":
        return "tp" if e.a_exit_price >= e.entry_price else "sl"
    return e.a_reason


@dataclass(frozen=True)
class Calibration:
    n: int
    reason_match: Optional[float]
    mean_abs_bps: Optional[float]
    bias_bps: Optional[float]  # mean signed (model - actual) net excess
    unreliable: bool

    def line(self) -> str:
        f = _fmt
        flag = " -> SHADOW UNRELIABLE" if self.unreliable else ""
        return (
            f"calibration (model at A +-5% vs A actual): n={self.n} reason match "
            f"{f(self.reason_match, '.0%')} mean |d| {f(self.mean_abs_bps, '.1f')} bps "
            f"bias {f(self.bias_bps, '+.1f')} bps{flag}"
        )


def calibration(evals: Sequence[TradeEval]) -> Calibration:
    """Model at A's own +-5% vs A's realised trades (natural exits only:
    forced exits are A's fill by construction)."""
    rows = [e for e in evals if CALIBRATION in e.legs and e.a_reason in NATURAL_EXITS]
    if not rows:
        return Calibration(0, None, None, None, False)
    d = [(e.legs[CALIBRATION].excess - e.a_excess) * 1e4 for e in rows]
    match = sum(e.legs[CALIBRATION].reason == _a_reason(e) for e in rows) / len(rows)
    bias = statistics.fmean(d)
    unreliable = len(rows) >= BIAS_MIN_TRADES and abs(bias) > BIAS_MAX_BPS
    return Calibration(
        len(rows), match, statistics.fmean(abs(x) for x in d), bias, unreliable
    )


def _fmt(v, spec: str) -> str:  # noqa: ANN001
    return "n/a" if v is None else format(v, spec)


@dataclass
class VariantStats:
    variant: str
    take_profit: float
    stop_loss: float
    doc: str
    n: int
    mean_bps: Optional[float]
    sd_bps: Optional[float]
    median_bps: Optional[float]
    hit_rate: Optional[float]
    exit_mix: dict[str, int]
    sequential: dict
    paired_n: int
    paired_mean_bps: Optional[float]
    paired_sd_bps: Optional[float]
    paired_t: Optional[float]
    paired_looks: list[LookResult] = field(default_factory=list)
    paired_next_look: Optional[int] = None
    paired_decision: str = "continue"

    def lines(self) -> list[str]:
        f = _fmt
        s = self.sequential
        if s["stopped_at"] is not None:
            seq = (
                f"STOP at N={s['stopped_at']} (mean {s['mean_at_stop_bps']:+.1f} < "
                f"{s['boundary_bps']:+.0f} bps)"
            )
        elif s["passed"] is not None:
            seq = (
                f"N=200 reached: {'PASS' if s['passed'] else 'no pass'} "
                f"(t={f(s['t_at_200'], '.2f')})"
            )
        else:
            seq = f"continue; next look N={s['next_look']}"
        mix = " ".join(f"{k} {v}" for k, v in sorted(self.exit_mix.items()))
        out = [
            f"shadow {self.variant} (TP {self.take_profit:+.0%} / SL "
            f"{self.stop_loss:+.0%}; {self.doc}): N={self.n} mean "
            f"{f(self.mean_bps, '+.1f')} bps sd {f(self.sd_bps, '.1f')} median "
            f"{f(self.median_bps, '+.1f')} hit {f(self.hit_rate, '.0%')} "
            f"exits [{mix}]",
            f"shadow {self.variant} sequential: {seq}",
            f"shadow {self.variant} - A paired: N={self.paired_n} mean "
            f"{f(self.paired_mean_bps, '+.1f')} bps sd {f(self.paired_sd_bps, '.1f')} "
            f"t {f(self.paired_t, '.2f')}",
        ]
        for lk in self.paired_looks:
            out.append(
                f"shadow {self.variant} look N={lk.n}: t {f(lk.t, '.2f')} vs "
                f"|t|>={lk.critical_t} -> "
                + ("SIGNIFICANT" if lk.significant else "not significant")
            )
        out.append(
            f"shadow {self.variant} decision: {self.paired_decision}"
            + (
                f"; next look N={self.paired_next_look}"
                if self.paired_next_look
                else ""
            )
        )
        return out


def variant_stats(v: ShadowVariant, evals: Sequence[TradeEval]) -> VariantStats:
    rows = [e for e in evals if v.name in e.legs]
    by_exit = sorted(rows, key=lambda e: (e.legs[v.name].exit_time, e.coid))
    xs = [e.legs[v.name].excess for e in by_exit]
    m, sd, _ = mean_sd_t(xs)
    mix: dict[str, int] = {}
    for e in rows:
        mix[e.legs[v.name].reason] = mix.get(e.legs[v.name].reason, 0) + 1
    # pairs complete at the later of the two exits (A's, for B/C in practice)
    paired = sorted(
        rows, key=lambda e: (max(e.legs[v.name].exit_time, e.a_exit_time), e.coid)
    )
    diffs = [e.legs[v.name].excess - e.a_excess for e in paired]
    pm, psd, pt = mean_sd_t(diffs)
    looks, next_look, decision = paired_decision(diffs, v.name)
    bps = lambda x: None if x is None else x * 1e4  # noqa: E731
    return VariantStats(
        variant=v.name,
        take_profit=v.take_profit,
        stop_loss=v.stop_loss,
        doc=v.doc,
        n=len(xs),
        mean_bps=bps(m),
        sd_bps=bps(sd),
        median_bps=bps(statistics.median(xs)) if xs else None,
        hit_rate=(sum(x > 0 for x in xs) / len(xs)) if xs else None,
        exit_mix=mix,
        sequential=asdict(sequential_status(xs, v.looks)),
        paired_n=len(diffs),
        paired_mean_bps=bps(pm),
        paired_sd_bps=bps(psd),
        paired_t=pt,
        paired_looks=looks,
        paired_next_look=next_look,
        paired_decision=decision,
    )


@dataclass
class ShadowReport:
    as_of: datetime
    n_a_closed: int
    n_scored: int
    pending: int  # closed A trades whose shadow window / data is not final
    a_open: int
    a_unpriced: int
    a_mean_bps: Optional[float]
    calibration: Calibration
    variants: list[VariantStats]
    partial: bool = False  # daemon hook ran out of time
    trades: list[dict] = field(default_factory=list)

    def lines(self) -> list[str]:
        f = _fmt
        out = [
            f"shadow on A fills: N={self.n_scored} scored of {self.n_a_closed} closed "
            f"A trades ({self.pending} awaiting data, {self.a_open} A open"
            + (", PARTIAL: time budget hit" if self.partial else "")
            + f"); A actual mean {f(self.a_mean_bps, '+.1f')} bps",
            self.calibration.line(),
        ]
        for v in self.variants:
            out += v.lines()
        return out

    def one_line(self) -> str:
        """The single daily-summary line (bps / counts only)."""
        f = _fmt
        parts = [
            f"{v.variant}: n={v.n}, mean {f(v.mean_bps, '+.1f')}bps "
            f"(d vs A {f(v.paired_mean_bps, '+.1f')})"
            for v in self.variants
        ]
        c = self.calibration
        tail = (
            f"; bias {f(c.bias_bps, '+.1f')}bps n={c.n}"
            + (" UNRELIABLE" if c.unreliable else "")
            + (f"; {self.pending} awaiting" if self.pending else "")
            + ("; partial" if self.partial else "")
        )
        return "shadow " + "; ".join(parts) + tail

    def to_dict(self) -> dict:
        d = asdict(self)
        d["as_of"] = self.as_of.isoformat()
        d["summary"] = self.lines()
        return d


def build_report(
    evals: Sequence[TradeEval],
    variants: Sequence[ShadowVariant],
    *,
    now: datetime,
    n_a_closed: int,
    pending: int,
    a_open: int,
    a_unpriced: int,
    partial: bool = False,
    include_trades: bool = False,
) -> ShadowReport:
    a = [e.a_excess for e in evals]
    am, _, _ = mean_sd_t(a)
    return ShadowReport(
        as_of=now,
        n_a_closed=n_a_closed,
        n_scored=len(evals),
        pending=pending,
        a_open=a_open,
        a_unpriced=a_unpriced,
        a_mean_bps=None if am is None else am * 1e4,
        calibration=calibration(evals),
        variants=[variant_stats(v, evals) for v in variants],
        partial=partial,
        trades=[json.loads(e.to_json()) for e in evals] if include_trades else [],
    )


def _all_variants(names: Iterable[str]) -> list[ShadowVariant]:
    """Calibration (A at +-5%) first, then the requested shadows."""
    out = [shadow_variant(CALIBRATION)]
    for n in names:
        if n == CALIBRATION:
            continue
        out.append(shadow_variant(n))
    return out


def shadow_report(
    store,  # noqa: ANN001
    minute_bars: MinuteBarsFn,
    cal: MarketCalendar,
    now: datetime,
    *,
    variants: Sequence[str] = DEFAULT_VARIANTS,
    exit_minutes_before_close: int,
    include_trades: bool = False,
) -> ShadowReport:
    """Recompute everything from scratch (read-only on ``store``)."""
    trades, a_open, unpriced = load_a_trades(store)
    allv = _all_variants(variants)
    sess = _Sessions(cal)
    evals: list[TradeEval] = []
    pending = 0
    for t in trades:
        e = evaluate_trade(
            t,
            allv,
            minute_bars,
            cal,
            now,
            exit_minutes_before_close=exit_minutes_before_close,
            sessions=sess,
        )
        if e is None:
            pending += 1
        else:
            evals.append(e)
    return build_report(
        evals,
        allv[1:],
        now=now,
        n_a_closed=len(trades),
        pending=pending,
        a_open=a_open,
        a_unpriced=unpriced,
        include_trades=include_trades,
    )


# --------------------------------------------------------------------------- #
# Daemon daily-report hook (never allowed to affect trading)
# --------------------------------------------------------------------------- #
def daily_shadow_line(
    store,  # noqa: ANN001
    minute_bars: MinuteBarsFn,
    cal: MarketCalendar,
    now: datetime,
    *,
    exit_minutes_before_close: int,
    timeout_s: float = DAILY_TIMEOUT_S,
    variants: Sequence[str] = DEFAULT_VARIANTS,
    worker: Optional[Callable[..., Optional[TradeEval]]] = None,
) -> Optional[str]:
    """One summary line, or None on ANY failure (logged as a warning).

    A's store is touched only from the calling thread: trades and cached
    records are read first, the bar fetching + evaluation runs in a daemon
    thread bounded by ``timeout_s``, and completed records are written back
    (derived cache, ``shadow:v<N>:<coid>`` kv rows) after the join. A
    timed-out worker is told to stop and abandoned; whatever it finished is
    kept, so a long backlog is worked off over several days."""
    try:
        return _daily_shadow_line(
            store,
            minute_bars,
            cal,
            now,
            exit_minutes_before_close=exit_minutes_before_close,
            timeout_s=timeout_s,
            variants=variants,
            worker=worker or evaluate_trade,
        )
    except Exception:  # noqa: BLE001 - must never break the daily report
        log.warning("shadow report failed", exc_info=True)
        return None


def _daily_shadow_line(
    store,  # noqa: ANN001
    minute_bars: MinuteBarsFn,
    cal: MarketCalendar,
    now: datetime,
    *,
    exit_minutes_before_close: int,
    timeout_s: float,
    variants: Sequence[str],
    worker: Callable[..., Optional[TradeEval]],
) -> Optional[str]:
    trades, a_open, unpriced = load_a_trades(store)
    allv = _all_variants(variants)
    names = {v.name for v in allv}
    cached: dict[str, TradeEval] = {}
    todo: list[ATrade] = []
    for t in trades:
        raw = store.kv_get(KV_SHADOW + t.coid)
        e = TradeEval.from_json(raw) if raw else None
        if e is not None and names <= set(e.legs):
            cached[t.coid] = e
        else:
            todo.append(t)

    done: list[TradeEval] = []
    lock = threading.Lock()
    stop = threading.Event()

    def work() -> None:
        sess = _Sessions(cal)
        for t in todo:
            if stop.is_set():
                return
            try:
                e = worker(
                    t,
                    allv,
                    minute_bars,
                    cal,
                    now,
                    exit_minutes_before_close=exit_minutes_before_close,
                    sessions=sess,
                )
            except Exception:  # noqa: BLE001 - one bad trade must not stop the rest
                log.warning("shadow trade evaluation failed", exc_info=True)
                continue
            if e is not None:
                with lock:
                    done.append(e)

    th = threading.Thread(target=work, name="shadow-report", daemon=True)
    th.start()
    th.join(timeout_s)
    partial = th.is_alive()
    if partial:
        stop.set()
        log.warning("shadow report hit its time budget; partial result")
    with lock:
        new = list(done)
    for e in new:
        try:
            store.kv_set(KV_SHADOW + e.coid, e.to_json())
        except Exception:  # noqa: BLE001 - cache only
            log.warning("shadow cache write failed", exc_info=True)
            break
        cached[e.coid] = e
    evals = [cached[t.coid] for t in trades if t.coid in cached]
    rep = build_report(
        evals,
        allv[1:],
        now=now,
        n_a_closed=len(trades),
        pending=len(trades) - len(evals),
        a_open=a_open,
        a_unpriced=unpriced,
        partial=partial,
    )
    return rep.one_line()


__all__ = [
    "ATrade",
    "BIAS_MAX_BPS",
    "BIAS_MIN_TRADES",
    "Calibration",
    "EXIT_COST",
    "KV_SHADOW",
    "ShadowExit",
    "ShadowReport",
    "ShadowVariant",
    "SlicedBars",
    "TradeEval",
    "build_report",
    "calibration",
    "daily_shadow_line",
    "evaluate_trade",
    "levels",
    "load_a_trades",
    "shadow_exit",
    "shadow_report",
    "shadow_variant",
]

"""Pre-registered A-vs-B comparison (docs/PREREGISTRATION_B.md, section A/B).

Reads the two variants' (decrypted) stores and pairs CLOSED trades on the SAME
filing (accession). Per pair: diff = B net excess - A net excess, each the
variant's own per-trade net excess vs SPY over its own holding window (the
values the pre-registration tracker caches in kv ``prereg:trade:<coid>``).
Exits differ (B +-4%, A +-5%), so one filing can be held for different
durations by the two variants; that is part of what is being compared.

Primary metric: mean paired difference. Two-sided test, two pre-registered
looks at N = 100 and N = 200 complete pairs (pairs ordered by the LATER of the
two exit times), O'Brien-Fleming boundaries. Amended 2026-12-03 (before any
B/C data): B-A and C-A form one family at alpha 0.05, Bonferroni alpha 0.025
per comparison -> |t| >= 3.183 at N = 100 and |t| >= 2.251 at N = 200.

Since the amendment variant B is primarily evaluated as a SHADOW on A's fills
(src/live/shadow.py, ``run_live.py shadow-report``), which reuses
``paired_decision``; this two-store mode remains for the dormant live-B path.

Offline: uses cached per-trade records only; a closed trade whose record is
not cached yet (the daemon writes it with the daily report) counts as
"awaiting data".
"""

from __future__ import annotations

import json
import math
import statistics
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Optional

from src.live.prereg import KV_TRADE
from src.live.store import Store

#: (N complete pairs, two-sided critical |t|) -- O'Brien-Fleming, 2 equal looks,
#: two-sided alpha 0.025 per comparison (exact 3.1826 / 2.2505, rounded up);
#: family B-A + C-A at alpha 0.05 (Bonferroni). docs/PREREGISTRATION_B.md / _C.md
AB_LOOKS: tuple[tuple[int, float], ...] = ((100, 3.183), (200, 2.251))
AB_ALPHA = 0.025
FAMILY_ALPHA = 0.05


@dataclass(frozen=True)
class ClosedTrade:
    accession: str
    symbol: str
    exit_time: datetime
    excess: float  # net excess vs SPY (fraction)
    reason: Optional[str]


@dataclass(frozen=True)
class Pair:
    accession: str
    symbol: str
    a_excess: float
    b_excess: float
    a_reason: Optional[str]
    b_reason: Optional[str]
    complete_at: datetime  # later of the two exits

    @property
    def diff(self) -> float:
        return self.b_excess - self.a_excess


def closed_trades(store: Store) -> tuple[dict[str, ClosedTrade], int]:
    """{accession: trade} of closed trades with a cached excess record, and the
    number of closed trades still awaiting data."""
    epoch = datetime(2000, 1, 1, tzinfo=timezone.utc)
    far = datetime(2100, 1, 1, tzinfo=timezone.utc)
    out: dict[str, ClosedTrade] = {}
    pending = 0
    for p in sorted(
        store.positions_closed_between(epoch, far),
        key=lambda p: p.exit_time or far,
    ):
        if not p.accession or p.exit_time is None:
            continue
        raw = store.kv_get(KV_TRADE + p.entry_client_order_id)
        if not raw:
            pending += 1
            continue
        rec = json.loads(raw)
        if p.accession in out:  # one trade per filing; keep the first exit
            continue
        out[p.accession] = ClosedTrade(
            p.accession, p.symbol, p.exit_time, float(rec["excess"]), rec.get("reason")
        )
    return out, pending


def pair_trades(a: dict[str, ClosedTrade], b: dict[str, ClosedTrade]) -> list[Pair]:
    """Trades BOTH variants took on the same accession, in completion order."""
    pairs = [
        Pair(
            acc,
            a[acc].symbol,
            a[acc].excess,
            b[acc].excess,
            a[acc].reason,
            b[acc].reason,
            max(a[acc].exit_time, b[acc].exit_time),
        )
        for acc in a.keys() & b.keys()
    ]
    return sorted(pairs, key=lambda p: (p.complete_at, p.accession))


def _mean_sd_t(
    xs: list[float],
) -> tuple[Optional[float], Optional[float], Optional[float]]:
    if not xs:
        return None, None, None
    m = statistics.fmean(xs)
    if len(xs) < 2:
        return m, None, None
    sd = statistics.stdev(xs)
    return m, sd, (m / (sd / math.sqrt(len(xs))) if sd > 0 else None)


def two_sided_p(t: Optional[float]) -> Optional[float]:
    """Normal approximation (N >= 100 at every pre-registered look)."""
    if t is None:
        return None
    return math.erfc(abs(t) / math.sqrt(2.0))


@dataclass(frozen=True)
class LookResult:
    n: int
    critical_t: float
    mean_diff_bps: Optional[float]
    sd_diff_bps: Optional[float]
    t: Optional[float]
    p_nominal: Optional[float]
    significant: bool


def paired_decision(
    diffs: list[float], label: str, looks: tuple[tuple[int, float], ...] = AB_LOOKS
) -> tuple[list[LookResult], Optional[int], str]:
    """Pre-registered group-sequential paired test on ``diffs`` (variant minus
    A, fractions, in completion order): (looks evaluated, next look, decision)."""
    bps = lambda v: None if v is None else v * 1e4  # noqa: E731
    out: list[LookResult] = []
    for n, crit in looks:
        if len(diffs) < n:
            return out, n, "continue"
        lm, lsd, lt = _mean_sd_t(diffs[:n])
        sig = lt is not None and abs(lt) >= crit
        out.append(LookResult(n, crit, bps(lm), bps(lsd), lt, two_sided_p(lt), sig))
        if sig:
            return (
                out,
                None,
                f"{label} {'better' if (lm or 0) > 0 else 'worse'} than A at N={n} "
                f"(two-sided, alpha {AB_ALPHA} per comparison, family {FAMILY_ALPHA})",
            )
    return out, None, f"no significant difference at N={looks[-1][0]} (final look)"


@dataclass
class ABReport:
    n_a_closed: int
    n_b_closed: int
    a_awaiting_data: int
    b_awaiting_data: int
    n_pairs: int
    a_only: int
    b_only: int
    mean_diff_bps: Optional[float]
    sd_diff_bps: Optional[float]
    t: Optional[float]
    mean_a_bps: Optional[float]
    mean_b_bps: Optional[float]
    looks: list[LookResult] = field(default_factory=list)
    next_look: Optional[int] = None
    decision: str = "continue"

    def lines(self) -> list[str]:
        f = lambda v, spec: "n/a" if v is None else format(v, spec)  # noqa: E731
        out = [
            f"A/B paired (same accession): N={self.n_pairs} "
            f"(A only {self.a_only}, B only {self.b_only}; awaiting data "
            f"A {self.a_awaiting_data} / B {self.b_awaiting_data})",
            f"mean diff B-A {f(self.mean_diff_bps, '+.1f')} bps "
            f"sd {f(self.sd_diff_bps, '.1f')} t {f(self.t, '.2f')} "
            f"(paired means A {f(self.mean_a_bps, '+.1f')} / "
            f"B {f(self.mean_b_bps, '+.1f')} bps)",
        ]
        for lk in self.looks:
            out.append(
                f"look N={lk.n}: mean diff {f(lk.mean_diff_bps, '+.1f')} bps "
                f"t {f(lk.t, '.2f')} vs |t|>={lk.critical_t} -> "
                + ("SIGNIFICANT" if lk.significant else "not significant")
            )
        out.append(
            f"decision: {self.decision}"
            + (f"; next look N={self.next_look}" if self.next_look else "")
        )
        return out

    def to_dict(self) -> dict:
        return asdict(self)


def ab_report(store_a: Store, store_b: Store) -> ABReport:
    a, pend_a = closed_trades(store_a)
    b, pend_b = closed_trades(store_b)
    pairs = pair_trades(a, b)
    diffs = [p.diff for p in pairs]
    m, sd, t = _mean_sd_t(diffs)
    ma, _, _ = _mean_sd_t([p.a_excess for p in pairs])
    mb, _, _ = _mean_sd_t([p.b_excess for p in pairs])
    bps = lambda v: None if v is None else v * 1e4  # noqa: E731
    looks, next_look, decision = paired_decision(diffs, "B")
    return ABReport(
        n_a_closed=len(a) + pend_a,
        n_b_closed=len(b) + pend_b,
        a_awaiting_data=pend_a,
        b_awaiting_data=pend_b,
        n_pairs=len(pairs),
        a_only=len(a.keys() - b.keys()),
        b_only=len(b.keys() - a.keys()),
        mean_diff_bps=bps(m),
        sd_diff_bps=bps(sd),
        t=t,
        mean_a_bps=bps(ma),
        mean_b_bps=bps(mb),
        looks=looks,
        next_look=next_look,
        decision=decision,
    )


__all__ = [
    "AB_LOOKS",
    "ABReport",
    "ClosedTrade",
    "Pair",
    "ab_report",
    "closed_trades",
    "pair_trades",
    "paired_decision",
    "two_sided_p",
]

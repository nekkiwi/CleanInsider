"""Paper fills vs historical SIP data (monitoring only).

Alpaca's paper engine fills against the free IEX feed and simulates no queue
position or market impact, so the forward test's fills can be better than a
real order would get. Once the data is old enough for the free plan
(>= 15 min), every strategy order is compared with the consolidated tape:

entries (buy limit at ask + buffer, cancelled at acceptance + 10 min)
  * ``shortfall_ref_bps``: fill vs the SIP ask when the order was submitted
    (+ = paid above the touch)
  * ``paper_edge_bps``: SIP ask at fill time minus the fill, over the SIP mid
    (+ = the paper fill beat the real touch, i.e. paper flatters)
  * ``touched``: did SIP minute bars trade at or below the limit while the
    order was live? An UNFILLED order with touched=1 is a fill paper may have
    missed; a FILLED order with the fill below the window low is a paper fill
    the tape cannot explain.
exits (take-profit / stop-loss / time exit, sells)
  * ``paper_edge_bps``: fill minus the SIP bid at fill time, over the mid
    (+ = paper flatters; large values on stop exits = gap fills paper priced
    at the stop).

The prereg tracker separately measures entry shortfall vs the 5-minute SIP
VWAP (the backtest's fill model); this audit adds the quote-level view, the
unfilled orders and the exits. Nothing here changes a trading decision.
"""

from __future__ import annotations

import logging
import statistics
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Optional

from src.live.broker import BrokerError
from src.live.config import LiveConfig
from src.live.market_calendar import Clock
from src.live.market_data import IntradayBar, Quote
from src.live.store import OrderRow, PositionRow, Store

log = logging.getLogger(__name__)

__all__ = ["FillAuditReport", "FillAuditor", "fill_audit_report"]

KV_RETRIES = "fill_audit:retries:"
LOOKBACK = timedelta(days=30)


def _bps(x: float) -> float:
    return round(x * 1e4, 2)


def _floor_minute(t: datetime) -> datetime:
    return t.replace(second=0, microsecond=0)


def _mid(q: Optional[Quote]) -> Optional[float]:
    return q.mid if q is not None and q.two_sided else None


class FillAuditor:
    def __init__(
        self, cfg: LiveConfig, store: Store, md, clock: Clock
    ) -> None:  # noqa: ANN001
        self.cfg = cfg
        self.mcfg = cfg.monitoring
        self.store = store
        self.md = md  # needs sip_quote_at() + minute_bars()
        self.clock = clock

    @property
    def available(self) -> bool:
        return hasattr(self.md, "sip_quote_at") and hasattr(self.md, "minute_bars")

    def run(self) -> int:
        """Audit every strategy order / exit old enough and not yet audited."""
        if not (self.mcfg.fill_audit_enabled and self.available):
            return 0
        now = self.clock.now()
        cutoff = now - timedelta(minutes=self.mcfg.fill_audit_delay_min)
        n = 0
        for o in self.store.orders_created_between(now - LOOKBACK, cutoff, "entry"):
            key = f"entry:{o.client_order_id}"
            end = o.filled_at if o.filled_qty > 0 else o.updated_at
            if not o.is_terminal or end is None or end > cutoff:
                continue
            if self.store.has_fill_audit(key):
                continue
            n += self._guarded(
                key, o.symbol, "entry", end, lambda o=o: self._entry(o, now)
            )
        for p in self.store.positions_closed_between(now - LOOKBACK, cutoff):
            key = f"exit:{p.entry_client_order_id}"
            if p.exit_price is None or p.exit_time is None:
                continue
            if self.store.has_fill_audit(key):
                continue
            n += self._guarded(
                key, p.symbol, "exit", p.exit_time, lambda p=p: self._exit(p, now)
            )
        return n

    def _guarded(
        self, key: str, symbol: str, kind: str, end: datetime, fn  # noqa: ANN001
    ) -> int:
        try:
            row = fn()
        except BrokerError as e:
            tries = int(self.store.kv_get(KV_RETRIES + key) or 0) + 1
            self.store.kv_set(KV_RETRIES + key, str(tries))
            if tries < self.mcfg.fill_audit_max_retries:
                return 0
            row = {
                "key": key,
                "kind": kind,
                "symbol": symbol,
                "side": "buy" if kind == "entry" else "sell",
                "outcome": "error",
                "end_at": end,
                "error": f"{type(e).__name__}"[:60],
                "audited_at": self.clock.now(),
            }
            log.warning("fill audit gave up on an order [%s]", type(e).__name__)
        self.store.upsert_fill_audit(row)
        return 1

    # ------------------------------------------------------------------ #
    def _window(
        self, symbol: str, start: datetime, end: datetime
    ) -> tuple[Optional[float], Optional[float]]:
        bars: list[IntradayBar] = self.md.minute_bars(
            symbol, _floor_minute(start), _floor_minute(end) + timedelta(minutes=1)
        )
        if not bars:
            return None, None
        return min(b.low for b in bars), max(b.high for b in bars)

    def _entry(self, o: OrderRow, now: datetime) -> dict:
        ref = o.submitted_at or o.created_at or o.updated_at
        filled = o.filled_qty > 0 and o.filled_avg_price is not None
        fill_at = (o.filled_at or o.updated_at) if filled else None
        end = fill_at if filled else (o.updated_at or ref)
        q_ref = self.md.sip_quote_at(o.symbol, ref) if ref else None
        q_fill = self.md.sip_quote_at(o.symbol, fill_at) if fill_at else None
        low, high = self._window(o.symbol, ref, end) if ref and end else (None, None)
        row: dict = {
            "key": f"entry:{o.client_order_id}",
            "kind": "entry",
            "symbol": o.symbol,
            "side": "buy",
            "outcome": "filled" if filled else "unfilled",
            "ref_at": ref,
            "fill_at": fill_at,
            "end_at": end,
            "fill_price": o.filled_avg_price if filled else None,
            "limit_price": o.limit_price,
            "sip_bid_ref": q_ref.bid if q_ref else None,
            "sip_ask_ref": q_ref.ask if q_ref else None,
            "sip_bid_fill": q_fill.bid if q_fill else None,
            "sip_ask_fill": q_fill.ask if q_fill else None,
            "window_low": low,
            "window_high": high,
            "touched": (
                None
                if low is None or o.limit_price is None
                else bool(low <= o.limit_price)
            ),
            "source": "sip_quotes+bars",
            "detail": None,
            "audited_at": now,
        }
        if filled:
            fill = float(o.filled_avg_price)  # type: ignore[arg-type]
            if q_ref is not None and q_ref.ask > 0:
                row["shortfall_ref_bps"] = _bps(fill / q_ref.ask - 1)
            m = _mid(q_fill)
            if m and q_fill is not None:
                row["paper_edge_bps"] = _bps((q_fill.ask - fill) / m)
            if low is not None and fill < low * (1 - 1e-6):
                row["detail"] = "fill_below_sip_low"
        return row

    def _exit(self, p: PositionRow, now: datetime) -> dict:
        fill = float(p.exit_price)  # type: ignore[arg-type]
        at = p.exit_time
        q = self.md.sip_quote_at(p.symbol, at)
        low, high = self._window(p.symbol, at, at)  # type: ignore[arg-type]
        row: dict = {
            "key": f"exit:{p.entry_client_order_id}",
            "kind": "exit",
            "symbol": p.symbol,
            "side": "sell",
            "outcome": "filled",
            "ref_at": at,
            "fill_at": at,
            "end_at": at,
            "fill_price": fill,
            "limit_price": None,
            "sip_bid_fill": q.bid if q else None,
            "sip_ask_fill": q.ask if q else None,
            "window_low": low,
            "window_high": high,
            "source": "sip_quotes+bars",
            "detail": p.exit_reason,
            "audited_at": now,
        }
        m = _mid(q)
        if m and q is not None:
            row["paper_edge_bps"] = _bps((fill - q.bid) / m)
        if high is not None and fill > high * (1 + 1e-6):
            row["detail"] = f"{p.exit_reason}:fill_above_sip_high"
        return row


# --------------------------------------------------------------------------- #
# summary
# --------------------------------------------------------------------------- #
def _med(xs: list[float]) -> Optional[float]:
    return round(statistics.median(xs), 1) if xs else None


def _mean(xs: list[float]) -> Optional[float]:
    return round(statistics.fmean(xs), 1) if xs else None


@dataclass(frozen=True)
class FillAuditReport:
    entries_filled: int
    entries_unfilled: int
    unfilled_touched: int  # SIP traded through the limit: paper may have missed
    fills_below_sip_low: int  # paper fill the tape cannot explain
    entry_edge_median_bps: Optional[float]
    entry_edge_mean_bps: Optional[float]
    entry_shortfall_median_bps: Optional[float]
    exits: int
    exit_edge_median_bps: Optional[float]
    exit_edge_mean_bps: Optional[float]
    exits_above_sip_high: int
    errors: int

    def to_dict(self) -> dict:
        return dict(self.__dict__)

    def lines(self) -> list[str]:
        if not (self.entries_filled or self.entries_unfilled or self.exits):
            return ["SIP fill check: no orders audited yet"]

        def f(x: Optional[float]) -> str:
            return "n/a" if x is None else f"{x:+.1f}"

        out = [
            f"SIP fill check entries: {self.entries_filled} filled, paper edge "
            f"median {f(self.entry_edge_median_bps)} bps (mean "
            f"{f(self.entry_edge_mean_bps)}), vs SIP ask at submit "
            f"{f(self.entry_shortfall_median_bps)} bps; below SIP low: "
            f"{self.fills_below_sip_low}",
            f"SIP fill check unfilled: {self.entries_unfilled}, of which SIP traded "
            f"through the limit: {self.unfilled_touched}",
        ]
        if self.exits:
            out.append(
                f"SIP fill check exits: {self.exits}, paper edge median "
                f"{f(self.exit_edge_median_bps)} bps (mean "
                f"{f(self.exit_edge_mean_bps)}); above SIP high: "
                f"{self.exits_above_sip_high}"
            )
        return out


def fill_audit_report(store: Store, since: datetime) -> FillAuditReport:
    rows = store.fill_audits(since)
    ent = [r for r in rows if r["kind"] == "entry"]
    filled = [r for r in ent if r["outcome"] == "filled"]
    unfilled = [r for r in ent if r["outcome"] == "unfilled"]
    exits = [r for r in rows if r["kind"] == "exit" and r["outcome"] == "filled"]

    def vals(rs: list[dict], col: str) -> list[float]:
        return [float(r[col]) for r in rs if r[col] is not None]

    return FillAuditReport(
        entries_filled=len(filled),
        entries_unfilled=len(unfilled),
        unfilled_touched=sum(1 for r in unfilled if r["touched"] == 1),
        fills_below_sip_low=sum(
            1 for r in filled if (r["detail"] or "") == "fill_below_sip_low"
        ),
        entry_edge_median_bps=_med(vals(filled, "paper_edge_bps")),
        entry_edge_mean_bps=_mean(vals(filled, "paper_edge_bps")),
        entry_shortfall_median_bps=_med(vals(filled, "shortfall_ref_bps")),
        exits=len(exits),
        exit_edge_median_bps=_med(vals(exits, "paper_edge_bps")),
        exit_edge_mean_bps=_mean(vals(exits, "paper_edge_bps")),
        exits_above_sip_high=sum(
            1 for r in exits if (r["detail"] or "").endswith("fill_above_sip_high")
        ),
        errors=sum(1 for r in rows if r["outcome"] == "error"),
    )

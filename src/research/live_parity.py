"""Offline parity: research events vs the LIVE signal functions.

Feeds research filings (``data/research/events.parquet``) through
``src.live.signal.replay_events`` with daily bars from the research cache
(``data/bars/daily_raw``) and compares the set of tradable RTH events with the
research set under the pre-registered rule:

    research: liquid & CEO/CFO (``r_liquid_ceocfo``), 5-trading-day issuer dedupe
              over ALL sessions (``dedupe_trading_days``), then acceptance in
              [09:30, close - 10 min) on a trading day
    live:     replay_events(...) accepted, entry_mode on_detection, detection
              latency 1 min

Run: ``python -m src.research.live_parity [--basis close|vwap]``.
"""

from __future__ import annotations

import argparse
import bisect
import os
from dataclasses import dataclass
from datetime import date, timedelta

import pandas as pd

from src.live.config import LiveConfig, load_config
from src.live.form4 import ReportingOwner
from src.live.market_calendar import MarketCalendar
from src.live.market_data import DailyBar
from src.live.signal import SignalDecision, classify_roles, replay_events
from src.live.store import EventRow
from src.research.bars import load_daily
from src.research.events import dedupe_trading_days

ET = "America/New_York"
START = pd.Timestamp("2025-01-01", tz=ET)
END = pd.Timestamp("2026-12-03", tz=ET)  # exclusive (data end 2026-12-02)
WARMUP = pd.Timestamp("2024-06-01", tz=ET)  # cooldown state before START


def research_rule_set(ev: pd.DataFrame, cutoff_min: int = 10) -> pd.DataFrame:
    """Research events tradable under the pre-registered rule (RTH window)."""
    e = ev[ev["liquid"] & ev["r_liquid_ceocfo"]]
    kept = dedupe_trading_days(e, e["td_idx"])
    kept = kept[kept["session"] == "rth"]
    t = kept["acceptance_dt"]
    mins = t.dt.hour * 60 + t.dt.minute
    from src.research.backtest_v2 import close_min

    cmin = kept["acc_date"].map(close_min)
    return kept[mins < cmin - cutoff_min]


def to_event(r) -> EventRow:  # noqa: ANN001 - pandas row
    """Research filing row -> live EventRow (title fed as the SEC officerTitle)."""
    title = r.title if isinstance(r.title, str) else ""
    owner = ReportingOwner(
        str(r.insider_key), r.insider_name, bool(title), False, False, False, title
    )
    return EventRow(
        accession=r.accession,
        issuer_cik=r.ticker,  # research has no issuer CIK; cluster is unused
        ticker=r.ticker,
        owner_key=str(r.insider_key),
        owner_name=r.insider_name,
        roles=tuple(sorted(classify_roles(owner))),
        officer_title=title,
        accepted_at=r.acceptance_dt.to_pydatetime(),
        transaction_date=None,
        shares=float(r.qty) if pd.notna(r.qty) else None,
        avg_price=float(r.price) if pd.notna(r.price) else None,
        value=float(r.value),
        is_10b5_1=False,
    )


class BarCache:
    """Research raw daily bars as live DailyBar lists (bars strictly before d)."""

    def __init__(self) -> None:
        self._bars: dict[str, list[DailyBar]] = {}
        self._days: dict[str, list[date]] = {}

    def _load(self, sym: str) -> None:
        df = load_daily(sym, "raw")
        bars: list[DailyBar] = []
        if df is not None and len(df):
            df = df.drop_duplicates("date").sort_values("date")
            for r in df.itertuples(index=False):
                vw = getattr(r, "vw", None)
                bars.append(
                    DailyBar(
                        r.date.date(),
                        r.o,
                        r.h,
                        r.l,
                        r.c,
                        r.v,
                        float(vw) if pd.notna(vw) else None,
                    )
                )
        self._bars[sym] = bars
        self._days[sym] = [b.day for b in bars]

    def __call__(self, sym: str, d: date, n: int) -> list[DailyBar]:
        if sym not in self._bars:
            self._load(sym)
        i = bisect.bisect_left(self._days[sym], d)
        return self._bars[sym][max(0, i - 3 * n) : i]


@dataclass
class ParityResult:
    research: set[str]
    live: set[str]
    decisions: dict[str, SignalDecision]
    events: pd.DataFrame

    @property
    def only_research(self) -> set[str]:
        return self.research - self.live

    @property
    def only_live(self) -> set[str]:
        return self.live - self.research


def run_parity(cfg: LiveConfig | None = None, basis: str | None = None) -> ParityResult:
    cfg = cfg or load_config("config/live.yaml", env={})
    s = cfg.strategy
    if basis is not None:
        s = s.model_copy(
            update={
                "universe": s.universe.model_copy(update={"dollar_volume_price": basis})
            }
        )
    ev = pd.read_parquet(os.path.join("data", "research", "events.parquet"))
    research = research_rule_set(ev)
    in_win = (research["acceptance_dt"] >= START) & (research["acceptance_dt"] < END)
    research_ids = set(research.loc[in_win, "accession"])

    # live sees every original filing; amended (OpenInsider 'A' flag = Form 4/A)
    # never become live events
    w = ev[
        (ev["acceptance_dt"] >= WARMUP) & (ev["acceptance_dt"] < END) & ~ev["amended"]
    ]
    events = [to_event(r) for r in w.itertuples(index=False)]
    cal = MarketCalendar(start=date(2024, 1, 1), end=date(2027, 12, 31))
    dec = replay_events(
        events,
        BarCache(),
        s,
        cal,
        latency=timedelta(minutes=1),
        entry_window=timedelta(minutes=cfg.execution.cancel_unfilled_after_min),
    )
    by_acc = {d.accession: d for d in dec}
    live_ids = {
        d.accession
        for d, e in zip(dec, sorted(events, key=lambda x: x.accepted_at))
        if d.accepted and START.to_pydatetime() <= e.accepted_at < END.to_pydatetime()
    }
    return ParityResult(research_ids, live_ids, by_acc, w.set_index("accession"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--basis", choices=["close", "vwap"], default=None)
    a = ap.parse_args()
    res = run_parity(basis=a.basis)
    print(f"research RTH rule events {START.date()}..{END.date()}: {len(res.research)}")
    print(f"live accepted: {len(res.live)}  both: {len(res.research & res.live)}")
    for label, ids in (
        ("only research", res.only_research),
        ("only live", res.only_live),
    ):
        print(f"{label}: {len(ids)}")
        for acc in sorted(ids):
            r = res.events.loc[acc]
            d = res.decisions.get(acc)
            print(
                f"  {acc} {r['ticker']} {r['acceptance_dt']} title={r['title']!r} "
                f"px={r['px_prev']:.2f} adv={r['adv20']:.0f} live={d.reasons if d else None} "
                f"live_metrics={d.metrics if d else None}"
            )


if __name__ == "__main__":
    main()

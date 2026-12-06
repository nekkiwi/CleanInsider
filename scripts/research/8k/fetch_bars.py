"""Daily + 1-min SIP bars for the 8-K return study (PREREG_8K §4, §6 descriptive).

Events: liquid_strict, not excluded, with a cached body, classified as a departure
(any dep_class), an appointment / interim exit, or a buyback positive; any session
(non-RTH bodies exist only for the seed-8 tier-2 sample). Plus SPY on every event
day. Minute window as ``bars.minute_window``: [day 04:00 ET, next trading day
10:30 ET], day = acceptance date (next trading day if the date is not one).
Symbols the main store already requested for that day (its ``.syms`` sidecar) are
not requested again (``load_minute_8k`` merges both layers).

Usage: fetch_bars.py [--dry-run] [--per-minute 90]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import pandas as pd  # noqa: E402

from src.research.bars8k import (  # noqa: E402
    LayeredPanel,
    alpaca_client,
    daily_path_layered,
    fetch_daily_layered,
    fetch_minute_8k,
    main_bar_dir,
)
from src.research.study8k import event_day, load_events  # noqa: E402


def main_has(day, sym_set: set[str]) -> set[str]:
    side = main_bar_dir() / "minute" / f"{pd.Timestamp(day):%Y-%m-%d}.parquet.syms"
    if not side.exists():
        return set()
    return sym_set & set(side.read_text().split())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--per-minute", type=int, default=90)
    a = ap.parse_args()
    ev = load_events()
    m = (
        ev["liquid_strict"]
        & ~ev["excluded"]
        & ev["has_body"]
        & (ev["dep_class"].notna() | ev["bb_positive"])
    )
    ev = ev[m].copy()
    panel = LayeredPanel()
    cal = panel.cal
    print(f"events {len(ev)}; calendar ends {cal[-1]:%Y-%m-%d}", flush=True)
    client = None if a.dry_run else alpaca_client(a.per_minute)
    # daily bars (raw + all) for any symbol missing from both layers
    syms = sorted(set(ev["ticker"].dropna()) | {"SPY"})
    miss = {
        adj: [s for s in syms if daily_path_layered(s, adj) is None]
        for adj in ("raw", "all")
    }
    print({k: len(v) for k, v in miss.items()}, flush=True)
    if not a.dry_run:
        for adj, ss in miss.items():
            if ss:
                fetch_daily_layered(ss, f"{cal[-1]:%Y-%m-%d}", adj, client=client)
    ev["day"] = [event_day(t, cal) for t in ev["acceptance_dt"]]
    ev = ev[ev["day"].notna()]
    day_syms: dict = {}
    for day, g in ev.groupby("day"):
        want = set(g["ticker"]) | {"SPY"}
        need = want - main_has(day, want)
        if need:
            day_syms[pd.Timestamp(day)] = need
    nxt = {}
    for d in day_syms:
        i = panel.pos[d]
        nxt[d] = cal[i + 1] if i + 1 < len(cal) else d + pd.Timedelta(days=1)
    print(
        f"minute: {len(day_syms)} days, {sum(map(len, day_syms.values()))} sym-days",
        flush=True,
    )
    if not a.dry_run and day_syms:
        fetch_minute_8k(day_syms, nxt, client=client)
        print(f"done, requests {client.n_requests}", flush=True)


if __name__ == "__main__":
    main()

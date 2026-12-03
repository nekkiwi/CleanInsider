"""R3: populate the Alpaca bar cache.

  python scripts/research/build_bar_store.py daily    # daily raw+all for candidate tickers
  python scripts/research/build_bar_store.py minute   # minute windows for liquid events

Daily candidates: every ticker with a purchase row accepted >= 2015-12-01 whose
insider-reported price is >= $5 (a loose pre-screen; the real $10 / $5M ADV liquidity
filter is computed later from the bars themselves). SPY always included.
Minute: events from data/research/events.parquet flagged liquid (any rule).
Resumable; safe to rerun.
"""

import os
import sys

import pandas as pd

sys.path.insert(0, os.getcwd())
from src.research.bars import AlpacaBars, fetch_daily, fetch_minute  # noqa: E402

END = "2026-12-02T23:59:00Z"


def oi_rows() -> pd.DataFrame:
    fp = os.path.join("data", "raw", "openinsider_rows.parquet")
    if os.path.exists(fp):
        return pd.read_parquet(fp)
    from src.research.openinsider_rows import clean_rows

    d = os.path.join("data", "raw", "oi_months")
    fr = [
        pd.read_parquet(os.path.join(d, f))
        for f in sorted(os.listdir(d))
        if f.endswith(".parquet")
    ]
    return clean_rows(pd.concat([f for f in fr if len(f)], ignore_index=True))


def main(mode: str) -> None:
    client = AlpacaBars()
    if mode == "daily":
        df = oi_rows()
        df = df[
            (df["acceptance_dt"] >= pd.Timestamp("2015-12-01", tz="America/New_York"))
            & (df["price"] >= 5)
        ]
        syms = sorted(set(df["ticker"].dropna()) | {"SPY"})
        syms = [s for s in syms if s and s.replace(".", "").isalnum()]
        print(f"{len(syms)} candidate symbols", flush=True)
        for adj in ("raw", "all"):
            fetch_daily(syms, END, adj, client=client)
        print("daily done; requests", client.n_requests)
    elif mode == "minute":
        ev = pd.read_parquet(os.path.join("data", "research", "events.parquet"))
        ev = ev[ev["liquid"] & (ev["acc_date"] >= pd.Timestamp("2016-01-04"))]
        day_syms = {
            d: s | {"SPY"}
            for d, s in ev.groupby("acc_date")["ticker"].apply(set).to_dict().items()
        }
        nxt = ev.groupby("acc_date")["next_td"].first().to_dict()
        print(f"{len(ev)} liquid events on {len(day_syms)} days", flush=True)
        fetch_minute(day_syms, nxt, client=client)
        print("minute done; requests", client.n_requests)


if __name__ == "__main__":
    main(sys.argv[1])

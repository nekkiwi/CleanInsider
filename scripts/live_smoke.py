"""READ-ONLY smoke test of the v2 live wiring against the PAPER account.

Never submits or cancels orders. Checks: config loads, Alpaca paper account /
positions / open orders readable, IEX snapshot + SIP daily bars for a symbol,
EDGAR atom feed reachable with the configured User-Agent.

    python scripts/live_smoke.py --symbol AAPL
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.live.broker import AlpacaBroker  # noqa: E402
from src.live.config import load_config  # noqa: E402
from src.live.edgar_feed import EdgarClient, filter_new_form4, parse_atom  # noqa: E402
from src.live.market_calendar import ET  # noqa: E402
from src.live.market_data import AlpacaMarketData, universe_stats  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/live.yaml")
    ap.add_argument("--symbol", default="AAPL")
    args = ap.parse_args(argv)
    try:
        from dotenv import load_dotenv

        load_dotenv(override=False)
    except ImportError:
        pass
    cfg = load_config(args.config)
    out: dict = {"paper_config": cfg.paper}
    key, sec = os.environ.get("ALPACA_API_KEY", ""), os.environ.get(
        "ALPACA_SECRET_KEY", ""
    )
    broker = AlpacaBroker(key, sec, paper=True)  # hard-wired paper: read-only smoke
    acct = broker.get_account()
    out["account"] = {
        "equity": acct.equity,
        "status": acct.status,
        "trading_blocked": acct.trading_blocked,
    }
    out["positions"] = [p.symbol for p in broker.list_positions()]
    out["open_orders"] = [
        (o.symbol, o.client_order_id, o.status) for o in broker.list_open_orders()
    ]
    md = AlpacaMarketData(key, sec)
    snap = md.live_snapshot(args.symbol)
    now = datetime.now(timezone.utc)
    out["snapshot"] = {
        "quote": (
            None
            if snap.quote is None
            else {
                "bid": snap.quote.bid,
                "ask": snap.quote.ask,
                "age_s": round((now - snap.quote.ts).total_seconds(), 1),
            }
        ),
        "trade_age_s": (
            None
            if snap.trade is None
            else round((now - snap.trade.ts).total_seconds(), 1)
        ),
        "bar_age_s": (
            None if snap.bar is None else round((now - snap.bar.ts).total_seconds(), 1)
        ),
    }
    bars = md.daily_bars(
        args.symbol, now.astimezone(ET).date(), cfg.strategy.universe.adv_lookback_days
    )
    stats = universe_stats(bars, cfg.strategy.universe.adv_lookback_days)
    out["daily_bars"] = {
        "n": len(bars),
        "last_day": str(bars[-1].day) if bars else None,
        "median_dollar_volume": stats.median_dollar_volume if stats else None,
    }
    client = EdgarClient(cfg.sec.user_agent, max_per_second=2)
    entries = parse_atom(client.get(cfg.sec.feed_url))
    new = filter_new_form4(entries, lambda a: False)
    out["edgar"] = {
        "entries": len(entries),
        "unique_form4": len(new),
        "newest": max((e.updated for e in entries), default=None),
    }
    print(json.dumps(out, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())

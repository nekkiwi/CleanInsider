"""Schedule 13D research bar store: same layout and code as ``src.research.bars``
but rooted at ``$CLEANINSIDER_DATA/research_13d/bars`` (default ``data/...``), so
the v2 store ``data/bars`` is never written.

    from src.research import bars13d
    bars13d.use_13d_store()          # repoint bars.BAR_DIR (process-wide)
    panel = bars13d.panel()          # DailyPanel over the 13D store
    bars13d.is_liquid(panel, "AAPL", "2020-03-02")             # v2 variant A rule
    bars13d.is_liquid(panel, "AAPL", "2020-03-02", PREFILTER)  # loose prefilter

``DailyPanel`` reads through ``bars.load_daily`` -> ``bars.daily_path``, which looks
up the module global ``bars.BAR_DIR`` at call time, so repointing it is enough.

CLI (Alpaca SIP daily raw + all-adjusted, resumable):
    python -m src.research.bars13d daily
"""

from __future__ import annotations

import os
import sys
from contextlib import contextmanager
from typing import NamedTuple

import numpy as np

from src.research import bars

DATA_ROOT = os.environ.get("CLEANINSIDER_DATA", "data")
D13_DIR = os.path.join(DATA_ROOT, "research_13d")
BAR_DIR_13D = os.path.join(D13_DIR, "bars")
DAILY_END = "2026-12-03T23:59:00Z"
UNIVERSE_SINCE = "2014-01-01"


class LiquidityRule(NamedTuple):
    min_close: float
    min_median_dollar_vol: float
    lookback: int = 20


# v2 variant A (config/live.yaml): raw close >= $10, 20d median $-vol >= $5M.
PRIMARY = LiquidityRule(10.0, 5e6)
# Loose screen deciding which 13D filings are worth fetching from SEC.
PREFILTER = LiquidityRule(5.0, 2e6)


def use_13d_store() -> str:
    """Point ``bars.BAR_DIR`` at the 13D store (process-wide); returns old value."""
    old = bars.BAR_DIR
    bars.BAR_DIR = BAR_DIR_13D
    return old


@contextmanager
def store_13d():
    old = use_13d_store()
    try:
        yield BAR_DIR_13D
    finally:
        bars.BAR_DIR = old


def panel(end: str | None = None):
    """``DailyPanel`` over the 13D store (repoints ``bars.BAR_DIR`` for good:
    the panel loads symbols lazily)."""
    from src.research.market import DailyPanel

    use_13d_store()
    return DailyPanel(end)


def liquidity(p, sym: str, day, rule: LiquidityRule = PRIMARY) -> tuple[float, float]:
    """(last raw close, median $-vol) strictly before ``day``; NaNs if unknown.

    Exactly ``DailyPanel.liquidity_before``: the last ``rule.lookback`` calendar
    sessions (SPY calendar) strictly before ``day``; $-vol = raw volume x raw VWAP
    (raw close where VWAP is missing); needs >= 15 finite $-vol sessions in the
    window and a finite raw close on the last session before ``day``."""
    return p.liquidity_before(sym, day, rule.lookback)


def is_liquid(p, sym: str, day, rule: LiquidityRule = PRIMARY) -> bool:
    close, mdv = liquidity(p, sym, day, rule)
    return bool(
        np.isfinite(close)
        and np.isfinite(mdv)
        and close >= rule.min_close
        and mdv >= rule.min_median_dollar_vol
    )


def is_liquid_cik(
    p, pit, cik, day, rule: LiquidityRule = PRIMARY
) -> tuple[bool, str | None]:
    """PIT ticker of ``cik`` before ``day`` and whether it passes ``rule``."""
    hit = pit.ticker_at(cik, day)
    if hit is None:
        return False, None
    return is_liquid(p, hit.ticker, day, rule), hit.ticker


def fetch_universe(per_minute: int = 90) -> None:
    """Daily raw + all bars for every PIT ticker observed since UNIVERSE_SINCE,
    plus SPY, into the 13D store."""
    from dotenv import load_dotenv

    from src.research.ticker_pit import TickerPIT

    env = os.path.join(os.path.dirname(os.path.abspath(DATA_ROOT)), ".env")
    load_dotenv(env)
    use_13d_store()
    pit = TickerPIT.load()
    syms = sorted(set(pit.tickers_since(UNIVERSE_SINCE)) | {"SPY"})
    print(f"{len(syms)} symbols", flush=True)
    client = bars.AlpacaBars(per_minute=per_minute)
    for adj in ("raw", "all"):
        bars.fetch_daily(syms, DAILY_END, adj, client=client)
    print(f"daily done; requests {client.n_requests}", flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["daily"]:
        fetch_universe()
    else:
        sys.exit(__doc__)

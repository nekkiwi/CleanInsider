"""Point-in-time tickers, daily bars and universe flags for the 8-K index.

Steps (outcome-free: only prices strictly before each acceptance date are used):
  f345      DERA Form 3/4/5 SUBMISSION.TSV (all quarters 2014q1+, any code)
            -> data/research_8k/f345_symbols.parquet (cik, symbol, filing_date)
  tickers   PREREG §2 PIT ticker + tier + reuse guard per 8-K, one row per
            accession -> data/research_8k/filings_tickers.parquet
  bars      Alpaca SIP daily raw + all for every mapped ticker missing from both
            bar layers -> data/research_8k/bars/daily_{raw,all}/
  universe  close_prior, adv20, liquid/liquid_strict, session, exclusion flags,
            is_502 -> data/research_8k/filings_8k.parquet

Usage: build_universe.py f345|tickers|bars|universe|all
"""

from __future__ import annotations

import logging
import sys
import zipfile
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.live.market_calendar import MarketCalendar  # noqa: E402
from src.research.bars8k import LayeredPanel, fetch_daily_layered  # noqa: E402
from src.research.edgar8k import (  # noqa: E402
    TickerMap,
    data_dir,
    exclusion_flags,
    load_current_ticker_map,
    map_tickers,
    prep_f345,
    session_label,
    ticker_reuse_flags,
)

BAR_END = "2026-12-03"
TIER_RANK = {"f345_before": 0, "f345_after": 1, "current_map": 2}


def step_f345() -> None:
    frames = []
    for zp in sorted((data_dir() / "bulk" / "form345").glob("*_form345.zip")):
        with zipfile.ZipFile(zp) as z:
            fn = next(n for n in z.namelist() if n.upper().endswith("SUBMISSION.TSV"))
            df = pd.read_csv(
                z.open(fn),
                sep="\t",
                dtype=str,
                quoting=3,
                on_bad_lines="skip",
                usecols=lambda c: c
                in ("ISSUERCIK", "ISSUERTRADINGSYMBOL", "FILING_DATE", "DOCUMENT_TYPE"),
            )
        frames.append(df)
        logging.info("%s: %d submissions", zp.name, len(df))
    raw = pd.concat(frames, ignore_index=True)
    f = prep_f345(raw)
    f.to_parquet(data_dir() / "f345_symbols.parquet", index=False)
    logging.info(
        "f345: %d (cik,symbol,date) rows, %d ciks, last filing %s",
        len(f),
        f["cik"].nunique(),
        f["filing_date"].max().date(),
    )


def step_tickers() -> None:
    idx = pd.read_parquet(data_dir() / "index_8k.parquet")
    f = pd.read_parquet(data_dir() / "f345_symbols.parquet")
    cur = load_current_ticker_map(
        (data_dir() / "bulk" / "company_tickers.json").read_bytes()
    )
    ev = idx.copy()
    ev["event_date"] = ev["acceptance_dt"].dt.tz_localize(None).dt.normalize()
    m = map_tickers(ev, TickerMap(f, cur))
    ev = pd.concat([ev, m], axis=1)
    ev["ticker_reuse"] = ticker_reuse_flags(ev, f)
    # one row per accession: co-registrants -> best ticker tier, then lowest CIK
    ev["_rank"] = ev["ticker_tier"].map(TIER_RANK).fillna(9)
    ev = (
        ev.sort_values(["accession", "_rank", "cik"])
        .drop_duplicates("accession")
        .drop(columns=["_rank"])
    )
    ev.to_parquet(data_dir() / "filings_tickers.parquet", index=False)
    tier = ev["ticker_tier"].fillna("none").value_counts(normalize=True).round(4)
    logging.info("tickers: %d accessions; tier shares:\n%s", len(ev), tier.to_string())
    logging.info("reuse-flagged: %.4f", ev["ticker_reuse"].mean())


def step_bars() -> None:
    ev = pd.read_parquet(data_dir() / "filings_tickers.parquet")
    syms = sorted(set(ev["ticker"].dropna()) | {"SPY"})
    logging.info("bars: %d mapped symbols", len(syms))
    for adj in ("raw", "all"):
        n = fetch_daily_layered(syms, BAR_END, adj)
        logging.info("bars %s: fetched %d missing symbols", adj, n)


def step_universe() -> None:
    ev = pd.read_parquet(data_dir() / "filings_tickers.parquet")
    panel = LayeredPanel(end=BAR_END)
    cal = MarketCalendar(start=date(2015, 1, 1), end=date(2027, 12, 31))
    day = ev["acceptance_dt"].dt.tz_localize(None).dt.normalize()
    close = np.full(len(ev), np.nan)
    adv = np.full(len(ev), np.nan)
    prior_bar = np.zeros(len(ev), dtype=bool)
    tick = ev["ticker"].to_numpy(dtype=object)
    order = np.argsort(tick.astype(str), kind="stable")
    last = None
    for k, i in enumerate(order):
        t = tick[i]
        if not isinstance(t, str):
            continue
        if last is not None and t != last:
            panel.drop(last)  # keep memory flat: one symbol cached at a time
        last = t
        c, a = panel.liquidity_before(t, day.iat[i])
        close[i], adv[i] = c, a
        prior_bar[i] = panel.has_bar_before(t, day.iat[i])
        if k % 100_000 == 0:
            logging.info("liquidity %d/%d", k, len(ev))
    ev["close_prior"] = close
    ev["adv20"] = adv
    ev["has_prior_bar"] = prior_bar
    ev["liquid"] = (ev["close_prior"] >= 5) & (ev["adv20"] >= 1e6)
    ev["liquid_strict"] = (ev["close_prior"] >= 10) & (ev["adv20"] >= 5e6)
    ev["session"] = [session_label(t.to_pydatetime(), cal) for t in ev["acceptance_dt"]]
    items = ev["items"].fillna("").str.split(",")
    ev["excl_flags"] = items.map(exclusion_flags)
    ev["excluded"] = (
        ev["excl_flags"].ne("") | ev["ticker"].isna() | ev["ticker_reuse"] | ~prior_bar
    )
    ev["is_502"] = items.map(lambda s: "5.02" in s)
    # EFTS columns are filled by select_candidates.py
    for col in ("efts_queries", "efts_docs", "efts_file_types", "efts_items"):
        ev[col] = ""
    ev["is_bb_candidate"] = False
    ev = ev.drop(columns=["event_date"]).sort_values("acceptance_dt")
    ev.to_parquet(data_dir() / "filings_8k.parquet", index=False)
    e = ev[~ev["is_amendment"]]
    logging.info(
        "universe: 8-K=%d liquid=%d liquid_strict=%d excluded=%d",
        len(e),
        int(e["liquid"].sum()),
        int(e["liquid_strict"].sum()),
        int(e["excluded"].sum()),
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    step = sys.argv[1] if len(sys.argv) > 1 else "all"
    steps = {
        "f345": step_f345,
        "tickers": step_tickers,
        "bars": step_bars,
        "universe": step_universe,
    }
    for name, fn in steps.items():
        if step in (name, "all"):
            fn()

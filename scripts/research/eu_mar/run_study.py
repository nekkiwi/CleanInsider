"""Pre-registered Swedish PDMR purchase study (docs/PREREG_EU_MAR.md), end to end.

    python scripts/research/eu_mar/run_study.py fetch     # OpenFIGI, Yahoo, bars (cached)
    python scripts/research/eu_mar/run_study.py analyze   # offline: events -> report

Caches (git-ignored, main checkout): ``data/research_eu_mar/{figi,prices}``.
Outputs: ``results/eu_mar/evidence.md`` and small aggregate CSVs in
``results/eu_mar/``. No personal names are written.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, os.getcwd())
from src.research.eu_mar import events_se as E  # noqa: E402
from src.research.eu_mar import fi_se  # noqa: E402
from src.research.eu_mar import prices as P  # noqa: E402

MAIN = Path(
    os.environ.get(
        "CLEANINSIDER_MAIN", r"C:/Users/nekta/Documents/Python Project/CleanInsider"
    )
)
DATA = MAIN / "data" / "research_eu_mar"
PARQUET = DATA / "fi_se" / "transactions.parquet"
FIGI_CACHE = DATA / "figi" / "openfigi.json"
YAHOO_CACHE = DATA / "figi" / "yahoo_search.json"
DAILY_DIR = DATA / "prices" / "daily"
H60_DIR = DATA / "prices" / "60m"
MAP_FILE = DATA / "figi" / "symbol_map.json"
INDEX = "^OMXSPI"
H60_FROM = pd.Timestamp("2024-01-01")  # yfinance 60m depth ~730 trading days

log = logging.getLogger("eu_mar.study")


def qualifying_events() -> tuple[pd.DataFrame, list[tuple[str, int]], E.Sessions]:
    """Rows -> events (steps 1-4) with timing; cooldown flag added, not applied."""
    df = pd.read_parquet(PARQUET)
    funnel = [("register rows (raw)", len(df))]
    pit = fi_se.point_in_time(df)
    rows, f = E.filter_rows(pit)
    funnel += f
    ev = E.aggregate_events(rows)
    funnel.append(("events (ISIN x publication second)", len(ev)))
    ev = ev.loc[ev["value"] >= E.MIN_EVENT_VALUE].reset_index(drop=True)
    funnel.append(("events with value >= SEK 100k", len(ev)))
    ses = E.Sessions.xsto()
    ev = ev.join(E.classify_timing(ev["published_at"], ses))
    ev["cooldown_keep"] = E.apply_cooldown(ev)
    return ev, funnel, ses


def fi_name_check(smap: dict) -> None:
    """Final cross-check: the Yahoo name of the chosen symbol must match one of
    the FI issuer names reported for the event ISIN (score >= NAME_MIN_SCORE).
    An OpenFIGI-name match alone is not enough: reporters sometimes mistype
    ISINs, which OpenFIGI then maps to another company."""
    reg = pd.read_parquet(PARQUET, columns=["isin", "issuer"])
    names = reg.groupby("isin")["issuer"].unique()
    for isin, v in smap.items():
        if not v.get("symbol"):
            continue
        md = P.bars_meta(v["symbol"], DAILY_DIR)
        ynames = [md.get("longName"), md.get("shortName")]
        sc = max(
            [P.name_score(n, y) for n in names.get(isin, []) for y in ynames] + [0.0]
        )
        v["fi_name_score"] = sc
        if sc < P.NAME_MIN_SCORE:
            v.update(
                rejected_symbol=v["symbol"],
                symbol=None,
                source=None,
                reason="fi_name_mismatch",
            )


def resolve_successors(smap: dict, isins: list[str]) -> None:
    """Unresolved ISINs: try other share ISINs of the same issuer and class
    (new ISIN after a split / redemption programme). Assigned only if every
    resolving successor points to one and the same symbol."""
    reg = pd.read_parquet(
        PARQUET, columns=["isin", "lei", "issuer", "instrument_name", "is_share"]
    )
    unres = [i for i in isins if not smap[i].get("symbol")]
    succ = {i: P.successor_isins(reg, i) for i in unres}
    need = sorted({y for v in succ.values() for y in v})
    log.info("%d unresolved ISINs, %d successor candidates", len(unres), len(need))
    if not need:
        return
    figi = P.openfigi_map(need, FIGI_CACHE)
    issuer = reg.groupby("isin")["issuer"].first()
    res = {
        y: P.resolve_symbol(y, issuer[y], figi.get(y, []), DAILY_DIR, YAHOO_CACHE)
        for y in need
    }
    for i, ys in succ.items():
        syms = {res[y]["symbol"] for y in ys if res[y]["symbol"]}
        if len(syms) == 1:
            sym = syms.pop()
            y = next(y for y in ys if res[y]["symbol"] == sym)
            smap[i] = {
                **smap[i],
                "symbol": sym,
                "source": "successor_isin",
                "successor": y,
                "name_score": res[y]["name_score"],
                "reason": "ok",
            }


def cmd_fetch(args: argparse.Namespace) -> None:
    ev, _, _ = qualifying_events()
    isins = sorted(ev["isin"].unique())
    log.info("%d events, %d ISINs", len(ev), len(isins))
    figi = P.openfigi_map(isins, FIGI_CACHE)
    issuer = ev.groupby("isin")["issuer"].first()
    smap = json.loads(MAP_FILE.read_text(encoding="utf-8")) if MAP_FILE.exists() else {}
    for k, isin in enumerate(isins):
        if isin in smap and not args.remap:
            continue
        smap[isin] = P.resolve_symbol(
            isin, issuer[isin], figi.get(isin, []), DAILY_DIR, YAHOO_CACHE
        )
        if k % 25 == 0:
            MAP_FILE.write_text(json.dumps(smap, indent=0), encoding="utf-8")
            log.info("resolved %d/%d", k + 1, len(isins))
    MAP_FILE.write_text(json.dumps(smap, indent=0), encoding="utf-8")
    resolve_successors(smap, isins)
    fi_name_check(smap)
    MAP_FILE.write_text(json.dumps(smap, indent=0), encoding="utf-8")
    P.fetch_bars(INDEX, DAILY_DIR, "1d")
    P.fetch_bars(INDEX, H60_DIR, "60m")
    # 60-minute bars for symbols with intraday events in the 60m window
    recent = ev.loc[(ev["timing"] == "intraday") & (ev["pub_date"] >= H60_FROM)]
    syms = sorted(
        {smap[i]["symbol"] for i in recent["isin"].unique() if smap[i]["symbol"]}
    )
    log.info("60m bars for %d symbols", len(syms))
    for k, s in enumerate(syms):
        P.fetch_bars(s, H60_DIR, "60m")
        if k % 50 == 0:
            log.info("60m %d/%d", k + 1, len(syms))
    log.info("fetch done")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--remap", action="store_true")
    a = sub.add_parser("analyze")
    a.add_argument("--seed", type=int, default=20261204)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)
    if args.cmd == "fetch":
        cmd_fetch(args)
    else:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from analyze_study import run  # noqa: E402

        run(args)


if __name__ == "__main__":
    main()

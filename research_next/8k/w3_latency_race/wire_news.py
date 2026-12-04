"""Direct wire timestamps from Yahoo Finance's news search (allowed host).

query1.finance.yahoo.com/v1/finance/search?q=<SYM>&newsCount=50 lists the latest ~50
news items for a ticker with `publisher` and `providerPublishTime` (unix seconds). Wire
press releases (PR Newswire, Business Wire, GlobeNewswire, ACCESS Newswire, CNW,
Newsfile) appear with their wire release minute. The newswire sites themselves are not
reachable from this sandbox, so this is the only wire-time source.

Matching rule (fixed before looking at lead times):
  publisher is a wire service AND (ticker in relatedTickers OR first word of the issuer
  name in the title) AND topic keyword in the title for the event's group AND
  published within [acceptance - 3 days, acceptance + 1 day]. Closest to acceptance wins.
  wire_lead_min = (acceptance - publish) in minutes; > 0 means the wire was first.

Run from repo root: python research_next/8k/w3_latency_race/wire_news.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import httpcache as hc  # noqa: E402

ET = ZoneInfo("America/New_York")
OUT = HERE / "out"
WIRE_PUBS = re.compile(
    r"pr newswire|business ?wire|globe ?newswire|access ?newswire|accesswire|cnw|newsfile", re.I
)
TOPIC = {
    "A_buyback": re.compile(r"repurchase|buy-?back|buys? back", re.I),
    "B_departure": re.compile(
        r"\bCEO\b|\bCFO\b|chief executive|chief financial|resign|retire|step(s|ping)? down|"
        r"depart|transition|leadership|successor|appoint|names|interim|president",
        re.I,
    ),
    "C_earnings": re.compile(r"result|earnings|quarter|fiscal|reports|Q[1-4]\b", re.I),
}


def url(sym: str) -> str:
    return f"https://query1.finance.yahoo.com/v1/finance/search?q={sym}&newsCount=50&quotesCount=0"


def news(sym: str) -> list[dict]:
    b = hc.get(url(sym), retries=2)
    if not b:
        return []
    try:
        return json.loads(b).get("news", []) or []
    except ValueError:
        return []


def name_token(display: str) -> str:
    w = re.sub(r"[^A-Za-z0-9 ]", " ", display or "").split()
    return w[0].lower() if w else ""


def match(ev: pd.Series) -> dict:
    sym = ev.ticker.replace(".", "-")
    acc = pd.Timestamp(ev.accepted_et).tz_convert("UTC")
    tok = name_token(ev.display)
    best = None
    n_wire_items = 0
    for n in news(sym):
        if not WIRE_PUBS.search(n.get("publisher", "")):
            continue
        n_wire_items += 1
        title = n.get("title", "")
        rel = [t.upper() for t in (n.get("relatedTickers") or [])]
        if not (sym.upper() in rel or (len(tok) > 2 and tok in title.lower())):
            continue
        if not TOPIC[ev.group].search(title):
            continue
        pt = pd.Timestamp(n["providerPublishTime"], unit="s", tz="UTC")
        lead = (acc - pt).total_seconds() / 60
        if not (-1440 <= lead <= 3 * 1440):
            continue
        if best is None or abs(lead) < abs(best["wire_lead_min"]):
            best = dict(wire_pub=n.get("publisher"), wire_title=title[:160],
                        wire_time_utc=pt, wire_lead_min=lead)
    out = dict(adsh=ev.adsh, n_wire_items=n_wire_items)
    if best:
        out.update(best)
    return out


def main() -> None:
    ev = pd.read_parquet(HERE / "events_recent.parquet")
    rows = []
    for i, r in enumerate(ev.itertuples()):
        rows.append(match(pd.Series(r._asdict())))
        if i % 50 == 0:
            print(i, len(ev), hc.STATS, flush=True)
    w = pd.DataFrame(rows)
    w.to_parquet(OUT / "wire_news.parquet")
    m = ev.merge(w, on="adsh")
    m["matched"] = m.wire_lead_min.notna()
    print(m.groupby("group").agg(n=("adsh", "size"), matched=("matched", "mean"),
                                  med_lead=("wire_lead_min", "median")))


if __name__ == "__main__":
    main()

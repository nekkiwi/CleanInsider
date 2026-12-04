"""Recent (2026-11-03 .. 2026-12-03) 8-K sample for the EDGAR-vs-newswire latency race.

Stages (idempotent; every HTTP response cached by sha1(url), SEC <= 1 req / 2 s):

  enum    : EDGAR full-text search (efts) with forms=8-K and NO query, one file date at a
            time, paginated -> every 8-K of the month with items + display name (ticker).
            Cross-checked against the daily form.idx count on a few days.
  flags   : phrase searches over the window (buyback phrases of w1, CEO/CFO departure
            phrases of w2 + a few more) -> which accessions mention them.
  fetch   : filing index page (EDGAR 'Accepted' time, document list) + the main 8-K
            document + the first EX-99 exhibit for the candidate sets:
              A  buyback-phrase hits (8-K, ticker)
              B  Item 5.02 + departure-phrase hits (8-K, ticker)
              C  control: Item 2.02 8-Ks with a ticker, deterministic random 280
  parse   : text + keyword classification -> events_recent.parquet

Run from the repo root:  python research_next/8k/w3_latency_race/build_recent.py <stage>
"""

from __future__ import annotations

import argparse
import hashlib
import html as html_lib
import json
import re
import sys
import urllib.parse as up
from datetime import date, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[2]))
import httpcache as hc  # noqa: E402
from src.live.edgar_feed import (  # noqa: E402
    daily_index_url,
    filing_index_url,
    parse_filing_index,
)

OUT = HERE / "out"
OUT.mkdir(exist_ok=True)
ET = ZoneInfo("America/New_York")
START, END = date(2026, 11, 3), date(2026, 12, 3)
N_CONTROL = 200

BUYBACK_PHRASES = [  # w1_buyback list
    '"authorized the repurchase"',
    '"new share repurchase program"',
    '"new stock repurchase program"',
    '"approved a stock repurchase program"',
    '"approved a new share repurchase"',
    '"authorized a new share repurchase"',
    '"increase to its share repurchase"',
    '"increase in its share repurchase"',
    '"increased its share repurchase"',
    '"accelerated share repurchase"',
    # added here (recall within one month matters more than precision; rule filters)
    '"share repurchase authorization"',
    '"stock repurchase authorization"',
    '"repurchase program" authorized',
    '"buyback program"',
]
DEPART_QUERIES = [  # w2_departures list + additions
    '"Chief Executive Officer" resign',
    '"Chief Financial Officer" resign',
    '"Chief Executive Officer" resigned',
    '"Chief Financial Officer" resigned',
    'terminated "Chief Executive Officer"',
    '"effective immediately" "Chief Executive Officer"',
    '"effective immediately" "Chief Financial Officer"',
    'retirement "Chief Executive Officer"',
    'retirement "Chief Financial Officer"',
    '"step down" "Chief Executive Officer"',
    '"step down" "Chief Financial Officer"',
    'departure "Chief Financial Officer"',
    'departure "Chief Executive Officer"',
]


def bdays(s: date, e: date):
    d = s
    while d <= e:
        if d.weekday() < 5:
            yield d
        d += timedelta(days=1)


def efts(q: str | None, s: date, e: date, frm: int = 0) -> str:
    u = "https://efts.sec.gov/LATEST/search-index?"
    if q:
        u += "q=" + up.quote(q) + "&"
    u += f"forms=8-K&startdt={s}&enddt={e}"
    return u + (f"&from={frm}" if frm else "")


def efts_all(q: str | None, s: date, e: date, cap: int = 2000) -> list[dict]:
    out, frm = [], 0
    while True:
        b = hc.get(efts(q, s, e, frm))
        if b is None:
            break
        d = json.loads(b)
        hits = d.get("hits", {}).get("hits", [])
        total = d.get("hits", {}).get("total", {}).get("value", 0)
        out += hits
        frm += len(hits)
        if not hits or frm >= total or frm >= cap:
            break
    return out


_TICK_RE = re.compile(r"\(([A-Z0-9.\-, ]+)\)\s+\(CIK")


def parse_ticker(names) -> str | None:
    for dn in names or []:
        m = _TICK_RE.search(dn)
        if m:
            t = m.group(1).split(",")[0].strip()
            if t:
                return t
    return None


def hit_row(h: dict) -> dict:
    s = h["_source"]
    return dict(
        adsh=s["adsh"],
        doc=h["_id"].split(":", 1)[1],
        cik=(s.get("ciks") or [None])[0],
        ticker=parse_ticker(s.get("display_names")),
        display=(s.get("display_names") or [""])[0],
        file_date=s.get("file_date"),
        items=",".join(s.get("items") or []),
        form=s.get("form"),
        file_type=s.get("file_type"),
    )


def stage_enum() -> None:
    rows = []
    for d in bdays(START, END):
        hits = efts_all(None, d, d)
        rows += [hit_row(h) for h in hits]
        print(d, len(hits), hc.STATS, flush=True)
    df = pd.DataFrame(rows).drop_duplicates("adsh")
    df.to_parquet(OUT / "all_8k.parquet")
    # completeness check vs the daily form index on 3 days
    chk = []
    for d in [date(2026, 11, 6), date(2026, 11, 20), date(2026, 12, 2)]:
        b = hc.get(daily_index_url(d))
        n_idx = sum(1 for ln in b.decode("latin1").splitlines() if ln.startswith("8-K "))
        n_efts = int(((df.file_date == str(d)) & (df.form == "8-K")).sum())
        chk.append(dict(day=str(d), form_idx_8k=n_idx, efts_8k=n_efts))
    pd.DataFrame(chk).to_csv(HERE / "enum_completeness.csv", index=False)
    print(pd.DataFrame(chk))
    print("8-K filings:", len(df), (df.form == "8-K").sum())


def stage_flags() -> None:
    rows = []
    for kind, qs in (("buyback", BUYBACK_PHRASES), ("depart", DEPART_QUERIES)):
        for q in qs:
            hits = efts_all(q, START, END)
            for h in hits:
                r = hit_row(h)
                r.update(kind=kind, query=q)
                rows.append(r)
            print(kind, q, len(hits), hc.STATS, flush=True)
    pd.DataFrame(rows).to_parquet(OUT / "flag_hits.parquet")


def _rand(a: str) -> float:
    return int(hashlib.sha1(a.encode()).hexdigest()[:8], 16) / 16**8


def candidates() -> pd.DataFrame:
    allk = pd.read_parquet(OUT / "all_8k.parquet")
    fl = pd.read_parquet(OUT / "flag_hits.parquet")
    allk = allk[(allk.form == "8-K") & allk.ticker.notna()].copy()
    # broad phrases hit hundreds of earnings releases that merely mention a program;
    # they only make an 8-K a candidate when it is NOT an earnings (2.02) filing
    broad = {'"repurchase program" authorized', '"share repurchase authorization"',
             '"stock repurchase authorization"', '"buyback program"'}
    fb = fl[fl.kind == "buyback"]
    spec = set(fb[~fb["query"].isin(broad)].adsh)
    brd = set(fb[fb["query"].isin(broad) & ~fb["items"].str.contains("2.02", regex=False)].adsh)
    bb = spec | brd
    dp = set(fl[fl.kind == "depart"].adsh)
    allk["cand_a"] = allk.adsh.isin(bb)
    allk["cand_b"] = allk.adsh.isin(dp) & allk["items"].str.contains("5.02", regex=False)
    allk["is_202"] = allk["items"].str.contains("2.02", regex=False)
    allk["r"] = allk.adsh.map(_rand)
    ctrl = allk[allk.is_202 & ~allk.cand_a & ~allk.cand_b].sort_values("r").head(N_CONTROL)
    allk["cand_c"] = allk.adsh.isin(set(ctrl.adsh))
    allk = allk.rename(columns={"doc": "main_doc"})
    a_docs = fb[fb.adsh.isin(bb)].groupby("adsh").doc.apply(lambda x: "|".join(sorted(set(x))))
    allk["a_docs"] = allk.adsh.map(a_docs).fillna("")
    fd = fl[fl.kind == "depart"]
    allk["b_nq"] = allk.adsh.map(fd.groupby("adsh")["query"].nunique()).fillna(0).astype(int)
    return allk[allk.cand_a | allk.cand_b | allk.cand_c].sort_values("file_date")


def doc_url(cik: str, adsh: str, doc: str) -> str:
    return f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{adsh.replace('-', '')}/{doc}"


_ROW_RE = re.compile(r"<tr[^>]*>(.*?)</tr>", re.S | re.I)
_TD_RE = re.compile(r"<td[^>]*>(.*?)</td>", re.S | re.I)
_HREF_RE = re.compile(r'href="([^"]+)"', re.I)
_TAG = re.compile(r"<[^>]+>")


def index_docs(html: str) -> list[tuple[str, str, str]]:
    out = []
    for row in _ROW_RE.findall(html):
        tds = _TD_RE.findall(row)
        if len(tds) < 4:
            continue
        href = _HREF_RE.search(tds[2])
        if not href:
            continue
        fname = href.group(1).split("/")[-1]
        typ = html_lib.unescape(_TAG.sub("", tds[3])).strip()
        desc = html_lib.unescape(_TAG.sub("", tds[1])).strip()
        out.append((desc, fname, typ))
    return out


def want_docs(docs) -> list[tuple[str, str]]:
    """(type, filename) to fetch: main 8-K document + first EX-99 exhibit (htm/txt)."""
    ok = [d for d in docs if d[1].lower().endswith((".htm", ".html", ".txt"))]
    main = [d for d in ok if d[2].upper().startswith("8-K")][:1]
    ex = [d for d in ok if d[2].upper().startswith("EX-99")][:1]
    return [(d[2], d[1]) for d in main + ex]


def _text(cik, adsh, fname) -> str:
    p = hc.cache_path(doc_url(cik, adsh, fname))
    return html_to_text(p.read_bytes()) if p.exists() else ""


def stage_fetch() -> None:
    """Two passes. Pass 1 classifies from the document EFTS already names (no index
    page): A -> the hit documents, B -> the main 8-K document; C -> index + EX-99.
    Pass 2 fetches index page (acceptance time) + main/EX-99 only for rule positives."""
    c = candidates()
    print("candidates A/B/C:", c.cand_a.sum(), c.cand_b.sum(), c.cand_c.sum(), flush=True)
    n = 0
    # C first (control calibrates the method), then A, then B by #queries hit
    for r in c[c.cand_c].itertuples():
        h = hc.get(filing_index_url(r.cik, r.adsh))
        if h is not None:
            for t, f in want_docs(index_docs(h.decode("utf-8", "replace"))):
                if t.upper().startswith("EX-99"):
                    hc.get(doc_url(r.cik, r.adsh, f))
        n += 1
        if n % 25 == 0:
            print("C", n, hc.STATS, flush=True)
    a = c[c.cand_a]
    b = c[c.cand_b & ~c.cand_a].sort_values(["b_nq", "file_date"], ascending=[False, True])
    for r in a.itertuples():
        for f in r.a_docs.split("|")[:2]:
            hc.get(doc_url(r.cik, r.adsh, f))
        n += 1
        if n % 25 == 0:
            print("A1", n, hc.STATS, flush=True)
    pos = []
    for r in a.itertuples():
        txt = "\n".join(_text(r.cik, r.adsh, f) for f in r.a_docs.split("|")[:2])
        if _BB_AUTH.search(txt):
            pos.append(r)
    print("A pass-1 positives", len(pos), "of", len(a), flush=True)
    for r in pos:
        _fetch_full(r)
        n += 1
        if n % 25 == 0:
            print("A2", n, hc.STATS, flush=True)
    for r in b.itertuples():
        hc.get(doc_url(r.cik, r.adsh, r.main_doc))
        if classify(_text(r.cik, r.adsh, r.main_doc), "", r.items)["rule_depart"]:
            _fetch_full(r)
        n += 1
        if n % 25 == 0:
            print("B", n, r.b_nq, hc.STATS, flush=True)
    print("done", hc.STATS)


def _fetch_full(r) -> None:
    h = hc.get(filing_index_url(r.cik, r.adsh))
    if h is None:
        return
    for _, f in want_docs(index_docs(h.decode("utf-8", "replace"))):
        hc.get(doc_url(r.cik, r.adsh, f))


def html_to_text(b: bytes) -> str:
    s = b.decode("utf-8", "replace")
    s = re.sub(r"(?is)<(script|style|ix:header)[^>]*>.*?</\1>", " ", s)
    s = re.sub(r"(?i)<br\s*/?>|</p>|</div>|</tr>", "\n", s)
    s = html_lib.unescape(_TAG.sub(" ", s)).replace("\xa0", " ")
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n\s*\n+", "\n", s)
    return s.strip()


# ---------------------------------------------------------------- classification rules
_BB_AUTH = re.compile(
    r"(authoriz|approv|adopt)\w*[^.]{0,250}(repurchase|buy-?back)[^.]{0,60}(program|plan|"
    r"authori[sz]ation)|"
    r"(new|additional|increase\w*|expan\w*|replenish\w*)[^.]{0,60}(share|stock|equity)"
    r"\s+(repurchase|buy-?back)\s+(program|plan|authori[sz]ation)|"
    r"(repurchase|buy-?back)\s+(program|plan|authori[sz]ation)[^.]{0,120}"
    r"(authoriz|approv|increas)|"
    r"accelerated (share|stock) repurchase",
    re.I,
)
_ROLE = r"(chief executive officer|chief financial officer|\bCEO\b|\bCFO\b|principal financial officer|principal executive officer)"
_DEP = (
    r"(resign|step(ped|ping|s)? down|retire|retirement|depart|terminat|separat|"
    r"will leave|ceased? to serve|no longer serve|transition (out|from)|stepping away)"
)
_DEPART = re.compile(_ROLE + r"[^.]{0,300}" + _DEP + "|" + _DEP + r"[^.]{0,300}" + _ROLE, re.I)
_EXCL_DEPART = re.compile(r"(interim|appointed|named)[^.]{0,80}(chief executive|chief financial)", re.I)


def classify(main: str, ex: str, items: str) -> dict:
    body = main + "\n" + ex
    is_bb = bool(_BB_AUTH.search(body))
    # departure: search the Item 5.02 section of the main document when we can find it
    m502 = re.search(r"Item\s*5\.02(.*?)(Item\s*\d\.\d\d|SIGNATURE)", main, re.I | re.S)
    sec = m502.group(1) if m502 else main
    is_dep = "5.02" in items and bool(_DEPART.search(sec))
    role = ""
    if is_dep:
        mm = _DEPART.search(sec).group(0).lower()
        role = "CEO" if ("executive" in mm or "ceo" in mm) else "CFO"
    return dict(rule_buyback=is_bb, rule_depart=is_dep, depart_role=role)


def stage_parse() -> None:
    c = candidates()
    rows = []
    for r in c.itertuples():
        p = hc.cache_path(filing_index_url(r.cik, r.adsh))
        if not p.exists():
            continue
        html = p.read_text("utf-8", "replace")
        _, acc = parse_filing_index(html)
        if acc is None:
            continue
        main, ex, ex_name = "", "", ""
        for typ, fname in want_docs(index_docs(html)):
            cp = hc.cache_path(doc_url(r.cik, r.adsh, fname))
            if not cp.exists():
                continue
            t = html_to_text(cp.read_bytes())
            if typ.upper().startswith("8-K"):
                main = t
            else:
                ex, ex_name = t, fname
        row = dict(
            adsh=r.adsh, cik=r.cik, ticker=r.ticker, display=r.display, file_date=r.file_date,
            items=r.items, accepted_et=acc, cand_a=r.cand_a, cand_b=r.cand_b, cand_c=r.cand_c,
            has_ex99=bool(ex), main_text=main[:60000], ex_text=ex[:80000],
        )
        row.update(classify(main, ex, r.items))
        rows.append(row)
    df = pd.DataFrame(rows)
    df["accepted_et"] = pd.to_datetime(df.accepted_et.astype(str), utc=True).dt.tz_convert(ET)
    # groups (a buyback 8-K that is also an earnings release is kept in A, flagged)
    df["group"] = None
    df.loc[df.cand_c & df.has_ex99, "group"] = "C_earnings"
    df.loc[df.cand_b & df.rule_depart, "group"] = "B_departure"
    df.loc[df.cand_a & df.rule_buyback, "group"] = "A_buyback"
    df["with_202"] = df["items"].str.contains("2.02", regex=False)
    df.to_parquet(OUT / "parsed_recent.parquet")
    ev = df[df.group.notna()].drop(columns=["main_text", "ex_text"])
    ev.to_parquet(HERE / "events_recent.parquet")
    print(df.groupby(["cand_a", "cand_b", "cand_c"]).size())
    print(ev.group.value_counts(), ev.groupby("group").with_202.mean())


# ---------------------------------------------------------- historical random control
def hist_days(n: int = 48) -> list[date]:
    """Deterministic pseudo-random business days 2018-01 .. 2026-10 (r = sha1(day))."""
    days = [d for d in bdays(date(2018, 1, 2), date(2026, 10, 30))]
    days.sort(key=lambda d: _rand(str(d)))
    return sorted(days[:n])


def stage_hist_control(per_day: int = 8) -> None:
    """Random Item 2.02 8-Ks with an EX-99 (earnings releases) on random historical days:
    efts q="results" one page per day, keep 2.02 + ticker, deterministic pick per day."""
    rows = []
    for d in hist_days():
        b = hc.get(efts('"financial results"', d, d))
        if b is None:
            continue
        hits = [hit_row(h) for h in json.loads(b).get("hits", {}).get("hits", [])]
        x = pd.DataFrame(hits)
        if x.empty:
            continue
        x = x[(x.form == "8-K") & x.ticker.notna() & x["items"].str.contains("2.02", regex=False)]
        x = x.drop_duplicates("adsh")
        x["r"] = x.adsh.map(_rand)
        rows.append(x.sort_values("r").head(per_day))
    h = pd.concat(rows)
    print("hist control candidates", len(h), flush=True)
    out = []
    for i, r in enumerate(h.itertuples()):
        ib = hc.get(filing_index_url(r.cik, r.adsh))
        if ib is None:
            continue
        html = ib.decode("utf-8", "replace")
        _, acc = parse_filing_index(html)
        docs = want_docs(index_docs(html))
        ex = [f for t, f in docs if t.upper().startswith("EX-99")]
        main = [f for t, f in docs if t.upper().startswith("8-K")]
        ex_t = html_to_text(hc.get(doc_url(r.cik, r.adsh, ex[0])) or b"") if ex else ""
        main_t = html_to_text(hc.get(doc_url(r.cik, r.adsh, main[0])) or b"") if main else ""
        out.append(dict(adsh=r.adsh, ticker=r.ticker, accepted_et=acc, items=r.items,
                        file_date=r.file_date, main_text=main_t[:60000], ex_text=ex_t[:80000]))
        if i % 25 == 0:
            print(i, len(h), hc.STATS, flush=True)
    pd.DataFrame(out).to_parquet(OUT / "hist_control_raw.parquet")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["enum", "flags", "fetch", "parse", "cands", "hist_control"])
    a = ap.parse_args()
    if a.stage == "enum":
        stage_enum()
    elif a.stage == "flags":
        stage_flags()
    elif a.stage == "fetch":
        stage_fetch()
    elif a.stage == "parse":
        stage_parse()
    elif a.stage == "hist_control":
        stage_hist_control()
    else:
        c = candidates()
        print(len(c), c.cand_a.sum(), c.cand_b.sum(), c.cand_c.sum())

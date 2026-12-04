"""Rule-based classifier for buyback 8-Ks (no model, no returns used).

Classes
  NEW        a new repurchase authorisation announced in this filing
  INCREASE   an increase / extension / replenishment of an existing authorisation
  ASR        an accelerated share repurchase or (Dutch-auction) tender offer
             entered into / launched in this filing
  MENTION    repurchase language only: buybacks already executed, remaining
             capacity, 10b5-1 plan updates, completed ASRs ...
  OTHER      no equity-repurchase content (debt/preferred repurchases, merger
             agreement boilerplate, ...)

Priority among fresh announcements: ASR > INCREASE > NEW. A filing counts as a
*fresh* announcement when an authorisation sentence carries an announcement cue
("today", "announced", "has authorized", "approved a new", the board authorised
on <date>) or the press-release headline is about the buyback.

Also extracts the authorised amount ($ / shares / % of shares outstanding) and
confound flags: earnings (Item 2.02 or earnings words), dividend change, M&A.

  python research_next/8k/w1_buyback/classify.py      -> out/classified.parquet
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"

REP = r"(?:re-?purchase|buy-?back|buy\s+back)"
REP_RE = re.compile(REP, re.I)
EQUITY_RE = re.compile(
    r"(common stock|common shares|ordinary shares|class [ab]|shares?\b|stock|equity|units?\b)",
    re.I,
)
DEBT_RE = re.compile(r"\b(notes|debentures|bonds|preferred|loans?|warrants)\b", re.I)
AUTH_RE = re.compile(r"(authori[sz]|approv|adopt|establish|declar|renew|reinstat)", re.I)
PROGRAM_RE = re.compile(
    r"(program|programme|plan\b|authori[sz]ation|up to|\$\s?[\d.,]+|[\d.,]+\s*(million\s+)?shares)",
    re.I,
)
FRESH_RE = re.compile(
    r"(\btoday\b|\bannounc\w*|\bhas (been )?(authori[sz]ed|approved)|"
    r"(authori[sz]ed|approved|adopted) (a |the )?(new|additional|increase)|"
    r"board of directors (has )?(authori[sz]|approv)\w*|board (has )?(authori[sz]|approv)\w*|"
    r"\bon (january|february|march|april|may|june|july|august|september|october|"
    r"november|december) \d{1,2}, 20\d\d|\beffective (immediately|as of)|will be effective)",
    re.I,
)
HARD_PAST_RE = re.compile(
    r"(previously (announced|authori[sz]ed|approved|disclosed|reported)|as (previously )?(announced|reported) (on|in)|"
    r"during (fiscal|the (first|second|third|fourth|fiscal))|in (fiscal|the (first|second|third|fourth) quarter))",
    re.I,
)
MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august",
     "september", "october", "november", "december"], 1)}
DATE_RE = re.compile(
    r"\b(on|in|during|of)\s+(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+(\d{1,2},?\s+)?(20\d\d)", re.I)
MONTHS.update({k[:3]: v for k, v in list(MONTHS.items())})


def stale(s: str, file_date: str | None) -> bool:
    """True if the sentence dates the authorisation > 2 days before filing."""
    if re.search(r"\btoday\b|\byesterday\b", s, re.I):
        return False
    if HARD_PAST_RE.search(s):
        return True
    if not file_date:
        return False
    fd = pd.Timestamp(file_date)
    # a past calendar year attached to the authorisation ("approved in 2014")
    for m in re.finditer(r"\b(?:in|on|during|since)\b[^.;]{0,25}?\b(20\d\d)\b", s, re.I):
        if int(m.group(1)) < fd.year - (1 if fd.month <= 1 else 0) and not re.search(
                r"(through|until|expir|ending|end of|by)\s[^.;]{0,15}" + m.group(1), s, re.I):
            return True
    for m in DATE_RE.finditer(s):
        mon = MONTHS[m.group(2).lower()[:3]]
        yr = int(m.group(4))
        if m.group(3):
            day = int(re.sub(r"\D", "", m.group(3)))
            try:
                dt = pd.Timestamp(yr, mon, day)
            except ValueError:
                continue
        else:
            dt = pd.Timestamp(yr, mon, 1) + pd.offsets.MonthEnd(0)
        if dt < fd - pd.Timedelta(days=2):
            return True
    return False


PAST_RE = re.compile(
    r"(previously (announced|authori[sz]ed|approved|disclosed)|remain(ed|ing|s)? (available|authori[sz]ed|under)|"
    r"under (the|its|our) (existing|current|prior|previous)|"
    r"(during|in) the (first|second|third|fourth|fiscal|quarter|year|three|six|nine|twelve)|"
    r"repurchased (approximately |a total of )?[\d.,$]|year[- ]to[- ]date)",
    re.I,
)
INC_RE = re.compile(
    r"(increas\w*|additional|expan\w*|replenish\w*|upsiz\w*|extend\w*|extension|"
    r"rais(e|ed|es|ing) (the|its)|augment\w*|top[- ]up|refresh\w*|add(ed|s|ing)? \$|"
    r"bringing (the )?(total|aggregate)|in addition to)",
    re.I,
)
REPLACE_RE = re.compile(r"(replac\w*|supersed\w*|terminat\w* (the|its) (prior|previous|existing))", re.I)
ASR_RE = re.compile(
    r"(accelerated (share|stock) re-?purchase|\bASR\b|tender offer|dutch auction|"
    r"self[- ]tender|issuer tender)",
    re.I,
)
ASR_FRESH_RE = re.compile(
    r"(enter(ed|s|ing)? into|commenc\w*|launch\w*|intends? to (commence|launch|enter)|"
    r"will (commence|launch|enter|execute)|has (entered|commenced|launched)|plans to (enter|commence)|"
    r"announc\w* (the )?(commencement|launch|intention)|expects to (enter|commence))",
    re.I,
)
ASR_PAST_RE = re.compile(r"(complet\w*|settle(d|ment)|final (delivery|settlement)|concluded)", re.I)
PLAN_10B51_RE = re.compile(r"10b5-?1", re.I)

EARN_RE = re.compile(
    r"((first|second|third|fourth|1st|2nd|3rd|4th)[- ]quarter|q[1-4]|fiscal (year )?20\d\d|full[- ]year|"
    r"quarterly|annual)\s+(and \w+[- ]\w+ )?(\d{4} )?(financial )?(results|earnings)|"
    r"diluted (earnings|eps|net income) per|earnings per (diluted )?share|"
    r"reports? (record )?(\w+ )?(quarter|year)",
    re.I,
)
DIV_CHANGE_RE = re.compile(
    r"((increas\w*|rais\w*|initiat\w*|reinstat\w*|special|reduc\w*|suspend\w*|cut|boost\w*|"
    r"\d+(\.\d+)?\s?% (increase|higher))\s+(\w+\s+){0,4}(quarterly |annual |cash )?dividend|"
    r"dividend\s+(\w+\s+){0,3}(increase|of \d+% higher|hike))",
    re.I,
)
DIV_ANY_RE = re.compile(r"dividend", re.I)
MA_RE = re.compile(
    r"(merger agreement|agreement and plan of merger|definitive agreement to (acquire|be acquired|merge)|"
    r"business combination|to be acquired by|tender offer for all|strategic alternatives|spin-?off|"
    r"separation of|(complet\w*|announc\w*|enter\w* into) (the |an? )?(acquisition|merger|divestiture|sale) of)",
    re.I,
)

AMT_RE = re.compile(
    r"(?:US)?\$\s?([\d]{1,3}(?:,\d{3})+|[\d]+(?:\.\d+)?)\s*(billion|million|thousand|bn|mm|m\b|b\b)?",
    re.I,
)
SHARES_RE = re.compile(
    r"([\d]{1,3}(?:,\d{3})+|[\d]+(?:\.\d+)?)\s*(million\s+)?(?:shares|ordinary shares|common shares)",
    re.I,
)
PCT_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s?(?:%|percent)\s+of\s+(?:the\s+)?(?:company'?s\s+|its\s+|our\s+)?"
    r"(?:then[- ])?(?:currently\s+)?(?:issued and\s+)?outstanding",
    re.I,
)
SENT_SPLIT = re.compile(r"(?<=[.;!?])\s+(?=[A-Z(\"])|\n+")


def sentences(text: str) -> list[str]:
    return [s.strip() for s in SENT_SPLIT.split(text or "") if len(s.strip()) > 15]


def strip_exhibit_header(t: str) -> str:
    t = t or ""
    head = t[:900]
    ms = list(re.finditer(r"(exhibit|ex[.-]?)\s*99(\.\d+)?", head, re.I))
    if ms:
        t = t[ms[-1].end():]
    lines = [ln for ln in t.split("\n")[:40] if ln.strip()
             and not re.fullmatch(r"\s*(\d+|[\w.-]+\.(htm|html|txt|jpg)|for immediate release:?|news release|press release|"
                                  r"contacts?:?|page \d+)\s*", ln.strip(), re.I)]
    return "\n".join(lines) + "\n" + "\n".join(t.split("\n")[40:])


def headline(ex_text: str, main_text: str) -> str:
    t = strip_exhibit_header(ex_text) if ex_text and ex_text.strip() else ""
    if not t:
        m = re.search(r"Item\s+(8\.01|7\.01)(.{0,800})", main_text or "", re.S | re.I)
        t = m.group(2) if m else ""
    return t[:400]


_AMT_CTX = re.compile(r"(up to|re-?purchas|buy-?back|buy back|additional|increas|program|authori[sz]ation|ASR)", re.I)


def parse_amount(s: str) -> float | None:
    best = None
    for m in AMT_RE.finditer(s):
        ctx = s[max(0, m.start() - 80): m.end() + 60]
        if not _AMT_CTX.search(ctx) or re.search(r"asset|revenue|sales|net income|cash", s[max(0, m.start() - 40): m.end() + 25], re.I):
            continue
        num = float(m.group(1).replace(",", ""))
        unit = (m.group(2) or "").lower()
        mult = {"billion": 1e9, "bn": 1e9, "b": 1e9, "million": 1e6, "mm": 1e6, "m": 1e6, "thousand": 1e3}.get(unit, 1.0)
        v = num * mult
        if v >= 1e5:  # ignore per-share prices
            best = v if best is None else best
            break
    return best


def parse_shares(s: str) -> float | None:
    for m in SHARES_RE.finditer(s):
        num = float(m.group(1).replace(",", ""))
        v = num * (1e6 if m.group(2) else 1.0)
        if v >= 1e4:
            return v
    return None


def classify_one(main_text: str, ex_text: str, items: str, file_date: str | None = None) -> dict:
    full = (main_text or "") + "\n" + (ex_text or "")
    head = headline(ex_text, main_text)
    head_rep = bool(REP_RE.search(head)) or bool(re.search(r"tender offer", head, re.I))
    sents = sentences(full)
    rep_s = [s for s in sents if REP_RE.search(s) or ASR_RE.search(s)]
    eq_s = [
        s
        for s in rep_s
        if EQUITY_RE.search(s) and not (DEBT_RE.search(s) and not re.search(r"common|ordinary|class [ab]", s, re.I))
    ]
    auth_s = [s for s in eq_s if AUTH_RE.search(s) and PROGRAM_RE.search(s)]
    auth_s = [s for s in auth_s if not stale(s, file_date)]
    fresh_auth = [s for s in auth_s if FRESH_RE.search(s) and not (PAST_RE.search(s) and not INC_RE.search(s))]
    if not fresh_auth and head_rep and auth_s:
        fresh_auth = [s for s in auth_s if not PAST_RE.search(s)] or auth_s[:1]
    asr_s = [s for s in eq_s if ASR_RE.search(s)]
    asr_fresh = [s for s in asr_s if ASR_FRESH_RE.search(s) and not ASR_PAST_RE.search(s)
                 and not stale(s, file_date)]
    is_10b51 = any(PLAN_10B51_RE.search(s) for s in eq_s)

    cls = "OTHER"
    key = ""
    if asr_fresh and (head_rep or fresh_auth or any(FRESH_RE.search(s) for s in asr_fresh)):
        cls, key = "ASR", asr_fresh[0]
    elif fresh_auth:
        inc = [s for s in fresh_auth if INC_RE.search(s) and not REPLACE_RE.search(s)]
        if inc:
            cls, key = "INCREASE", inc[0]
        else:
            cls, key = "NEW", fresh_auth[0]
    elif eq_s:
        cls, key = "MENTION", eq_s[0]

    amt_usd = shares = pct = None
    if cls in ("NEW", "INCREASE", "ASR"):
        pool = [key] + [s for s in (fresh_auth + asr_fresh) if s is not key]
        for s in pool:
            if amt_usd is None:
                amt_usd = parse_amount(s)
            if shares is None and amt_usd is None:
                shares = parse_shares(s)
            if pct is None:
                m = PCT_RE.search(s)
                if m:
                    pct = float(m.group(1)) / 100.0
            if amt_usd is not None:
                break

    items = items or ""
    earn = ("2.02" in items) or bool(EARN_RE.search(head)) or bool(
        EARN_RE.search((ex_text or "")[:3000])
    )
    div_change = bool(DIV_CHANGE_RE.search(full[:20000]))
    ma = bool(MA_RE.search(full[:20000])) or ("1.01" in items and "merger" in full.lower()) or "2.01" in items
    return dict(
        cls=cls,
        headline_buyback=head_rep,
        key_sentence=key[:600],
        amount_usd=amt_usd,
        amount_shares=shares,
        amount_pct_text=pct,
        is_10b51=is_10b51,
        conf_earnings=earn,
        conf_dividend=div_change,
        conf_ma=ma,
        n_rep_sent=len(rep_s),
    )


def main() -> None:
    df = pd.read_parquet(OUT / "filings_raw.parquet")
    res = pd.DataFrame(
        [classify_one(r.main_text, r.ex_text, r["items"], r.file_date) for _, r in df.iterrows()],
        index=df.index,
    )
    out = pd.concat([df.drop(columns=["main_text", "ex_text"]), res], axis=1)
    out["confounded"] = out.conf_earnings | out.conf_dividend | out.conf_ma
    out.to_parquet(OUT / "classified.parquet")
    print(out.cls.value_counts())
    print(out.groupby("cls")[["conf_earnings", "conf_dividend", "conf_ma", "headline_buyback"]].mean().round(2))
    print("amount found:", out.groupby("cls").amount_usd.apply(lambda x: x.notna().mean()).round(2))


if __name__ == "__main__" and len(sys.argv) == 1:
    sys.exit(main())


# --------------------------------------------------------------------------- #
# Hand-label set: stratified by predicted class, excerpts shown WITHOUT the
# predicted class and without any price data (blind labelling).
# --------------------------------------------------------------------------- #
def excerpt(main_text: str, ex_text: str, items: str, max_chars: int = 3500) -> str:
    head = headline(ex_text, main_text)
    full = (main_text or "") + "\n" + (ex_text or "")
    sents = sentences(full)
    keep = []
    for i, s in enumerate(sents):
        if REP_RE.search(s) or ASR_RE.search(s) or DIV_ANY_RE.search(s):
            keep.append(s)
    body = "\n- ".join(keep)
    txt = f"ITEMS: {items}\nHEADLINE/LEAD: {head[:400]}\nREPURCHASE/DIVIDEND SENTENCES:\n- {body}"
    return txt[:max_chars]


def make_label_set(n_per: dict | None = None, seed: int = 11) -> None:
    import json

    n_per = n_per or {"NEW": 30, "INCREASE": 30, "ASR": 20, "MENTION": 25, "OTHER": 15}
    raw = pd.read_parquet(OUT / "filings_raw.parquet")
    cl = pd.read_parquet(OUT / "classified.parquet")[["adsh", "cls"]]
    df = raw.merge(cl, on="adsh")
    dev = OUT / "dev_set_adsh.csv"
    if dev.exists():  # filings inspected while writing the rules are excluded
        df = df[~df.adsh.isin(pd.read_csv(dev).adsh)]
    parts = []
    for c, n in n_per.items():
        sub = df[df.cls == c]
        parts.append(sub.sample(min(n, len(sub)), random_state=seed))
    s = pd.concat(parts).sample(frac=1, random_state=seed)
    d = HERE / "labels"
    d.mkdir(exist_ok=True)
    with open(d / "label_items.jsonl", "w") as fh:
        for _, r in s.iterrows():
            fh.write(json.dumps(dict(adsh=r.adsh, company=r.display_name, file_date=r.file_date,
                                     excerpt=excerpt(r.main_text, r.ex_text, r["items"]))) + "\n")
    s[["adsh", "cls"]].to_csv(d / "label_items_predicted_DO_NOT_SHOW.csv", index=False)
    print("label items", len(s), s.cls.value_counts().to_dict())


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "labelset":
    make_label_set()

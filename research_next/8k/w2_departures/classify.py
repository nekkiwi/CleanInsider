"""Rule-based classifier for 8-K Item 5.02 CEO/CFO departures.

Input : out/sample_candidates.parquet + cached full-submission .txt files.
Output: sample.parquet (one row per filing) and out/texts.parquet (5.02 excerpt,
        EX-99.1 excerpt) used for hand labelling.

Labels
  role : CEO | CFO | other           (role of the *departing* officer; CEO wins if both)
  type : death_health | termination | planned | abrupt_resignation |
         interim_only | appointment_only | none
  flags: eff_immediately, no_disagreement, successor_named, interim_named,
         confound_202 (earnings), confound_402 (non-reliance), confound_101,
         confound_ma (2.01 / 1.01 + merger words), investigation (investigation /
         restatement / misconduct language)

The rules were written before looking at any returns. The type priority is
death_health > termination > planned > abrupt_resignation > interim_only >
appointment_only.
"""

from __future__ import annotations

import html
import re
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import httpcache  # noqa: E402
from build_sample import txt_url  # noqa: E402

OUT = HERE / "out"

# ------------------------------------------------------------------ parsing --
DOC_RE = re.compile(r"<DOCUMENT>(.*?)</DOCUMENT>", re.S)
TAG_RE = re.compile(r"<(TYPE|FILENAME)>([^\n<]*)")
ACC_RE = re.compile(r"<ACCEPTANCE-DATETIME>(\d{14})")


def html_to_text(s: str) -> str:
    s = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", s)
    s = re.sub(r"\s+", " ", s)  # source line wraps are not sentence breaks
    s = re.sub(r"(?i)<br\s*/?>|</p>|</div>|</tr>|</h\d>", "\n", s)
    s = re.sub(r"<[^>]+>", " ", s)
    s = html.unescape(s)
    s = s.replace("\xa0", " ").replace("’", "'").replace("“", '"')
    s = s.replace("”", '"').replace("—", "-").replace("–", "-")
    s = re.sub(r"[ \t\r\f\v]+", " ", s)
    s = re.sub(r"\n\s*\n+", "\n", s)
    return s.strip()


def parse_submission(raw: bytes) -> dict:
    t = raw.decode("latin-1", errors="replace")
    m = ACC_RE.search(t)
    docs = []
    for dm in DOC_RE.finditer(t):
        body = dm.group(1)
        tags = dict(TAG_RE.findall(body[:600]))
        typ = tags.get("TYPE", "").strip().upper()
        if typ.startswith(("GRAPHIC", "ZIP", "EX-101", "XML", "JSON", "EXCEL")):
            continue
        tm = re.search(r"<TEXT>(.*?)(</TEXT>|$)", body, re.S)
        txt = tm.group(1) if tm else body
        if "<html" in txt[:2000].lower() or "<p" in txt[:5000].lower() or "<div" in txt[:5000].lower():
            txt = html_to_text(txt)
        docs.append({"type": typ, "filename": tags.get("FILENAME", "").strip(), "text": txt})
    return {"accepted": m.group(1) if m else None, "docs": docs}


ITEM_HDR = re.compile(r"(?i)\bitem\s*(\d)\s*\.\s*(\d\d)\b")


def extract_502(main: str) -> str:
    """Text of the Item 5.02 section (falls back to the whole body)."""
    pos = [(m.start(), m.group(1) + "." + m.group(2)) for m in ITEM_HDR.finditer(main)]
    starts = [p for p, it in pos if it == "5.02"]
    if not starts:
        return main[:6000]
    # the section header is usually the last 'Item 5.02' that precedes a different item
    best = ""
    for s in starts:
        nxt = [p for p, it in pos if p > s + 10 and it != "5.02"]
        end = nxt[0] if nxt else len(main)
        sig = re.search(r"(?i)\bSIGNATURES?\b", main[s:end])
        if sig:
            end = s + sig.start()
        seg = main[s:end]
        if len(seg) > len(best):
            best = seg
    return best[:12000]


# ------------------------------------------------------------- vocabularies --
CEO = r"(chief\s+executive\s+officer|\bceo\b|principal\s+executive\s+officer)"
CFO = r"(chief\s+financial(?:\s+(?:and|&)\s+\w+)?\s+officer|\bcfo\b|principal\s+financial\s+officer)"
DEPART = (
    r"(resign|resignation|retire|retirement|step(?:ped|ping|s)?\s+down|depart|"
    r"terminat|separat|removed|remove\s|dismiss|passed\s+away|death|died|"
    r"leave\s+of\s+absence|will\s+leave|leaving\s+the\s+company|cease[sd]?\s+to\s+serve|"
    r"no\s+longer\s+serv|not\s+(?:to\s+)?(?:seek|stand)\s+for|transition\s+(?:out|from)|"
    r"succeed(?:s|ing)?\s+(?!him\b|her\b)|replac(?:e|es|ing)\s+(?!him\b|her\b))"
)
APPOINT = r"(appoint|named|elected|promot|hire|hired|will\s+join|to\s+serve\s+as|has\s+agreed\s+to\s+serve)"

SENT_SPLIT = re.compile(r"(?<=[.;!?])\s+(?=[A-Z(\"])|\n")


BOILER = re.compile(
    r"(?i)(until|or\s+until)\s+(his|her|their|such\s+\w+'s|the)\s+[^.;]{0,160}?"
    r"(death|resignation|removal|disqualification|retirement)(\s*,?\s*(or\s+)?(death|resignation|removal|disqualification|retirement|disability))*"
    r"|earlier\s+(death|resignation|retirement|removal)[^.;]{0,60}")


def sentences(s: str) -> list[str]:
    s = BOILER.sub(" ", s)
    s = re.sub(r"\b(Mr|Ms|Mrs|Dr|Jr|Sr|Inc|Co|Corp|Ltd|No|St|U\.S)\.", r"\1", s)
    s = re.sub(r"\b([A-Z])\.(?=\s*[A-Z])", r"\1", s)  # middle initials
    return [x.strip() for x in SENT_SPLIT.split(s) if len(x.strip()) > 15]


def _has(p: str, s: str) -> bool:
    return re.search(p, s, re.I) is not None


# v3: the CEO/CFO title must be the object / subject of the departure, not a bystander
VERB = (r"(resign\w*|retir\w*|step(?:s|ped|ping)?\s+down|depart\w*|terminat\w*|remov\w*|separat\w*|"
        r"ceas\w*\s+to\s+serve|no\s+longer\s+serv\w*|leav\w*|dismiss\w*|relinquish\w*|"
        r"passed\s+away|died|death|leave\s+of\s+absence|transition\w*\s+(?:out|from))")
NONROLE_OBJ = re.compile(r"(?i)(resign\w*|step\w*\s+down|retir\w*)\s+(?:from\s+)?(?:his|her|their|the)?\s*"
                         r"(?:position|role|office|seat)?s?\s*(?:as|from)\s+(?:a\s+|the\s+)?(?:company's\s+)?"
                         r"(?:president|chair\w*|lead\s+director|(?:a\s+)?director|member|vice\s+chair\w*|board|secretary|treasurer)\b(?!\s*(?:,|and|&)\s*(?:and\s+)?(?:chief|ceo|cfo))")
SEGMENT = re.compile(r"(?i)^\s*,?\s*(?:of|for)\s+(?:the\s+|its\s+|our\s+)?[^.,;]{0,40}?\b(segment|division|business\s+unit|cib\b|international|americas|north\s+america|europe|asia)")


def _title_departs(s: str, title: str) -> bool:
    for m in re.finditer(title, s, re.I):
        pre = s[max(0, m.start() - 160):m.start()]
        post = s[m.end():m.end() + 160]
        if SEGMENT.search(post):
            continue
        if re.search(r"(?i)(informed|notified|advised|told|report(?:s|ing)?\s+to|said|according\s+to)\s+[^.]{0,25}$", pre[-60:]):
            continue
        # interim / acting holders are still CEO/CFO, but flag via text elsewhere
        # (a) verb ... as/of <title>   e.g. "resigned from her position as Chief Financial Officer"
        if re.search(rf"(?i){VERB}[^.;]{{0,90}}\b(as|of|from)\s+(?:the\s+)?(?:company's\s+|its\s+|our\s+)?[^.;]{{0,50}}$", pre) \
                and not NONROLE_OBJ.search(pre[-120:] + s[m.start():m.end()]):
            return True
        # (b) <title> ... verb   e.g. "Jane Doe, Chief Financial Officer, notified ... of her decision to resign"
        if re.search(rf"(?i)^[^.;]{{0,110}}?\b(has\s+|had\s+|will\s+|would\s+|to\s+|is\s+|was\s+|decision\s+to\s+|intention\s+to\s+|intent\s+to\s+|plans?\s+to\s+)?{VERB}", post) \
                and not NONROLE_OBJ.search(post[:140]) and not re.search(r"(?i)^[^.;]{0,30}(of|at)\s+[A-Z][\w&.,]+\s+(Inc|Corp|LLC|Ltd|Company|Co)\b", post):
            return True
        # (c) "Departure / Resignation / Retirement / Termination of (the) <title>"
        if re.search(r"(?i)(departure|resignation|retirement|termination|separation|transition)\s+of\s+(?:the\s+)?(?:company's\s+)?(?:president\s+and\s+)?$", pre[-60:]):
            return True
        # (d) "<successor> to succeed / succeeds / replacing <name> as <title>"
        if re.search(r"(?i)(succeed\w*|replac\w*)\s+[^.;]{0,60}?\bas\s+(?:the\s+)?(?:company's\s+)?(?:president\s+and\s+)?$", pre[-110:]) \
                and not re.search(r"(?i)interim|acting", pre[-60:]):
            return True
    return False


def _dep_sentence_roles(sents: list[str]) -> tuple[set, list[str]]:
    roles, dep_sents = set(), []
    for s in sents:
        if not _has(DEPART, s):
            continue
        # departure verb about compensation boilerplate ("upon termination without cause")
        if _has(r"(in the event of|upon (a |his |her )?(termination|separation)|"
                r"if (his|her|the executive's) employment is terminated|severance|"
                r"change (in|of) control|good reason)", s) and not _has(
                r"(resigned|has resigned|will resign|tendered|retire|passed away|stepped down|step down)", s):
            continue
        if _has(r"previously\s+(disclosed|reported|announced)|as\s+disclosed\s+in", s):
            continue
        r = set()
        for role, pat in (("CEO", CEO), ("CFO", CFO)):
            if _title_departs(s, pat):
                r.add(role)
        if r:
            roles |= r
            dep_sents.append(s)
    return roles, dep_sents


MONTHS = "january|february|march|april|may|june|july|august|september|october|november|december"
DATE_RE = re.compile(rf"(?i)\b({MONTHS})\s+(\d{{1,2}}),?\s+(\d{{4}})")


def _effective_dates(sents: list[str]) -> list[datetime]:
    out = []
    for s in sents:
        for m in re.finditer(rf"(?i)effective\s+(?:as\s+of\s+|on\s+|upon\s+)?(?:the\s+close\s+of\s+business\s+on\s+)?({MONTHS})\s+(\d{{1,2}}),?\s+(\d{{4}})", s):
            try:
                out.append(datetime.strptime(f"{m.group(1)} {m.group(2)} {m.group(3)}", "%B %d %Y"))
            except ValueError:
                pass
    return out


def classify_text(sec: str, ex99: str, items: list[str], accepted: datetime | None) -> dict:
    sents = sentences(sec)
    roles, dep = _dep_sentence_roles(sents)
    if not roles:  # fall back on the press release (some 5.02 sections only cross-refer)
        ex_sents = sentences(ex99[:6000])
        roles, dep = _dep_sentence_roles(ex_sents)
    dep_txt = " ".join(dep)
    alltxt = sec + "\n" + ex99[:6000]

    role = "CEO" if "CEO" in roles else ("CFO" if "CFO" in roles else "other")

    eff_imm = _has(r"effective\s+(immediately|as\s+of\s+the\s+date\s+hereof|today)|with\s+immediate\s+effect", dep_txt) or (
        _has(r"effective\s+immediately", sec) and bool(dep))
    no_dis = _has(r"not\s+(the\s+)?(a\s+)?result\s+of\s+any\s+disagreement|no\s+disagreement|not\s+due\s+to\s+any\s+disagreement|not\s+related\s+to\s+any\s+disagreement|not\s+because\s+of\s+any\s+disagreement", alltxt)
    interim = _has(rf"interim\s+{CEO}|interim\s+{CFO}|{CEO}\s+on\s+an\s+interim\s+basis|{CFO}\s+on\s+an\s+interim\s+basis|acting\s+{CEO}|acting\s+{CFO}|interim\s+(president|principal)", alltxt)
    perm_successor = False
    for s in sentences(alltxt):
        if _has(APPOINT, s) and (_has(CEO, s) or _has(CFO, s)) and not _has(r"interim|acting|on\s+an\s+interim", s):
            perm_successor = True
            break
    if _has(r"\b(will\s+succeed|to\s+succeed|succeeding|as\s+(his|her)\s+successor|successor\s+to)\b", alltxt) and not _has(r"search\s+for\s+(a\s+)?(permanent\s+)?successor", alltxt):
        perm_successor = True
    succ = perm_successor or interim

    no_resign_words = not _has(r"resign|retire|step(?:ped|ping|s)?\s+down", dep_txt)
    death = _has(r"passed\s+away|\bdeath\b|\bdied\b|untimely|health\s+reasons|health[- ]related|medical\s+(leave|condition|reasons)|illness|personal\s+health", dep_txt or alltxt[:3000])
    term = _has(
        r"(board|company)\s+(of\s+directors\s+)?(has\s+|had\s+)?(voted\s+to\s+)?(terminated|removed|dismissed)|"
        r"(was|were|has\s+been|had\s+been)\s+(terminated|removed|dismissed)|"
        r"terminat\w*\s+(the\s+)?(employment|services)\s+of|"
        r"(?<!without\s)(?<!other\s than\s)(?<!not\s)\bfor\s+cause\b|"
        r"terminated\s+(his|her)\s+employment|relieved\s+of\s+(his|her)\s+duties|"
        r"termination\s+by\s+the\s+company", dep_txt) or (bool(dep) and no_resign_words and _has(
        r"qualifying\s+termination|termination\s+(by\s+the\s+company\s+)?without\s+cause|terminated\s+without\s+cause|"
        r"termination\s+of\s+\w+\.?\s*\w*'s\s+employment", sec))
    retire = _has(r"retire|retirement", dep_txt)
    resign = _has(r"resign|step(?:ped|ping|s)?\s+down|depart|leave\s+the\s+company|will\s+leave|separat|cease|no\s+longer\s+serv|transition", dep_txt)
    investig = _has(r"investigat|restat|misconduct|violation\s+of\s+(the\s+)?(company's\s+)?(code|polic)|"
                    r"special\s+committee|audit\s+committee\s+review|whistleblow|inappropriate|"
                    r"irregularit|non-?reliance", alltxt)

    future = False
    if accepted is not None:
        eds = _effective_dates(dep)
        acc0 = accepted.replace(tzinfo=None)
        if eds and max(eds) > acc0 + timedelta(days=30):
            future = True
        # effective on/before the acceptance date counts as immediate
        if eds and max(eds) <= acc0 + timedelta(days=1):
            eff_imm = True
        # past-tense departure with no future effective date and no future-tense plan
        if (not eds or max(eds) <= acc0 + timedelta(days=1)) and _has(
                r"\b(resigned|stepped\s+down|was\s+terminated|was\s+removed|departed)\b", dep_txt) and not _has(
                r"will\s+(resign|retire|step|remain|continue|serve)|intends?\s+to|plans?\s+to|effective\s+(upon|as\s+of\s+the\s+(earlier|later))", dep_txt):
            eff_imm = True

    body = re.sub(r"(?is)^.{0,40}?item\s*5\.02.{0,260}?officers\.?", "", sec.strip())[:700]
    prev_disc = _has(r"(as|was|were|been)\s+previously\s+(disclosed|announced|reported)|previously\s+(disclosed|announced|reported)\s+(departure|retirement|resignation|transition|plan)", body)
    if not dep or prev_disc:
        typ = "appointment_only" if (succ or _has(APPOINT, sec)) else "none"
    elif death:
        typ = "death_health"
    elif term:
        typ = "termination"
    elif retire and not eff_imm:
        typ = "planned"
    elif (perm_successor and not eff_imm) or (future and not interim):
        typ = "planned"
    elif resign or retire:
        typ = "abrupt_resignation"
    elif interim:
        typ = "interim_only"
    else:
        typ = "abrupt_resignation"

    its = set(items)
    ma_words = _has(r"merger\s+agreement|agreement\s+and\s+plan\s+of\s+merger|acquisition\s+of\s+the\s+company|"
                    r"completion\s+of\s+the\s+merger|consummation\s+of\s+the\s+merger|business\s+combination", sec[:4000] + ex99[:2000])
    return {
        "role": role,
        "type": typ,
        "eff_immediately": bool(eff_imm),
        "no_disagreement": bool(no_dis),
        "successor_named": bool(perm_successor),
        "interim_named": bool(interim),
        "future_effective": bool(future),
        "retire_lang": bool(retire),
        "confound_202": "2.02" in its,
        "confound_402": "4.02" in its,
        "confound_101": "1.01" in its,
        "confound_ma": bool("2.01" in its or "5.01" in its or ("1.01" in its and ma_words) or ma_words),
        "investigation": bool(investig),
        "n_dep_sents": len(dep),
        "prev_disclosed": bool(prev_disc),
    }


def process_one(row) -> dict | None:
    raw = httpcache.cache_path(txt_url(row.cik, row.adsh))
    if not raw.exists():
        return None
    sub = parse_submission(raw.read_bytes())
    if not sub["accepted"]:
        return None
    acc = datetime.strptime(sub["accepted"], "%Y%m%d%H%M%S")
    main = next((d["text"] for d in sub["docs"] if d["type"].startswith("8-K")), "")
    ex = [d for d in sub["docs"] if d["type"].startswith("EX-99")]
    ex99 = ex[0]["text"] if ex else ""
    sec = extract_502(main)
    items = row.items.split(",")
    out = classify_text(sec, ex99, items, acc)
    out.update({"adsh": row.adsh, "cik": row.cik, "ticker": row.ticker, "company": row.company,
                "accepted_et": acc, "items": row.items, "file_date": row.file_date,
                "has_ex99": bool(ex99), "sec_len": len(sec)})
    return out | {"_sec": sec[:5000], "_ex99": ex99[:3000]}


def main() -> None:
    samp = pd.read_parquet(OUT / "sample_candidates.parquet")
    rows, texts = [], []
    for r in samp.itertuples():
        o = process_one(r)
        if o is None:
            continue
        texts.append({"adsh": o["adsh"], "sec502": o.pop("_sec"), "ex99": o.pop("_ex99")})
        rows.append(o)
    df = pd.DataFrame(rows)
    pd.DataFrame(texts).to_parquet(OUT / "texts.parquet")
    df.to_parquet(OUT / "classified_raw.parquet")
    from event_study import session_of  # exchange-calendar session split
    df["session"] = [session_of(a.to_pydatetime())[0] for a in pd.to_datetime(df["accepted_et"])]
    df["is_departure"] = df["role"].isin(["CEO", "CFO"]) & df["type"].isin(
        ["abrupt_resignation", "termination", "planned", "death_health"])
    cols = ["adsh", "cik", "ticker", "company", "accepted_et", "session", "role", "type", "is_departure",
            "eff_immediately", "no_disagreement", "successor_named", "interim_named", "future_effective",
            "retire_lang", "prev_disclosed", "confound_202", "confound_402", "confound_101", "confound_ma",
            "investigation", "items", "file_date", "has_ex99"]
    df[cols].to_parquet(HERE / "sample.parquet")
    print(len(df), "classified;", int(df["is_departure"].sum()), "CEO/CFO departures")
    print(pd.crosstab(df["type"], df["role"]))


def export_label_set(n_dev: int = 50, n_rand: int = 70, n_strat: int = 84, seed: int = 7) -> None:
    """Write hand-labelling packets WITHOUT classifier output (blind) or returns.

    dev  : n_dev simple-random filings (may be used to refine rules)
    test : n_rand simple-random + n_strat stratified by predicted type (never tuned on)
    """
    df = pd.read_parquet(OUT / "classified_raw.parquet")
    tx = pd.read_parquet(OUT / "texts.parquet").set_index("adsh")
    rng = np.random.default_rng(seed)
    df = df.assign(u=rng.random(len(df))).sort_values("u")
    dev = df.head(n_dev)
    rest = df.iloc[n_dev:]
    rand = rest.head(n_rand)
    rest2 = rest.iloc[n_rand:]
    per = max(1, n_strat // rest2["type"].nunique())
    strat = rest2.groupby("type").head(per)
    sets = [("dev", dev), ("test_random", rand), ("test_strat", strat)]
    meta = []
    lid = 0
    for name, d in sets:
        lines = []
        for r in d.itertuples():
            lid += 1
            meta.append({"label_id": lid, "set": name, "adsh": r.adsh})
            t = tx.loc[r.adsh]
            lines.append(f"\n\n========== LABEL_ID {lid} | adsh {r.adsh} | {r.company} | "
                         f"8-K items {r.items} | accepted {r.accepted_et} ==========\n"
                         f"--- ITEM 5.02 SECTION ---\n{t.sec502[:2500]}\n"
                         f"--- EX-99 (first 700 chars) ---\n{(t.ex99 or '')[:700]}")
        (HERE / "labeling" / f"packet_{name}.txt").parent.mkdir(exist_ok=True)
        (HERE / "labeling" / f"packet_{name}.txt").write_text("".join(lines))
    pd.DataFrame(meta).to_csv(HERE / "labeling" / "label_ids.csv", index=False)
    print({k: len(v) for k, v in sets})


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "labelset":
        export_label_set()
    else:
        main()

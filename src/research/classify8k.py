"""Deterministic 8-K text classifiers (PREREG_8K §3). Text only: no price, return or
bar data is used here. Market cap for the buyback size uses the prior raw close and
point-in-time XBRL shares (§3.2), passed in by the caller.

Departures (§3.1): ``classify_departure`` on the Item 5.02 section of the primary
document plus the EX-99 exhibits. Buybacks (§3.2): ``classify_buyback`` on the
primary document plus the EX-99 exhibits. Earnings confound (§3.3):
``earnings_confound``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, timedelta

import numpy as np
import pandas as pd

from src.common.insider_roles import CEO_RE, CFO_RE
from src.research import text8k as T

# ============================================================================ common
_MONTHS = {
    m: i + 1
    for i, m in enumerate(
        (
            "january",
            "february",
            "march",
            "april",
            "may",
            "june",
            "july",
            "august",
            "september",
            "october",
            "november",
            "december",
        )
    )
}
_MON_ABBR = {k[:3]: v for k, v in _MONTHS.items()}
_MON_ABBR["sept"] = 9
_MONTH_RX = (
    r"(?:january|february|march|april|may|june|july|august|september|october|"
    r"november|december|jan|feb|mar|apr|jun|jul|aug|sept|sep|oct|nov|dec)\.?"
)
DATE_RE = re.compile(
    r"\b(?P<mon>" + _MONTH_RX + r")\s+(?P<day>\d{1,2})(?:st|nd|rd|th)?,?\s+"
    r"(?P<year>(?:19|20)\d{2})\b|\b(?P<m2>\d{1,2})/(?P<d2>\d{1,2})/(?P<y2>(?:19|20)\d{2})\b",
    re.I,
)
MONTH_YEAR_RE = re.compile(
    r"\b(?P<mon>" + _MONTH_RX + r")\s+(?:of\s+)?(?P<year>(?:19|20)\d{2})\b", re.I
)
END_OF_YEAR_RE = re.compile(
    r"\b(?:end|close)\s+of\s+(?:(?:the\s+)?(?:calendar\s+)?(?P<year>(?:19|20)\d{2})|"
    r"(?:the|this)\s+(?:calendar\s+)?year)\b",
    re.I,
)


def _month(s: str) -> int:
    s = s.lower().rstrip(".")
    return _MONTHS.get(s) or _MON_ABBR.get(s[:4]) or _MON_ABBR.get(s[:3], 0)


def find_dates(s: str) -> list[tuple[int, date]]:
    """[(offset, date)] of full dates ("March 1, 2025", "3/1/2025") in ``s``."""
    out = []
    for m in DATE_RE.finditer(s):
        try:
            if m.group("mon"):
                d = date(
                    int(m.group("year")), _month(m.group("mon")), int(m.group("day"))
                )
            else:
                d = date(int(m.group("y2")), int(m.group("m2")), int(m.group("d2")))
        except ValueError:
            continue
        out.append((m.start(), d))
    return out


# ============================================================================ roles
_FORMER = re.compile(
    r"(?i:former|formerly|ex-|then-|prior|previous|previously|past|retired)\s*"
    r"(?i:the\s+|a\s+)?"
    r"(?:[A-Z][\w-]*,?\s+(?:and\s+)?){0,5}$"
)
_INTERIM = re.compile(r"\b(?:interim|acting|temporary)\b", re.I)
_PRINCIPAL_OFFICE = re.compile(r"principal\s+executive\s+offices?", re.I)
_INTERNAL_OF = re.compile(
    r"^\s*(?:of|at|for)\s+(?:the\s+)?(?:company|bank|registrant|corporation|"
    r"partnership|trust|general\s+partner|holding|parent|issuer|reit|fund|"
    r"operating\s+partnership|manager|our|its|us\b)",
    re.I,
)
_OF = re.compile(
    r"^\s*(?:,?\s*(?:and|&)\s+(?:[\w-]+\s+){1,3})?(?:of|at)\s+(?P<rest>.*)", re.S
)
_SUBSIDIARY = re.compile(
    r"(?:the\s+|our\s+|its\s+|the\s+company's\s+|a\s+)?(?:\w+\s+){0,2}?"
    r"(?:wholly[-\s]owned\s+)?(?:operating\s+)?(?:subsidiar(?:y|ies)|divisions?|"
    r"segments?|business\s+units?|business\s+segments?|affiliates?)\b",
    re.I,
)
_ORG_PHRASE = re.compile(
    r"^(?:[a-z][\w-]*\s+){0,2}(?:The\s+)?(?P<org>(?:[A-Z][\w&'.-]*(?:\s+|$)){1,6})"
)
_STOP_NAME = {
    "inc",
    "corp",
    "corporation",
    "company",
    "co",
    "the",
    "group",
    "holdings",
    "holding",
    "ltd",
    "llc",
    "plc",
    "lp",
    "l.p",
    "incorporated",
    "trust",
    "bancorp",
    "international",
    "&",
    "and",
}


def registrant_tokens(name: str | None) -> set[str]:
    if not name:
        return set()
    toks = re.findall(r"[a-z0-9]+", name.lower())
    out = {t for t in toks if t not in _STOP_NAME and len(t) > 1}
    initials = "".join(t[0] for t in toks if t not in ("the", "and"))
    if out and len(initials) >= 2:
        out.add("#" + initials)  # acronym marker ("PSC" for Progress Software Corp)
    return out


_TITLE_WORDS = {
    "president",
    "chairman",
    "chair",
    "chairwoman",
    "chairperson",
    "executive",
    "senior",
    "vice",
    "co",
    "interim",
    "acting",
    "chief",
    "current",
    "currently",
    "former",
    "new",
    "group",
    "global",
    "corporate",
    "our",
    "its",
    "the",
    "and",
    "company",
    "company's",
    "board",
    "founder",
    "director",
    "deputy",
    "evp",
    "svp",
    "as",
    "of",
    "s",
    "announces",
    "announced",
    "names",
    "named",
    "appoints",
    "appointed",
    "elects",
    "elected",
    "promotes",
    "promoted",
    "welcomes",
    "transition",
    "succession",
    "departure",
    "retirement",
    "resignation",
    "appointment",
    "planned",
    "longtime",
    "outgoing",
    "incoming",
    "permanent",
    "next",
    "mr",
    "ms",
    "mrs",
    "dr",
    "sr",
    "jr",
    "to",
    "a",
    "an",
    "is",
    "will",
}


def _foreign_prefix(before: str, reg_tokens: set[str]) -> bool:
    """True if the title is directly preceded by another organisation's name
    ("AXIS A&H CEO Chris DiSipio" for registrant AXIS Capital Holdings)."""
    m = re.search(r"((?:[A-Z][\w&'.-]*\s+){1,4})$", before)
    if not m or not reg_tokens:
        return False
    toks = [t.lower() for t in re.findall(r"[A-Za-z0-9]+", m.group(1))]
    toks = [t for t in toks if t not in _TITLE_WORDS and t not in _STOP_NAME]
    if not toks:
        return False
    return not set(toks) <= reg_tokens


def _is_foreign(after: str, reg_tokens: set[str]) -> bool:
    """True if a title is followed by "of/at <an organisation other than the
    registrant>" ("CFO of Macy's", "CEO and Founder of Accompany", "CEO of Jones
    Lang LaSalle Technologies" for registrant Jones Lang LaSalle Inc)."""
    m = _OF.match(after)
    if m and _SUBSIDIARY.match(m.group("rest")):
        return True
    if not m or _INTERNAL_OF.match("of " + m.group("rest")):
        return False
    om = _ORG_PHRASE.match(m.group("rest"))
    if not om or not reg_tokens:
        return False
    words = re.findall(r"[A-Za-z0-9]+", om.group("org"))
    toks = {w.lower() for w in words} - _STOP_NAME
    toks = {t for t in toks if len(t) > 1}
    if not toks:
        return False
    if len(words) == 1 and words[0].isupper() and len(words[0]) <= 6:
        ini = next((t[1:] for t in reg_tokens if t.startswith("#")), "")
        if ini.startswith(words[0].lower()):
            return False
    return not toks <= reg_tokens


@dataclass(frozen=True)
class RoleMention:
    start: int
    end: int
    role: str  # "CEO" | "CFO"
    interim: bool


def role_mentions(s: str, reg_tokens: set[str] = frozenset()) -> list[RoleMention]:
    """CEO/CFO mentions in ``s`` that name a current officer of the registrant
    (insider_roles regexes; drops "principal executive offices", "former CEO",
    "CEO of <another company>")."""
    out = []
    for role, rx in (("CEO", CEO_RE), ("CFO", CFO_RE)):
        for m in rx.finditer(s):
            if role == "CEO" and _PRINCIPAL_OFFICE.match(s, m.start()):
                continue
            # extend "chief executive" -> "chief executive officer"
            end = m.end()
            mm = re.match(r"\s+officer", s[end:], re.I)
            if mm:
                end += mm.end()
            before = s[max(0, m.start() - 70) : m.start()]
            if _FORMER.search(before):
                continue
            if _is_foreign(s[end : end + 120], reg_tokens):
                continue
            if _foreign_prefix(s[max(0, m.start() - 60) : m.start()], reg_tokens):
                continue
            if re.match(r"\s*[-–—]\s*[A-Z]", s[end : end + 6]):
                continue  # "Chief Executive Officer - Family Care" (a segment)
            # interim/acting within the same title phrase (back to the last comma)
            seg = s[max(0, m.start() - 45) : m.start()]
            seg = re.split(r"[,;()]|\bwho\b|\band\s+(?:the|as)\b", seg)[-1]
            tail = s[end : end + 40]
            interim = bool(_INTERIM.search(seg)) or bool(
                re.match(r"\s*(?:,\s*)?(?:on\s+an\s+)?(?:interim|acting)\b", tail, re.I)
            )
            out.append(RoleMention(m.start(), end, role, interim))
    out.sort(key=lambda r: r.start)
    # "Interim Chief Financial Officer, Principal Financial Officer and Principal
    # Accounting Officer": a title list inherits "interim" from its first title
    for k in range(1, len(out)):
        gap = s[out[k - 1].end : out[k].start]
        if out[k - 1].interim and re.fullmatch(
            r"[\s,&/()\"]*(?:and\s+)?(?:[A-Z][\w-]*\s*,?\s*(?:and\s+)?){0,4}", gap
        ):
            out[k] = RoleMention(out[k].start, out[k].end, out[k].role, True)
    return out


def _roles_in(mentions: list[RoleMention], a: int, b: int) -> list[RoleMention]:
    return [r for r in mentions if r.start >= a and r.end <= b]


def role_label(roles: set[str]) -> str | None:
    if not roles:
        return None
    if roles >= {"CEO", "CFO"}:
        return "CEO+CFO"
    return next(iter(roles))


# ============================================================================ departures
# departure terms (§3.1). Verb forms take the subject before them; noun forms
# ("resignation of X", "X's retirement") take the person after "of" / the possessor.
_DEP = re.compile(
    r"\b(?:"
    r"(?P<noun>resignation|retirement|departure|termination|separation|removal|death)"
    r"|(?P<verb>resign(?:s|ed|ing)?|retir(?:e|es|ed|ing)|step(?:s|ped|ping)?\s+down|"
    r"depart(?:s|ed|ing)?|leav(?:e|es|ing)|left|terminat(?:e|es|ed|ing)|"
    r"separat(?:e|es|ed|ing)|cease(?:s|d)?\s+to\s+(?:serve|be)|ceasing\s+to\s+(?:serve|be)|"
    r"will\s+not\s+continue|(?:no|not)\s+longer\s+(?:serve|serving|be\s+employed|"
    r"be\s+(?:the|our|its|an?|chief|ceo|cfo)\b)|"
    r"remov(?:e|es|ed|ing)|passed\s+away|died)"
    r")\b",
    re.I,
)
_DEP_BAD_AFTER = re.compile(
    r"^(?:\s+of\s+absence|\s+(?:plans?|benefits?|savings|eligib\w*|accounts?|programs?|"
    r"income|age|arrangements?|contributions?|policy|policies)\b|"
    r"\s+[A-Z][a-z]+\s+(?:Date|Agreement)\b|\s+(?:Date|Agreement|Letter|Plan)\b)"
)
_DEP_BAD_BEFORE = re.compile(
    r"(?:\b(?:not|never|no\s+plans?\s+to|no\s+intention\s+(?:of|to)|without)\s+(?:\w+\s+){0,2}$|"
    r"\b(?:may|might|can|could|would|shall|should)\s+(?:\w+\s+){0,2}$|"
    r"\bsince\s+$|\b(?:supplemental|executive|deferred|early|normal)\s+$|"
    r"\bin\s+the\s+event\s+of\s+(?:\w+\s+){0,3}$|\bupon\s+(?:a|any|his|her)\s+$)",
    re.I,
)
_TERM_CTX = re.compile(
    r"employment|services?\b|\bas\b|without\s+cause|for\s+cause|\bmr\.|\bms\.|\bmrs\.|"
    r"\bdr\.|\bhim\b|\bher\b|\bhis\b",
    re.I,
)
_LEAVE_CTX = re.compile(
    r"^\s+(?:the\s+(?:company|bank|firm|corporation)|(?:his|her|their|the)\s+"
    r"(?:position|role|employment|post|office)s?|as\b|to\s+pursue|to\s+join|to\s+become|"
    r"effective|on\s+|at\s+the\s+end)",
    re.I,
)
_REMOVE_CTX = re.compile(r"^\s+(?:\S+\s+){0,4}?(?:as|from)\b", re.I)
_DEATH_CTX = re.compile(r"or\s+disab|or\s+incapac", re.I)

_APPOINT = re.compile(
    r"\b(?:appoint(?:s|ed|ing|ment)?|nam(?:e|es|ed|ing)|elect(?:s|ed|ing|ion)?|"
    r"promot(?:e|es|ed|ing|ion)|hir(?:e|es|ed|ing)|designat(?:e|es|ed|ing|ion)|"
    r"select(?:s|ed|ing)?|succe(?:ed|eds|eded|eding|ssor)|replac(?:e|es|ed|ing|ement)|"
    r"assum(?:e|es|ed|ing)|join(?:s|ed|ing)?)\b",
    re.I,
)
_CUT_AFTER = re.compile(
    r"[;]|\bbut\b|\bwhile\b|\bwhereas\b|\bwill\s+(?:continue|remain)|"
    r"\bcontinu(?:e|es|ing)\s+to\s+serve|\bremain(?:s|ing)?\b|\bfollowing\b|"
    r"\bin\s+connection\s+with\b|\bupon\b|\buntil\b|\bgiven\b|\bdue\s+to\b|"
    r"\bas\s+(?:he|she|they)\b|\bto\s+(?:become|join|serve|pursue|accept|take|lead)\b|"
    r"\bin\s+order\s+to\b|,?\s+at\s+which\s+time\b|,\s+whereupon\b|,\s+after\s+which\b|"
    + _APPOINT.pattern,
    re.I,
)
_OBJ_AS = re.compile(
    r"^\s*,?\s*(?:(?:(?:from|of)\s+)?(?:all\s+)?(?:(?:his|her|their|the|its)\s+)?"
    r"(?:company's\s+)?(?:positions?|roles?|offices?|posts?|duties|employment)\s+"
    r"(?:of|as|with\s+the\s+company\s+as)\s+|as\s+)",
    re.I,
)
_OBJ_BOARD = re.compile(
    r"^\s*,?\s*(?:from\s+(?:the\s+|its\s+|our\s+|the\s+company's\s+)?"
    r"(?:[A-Z][\w&'.-]*\s+){0,3}(?:'s\s+)?board|"
    r"as\s+(?:a\s+)?(?:member\s+of\s+the\s+board|director|independent\s+director|"
    r"non-executive|chair(?:man|woman|person)?\b|lead\s+director))",
    re.I,
)
_CUT_BEFORE = re.compile(
    r";|,\s+and\s|\bbut\b|\bwhile\b|\"|\b(?:said|says|added|adds|stated|states|"
    r"commented|comments|noted|notes|remarked)\b",
    re.I,
)
_OBJ_NOUN = re.compile(r"^\s*(?:of|as)\b", re.I)
# end of a title phrase: "as President, Chief Executive Officer and a director of X,
# effective ..." ends at "effective" / a comma followed by a non-title word
_TITLE_END = re.compile(
    r"\beffective\b|\bat\s+which\b|\bwhen\b|\bafter\b|\bbefore\b|\bto\s+\w+|"
    r",\s+(?!and\b|chief\b|principal\b|president\b|executive\b|senior\b|vice\b|"
    r"treasurer\b|secretary\b|director\b|chair\w*\b|co-|global\b|group\b|corporate\b|"
    r"[A-Z][\w&'.-]*\s*(?:,|and\b|of\b|$)|interim\b|acting\b|as\b|a\s+member\b)",
    re.I,
)
_AND_ROLE = re.compile(
    r"\b(?:and|as\s+well\s+as)\s+(?:(?:from\s+)?(?:his|her|the|its)\s+(?:positions?|roles?|"
    r"offices?)\s+(?:of|as)\s+|as\s+)",
    re.I,
)

_NAME = re.compile(
    r"\b(?:(?:Mr|Ms|Mrs|Dr)\.\s+(?P<s1>[A-Z][A-Za-z'\-]+)|"
    r"(?P<first>[A-Z][a-z]+(?:\s+[A-Z]\.)?(?:\s+[A-Z][a-z]+)?)\s+"
    r"(?P<s2>[A-Z][A-Za-z'\-]{2,})(?:,?\s+(?:Jr|Sr|III|II|IV)\.?)?)"
)
_NOT_SURNAME = {
    "Officer",
    "Officers",
    "Board",
    "Directors",
    "Director",
    "Company",
    "Chief",
    "Executive",
    "Financial",
    "President",
    "Vice",
    "Chairman",
    "Item",
    "Exhibit",
    "Inc",
    "Corporation",
    "Agreement",
    "Committee",
    "Report",
    "Form",
    "Current",
    "Securities",
    "Exchange",
    "Commission",
    "Act",
    "Plan",
    "Date",
    "Group",
    "Holdings",
    "Senior",
    "Interim",
    "Acting",
}


def _surnames(s: str) -> list[str]:
    out = []
    for m in _NAME.finditer(s):
        sn = m.group("s1") or m.group("s2")
        if sn and sn not in _NOT_SURNAME:
            out.append(sn)
    return out


def name_role_map(text: str, reg_tokens: set[str]) -> dict[str, tuple[str, bool]]:
    """{surname: (role, interim)} from appositives ("John Doe, the Company's Chief
    Financial Officer", "Chief Executive Officer John Doe"); assigned roles
    ("appointed X as CFO") are not current roles and are skipped."""
    out: dict[str, tuple[str, bool]] = {}
    for sent in T.sentences(text):
        ments = role_mentions(sent, reg_tokens)
        for r in ments:
            before = sent[max(0, r.start - 140) : r.start]
            # assigned role? (appointment verb + "as"/"to" right before the title)
            if re.search(
                r"(?:appoint\w*|nam\w*|elect\w*|promot\w*|hir\w*|designat\w*|"
                r"succe\w*|serve|serving|become|assume\w*|join\w*)\s+(?:\S+\s+){0,6}?"
                r"(?:as|to)\s+(?:the\s+)?(?:company's\s+|its\s+|our\s+)?"
                r"(?:new\s+|next\s+|permanent\s+|interim\s+|acting\s+)?"
                r"(?:[A-Z][\w,&-]*\s+){0,6}$",
                before,
                re.I,
            ):
                continue
            m = re.search(
                r"(?P<name>(?:(?:Mr|Ms|Mrs|Dr)\.\s+)?[A-Z][A-Za-z'.\-]+(?:\s+[A-Z][A-Za-z'.\-]+){0,3}"
                r"(?:,?\s+(?:Jr|Sr|III|II|IV)\.?)?)\s*,\s*(?:age\s+\d+,\s*)?"
                r"(?i:the\s+company's\s+|our\s+|its\s+|the\s+)?(?i:current\s+)?"
                r"(?:[A-Z][\w&'-]*,?\s+(?:and\s+)?){0,8}$",
                before,
            )
            if m:
                sn = _surnames(m.group("name"))
                if sn:
                    out.setdefault(sn[-1], (r.role, r.interim))
                    continue
            m2 = _NAME.match(sent, r.end + 1) if r.end + 1 < len(sent) else None
            if m2 and sent[r.end : r.end + 1] == " ":
                sn = _surnames(m2.group(0))
                if sn:
                    out.setdefault(sn[-1], (r.role, r.interim))
    # a surname shared by two people ("Malcolm Morris", "Stewart Morris") is unusable
    firsts: dict[str, set[str]] = {}
    for m in _NAME.finditer(text):
        if m.group("s2") and m.group("first"):
            firsts.setdefault(m.group("s2"), set()).add(m.group("first").split()[0])
    return {k: v for k, v in out.items() if len(firsts.get(k, ())) <= 1}


@dataclass
class DepHit:
    sentence: str
    roles: set[str]
    interim: bool
    source: str  # "primary" | "ex99"


def _dep_term_ok(sent: str, m: re.Match) -> bool:
    word = m.group(0).lower()
    after = sent[m.end() : m.end() + 60]
    before = sent[max(0, m.start() - 40) : m.start()]
    if _DEP_BAD_AFTER.match(after) or _DEP_BAD_BEFORE.search(before):
        return False
    if word.startswith("terminat"):
        ctx = sent[max(0, m.start() - 30) : m.end() + 50]
        if not _TERM_CTX.search(ctx):
            return False
        if re.match(
            r"\s+of\s+(?:the|this|that|such|any)\s+(?!employment)", after, re.I
        ):
            return False
    if word.startswith(("leav", "left")):
        if not _LEAVE_CTX.match(after):
            return False
    if word.startswith("remov"):
        if not _REMOVE_CTX.match(after):
            return False
    if word.startswith("separat"):
        if word == "separation":
            if not re.match(r"\s+(?:of|from)\b", after, re.I):
                return False
        elif not re.match(r"\s+(?:\S+\s+){0,3}?from\b", after, re.I):
            return False
    if word == "death":
        if _DEATH_CTX.match(after.lstrip()) or not re.search(
            r"(?:his|her|the|untimely|sudden|unexpected)\s+$", before, re.I
        ):
            return False
    return True


_HYPOTHETICAL = re.compile(
    r"\bmeans\b|\bshall\s+mean|\bis\s+defined\b|\bin\s+the\s+event\b|"
    r"\bat\s+any\s+time\b|\bif\s+(?:the\s+)?(?:company|executive|employment|he|she|"
    r"mr|ms|mrs|dr|his|her|such|any)\b|\bupon\s+(?:a|any)\s+|\bin\s+the\s+case\s+of\b|"
    r"\bprovided\s+that\b|\bwhether\s+or\s+not\b|\bunless\b|\bgood\s+reason\b|"
    r"\bfor\s+any\s+reason\b|\bprovides?\s+(?:for|that)\b|\bagrees?\s+to\b|"
    r"\b(?:entitled|eligible)\s+(?:to|for)\b|\bshall\b|"
    r"\b(?:retirement|death|disability|termination|resignation)\s*,?\s+or\s+(?:the\s+)?"
    r"(?:\w+\s+){0,2}(?:retirement|death|disability|termination|resignation)\b",
    re.I,
)


def _old_event(sent: str, acc_date: date) -> bool:
    """Every date in the sentence (full, month-year, "in <year>") lies > 180 days
    before the filing: a biography or history line, not this filing's event."""
    ds = [d for _, d in find_dates(sent)]
    for m in MONTH_YEAR_RE.finditer(sent):
        mo = _month(m.group("mon"))
        if mo:
            y = int(m.group("year"))
            ds.append(date(y + mo // 12, mo % 12 + 1, 1) - timedelta(days=1))
    for y in re.findall(r"\b(?:in|since|until|of)\s+((?:19|20)\d{2})\b", sent):
        ds.append(date(int(y), 12, 31))
    return bool(ds) and max(ds) < acc_date - timedelta(days=180)


def board_leavers(text: str) -> set[str]:
    """Surnames of people whose departure sentence names the board as the object
    ("resigned his position as a member of the Board")."""
    out: set[str] = set()
    for sent in T.sentences(text):
        for m in _DEP.finditer(sent):
            after = sent[m.end() : m.end() + 80]
            if m.group("verb") and _OBJ_BOARD.match(after):
                out.update(_surnames(sent[: m.start()][-120:]))
            elif m.group("noun") and re.match(
                r"\s+(?:from|as)\s+(?:a\s+)?(?:the\s+)?(?:board|director|member)",
                after,
                re.I,
            ):
                out.update(_surnames(sent[: m.start()][-60:]))
    return out


def departure_hits(
    text: str,
    source: str,
    reg_tokens: set[str],
    names: dict[str, tuple[str, bool]],
    board_only: set[str] = frozenset(),
    acc_date: date | None = None,
) -> list[DepHit]:
    """Sentences in ``text`` that link a departure term to a current CEO/CFO.
    Name-based links skip people whose own departure is from the board only."""
    names = {k: v for k, v in names.items() if k not in board_only}
    hits = []
    for sent in T.sentences(text):
        if not _DEP.search(sent) or _HYPOTHETICAL.search(sent):
            continue
        if acc_date is not None and _old_event(sent, acc_date):
            continue
        ments = role_mentions(sent, reg_tokens)
        linked: list[RoleMention] = []
        name_roles: list[tuple[str, bool]] = []
        for m in _DEP.finditer(sent):
            if not _dep_term_ok(sent, m):
                continue
            is_noun = m.group("noun") is not None
            # ---- after window: the object of the departure ("as CEO", "of X, CFO")
            aw_end = min(len(sent), m.end() + 170)
            cut = _CUT_AFTER.search(sent, m.end(), aw_end)
            if cut and cut.start() > m.end():
                aw_end = cut.start()
            after = sent[m.end() : aw_end]
            obj_roles = _roles_in(ments, m.end(), aw_end)
            explicit = bool(_OBJ_AS.match(after)) or bool(_OBJ_BOARD.match(after))
            if is_noun:
                if _OBJ_NOUN.match(after) and obj_roles:
                    linked += obj_roles
                    continue
                # possessor: "Mr. Doe's resignation", "his retirement as CFO"
                if obj_roles and explicit:
                    linked += obj_roles
                    continue
                poss = re.search(
                    r"([A-Z][A-Za-z'\-]+)'s?\s+(?:\w+\s+)?$", sent[: m.start()]
                )
                cand = [poss.group(1)] if poss else []
                if _OBJ_NOUN.match(after):
                    cand += _surnames(after[:80])
                for sn in cand:
                    if sn in names:
                        name_roles.append(names[sn])
                        break
                continue
            # ---- before window: the subject ("John Doe, CFO, will retire")
            bstart = 0
            for rx in (_APPOINT, _CUT_BEFORE):
                for mm in rx.finditer(sent, 0, m.start()):
                    bstart = max(bstart, mm.end())
            subj_roles = _roles_in(ments, bstart, m.start())
            # interim title of the subject itself (no other person named between)
            subj_interim = {
                r.role
                for r in subj_roles
                if r.interim and not _surnames(sent[r.end : m.start()])
            }
            if explicit or (
                obj_roles and re.match(r"^\s*,?\s*(?:from|of)\b", after, re.I)
            ):
                # the object is the title phrase right after the verb
                te = _TITLE_END.search(after)
                if te:
                    obj_roles = [r for r in obj_roles if r.start < m.end() + te.start()]
                if _OBJ_BOARD.match(after):  # "from the Board and as CEO" only
                    obj_roles = [
                        r
                        for r in obj_roles
                        if _AND_ROLE.search(sent[m.end() : r.start])
                    ]
                # "X, Acting CFO, will step down from the CFO role": still interim
                linked += [
                    RoleMention(
                        r.start, r.end, r.role, r.interim or r.role in subj_interim
                    )
                    for r in obj_roles
                ]
                if explicit or obj_roles:
                    continue  # explicit non-role object (board, other title): no link
            if subj_roles:
                linked += subj_roles
                continue
            for sn in reversed(_surnames(sent[bstart : m.start()])):
                if sn in names:
                    name_roles.append(names[sn])
                    break
        roles = {r.role for r in linked} | {r for r, _ in name_roles}
        if not roles:
            continue
        interim_flags = [r.interim for r in linked] + [i for _, i in name_roles]
        hits.append(DepHit(sent, roles, all(interim_flags), source))
    return hits


# ---------------------------------------------------------------- abrupt / planned cues
_C_TERMINATION = re.compile(
    r"\bterminat(?:ed|ion|es|e|ing)\b|\bremov(?:ed|al)\b|\bfor\s+cause\b|\bwithout\s+cause\b",
    re.I,
)
_C_BENEFIT_CTX = re.compile(
    r"treated\s+as|deemed|for\s+(?:the\s+)?purposes?\s+of|qualifying\s+termination|"
    r"in\s+the\s+event|\bif\s+(?:his|her|the)\b|upon\s+(?:a|any)\s+termination|"
    r"would\s+(?:be|have)|eligib\w+|entitled|severance\s+plan|consistent\s+with",
    re.I,
)
_C_DEATH = re.compile(
    r"passed\s+away|\bdied\b|(?:his|her|untimely|sudden|unexpected)\s+death"
    r"(?!\s+or\s+(?:disab|incapac|permanent))|"
    r"death\s+of\s+(?:mr|ms|mrs|dr|our|the|its)\b|health\s+(?:reasons|issues|concerns|"
    r"condition|matters|challenges)|medical\s+(?:reasons|condition|issues|leave)|"
    r"\billness\b|health-related|\bhis\s+health\b|\bher\s+health\b",
    re.I,
)
_C_IMMEDIATE = re.compile(
    r"effective\s+immediately|immediately\s+effective|with\s+immediate\s+effect|"
    r"effective\s+(?:as\s+of\s+)?(?:today|the\s+date\s+(?:hereof|of\s+this)|"
    r"the\s+same\s+day)",
    re.I,
)
_C_PERSONAL = re.compile(
    r"pursue\s+(?:other|another|new)\s+(?:\w+\s+)?(?:opportunit\w+|interests?|"
    r"endeavou?rs?|ventures?|challenges?)|other\s+(?:career|professional|business)\s+"
    r"opportunit\w+|personal\s+(?:and\s+family\s+)?reasons|family\s+reasons|"
    r"family\s+(?:matters|considerations)|spend\s+more\s+time\s+with\s+(?:his|her)\s+family",
    re.I,
)
_C_RETIRE = re.compile(
    r"\bretir(?:e|es|ed|ing|ement)\b(?!\s+(?:plans?|benefits?|savings|eligib|accounts?|programs?|income))",
    re.I,
)
_C_SUCCESSION = re.compile(r"\bsuccession\s+(?:plan|planning|process)", re.I)
_C_ADVISORY = re.compile(
    r"\b(?:advis[oe]r|advisory|consultant|consulting|transition(?:al)?|non-executive|"
    r"special\s+(?:advis[oe]r|assistant)|non-employee)\b",
    re.I,
)
_C_PERIOD = re.compile(
    r"\b(?:through|until|till|for\s+a\s+(?:period|term)\s+of|for\s+(?:a|an|one|two|three|"
    r"four|five|six|nine|twelve|eighteen|\d+)\s+(?:-\s*)?(?:months?|years?|weeks?)|"
    r"transition\s+period)\b",
    re.I,
)
_C_STAY = re.compile(
    r"\b(?:remain|continue|stay|serve|serving|assist|support)\w*\b", re.I
)
_EFFECTIVE_BEFORE = re.compile(
    r"(?:effective|as\s+of|through|until|by|no\s+later\s+than|at\s+the\s+close\s+of\s+"
    r"business\s+on|on\s+or\s+about)\s*(?:as\s+of\s+)?(?:\w+\s+){0,2}$|"
    r"(?:retir\w*|resign\w*|step\w*\s+down|depart\w*|leav\w*|separat\w*|terminat\w*|"
    r"position|role|employment|officer)\s+(?:\w+\s+){0,4}on\s+$",
    re.I,
)
_NO_SUCCESSOR = re.compile(
    r"search\s+for|until\s+(?:a|his|her|the)\s+(?:\w+\s+)?successor|"
    r"(?:intends?|expects?|plans?|will\s+begin|has\s+(?:begun|commenced|initiated)|"
    r"commenced|initiated|conduct\w*|retained|engaged)\s+(?:\w+\s+){0,4}"
    r"(?:to\s+)?(?:identify|appoint|name|find|search|select|hire)|"
    r"(?:a|any)\s+(?:permanent\s+)?successor\s+(?:has\s+been|is)\s+(?:named|appointed)|"
    r"identif\w+\s+(?:a|his|her)\s+(?:permanent\s+)?successor|"
    r"successor\s+is\s+(?:named|appointed|identified|found)",
    re.I,
)
_ASSIGN = re.compile(
    r"\b(?:appoint\w*|nam(?:e|es|ed|ing)|elect(?:s|ed|ing)?|promot\w*|hir(?:e|es|ed|ing)|"
    r"designat\w*|select(?:s|ed|ing)?|succe(?:ed|eds|eded|eding)|assum\w*|"
    r"will\s+(?:serve|become|join|lead)|to\s+(?:serve|become)|"
    r"(?:will|to)\s+be\s+(?:the\s+)?(?:company's\s+)?(?:new|next)|"
    r"serv(?:e|es|ing)\s+as)\b",
    re.I,
)


def _assigned_roles(sent: str, reg_tokens: set[str]) -> list[RoleMention]:
    """Roles given to someone in ``sent`` ("appointed X as CFO", "X will succeed Y as
    CEO", "named X interim CEO")."""
    if not _ASSIGN.search(sent) or _NO_SUCCESSOR.search(sent):
        return []
    out = []
    ments = role_mentions(sent, reg_tokens)
    for a in _ASSIGN.finditer(sent):
        win_end = min(len(sent), a.end() + 160)
        cut = re.compile(r";").search(sent, a.end(), win_end)
        if cut:
            win_end = cut.start()
        for r in _roles_in(ments, a.end(), win_end):
            pre = sent[a.end() : r.start]
            # the assigned title follows "as" / "to the position of" / directly
            if re.search(
                r"(?:\bas|\bto\s+(?:the\s+)?(?:\w+\s+)?(?:position|role|office|post|"
                r"title)s?\s+of|\bto\s+serve\s+as|\bbecome|\bbe|\bassume\s+(?:the\s+)?"
                r"(?:\w+\s+)?(?:role|position|duties|responsibilities)\s+of)\s+"
                r"(?:the\s+)?(?:company's\s+|its\s+|our\s+)?(?:new\s+|next\s+|"
                r"permanent\s+|interim\s+|acting\s+|co-)?(?:[A-Z][\w,&'-]*\s+(?:and\s+)?){0,6}$",
                pre,
                re.I,
            ) or (
                a.group(0).lower().startswith(("nam", "appoint", "elect", "promot"))
                and re.fullmatch(
                    r"\s*(?:(?:Mr|Ms|Mrs|Dr)\.\s+)?(?:[A-Z][\w.'-]*\s+){1,4}(?:,\s*)?"
                    r"(?:(?:as|its|the\s+company's|our)\s+)?(?:new\s+|interim\s+|acting\s+)?"
                    r"(?:[A-Z][\w,&'-]*\s+(?:and\s+)?){0,6}",
                    pre,
                )
            ):
                out.append(r)
    return out


def _effective_days(sents: list[str], acc_date: date) -> list[int]:
    """Days from acceptance to the stated effective/exit dates in ``sents``
    (dates introduced by "effective", "as of", "through", "on", ...; a leading
    "On <date>," announcement date is skipped)."""
    out = []
    for s in sents:
        for pos, d in find_dates(s):
            if pos < 4 and re.match(r"\s*on\b", s, re.I):
                continue
            if re.match(r"\s*on\s*$", s[:pos], re.I):
                continue
            pre = s[max(0, pos - 45) : pos]
            if re.search(
                r"(?:announc|disclos|report|notif|inform|filed|issued|dated)\w*\s+"
                r"(?:\w+\s+){0,6}(?:on|dated)\s+$",
                pre,
                re.I,
            ):
                continue  # the date of an announcement, not of the exit
            if _EFFECTIVE_BEFORE.search(pre):
                out.append((d - acc_date).days)
        for m in END_OF_YEAR_RE.finditer(s):
            y = int(m.group("year")) if m.group("year") else acc_date.year
            out.append((date(y, 12, 31) - acc_date).days)
    return out


@dataclass
class DepResult:
    is_departure: bool = False
    role: str | None = None
    cls: str | None = None  # abrupt | planned | unclear | appointment | interim_exit
    evidence: str = ""
    ex99_only: bool = False
    cues: dict = field(default_factory=dict)
    prev_announced: bool = False  # descriptive flag, not part of the §3.1 rule


_PREV_ANNOUNCED = re.compile(
    r"previously\s+(?:announced|disclosed|reported)|\bas\s+(?:announced|disclosed|"
    r"reported)\b|had\s+(?:announced|disclosed|reported)",
    re.I,
)


def classify_departure(
    primary: str,
    ex99: list[str],
    acc_date: date,
    registrant: str | None = None,
) -> DepResult:
    """PREREG §3.1 on one Item 5.02 filing (texts already HTML-stripped)."""
    reg = registrant_tokens(registrant)
    section = T.item_section(primary, "5.02") or primary
    corpus = [("primary", section)] + [("ex99", t) for t in ex99]
    names: dict[str, tuple[str, bool]] = {}
    for _, t in corpus:
        for k, v in name_role_map(t, reg).items():
            names.setdefault(k, v)
    board_only: set[str] = set()
    for _, t in corpus:
        board_only |= board_leavers(t)
    hits: list[DepHit] = []
    for src, t in corpus:
        hits += departure_hits(t, src, reg, names, board_only, acc_date)
    all_sents = [s for _, t in corpus for s in T.sentences(t)]
    assigned = [r for s in all_sents for r in _assigned_roles(s, reg)]
    res = DepResult()
    real = [h for h in hits if not h.interim]
    if not hits:
        if assigned:
            res.cls = "appointment"
            res.role = role_label({r.role for r in assigned})
            s = next(s for s in all_sents if _assigned_roles(s, reg))
            res.evidence = s[:300]
        return res
    if not real:
        res.cls = "interim_exit"
        res.role = role_label(set().union(*(h.roles for h in hits)))
        res.evidence = hits[0].sentence[:300]
        res.ex99_only = all(h.source == "ex99" for h in hits)
        return res
    roles = set().union(*(h.roles for h in real))
    res.is_departure = True
    res.role = role_label(roles)
    res.evidence = real[0].sentence[:300]
    res.ex99_only = all(h.source == "ex99" for h in real)
    dep_sents = [h.sentence for h in real]
    # sentences about the departing officer: the departure sentences, the sentence
    # right after each, and every sentence naming the same person
    dep_set = set(dep_sents)
    people = {sn for s in dep_sents for sn in _surnames(s)}
    related = [
        s
        for i, s in enumerate(all_sents)
        if s in dep_set
        or (i > 0 and all_sents[i - 1] in dep_set)
        or any(re.search(r"\b" + re.escape(p) + r"\b", s) for p in people)
    ]

    # ---- cues
    succ_interim = any(r.interim and r.role in roles for r in assigned)
    succ_perm = any((not r.interim) and r.role in roles for r in assigned)
    termination = any(
        _C_TERMINATION.search(s) and not _C_BENEFIT_CTX.search(s) for s in dep_sents
    )
    death = any(_C_DEATH.search(s) for s in related)
    days = _effective_days(dep_sents, acc_date)
    immediate = any(_C_IMMEDIATE.search(s) for s in dep_sents) or any(
        d <= 7 for d in days
    )
    personal = any(_C_PERSONAL.search(s) for s in related)
    retire = any(_C_RETIRE.search(s) for s in dep_sents)
    late = any(d > 30 for d in days)
    advisory = any(
        _C_ADVISORY.search(s) and _C_PERIOD.search(s) and _C_STAY.search(s)
        for s in related
    )
    succession = any(_C_SUCCESSION.search(s) for s in all_sents)
    res.prev_announced = any(_PREV_ANNOUNCED.search(s) for s in dep_sents)
    res.cues = dict(
        termination=termination,
        death_health=death,
        interim_successor=succ_interim,
        immediate=immediate,
        personal=personal,
        successor=succ_perm,
        retire=retire,
        late=late,
        advisory=advisory,
        succession=succession,
    )
    if (
        termination
        or death
        or succ_interim
        or (immediate and not succ_perm)
        or (personal and not succ_perm)
    ):
        res.cls = "abrupt"
    elif retire or succ_perm or late or advisory or succession:
        res.cls = "planned"
    else:
        res.cls = "unclear"
    return res


# ============================================================================ earnings
EARNINGS_MARKERS = (
    ("quarter ended", r"quarters?\s+ended"),
    ("three months ended", r"three\s+months\s+ended"),
    ("fiscal year ended", r"fiscal\s+year\s+ended"),
    ("net income", r"net\s+income"),
    ("net loss", r"net\s+loss"),
    ("earnings per share", r"earnings\s+per\s+(?:diluted\s+)?share"),
    ("diluted EPS", r"diluted\s+eps"),
    ("per diluted share", r"per\s+diluted\s+share"),
    ("revenue(s) of", r"revenues?\s+of"),
    ("results of operations", r"results\s+of\s+operations"),
    ("financial results", r"financial\s+results"),
)
_EARN_RX = [(k, re.compile(r"\b" + p + r"\b", re.I)) for k, p in EARNINGS_MARKERS]


def earnings_markers(texts: list[str]) -> list[str]:
    """Distinct §3.3 earnings markers present in ``texts``."""
    joined = "\n".join(texts)
    return [k for k, rx in _EARN_RX if rx.search(joined)]


def earnings_confound(items: list[str], texts: list[str]) -> tuple[bool, int]:
    n = len(earnings_markers(texts))
    return ("2.02" in items) or n >= 3, n


# ============================================================================ buybacks
_NUM_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "fifteen": 15,
    "twenty": 20,
    "twenty-five": 25,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy-five": 75,
    "hundred": 100,
    "one hundred": 100,
    "two hundred": 200,
    "three hundred": 300,
    "five hundred": 500,
    "half": 0.5,
    "one-half": 0.5,
    "thirteen": 13,
    "fourteen": 14,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}
_ONES = ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine")
for _t, _tv in (
    ("twenty", 20),
    ("thirty", 30),
    ("forty", 40),
    ("fifty", 50),
    ("sixty", 60),
    ("seventy", 70),
    ("eighty", 80),
    ("ninety", 90),
):
    _NUM_WORDS[_t] = _tv
    for _i, _o in enumerate(_ONES, 1):
        _NUM_WORDS[f"{_t}-{_o}"] = _tv + _i
        _NUM_WORDS[f"{_t} {_o}"] = _tv + _i
_SCALE = {
    "thousand": 1e3,
    "k": 1e3,
    "million": 1e6,
    "mm": 1e6,
    "mn": 1e6,
    "m": 1e6,
    "mil": 1e6,
    "billion": 1e9,
    "bn": 1e9,
    "b": 1e9,
}
_NUMW = "|".join(sorted((re.escape(k) for k in _NUM_WORDS), key=len, reverse=True))
_NUMBER = r"(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?|(?<![\w-])(?:" + _NUMW + r"))"
_SCALE_RX = r"(?:thousand|million|billion|mm|mn|bn|mil|[kmb])\b"
USD_RE = re.compile(
    r"(?:US\s?\$|U\.S\.\s?\$|\$|USD\s?)\s*(?P<num>" + _NUMBER + r")\s*(?:\(\w+\)\s*)?"
    r"(?P<scale>" + _SCALE_RX + r")?"
    r"|(?P<num2>" + _NUMBER + r")\s+(?P<scale2>thousand|million|billion)\s+"
    r"(?:(?:U\.S\.|US)\s+)?dollars\b",
    re.I,
)
SHARES_RE = re.compile(
    r"(?P<num>" + _NUMBER + r")\s*(?P<scale>thousand|million|billion|mm|m)?\s+"
    r"(?:additional\s+|more\s+)?"
    r"(?:(?:of\s+)?(?:the\s+)?(?:company's\s+|its\s+|our\s+)?(?:outstanding\s+)?"
    r"(?:issued\s+and\s+outstanding\s+)?(?:class\s+[a-c]\s+)?(?:common\s+|ordinary\s+)?)"
    r"(?:shares|stock\b(?!\s+(?:re)?purchase)|share(?=\s+(?:re-?purchase|buy)))",
    re.I,
)
PCT_RE = re.compile(
    r"(?P<num>\d+(?:\.\d+)?|"
    + _NUMW
    + r")\s*(?:%|percent|per\s+cent)\s*(?:\(\s*\d+(?:\.\d+)?\s*%\s*\)\s*)?"
    r"(?:of\s+(?:the\s+)?(?:company's\s+|its\s+|our\s+)?(?:then[-\s])?(?:currently\s+)?"
    r"(?:issued\s+and\s+)?outstanding|of\s+(?:the\s+)?(?:company's\s+|its\s+|our\s+)?"
    r"(?:common\s+)?(?:shares|stock)\s+(?:then\s+)?outstanding)",
    re.I,
)


def parse_number(num: str, scale: str | None) -> float | None:
    n = num.strip().lower()
    if n in _NUM_WORDS:
        v = float(_NUM_WORDS[n])
    else:
        try:
            v = float(n.replace(",", ""))
        except ValueError:
            return None
    if scale:
        v *= _SCALE.get(scale.lower(), 1.0)
    return v


_BB_TERM = re.compile(
    r"\b(?:re-?purchas\w*|buy-?backs?|buy\s+back|share\s+purchase\s+program|"
    r"stock\s+purchase\s+program)\b",
    re.I,
)
_BB_PURCHASE_OWN = re.compile(
    r"\bpurchase\s+(?:of\s+)?(?:up\s+to\s+)?[^.;]{0,60}?(?:of\s+)?(?:the\s+company's|its|our)\s+"
    r"(?:own\s+)?(?:outstanding\s+)?(?:class\s+[a-c]\s+)?(?:common\s+|ordinary\s+)?"
    r"(?:stock|shares)",
    re.I,
)
_BOARD = re.compile(
    r"\b(?:board(?:\s+of\s+directors)?|directors|board\s+of\s+trustees|trustees|"
    r"supervisory\s+board)\b",
    re.I,
)
_AUTH = re.compile(
    r"\b(?:authori[sz]ed|approved|declared|adopted|authori[sz]ation|approval|"
    r"authori[sz]es|approves|re-?authori[sz]ed|reauthori[sz]ation|renewed)\b",
    re.I,
)
_INCREASE = re.compile(
    r"\b(?:increas\w*|additional|expan\w*|replenish\w*|add(?:s|ed|ing|ition)?|incremental|upsiz\w*|"
    r"augment\w*|top\s+up|raise[sd]?)\b",
    re.I,
)
_BB_EXCL = {
    "tender": re.compile(
        r"tender\s+offer|dutch\s+auction|self-tender|tender\s+for", re.I
    ),
    "odd_lot": re.compile(r"odd[-\s]lot", re.I),
    "asr_existing": re.compile(
        r"(?:accelerated\s+(?:share|stock)\s+(?:re)?purchase|\bASR\b)[^.]*"
        r"(?:existing|previously|remaining|current)|(?:existing|previously|remaining|"
        r"current)[^.]*(?:accelerated\s+(?:share|stock)\s+(?:re)?purchase|\bASR\b)",
        re.I,
    ),
}
_NON_COMMON = re.compile(
    r"\b(?:notes|debentures|bonds|warrants|preferred|debt\s+securities|"
    r"convertible|senior\s+(?:secured\s+)?notes|units|depositary)\b",
    re.I,
)
_COMMON = re.compile(
    r"\b(?:common\s+(?:stock|shares|units)|ordinary\s+shares|class\s+[a-c]\s+"
    r"(?:common\s+)?(?:stock|shares)|share\s+(?:re)?purchase|stock\s+(?:re)?purchase|"
    r"(?:its|our|the\s+company's)\s+(?:outstanding\s+)?shares|outstanding\s+shares|"
    r"buy-?backs?)\b",
    re.I,
)
_EXISTING = re.compile(
    r"\b(?:previously\s+(?:authori[sz]ed|approved|announced)|remaining\s+(?:under|on|"
    r"available|authori[sz])|remain(?:s|ed)?\s+(?:available|authori[sz]ed)|"
    r"(?:under|pursuant\s+to)\s+(?:the|its|our|this|that|such)\s+(?:existing|current|"
    r"\$|\w+\s+(?:share|stock)|share|stock|repurchase|buyback)|"
    r"under\s+(?:the|its|our|this|that|such|an?)\s+(?:[\w-]+\s+){0,3}"
    r"(?:authori[sz]ations?|programs?|plans?)|"
    r"\$[\d.,]+\s*(?:million|billion)?\s+(?:remaining|available|left)|"
    r"which\s+(?:authori[sz]es|allows|permits)|"
    r"(?:was|were)\s+(?:originally\s+)?(?:authori[sz]ed|approved|announced)\s+(?:in|on)\s|"
    r"since\s+(?:the\s+)?(?:inception|program)|to\s+date)\b",
    re.I,
)
_EXECUTED = re.compile(
    r"\b(?:repurchased|bought\s+back|purchased|acquired|retired)\s+(?:a\s+total\s+of\s+|"
    r"approximately\s+|an\s+aggregate\s+of\s+|over\s+|nearly\s+|about\s+)?[\d$]",
    re.I,
)
_PRIVATE = re.compile(
    r"\b(?:re)?purchase\w*\b[^.;]{0,120}?\bfrom\s+(?!time\s+to\s+time)(?:the\s+|certain\s+|"
    r"its\s+|an?\s+)?(?:selling\s+)?(?:stockholders?|shareholders?|holders?|affiliates?|"
    r"estate|trust|funds?|[A-Z][a-z]+\s+[A-Z])",
)
_EXTEND = re.compile(r"\bextend\w*|\bextension\b", re.I)
_OPTION_CTX = re.compile(
    r"\boptions?\s+to\s+(?:purchase|acquire)|\b(?:right|warrant)s?\s+to\s+purchase|"
    r"employee\s+stock\s+purchase|stock\s+option|\bgrant(?:s|ed)?\b|\baward",
    re.I,
)
_AUTH_VERB = re.compile(
    r"\b(?:authori[sz]ed|approved|declared|adopted|authori[sz]es|approves|"
    r"re-?authori[sz]ed|renewed|increased|expanded|replenished|authori[sz]ing|"
    r"approving)\b",
    re.I,
)


def _increase_near(s: str) -> bool:
    """An increase term within 150 characters of a buyback term (§3.2 new vs
    increase; "an increase of 2% in the dividend" elsewhere does not count)."""
    terms = [m.start() for m in _BB_TERM.finditer(s)] + [
        m.start() for m in _BB_PURCHASE_OWN.finditer(s)
    ]
    for m in _INCREASE.finditer(s):
        if re.match(r"[^.;]{0,40}?\bdividend", s[m.end() :], re.I):
            continue  # "a 50% increase of the quarterly dividend"
        if any(abs(m.start() - t) <= 150 for t in terms):
            return True
    return False


_NEW = re.compile(r"\bnew\b", re.I)
_HEADING_MAX_WORDS = 14


@dataclass
class BbResult:
    positive: bool = False
    kind: str | None = None  # "new" | "increase"
    size_usd: float | None = None
    size_shares: float | None = None
    size_pct_direct: float | None = None  # "% of outstanding shares"
    size_source: str | None = None  # usd | shares | pct
    evidence: str = ""
    ex99_only: bool = False
    excluded_by: str | None = None  # first exclusion seen on an otherwise positive


_BULLETS = re.compile("[•▪●◦‣⁃■➢]")


def _bb_units(text: str) -> list[str]:
    """Sentences, with a short heading line glued to the first sentence after it."""
    out = []
    lines = [
        p.strip() for ln in T.paragraphs(text) for p in _BULLETS.split(ln) if p.strip()
    ]
    pending = ""
    for ln in lines:
        words = ln.split()
        if len(words) <= _HEADING_MAX_WORDS and not ln.rstrip().endswith((".", ":")):
            pending = ln if _BB_TERM.search(ln) else ""
            out.append(ln)
            continue
        sents = T.sentences(ln)
        for k, s in enumerate(sents):
            out.append((pending + " - " + s) if (k == 0 and pending) else s)
        pending = ""
    return out


_RECENT_PAST = re.compile(
    r"\b(?:previously|recently|earlier\s+this\s+(?:year|quarter|month)|"
    r"as\s+(?:announced|disclosed|reported)|during\s+the\s+(?:\w+\s+)?(?:quarter|year|"
    r"period)|had\s+(?:been\s+)?(?:authori[sz]ed|approved|increased))\b|\brecent\s+"
    r"(?:authori[sz]ation|approval|announcement|increase)",
    re.I,
)
_REPLACES = re.compile(
    r"\b(?:new|replac\w*|supersed\w*|terminat\w*|in\s+place\s+of|in\s+lieu\s+of)\b",
    re.I,
)
_BARE_MONTH = re.compile(
    r"\b(?:in|during|since)\s+(?:(?:late|early|mid)[-\s])?(?P<mon>" + _MONTH_RX + r")"
    r"(?!\s*\d)",
    re.I,
)


def _dated(s: str) -> list[tuple[int, date]]:
    """[(offset, date)]: full dates, month-year (month end), "in <year>" (Dec 31)."""
    ds = find_dates(s)
    for m in MONTH_YEAR_RE.finditer(s):
        mo = _month(m.group("mon"))
        if mo:
            y = int(m.group("year"))
            ds.append(
                (m.start(), date(y + mo // 12, mo % 12 + 1, 1) - timedelta(days=1))
            )
    for m in re.finditer(r"\b(?:in|during|since)\s+((?:19|20)\d{2})\b", s, re.I):
        ds.append((m.start(), date(int(m.group(1)), 12, 31)))
    return sorted(ds)


def _historical(s: str, acc_date: date) -> bool:
    """An authorisation described, not announced: its date lies > 45 days before
    the filing (the last date before the authorising verb, else the latest date in
    the sentence), a bare earlier month ("In December, the Board authorized ..."),
    or "previously / recently / as announced / during the quarter"."""
    if _RECENT_PAST.search(s) and not _REPLACES.search(s):
        return True
    dated = _dated(s)
    av = _AUTH_VERB.search(s)
    before = [d for p, d in dated if av and p < av.start()]
    ref = before[-1] if before else (max(d for _, d in dated) if dated else None)
    if ref is not None and (acc_date - ref).days > 45:
        return True
    if not dated:
        for m in _BARE_MONTH.finditer(s):
            mo = _month(m.group("mon"))
            if mo and mo != acc_date.month:
                return True
    return False


# an amount already spent / still left is not the authorised amount
_SPENT_PRE = re.compile(
    r"(?:repurchased|bought(?:\s+back)?|spent|purchased|retired|utilized|used|"
    r"acquired|completed|executed)\s+(?:(?:a\s+total\s+of|approximately|an\s+aggregate\s+of|"
    r"about|over|nearly|roughly|some)\s+)?(?:[\d.,]+\s+(?:million\s+)?shares\s+"
    r"(?:\w+\s+){0,6}?for\s+(?:a\s+total\s+of\s+)?)?(?:approximately\s+)?$|"
    r"(?:remaining|available|left)\s+(?:\w+\s+){0,2}$",
    re.I,
)
_LEFT_POST = re.compile(
    r"^\s*(?:of\s+(?:common\s+)?(?:stock|shares)\s+)?(?:remain\w*|available|left|"
    r"utilized|used|spent|outstanding\b(?!\s+(?:common\s+)?(?:stock|shares)))",
    re.I,
)


def _size(
    s: str, increase: bool, terms: list[int] | None = None
) -> tuple[float | None, float | None, float | None, str | None]:
    """(usd, shares, pct, source) of the authorised amount stated in ``s``; amounts
    more than 150 characters from every buyback term (``terms``) are ignored."""

    def far(pos: int) -> bool:
        return bool(terms) and all(abs(pos - t) > 150 for t in terms)

    usd = []
    for m in USD_RE.finditer(s):
        num, scale = (
            (m.group("num"), m.group("scale"))
            if m.group("num")
            else (
                m.group("num2"),
                m.group("scale2"),
            )
        )
        v = parse_number(num, scale)
        if v is None:
            continue
        pre = s[max(0, m.start() - 60) : m.start()].lower()
        post = s[m.end() : m.end() + 40].lower()
        if re.search(
            r"per\s+share|average|price\s+of|a\s+share|each", post[:20]
        ) or re.search(
            r"average\s+(?:price|cost)|at\s+(?:a\s+)?price|per\s+share", pre[-25:]
        ):
            continue
        if _SPENT_PRE.search(pre) or _LEFT_POST.match(post):
            continue
        if v < 1e5:  # "$10" share prices, "$0.25" dividends
            continue
        if not far(m.start()):
            usd.append((m.start(), v, pre, post))
    shares = []
    for m in SHARES_RE.finditer(s):
        v = parse_number(m.group("num"), m.group("scale"))
        if v is None or v < 1e4:
            continue
        pre = s[max(0, m.start() - 60) : m.start()].lower()
        post = s[m.end() : m.end() + 40].lower()
        if _SPENT_PRE.search(pre) or _LEFT_POST.match(post):
            continue
        if re.search(r"outstanding\s+of\s+$|total\s+of\s+\S*\s*outstanding", pre):
            continue
        if not far(m.start()):
            shares.append((m.start(), v, pre))
    pct = []
    for m in PCT_RE.finditer(s):
        v = parse_number(m.group("num"), None)
        if v is not None and 0 < v <= 100 and not far(m.start()):
            pct.append(v)
    if usd:
        if increase:
            # "from $A to $B" -> B - A; "additional $X" / "by $X" -> X
            fm = re.search(
                r"from\s+(?:\$|US\$)\s*([\d.,]+)\s*(million|billion)?\s+to\s+(?:\$|US\$)\s*"
                r"([\d.,]+)\s*(million|billion)?",
                s,
                re.I,
            )
            if fm:
                a = parse_number(fm.group(1), fm.group(2) or fm.group(4))
                b = parse_number(fm.group(3), fm.group(4))
                if a is not None and b is not None and b > a:
                    return b - a, None, None, "usd"
            for _, v, pre, _post in usd:
                if re.search(
                    r"additional|by\s+(?:an?\s+)?(?:additional\s+)?$|increase\s+of\s+$",
                    pre[-25:],
                ):
                    return v, None, None, "usd"
        for _, v, pre, _post in usd:
            if re.search(
                r"up\s+to\s+(?:an?\s+)?(?:aggregate\s+(?:of\s+)?)?$|of\s+up\s+to\s+$",
                pre[-30:],
            ):
                return v, None, None, "usd"
        return usd[0][1], None, None, "usd"
    if shares:
        for _, v, pre in shares:
            if re.search(
                r"additional|up\s+to\s+(?:an?\s+)?(?:aggregate\s+(?:of\s+)?)?$",
                pre[-30:],
            ):
                return None, v, None, "shares"
        return None, shares[0][1], None, "shares"
    if pct:
        return None, None, pct[0], "pct"
    return None, None, None, None


def _bb_sentence(s: str, acc_date: date) -> tuple[bool, str | None]:
    """(positive, exclusion) for one sentence (§3.2)."""
    if not _BB_TERM.search(s):
        # "authorized the purchase of up to 1,000,000 of its shares": a program,
        # not an option grant or an employee stock purchase plan
        if not _BB_PURCHASE_OWN.search(s) or _OPTION_CTX.search(s):
            return False, None
        if not re.search(r"\b(?:program|plan|authori[sz]\w*)\b", s, re.I):
            return False, None
    if not (_BOARD.search(s) and _AUTH.search(s)):
        return False, None
    if not _AUTH_VERB.search(s) and not (_NEW.search(s) or _INCREASE.search(s)):
        return False, None  # "the authorization provided by our Board" (existing)
    # board, authorisation and size must sit near a buyback term (slide text is
    # one long run-on "sentence")
    terms = [m.start() for m in _BB_TERM.finditer(s)] + [
        m.start() for m in _BB_PURCHASE_OWN.finditer(s)
    ]

    def near(rx: re.Pattern, w: int) -> bool:
        return any(abs(m.start() - t) <= w for m in rx.finditer(s) for t in terms)

    if not (near(_BOARD, 250) and near(_AUTH, 250)):
        return False, None
    usd, sh, pct, _ = _size(s, _increase_near(s), terms)
    if usd is None and sh is None and pct is None:
        return False, None
    for k, rx in _BB_EXCL.items():
        if rx.search(s):
            return False, k
    if _NON_COMMON.search(s) and not _COMMON.search(s):
        return False, "non_common"
    if re.search(r"\bpreferred\b", s, re.I) and not re.search(r"\bcommon\b", s, re.I):
        return False, "non_common"
    if _PRIVATE.search(s):
        return False, "private"
    if _historical(s, acc_date):
        return False, "historical"
    if _EXISTING.search(s) and not (_INCREASE.search(s) or _NEW.search(s)):
        return False, "existing"
    if _EXECUTED.search(s) and not (_INCREASE.search(s) or _NEW.search(s)):
        return False, "executed"
    if _EXTEND.search(s) and not (_INCREASE.search(s) or _NEW.search(s)):
        return False, "extension"
    return True, None


def classify_buyback(primary: str, ex99: list[str], acc_date: date) -> BbResult:
    """PREREG §3.2 on one filing (primary document + EX-99 texts, HTML-stripped)."""
    res = BbResult()
    found: list[tuple[str, str]] = []
    for src, text in [("primary", primary)] + [("ex99", t) for t in ex99]:
        for s in _bb_units(text):
            ok, excl = _bb_sentence(s, acc_date)
            if ok:
                found.append((src, s))
            elif excl and res.excluded_by is None:
                res.excluded_by = excl
    if not found:
        return res
    src, s = found[0]
    res.positive = True
    res.excluded_by = None
    res.evidence = s[:400]
    res.ex99_only = all(f[0] == "ex99" for f in found)
    inc = _increase_near(s)
    res.kind = "increase" if inc else "new"
    terms = [m.start() for m in _BB_TERM.finditer(s)] + [
        m.start() for m in _BB_PURCHASE_OWN.finditer(s)
    ]
    usd, sh, pct, source = _size(s, inc, terms)
    res.size_usd, res.size_shares, res.size_pct_direct, res.size_source = (
        usd,
        sh,
        pct,
        source,
    )
    return res


# ============================================================================ size %
SHARES_MAX_AGE_DAYS = 548  # stale shares facts (> 18 months) -> size unknown


def pit_shares(
    shares: pd.DataFrame, cik: int, acc_date: date
) -> tuple[float | None, str | None]:
    """Latest XBRL shares outstanding filed strictly before ``acc_date`` (§3.2):
    dei:EntityCommonStockSharesOutstanding (classes of the same filing summed),
    fallback us-gaap:CommonStockSharesOutstanding. ``shares``: one CIK's rows of
    ``shares_pit.parquet`` (or all rows)."""
    d = shares[shares["cik"] == cik] if "cik" in shares else shares
    ts = pd.Timestamp(acc_date)
    lo = ts - pd.Timedelta(days=SHARES_MAX_AGE_DAYS)
    for tag in ("EntityCommonStockSharesOutstanding", "CommonStockSharesOutstanding"):
        x = d[
            (d["tag"] == tag) & (d["filed"] < ts) & (d["filed"] >= lo) & (d["val"] > 0)
        ]
        if x.empty:
            continue
        last = x[x["filed"] == x["filed"].max()]
        last = last[last["end"] == last["end"].max()]
        if tag.startswith("Entity"):
            v = float(last.drop_duplicates(["accn", "val"])["val"].sum())
        else:
            v = float(last["val"].max())
        return v, tag
    return None, None


def size_pct(
    bb: BbResult, shares_out: float | None, close_prior: float | None
) -> float | None:
    """Authorised size in % of market cap at the prior close (§3.2)."""
    if bb.size_pct_direct is not None:
        return bb.size_pct_direct
    if not shares_out or shares_out <= 0:
        return None
    if bb.size_shares is not None:
        return 100.0 * bb.size_shares / shares_out
    if (
        bb.size_usd is not None
        and close_prior
        and np.isfinite(close_prior)
        and close_prior > 0
    ):
        return 100.0 * bb.size_usd / (shares_out * close_prior)
    return None


__all__ = [
    "BbResult",
    "DepResult",
    "classify_buyback",
    "classify_departure",
    "earnings_confound",
    "earnings_markers",
    "pit_shares",
    "size_pct",
    "find_dates",
    "role_mentions",
    "timedelta",
]

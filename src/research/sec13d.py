"""Schedule 13D event construction from SEC EDGAR (research, outcome-free).

Pieces:

* quarterly full index (``master.idx``) -> one row per (accession, CIK) for the
  13D form types (13G is excluded: passive holders, no activist intent);
* full-submission fetch (``{accession}.txt``: SGML header + every document in
  one request), rate-limited (default 2 req/s) and cached gzipped on disk;
* SGML header parser (acceptance time, subject company, filer(s), group);
* body parsers for the legacy text/HTML ``SC 13D`` and the structured XML
  ``SCHEDULE 13D`` (EDGAR, from 2024-12-18): Item 4 text, percent of class,
  amendment number, subject CUSIP.

Why ``master.idx`` (not ``form.idx``): same rows, but pipe-delimited
(``CIK|Company Name|Form Type|Date Filed|Filename``) instead of fixed-width
columns, so company names with odd spacing can never shift a field.

The index lists a filing once per associated entity (subject company AND each
filer), so one accession maps to several rows / CIKs. The index does not say
which CIK is the subject; the submission header does.
"""

from __future__ import annotations

import gzip
import html
import logging
import os
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import Iterable
from zoneinfo import ZoneInfo

import pandas as pd
import requests

logger = logging.getLogger(__name__)

NY = ZoneInfo("America/New_York")
SEC_ARCHIVES = "https://www.sec.gov/Archives/edgar"
DEFAULT_CACHE = Path(
    "C:/Users/nekta/Documents/Python Project/CleanInsider/data/research_13d"
)
MAX_PER_SECOND = 2.0

# Exact strings as they appear in the EDGAR index (verified on 2013-2026 data).
# Legacy forms until the 2024-12-18 EDGAR switch; structured XML afterwards.
FORMS_13D = frozenset({"SC 13D", "SC 13D/A", "SCHEDULE 13D", "SCHEDULE 13D/A"})
STRUCTURED_FORMS = frozenset({"SCHEDULE 13D", "SCHEDULE 13D/A"})
INDEX_COLUMNS = ["accession", "form_type", "cik", "company_name", "date_filed", "path"]


# ---------------------------------------------------------------------------
# HTTP client + cache
# ---------------------------------------------------------------------------


class CountingSession(requests.Session):
    """``requests.Session`` that counts every GET (retries included)."""

    def __init__(self) -> None:
        super().__init__()
        self.n_requests = 0

    def get(self, url, **kwargs):  # type: ignore[override]
        self.n_requests += 1
        return super().get(url, **kwargs)


MAIN_ENV = "C:/Users/nekta/Documents/Python Project/CleanInsider/.env"
FALLBACK_USER_AGENT = "CleanInsiderResearch research@example.com"  # src/config.py


def user_agent(env_file: str | None = MAIN_ENV) -> str:
    """``SEC_USER_AGENT`` from env / ``.env``; else the repo's placeholder."""
    if env_file:
        from dotenv import load_dotenv

        load_dotenv(env_file)
    ua = os.environ.get("SEC_USER_AGENT", "").strip()
    if not ua:
        logger.warning("SEC_USER_AGENT not set; using the repo placeholder UA")
        ua = FALLBACK_USER_AGENT
    return ua


def make_client(user_agent: str, max_per_second: float = MAX_PER_SECOND):
    """EDGAR client (live helper, unmodified) at ``max_per_second``.

    Returns ``(client, session)``; ``session.n_requests`` counts requests.
    Retries (429/5xx, Retry-After honoured) go through the same limiter.
    """
    from src.live.edgar_feed import EdgarClient

    if max_per_second > MAX_PER_SECOND:
        raise ValueError("research cap is 2 req/s")
    session = CountingSession()
    client = EdgarClient(
        user_agent, session=session, max_per_second=max_per_second, timeout=60
    )
    return client, session


def _atomic_write_gz(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with gzip.open(tmp, "wb", compresslevel=6) as fh:
        fh.write(data)
    os.replace(tmp, path)


def read_gz(path: Path) -> bytes:
    with gzip.open(path, "rb") as fh:
        return fh.read()


# ---------------------------------------------------------------------------
# Full index
# ---------------------------------------------------------------------------


def index_url(year: int, qtr: int) -> str:
    return f"{SEC_ARCHIVES}/full-index/{year}/QTR{qtr}/master.idx"


def index_cache_path(year: int, qtr: int, cache_dir: Path = DEFAULT_CACHE) -> Path:
    return Path(cache_dir) / "index" / f"{year}_QTR{qtr}_master.idx.gz"


def quarters(start: tuple[int, int], end: tuple[int, int]) -> list[tuple[int, int]]:
    out, (y, q) = [], start
    while (y, q) <= end:
        out.append((y, q))
        y, q = (y + 1, 1) if q == 4 else (y, q + 1)
    return out


def fetch_index(client, year: int, qtr: int, cache_dir: Path = DEFAULT_CACHE) -> bytes:
    """Return the raw ``master.idx`` bytes (cached; never refetched)."""
    path = index_cache_path(year, qtr, cache_dir)
    if path.exists():
        return read_gz(path)
    data = client.get(index_url(year, qtr))
    _atomic_write_gz(path, data)
    return data


_ACC_RE = re.compile(r"(\d{10}-\d{2}-\d{6})")


def parse_master_index(
    text: str, forms: Iterable[str] | None = FORMS_13D
) -> pd.DataFrame:
    """Parse ``master.idx`` text; keep ``forms`` (exact match; None keeps all).

    Rows: ``CIK|Company Name|Form Type|Date Filed|Filename`` after a dashed
    separator line. ``Filename`` is ``edgar/data/{cik}/{accession}.txt``.
    """
    keep = None if forms is None else frozenset(forms)
    rows = []
    started = False
    for line in text.splitlines():
        if not started:
            if line.startswith("-----"):
                started = True
            continue
        parts = line.split("|")
        if len(parts) < 5:
            continue
        # a "|" inside the company name would add fields: anchor on both ends
        cik, form, filed, path = (p.strip() for p in (parts[0], *parts[-3:]))
        name = "|".join(parts[1:-3]).strip()
        if keep is not None and form not in keep:
            continue
        m = _ACC_RE.search(path)
        if not m or not cik.isdigit():
            continue
        rows.append((m.group(1), form, int(cik), name, filed, path))
    df = pd.DataFrame(rows, columns=INDEX_COLUMNS)
    df["date_filed"] = pd.to_datetime(df["date_filed"], format="%Y-%m-%d").dt.date
    df["cik"] = df["cik"].astype("int64")
    return df


def form_types_matching(text: str, needle: str = "13D") -> dict[str, int]:
    """Count every distinct form-type string containing ``needle`` (audit)."""
    counts: dict[str, int] = {}
    for line in text.splitlines():
        parts = line.split("|")
        if len(parts) >= 5 and needle in parts[-3]:
            counts[parts[-3]] = counts.get(parts[-3], 0) + 1
    return counts


# ---------------------------------------------------------------------------
# Full-submission fetch
# ---------------------------------------------------------------------------


def submission_url(cik: int | str, accession: str) -> str:
    return (
        f"{SEC_ARCHIVES}/data/{int(cik)}/{accession.replace('-', '')}/{accession}.txt"
    )


def submission_cache_path(accession: str, cache_dir: Path = DEFAULT_CACHE) -> Path:
    # one file per accession (the same document is served under every CIK)
    yy = accession.split("-")[1]
    return Path(cache_dir) / "edgar" / yy / f"{accession}.txt.gz"


def load_submission(accession: str, cache_dir: Path = DEFAULT_CACHE) -> str | None:
    path = submission_cache_path(accession, cache_dir)
    if not path.exists():
        return None
    return read_gz(path).decode("utf-8", errors="replace")


def fetch_submissions(
    client,
    items: Iterable[tuple[str, int]],
    cache_dir: Path = DEFAULT_CACHE,
    log_path: Path | None = None,
    progress_every: int = 50,
) -> dict[str, int]:
    """Fetch ``(accession, cik)`` full submissions; resumable via the cache.

    Cached accessions are skipped; a 404 leaves a ``.404`` marker so it is not
    retried; other failures are logged and retried on the next run.
    """
    from src.live.edgar_feed import EdgarHTTPError

    stats = {"cached": 0, "fetched": 0, "missing": 0, "failed": 0}
    seen: set[str] = set()
    todo = []
    for acc, cik in items:
        if acc in seen:
            continue
        seen.add(acc)
        path = submission_cache_path(acc, cache_dir)
        if path.exists() or path.with_suffix(".404").exists():
            stats["cached"] += 1
        else:
            todo.append((acc, cik))

    def log(msg: str) -> None:
        line = f"{datetime.now().isoformat(timespec='seconds')} {msg}"
        logger.info(line)
        if log_path is not None:
            with open(log_path, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")

    log(f"start: {len(seen)} accessions, {stats['cached']} cached, {len(todo)} to go")
    for i, (acc, cik) in enumerate(todo, 1):
        path = submission_cache_path(acc, cache_dir)
        try:
            data = client.get(submission_url(cik, acc))
        except EdgarHTTPError as exc:
            if exc.status == 404:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.with_suffix(".404").write_text("404", encoding="utf-8")
                stats["missing"] += 1
            else:
                stats["failed"] += 1
            log(f"error {acc} cik={cik}: status={exc.status}")
            continue
        _atomic_write_gz(path, data)
        stats["fetched"] += 1
        if i % progress_every == 0 or i == len(todo):
            log(f"progress {i}/{len(todo)} {stats}")
    log(f"done {stats}")
    return stats


# ---------------------------------------------------------------------------
# SGML header
# ---------------------------------------------------------------------------


@dataclass
class Entity:
    cik: int | None = None
    name: str | None = None
    sic: str | None = None
    state_of_incorporation: str | None = None
    business_state: str | None = None


@dataclass
class Header:
    accession: str | None = None
    acceptance_dt: datetime | None = None  # tz-aware America/New_York
    submission_type: str | None = None
    filed_as_of: str | None = None  # YYYYMMDD
    subject: Entity | None = None
    filers: list[Entity] = field(default_factory=list)
    group_members: list[str] = field(default_factory=list)


_KV_RE = re.compile(r"^\s*([A-Z][A-Z0-9 ,\-/]*?):\s*(.*?)\s*$")


def parse_acceptance(value: str) -> datetime | None:
    """``YYYYMMDDHHMMSS`` (EDGAR, America/New_York) -> tz-aware datetime."""
    value = (value or "").strip()
    if not re.fullmatch(r"\d{14}", value):
        return None
    return datetime.strptime(value, "%Y%m%d%H%M%S").replace(tzinfo=NY)


def parse_header(text: str) -> Header:
    """Parse the SGML header of a full submission (``.txt``) or ``.hdr.sgml``."""
    end = text.find("</SEC-HEADER>")
    head = text[: end if end >= 0 else 20000]
    h = Header()
    m = re.search(r"<ACCEPTANCE-DATETIME>\s*(\d{14})", head)
    if m:
        h.acceptance_dt = parse_acceptance(m.group(1))
    sub: str | None = None  # COMPANY DATA / BUSINESS ADDRESS / ...
    cur: Entity | None = None
    for line in head.splitlines():
        km = _KV_RE.match(line)
        if not km:
            continue
        key, val = km.group(1).strip(), km.group(2)
        indent = len(line) - len(line.lstrip("\t "))
        if indent == 0:
            if key == "SUBJECT COMPANY":
                cur, sub = Entity(), None
                h.subject = cur
                continue
            if key in ("FILED BY", "FILER"):
                cur, sub = Entity(), None
                h.filers.append(cur)
                continue
            cur = None
            if key == "ACCESSION NUMBER":
                h.accession = val
            elif key == "CONFORMED SUBMISSION TYPE":
                h.submission_type = val
            elif key == "FILED AS OF DATE":
                h.filed_as_of = val
            elif key == "GROUP MEMBERS" and val:
                h.group_members.append(val)
            continue
        if cur is None:
            continue
        if not val:  # sub-block heading, e.g. "COMPANY DATA:"
            sub = key
            continue
        if sub == "COMPANY DATA":
            if key == "COMPANY CONFORMED NAME":
                cur.name = val
            elif key == "CENTRAL INDEX KEY" and val.isdigit():
                cur.cik = int(val)
            elif key == "STANDARD INDUSTRIAL CLASSIFICATION":
                cur.sic = val
            elif key == "STATE OF INCORPORATION":
                cur.state_of_incorporation = val
        elif sub == "BUSINESS ADDRESS" and key == "STATE":
            cur.business_state = val
    return h


def header_record(h: Header) -> dict:
    """Flatten a :class:`Header` to one row (filer lists ';'-joined)."""
    s = h.subject or Entity()
    return {
        "accession": h.accession,
        "acceptance_dt": h.acceptance_dt,
        "submission_type": h.submission_type,
        "filed_as_of": h.filed_as_of,
        "subject_cik": s.cik,
        "subject_name": s.name,
        "subject_sic": s.sic,
        "subject_state_inc": s.state_of_incorporation,
        "subject_business_state": s.business_state,
        "filer_ciks": ";".join(str(f.cik) for f in h.filers if f.cik is not None),
        "filer_names": ";".join(f.name or "" for f in h.filers),
        "n_filers": len(h.filers),
        "group_members": ";".join(h.group_members),
    }


# ---------------------------------------------------------------------------
# Documents
# ---------------------------------------------------------------------------


@dataclass
class Document:
    type: str
    sequence: str | None
    filename: str | None
    text: str


_DOC_RE = re.compile(r"<DOCUMENT>(.*?)</DOCUMENT>", re.S | re.I)


def split_documents(text: str) -> list[Document]:
    docs = []
    for m in _DOC_RE.finditer(text):
        block = m.group(1)

        def tag(name: str, block: str = block) -> str | None:
            t = re.search(rf"<{name}>([^\n<]*)", block, re.I)
            return t.group(1).strip() if t else None

        tm = re.search(r"<TEXT>(.*?)(?:</TEXT>|\Z)", block, re.S | re.I)
        docs.append(
            Document(
                type=(tag("TYPE") or "").upper(),
                sequence=tag("SEQUENCE"),
                filename=tag("FILENAME"),
                text=tm.group(1) if tm else "",
            )
        )
    return docs


def primary_document(
    docs: list[Document], submission_type: str | None
) -> Document | None:
    """First document whose TYPE equals the submission type, else the first."""
    if not docs:
        return None
    st = (submission_type or "").upper()
    for d in docs:
        if d.type == st:
            return d
    for d in docs:
        if "13D" in d.type:
            return d
    return docs[0]


class _TextExtractor(HTMLParser):
    _BLOCK = {
        "p", "div", "br", "tr", "li", "table", "h1", "h2", "h3", "h4", "h5", "h6",
        "center", "pre", "hr", "title", "ul", "ol",
    }  # fmt: skip
    _CELL = {"td", "th"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self._skip += 1
        elif tag in self._BLOCK:
            self.parts.append("\n")
        elif tag in self._CELL:
            self.parts.append(" \t ")

    def handle_endtag(self, tag):
        if tag in ("script", "style"):
            self._skip = max(0, self._skip - 1)
        elif tag in self._BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self._skip:
            self.parts.append(data)


def html_to_text(raw: str) -> str:
    """Strip HTML (or pass plain text through) and normalise whitespace."""
    if re.search(r"<(html|body|p|div|table|font|br)\b", raw[:20000], re.I):
        ex = _TextExtractor()
        ex.feed(raw)
        ex.close()
        text = "".join(ex.parts)
    else:
        text = html.unescape(re.sub(r"</?PAGE>|<[A-Z]+>", " ", raw))
    text = text.replace("\xa0", " ").replace("\u200b", "")
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


# ---------------------------------------------------------------------------
# Body fields
# ---------------------------------------------------------------------------

_DASH = r"[\.\:\-\u2013\u2014\u2012]"
_ITEM4_RE = re.compile(
    rf"\bitem\s*(?:no\.?\s*)?4\s*{_DASH}*\s*{_DASH}?\s*"
    r"(?:the\s+)?purposes?\s+of\s+(?:the\s+)?transactions?",
    re.I,
)
# loose fallbacks only at a line start (inline "see Item 4." cross references)
_ITEM4_LOOSE_RE = re.compile(rf"^[ \t]*item\s*4\s*{_DASH}", re.I | re.M)
_ITEM4_ANY_RE = re.compile(r"\bitem\s*(?:no\.?\s*)?4\b", re.I)
_ITEM5_RE = re.compile(
    rf"\bitem\s*(?:no\.?\s*)?5\s*{_DASH}*\s*{_DASH}?\s*interests?\s+in\s+"
    r"(?:the\s+)?securit",
    re.I,
)
_ITEM5_LOOSE_RE = re.compile(rf"^[ \t]*item\s*5\s*{_DASH}", re.I | re.M)
_ITEM_NEXT_RE = re.compile(r"^[ \t]*item\s*[5-7]\b", re.I | re.M)
ITEM4_MAX_CHARS = 200_000


def extract_item4(text: str) -> str | None:
    """Item 4 "Purpose of Transaction" body (heading excluded), up to Item 5."""
    m = _ITEM4_RE.search(text)
    if m is None:
        m = _ITEM4_LOOSE_RE.search(text)
        if m is None:
            return None
    start = m.end()
    end_m = (
        _ITEM5_RE.search(text, start)
        or _ITEM5_LOOSE_RE.search(text, start)
        or _ITEM_NEXT_RE.search(text, start)
    )
    end = end_m.start() if end_m else min(len(text), start + ITEM4_MAX_CHARS)
    body = text[start:end].lstrip(" .:-\n\t\u2013\u2014").strip()
    return body[:ITEM4_MAX_CHARS] or None


_ROW13_RE = re.compile(
    r"percent\s+of\s+(?:the\s+)?class\s+represented\s+by\s+amount\s+in\s+row"
    r"\s*\(?\s*(?:11|9)\s*\)?(?:\s*\(?\s*see\s+instructions\s*\)?)?",
    re.I,
)
_PCT_RE = re.compile(r"(?<![\d.])(\d{1,3}(?:[.,]\d+)?|\.\d+)\s*(%|percent)", re.I)
_PCT_BARE_RE = re.compile(r"^\W*(\d{1,3}(?:\.\d+)?|\.\d+)\b")
_ROW14_RE = re.compile(
    r"\b14\s*[\.\)]?\s*type\s+of\s+reporting|type\s+of\s+reporting", re.I
)


def _to_pct(s: str) -> float | None:
    try:
        v = float(s.replace(",", "."))
    except ValueError:
        return None
    return v if 0 <= v <= 100 else None


def extract_percents(text: str) -> list[float]:
    """Every cover-page row-13 percent (one per reporting person)."""
    out = []
    for m in _ROW13_RE.finditer(text):
        window = text[m.end() : m.end() + 400]
        stop = _ROW14_RE.search(window)
        if stop:
            window = window[: stop.start()]
        if re.match(r"\W*less\s+than\s+(?:one|1)\s*(%|percent)", window, re.I):
            out.append(0.0)
            continue
        pm = _PCT_RE.search(window)
        val = _to_pct(pm.group(1)) if pm else None
        if val is None:
            bm = _PCT_BARE_RE.match(window.replace("*", " "))
            val = _to_pct(bm.group(1)) if bm else None
        if val is not None:
            out.append(val)
    return out


_AMEND_RE = re.compile(r"amendment\s+(?:no\.?|number)\s*:?\s*\(?\s*(\d{1,3})\b", re.I)


_NAME_OF_ISSUER_RE = re.compile(r"\(\s*name\s+of\s+(?:the\s+)?issuer\s*\)", re.I)
_TO_13G_RE = re.compile(r"\s*\)?\s*to\s+(?:the\s+)?(?:schedule\s+)?13G", re.I)


def extract_amendment_no(text: str) -> int | None:
    """Cover-page "(Amendment No. N)", searched only above "(Name of Issuer)"
    (else the first 3,000 chars) so body references to earlier amendments do
    not count; "Amendment No. N to Schedule 13G" (13G -> 13D switch) is skipped.
    """
    stop = _NAME_OF_ISSUER_RE.search(text[:20000])
    head = text[: stop.start()] if stop else text[:3000]
    for m in _AMEND_RE.finditer(head):
        if not _TO_13G_RE.match(head, m.end()):
            return int(m.group(1))
    return None


def cusip_check_digit_ok(cusip: str) -> bool:
    if not re.fullmatch(r"[0-9A-Z*@#]{9}", cusip):
        return False
    total = 0
    for i, ch in enumerate(cusip[:8]):
        if ch.isdigit():
            v = int(ch)
        elif ch.isalpha():
            v = ord(ch) - 55
        else:
            v = {"*": 36, "@": 37, "#": 38}[ch]
        if i % 2 == 1:
            v *= 2
        total += v // 10 + v % 10
    return (10 - total % 10) % 10 == int(cusip[8]) if cusip[8].isdigit() else False


_CUSIP_TOKEN = r"([0-9A-Z]{3}[ \-]?[0-9A-Z]{3}[ \-]?[0-9A-Z]{2}[ \-]?[0-9A-Z]?)"
_CUSIP_AFTER_RE = re.compile(
    rf"CUSIP\s*(?:No\.?|Number|#)?\s*[:\.]?\s*{_CUSIP_TOKEN}(?![0-9A-Z])", re.I
)
_CUSIP_BEFORE_RE = re.compile(
    rf"(?<![0-9A-Z]){_CUSIP_TOKEN}\s*\n?\s*\(?\s*\(CUSIP\s+Number", re.I
)


def _norm_cusip(tok: str) -> str:
    return re.sub(r"[ \-]", "", tok).upper()


def extract_cusip(text: str) -> str | None:
    """Subject CUSIP: prefer a candidate with a valid check digit."""
    head = text[:60000]
    cands = [_norm_cusip(m.group(1)) for m in _CUSIP_BEFORE_RE.finditer(head)]
    cands += [_norm_cusip(m.group(1)) for m in _CUSIP_AFTER_RE.finditer(head)]
    cands = [
        c for c in cands if len(c) in (8, 9) and sum(ch.isdigit() for ch in c) >= 3
    ]
    for c in cands:
        if len(c) == 9 and cusip_check_digit_ok(c):
            return c
    return cands[0] if cands else None


# ---------------------------------------------------------------------------
# Structured XML (SCHEDULE 13D, 2024-12-18+)
# ---------------------------------------------------------------------------


def _strip_ns(root: ET.Element) -> ET.Element:
    for el in root.iter():
        if isinstance(el.tag, str) and "}" in el.tag:
            el.tag = el.tag.split("}", 1)[1]
    return root


def _xml_payload(raw: str) -> str | None:
    m = re.search(r"<XML>\s*(.*?)\s*</XML>", raw, re.S | re.I)
    body = m.group(1) if m else raw
    i = body.find("<")
    return body[i:] if i >= 0 else None


def _first_text(root: ET.Element, *names: str) -> str | None:
    for name in names:
        for el in root.iter(name):
            if el.text and el.text.strip():
                return el.text.strip()
    return None


def _empty_body() -> dict:
    return {
        "item4": None, "item4_heading": False, "pct_values": [],
        "amendment_no": None, "cusip": None,
    }  # fmt: skip


def parse_structured(raw: str) -> dict:
    """Body fields from a structured ``SCHEDULE 13D`` primary XML document."""
    out = _empty_body()
    payload = _xml_payload(raw)
    if not payload:
        return out
    try:
        root = _strip_ns(ET.fromstring(payload.encode("utf-8")))
    except ET.ParseError:
        return out
    item4 = _first_text(root, "transactionPurpose", "purposeOfTransaction")
    if item4 is None:
        for el in root.iter("item4"):
            item4 = " ".join(t.strip() for t in el.itertext() if t.strip()) or None
            break
    out["item4"] = html_to_text(item4) if item4 else None
    for el in root.iter("percentOfClass"):
        if el.text:
            v = _to_pct(el.text.strip().rstrip("%"))
            if v is not None:
                out["pct_values"].append(v)
    amend = _first_text(root, "amendmentNo", "amendmentNumber")
    if amend and re.fullmatch(r"\d+", amend):
        out["amendment_no"] = int(amend)
    out["item4_heading"] = any(True for _ in root.iter("item4"))
    # one CUSIP: <issuerCUSIP>; several: <issuerCusips><issuerCusipNumber>...
    cusip = _first_text(root, "issuerCUSIP", "issuerCusipNumber", "issuerCusip")
    if cusip:
        out["cusip"] = _norm_cusip(cusip.split(",")[0])
    return out


def parse_legacy(raw: str) -> dict:
    text = html_to_text(raw)
    return {
        "item4": extract_item4(text),
        "item4_heading": bool(_ITEM4_ANY_RE.search(text)),
        "pct_values": extract_percents(text),
        "amendment_no": extract_amendment_no(text),
        "cusip": extract_cusip(text),
    }


def parse_submission(text: str) -> dict:
    """Header + body fields for one full submission (one flat row).

    ``pct_max`` is the max row-13 percent across reporting persons: for a group
    filing the members typically report the same aggregate, and the max is the
    stake the group discloses (sub-entities report smaller slices).
    """
    h = parse_header(text)
    rec = header_record(h)
    docs = split_documents(text)
    doc = primary_document(docs, h.submission_type)
    structured = bool(
        doc is not None
        and (
            (h.submission_type or "").upper() in STRUCTURED_FORMS
            or re.search(r"<XML>", doc.text[:2000], re.I)
        )
    )
    body = (
        _empty_body()
        if doc is None
        else (parse_structured(doc.text) if structured else parse_legacy(doc.text))
    )
    if doc is not None and not structured and body["item4"] is None:
        # a few filers split the schedule over two 13D-typed documents
        # (exhibits are not searched: letters/agreements carry their own "Item 4")
        for d in docs:
            if d is not doc and "13D" in d.type:
                alt = extract_item4(html_to_text(d.text))
                if alt:
                    body["item4"], body["item4_heading"] = alt, True
                    break
    pcts = body.pop("pct_values")
    rec.update(
        structured=structured,
        primary_filename=doc.filename if doc else None,
        n_documents=len(docs),
        item4=body["item4"],
        item4_len=len(body["item4"]) if body["item4"] else 0,
        item4_heading=body["item4_heading"],
        pct_max=max(pcts) if pcts else None,
        pct_n=len(pcts),
        amendment_no=body["amendment_no"],
        cusip=body["cusip"],
    )
    return rec

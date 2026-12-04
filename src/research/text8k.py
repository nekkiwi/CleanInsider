"""Text extraction for 8-K bodies (PREREG_8K §3): HTML/SGML -> plain text, Item
section splitter, sentence splitter. Pure functions, no I/O except ``read_body``.

Bodies are stored by ``scripts/research/8k/fetch_bodies.py`` as the raw ``<TEXT>``
content of each document (HTML, inline XBRL, or plain SGML text), gzip'd.
"""

from __future__ import annotations

import gzip
import html
import re
from pathlib import Path

# ----------------------------------------------------------------------------- decode
_HTML_HINT = re.compile(rb"<(?:html|body|p|div|font|table|td|br|span)\b", re.I)


def decode_bytes(raw: bytes) -> str:
    """Bytes -> str: UTF-8, else cp1252 (EDGAR's de-facto legacy charset)."""
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("cp1252", "replace")


def is_text_name(name: str) -> bool:
    """Document filename that holds text (HTML or plain), not a PDF/image."""
    return name.lower().endswith((".htm", ".html", ".txt", ".xml")) or "." not in name


def read_body(path: Path) -> str:
    """Plain text of one cached body file (``.gz``)."""
    raw = gzip.decompress(Path(path).read_bytes())
    return to_text(raw)


# ----------------------------------------------------------------------------- HTML
_DROP_BLOCKS = re.compile(
    r"<(script|style|head|title|ix:header)\b.*?</\1\s*>", re.I | re.S
)
_HIDDEN_DIV = re.compile(
    r"<div[^>]*display\s*:\s*none[^>]*>.*?</div\s*>", re.I | re.S
)  # iXBRL hidden fact blocks (non-nested in practice)
_COMMENT = re.compile(r"<!--.*?-->", re.S)
_CELL = re.compile(r"</?(?:td|th)\b[^>]*>", re.I)
_BLOCK = re.compile(
    r"</?(?:p|div|br|tr|li|ul|ol|table|tbody|thead|h[1-6]|center|blockquote|"
    r"page|hr|dt|dd|dl|pre|section|article)\b[^>]*>",
    re.I,
)
_TAG = re.compile(r"<[^>]*>")
_SGML_MARK = re.compile(r"(?im)^\s*<(?:PAGE|/?PRE|/?S|/?C|/?FN|/?CAPTION|/?TABLE)>\s*$")
# every Unicode space-like char incl. NBSP, thin space, zero-width
_SPACES = re.compile(r"[ \t\f\v   -​  　﻿]+")
_QUOTES = str.maketrans(
    {
        "‘": "'",
        "’": "'",
        "“": '"',
        "”": '"',
        "–": "-",
        "—": "-",
        "‒": "-",
        "‑": "-",
        "­": "",
    }
)


def is_html(s: str | bytes) -> bool:
    b = s if isinstance(s, bytes) else s[:20000].encode("utf-8", "ignore")
    return bool(_HTML_HINT.search(b[:20000]))


def html_to_text(s: str) -> str:
    """HTML / inline XBRL -> text. Block elements and table rows become line
    breaks, table cells a space, inline tags vanish (no space, as rendered)."""
    s = re.sub(r"\s+", " ", s)  # raw line breaks in HTML are plain whitespace
    s = _COMMENT.sub(" ", s)
    s = _DROP_BLOCKS.sub(" ", s)
    s = _HIDDEN_DIV.sub(" ", s)
    s = _CELL.sub(" ", s)
    s = _BLOCK.sub("\n", s)
    s = _TAG.sub("", s)
    s = html.unescape(s)
    return normalise(s)


def plain_to_text(s: str) -> str:
    """SGML plain-text document -> text: hard-wrapped lines inside a paragraph are
    joined; blank lines separate paragraphs."""
    s = _SGML_MARK.sub("\n", s)
    s = html.unescape(s)
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    paras = re.split(r"\n\s*\n", s)
    out = []
    for p in paras:
        lines = [ln.strip() for ln in p.split("\n") if ln.strip()]
        if not lines:
            continue
        # keep short heading-like lines ("ITEM 5.02 ...") on their own line
        buf: list[str] = []
        for ln in lines:
            if _ITEM_HEAD_LINE.match(ln) and buf:
                out.append(" ".join(buf))
                buf = []
            buf.append(ln)
        out.append(" ".join(buf))
    return normalise("\n".join(out))


def normalise(s: str) -> str:
    s = s.translate(_QUOTES)
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = _SPACES.sub(" ", s)
    lines = [ln.strip() for ln in s.split("\n")]
    s = "\n".join(ln for ln in lines if ln)
    return s


def to_text(raw: bytes | str) -> str:
    s = decode_bytes(raw) if isinstance(raw, bytes) else raw
    return html_to_text(s) if is_html(s) else plain_to_text(s)


# ----------------------------------------------------------------------------- items
# "Item 5.02", "ITEM 5.02.", "Item 5.02:", "Item  5. 02", "Items 5.02 and 9.01",
# "Item No. 5.02"; at the start of a line (block boundary)
_ITEM_HEAD_LINE = re.compile(
    r"^\s*(?:\(?[a-z0-9]\)\s*)?items?\s*\.?\s*(?:no\.?\s*)?"
    r"(\d{1,2})\s*\.\s*(\d{1,2})(?!\d)",
    re.I,
)
# no word boundary after the code: inline tags vanish, so "Item 5.02Departure" occurs;
# "Item. 5.02" and "Item.5.02." occur too
_ITEM_HEAD = re.compile(
    r"(?im)^[ \t]*(?:\(?[a-z0-9]\)[ \t]*)?items?[ \t]*\.?[ \t]*(?:no\.?[ \t]*)?"
    r"(\d{1,2})[ \t]*\.[ \t]*(\d{1,2})(?!\d)"
)
# official item titles, used when the number is missing or mistyped
# ("5.02 Departure of ...", "Item 5.05. Departure of Directors or Certain Officers")
ITEM_TITLES = {
    "5.02": re.compile(
        r"departure\s+of\s+(?:a\s+)?directors?\s+or\s+(?:certain|principal)\s+officers?",
        re.I,
    ),
}
_TITLE_LINE = re.compile(
    r"(?im)^[ \t]*(?:\d{1,2}[ \t]*\.[ \t]*\d{2}[ \t.:-]*)?(?=departure\s+of\s)"
)
_SIGNATURE = re.compile(
    r"(?im)^[ \t]*signatures?[ \t]*\.?[ \t]*$|"
    r"pursuant to the requirements of the securities exchange act of 1934,? "
    r"(?:as amended,? )?the registrant has duly caused"
)


def item_code(major: str, minor: str) -> str:
    return f"{int(major)}.{int(minor):02d}"


def item_headings(text: str) -> list[tuple[int, str]]:
    """[(char offset, item code)] of every Item heading at a line start. A heading
    whose line (or next line) carries an official item title gets that item's code;
    a line that starts with the title alone counts as a heading of that item."""
    out: dict[int, str] = {}

    def titled(pos: int) -> str | None:
        nl = text.find("\n", pos)
        nl = len(text) if nl < 0 else nl
        end = nl
        if nl - pos < 20:  # bare "Item 5.02" line: the title is on the next line
            nl2 = text.find("\n", nl + 1)
            end = len(text) if nl2 < 0 else nl2
        window = text[pos:end][:400]
        for code, rx in ITEM_TITLES.items():
            if rx.search(window):
                return code
        return None

    for m in _ITEM_HEAD.finditer(text):
        out[m.start()] = titled(m.start()) or item_code(m.group(1), m.group(2))
    for m in _TITLE_LINE.finditer(text):
        line_start = text.rfind("\n", 0, m.start()) + 1
        if line_start in out or m.start() in out:
            continue
        code = titled(m.start())
        if code:
            out[m.start()] = code
    return sorted(out.items())


def item_section(text: str, code: str) -> str | None:
    """Text of Item ``code`` (heading line included) up to the next Item heading of a
    different code or the signature block. Several headings for the same item (a
    cover-page list, a repeated heading) -> the longest section. None if absent."""
    heads = item_headings(text)
    sig = [m.start() for m in _SIGNATURE.finditer(text)]
    best = None
    for k, (pos, c) in enumerate(heads):
        if c != code:
            continue
        end = len(text)
        for pos2, c2 in heads[k + 1 :]:
            if c2 != code:
                end = pos2
                break
        for sp in sig:
            if pos < sp < end:
                end = sp
                break
        sec = text[pos:end].strip()
        if best is None or len(sec) > len(best):
            best = sec
    return best


# ----------------------------------------------------------------------------- sentences
_ABBREV = (
    "mr|mrs|ms|dr|prof|sr|jr|st|inc|corp|co|ltd|llc|l\\.p|lp|plc|no|nos|vs|"
    "approx|e\\.g|i\\.e|u\\.s|u\\.k|n\\.a|s\\.a|n\\.v|b\\.v|ave|dept|est|fig|"
    "jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec|gen|gov|sen|rep|hon|"
    "messrs|mmes|esq|ph\\.d|m\\.d|cpa|cfa|a\\.m|p\\.m|pp|para|sec|art|ch|vol"
)
_ABBREV_END = re.compile(r"(?i)(?:^|[\s(])(?:" + _ABBREV + r")\.$")
_INITIAL_END = re.compile(r"(?:^|\s)[A-Z]\.$")
_SPLIT = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[\"'(\[]?[A-Z0-9$])")


def sentences(text: str) -> list[str]:
    """Split into sentences: every line (block) is split on terminal punctuation
    not after common abbreviations or single initials."""
    out: list[str] = []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        start = 0
        for m in _SPLIT.finditer(line):
            head = line[start : m.start()].rstrip("\"')]")
            if _ABBREV_END.search(head) or _INITIAL_END.search(head):
                continue
            seg = line[start : m.start()].strip()
            if seg:
                out.append(seg)
            start = m.end()
        seg = line[start:].strip()
        if seg:
            out.append(seg)
    return out


def paragraphs(text: str) -> list[str]:
    return [p for p in text.split("\n") if p.strip()]

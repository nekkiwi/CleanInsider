"""Parse SEC Form 4 (``ownershipDocument``) XML into immutable dataclasses.

The parser is deliberately defensive: EDGAR Form 4 documents are produced by
hundreds of different filer agents and optional fields are frequently missing,
empty, carry only a ``footnoteId`` instead of a ``value``, or contain numbers
with thousands separators. Missing/garbled optional data becomes ``None`` / ``""``
rather than an exception. Only structurally unusable documents (malformed XML,
wrong root element, DTD/entity declarations) raise :class:`Form4ParseError`.
"""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, datetime
from types import MappingProxyType
from zoneinfo import ZoneInfo

__all__ = [
    "ET_TZ",
    "TEN_B5_ONE_RE",
    "Form4Filing",
    "Form4ParseError",
    "Form4Transaction",
    "ReportingOwner",
    "parse_form4_xml",
]

ET_TZ = ZoneInfo("America/New_York")

#: Matches Rule 10b5-1 trading-plan mentions, tolerant of the various dash
#: characters filers paste in (hyphen, non-breaking hyphen, en/em dash).
TEN_B5_ONE_RE = re.compile(r"10b5\s*[-‐‑‒–—]\s*1|Rule\s+10b5", re.IGNORECASE)

_UTF8_BOM = b"\xef\xbb\xbf"
_FORBIDDEN_DECL_RE = re.compile(rb"<!\s*(DOCTYPE|ENTITY)", re.IGNORECASE)
_DATE_RE = re.compile(r"(\d{4})-(\d{2})-(\d{2})")
_NUMBER_JUNK_RE = re.compile(r"[,\s$]")
_WS_RE = re.compile(r"\s+")
_TRUE_STRINGS = frozenset({"1", "true", "yes", "y", "t"})
_MISSING_TICKERS = frozenset({"", "NONE", "N/A", "NA", "NULL", "-"})
_TICKER_SPLIT_RE = re.compile(r"[,;/\s]+")
_DASH_CLASS_RE = re.compile(r"[A-Z]{1,6}-[A-Z]{1,2}")


class Form4ParseError(ValueError):
    """Raised when a document cannot be interpreted as a Form 4 at all."""


@dataclass(frozen=True)
class ReportingOwner:
    cik: str
    name: str
    is_officer: bool
    is_director: bool
    is_ten_percent_owner: bool
    is_other: bool
    officer_title: str  # "" if none


@dataclass(frozen=True)
class Form4Transaction:
    security_title: str
    transaction_date: date | None
    code: str
    shares: float | None
    price: float | None
    acquired_disposed: str
    shares_owned_after: float | None
    direct_indirect: str
    footnote_ids: tuple[str, ...]

    @property
    def value(self) -> float | None:
        """Dollar value ``shares * price``; ``None`` if either is unknown."""
        if self.shares is None or self.price is None:
            return None
        return self.shares * self.price

    @property
    def is_open_market_purchase(self) -> bool:
        # Transaction code P alone, like OpenInsider/research: filers sometimes
        # mis-tick the A/D box on a purchase (source-parity sample: 1 of 150).
        return self.code == "P"


@dataclass(frozen=True)
class Form4Filing:
    accession: str
    accepted_at: datetime | None  # tz-aware America/New_York
    document_type: str
    period_of_report: date | None
    issuer_cik: str
    issuer_name: str
    ticker: str  # upper-cased, stripped; "" if missing / "NONE"
    owners: tuple[ReportingOwner, ...]
    transactions: tuple[Form4Transaction, ...]
    footnotes: Mapping[str, str] = field(hash=False)
    aff_10b5_1: bool | None
    remarks: str = ""

    def purchases(self) -> tuple[Form4Transaction, ...]:
        """Non-derivative open-market purchases (transaction code ``P``)."""
        return tuple(t for t in self.transactions if t.is_open_market_purchase)

    @property
    def purchase_value(self) -> float | None:
        """Total open-market purchase value of the filing: sum of shares x price
        over its code-P rows (= OpenInsider's per-filing "Value" used by
        research); ``None`` if no purchase has a value."""
        values = [v for v in (t.value for t in self.purchases()) if v is not None]
        return sum(values) if values else None

    @property
    def primary_owner(self) -> ReportingOwner | None:
        return self.owners[0] if self.owners else None

    @property
    def purchase_footnotes_mention_10b5_1(self) -> bool:
        """Any footnote referenced by a purchase transaction mentions 10b5-1."""
        ids = {fid for t in self.purchases() for fid in t.footnote_ids}
        return any(TEN_B5_ONE_RE.search(self.footnotes.get(fid, "")) for fid in ids)

    @property
    def any_footnote_mentions_10b5_1(self) -> bool:
        """Any footnote in the document (or the remarks) mentions 10b5-1."""
        texts = [*self.footnotes.values(), self.remarks]
        return any(TEN_B5_ONE_RE.search(text) for text in texts)

    @property
    def is_10b5_1(self) -> bool:
        """True if the filer ticked the 10b5-1 box or a purchase footnote says so."""
        return self.aff_10b5_1 is True or self.purchase_footnotes_mention_10b5_1


# ---------------------------------------------------------------------------
# Conversion helpers
# ---------------------------------------------------------------------------


def _clean(text: str | None) -> str:
    return _WS_RE.sub(" ", text).strip() if text else ""


def _text(el: ET.Element | None, path: str) -> str:
    if el is None:
        return ""
    found = el.find(path)
    if found is None:
        return ""
    return _clean("".join(found.itertext()))


def _to_float(raw: str) -> float | None:
    cleaned = _NUMBER_JUNK_RE.sub("", raw or "")
    if not cleaned:
        return None
    try:
        num = float(cleaned)
    except ValueError:
        return None
    return num if math.isfinite(num) else None


def _to_bool(raw: str) -> bool:
    return (raw or "").strip().lower() in _TRUE_STRINGS


def _to_optional_bool(raw: str) -> bool | None:
    return _to_bool(raw) if (raw or "").strip() else None


def _to_date(raw: str) -> date | None:
    match = _DATE_RE.search(raw or "")
    if match is None:
        return None
    try:
        return date(int(match.group(1)), int(match.group(2)), int(match.group(3)))
    except ValueError:
        return None


def _normalize_ticker(raw: str) -> str:
    """Upper-case symbol; multi-class lists ("GEF, GEF-B", "HEI, HEI.A") keep
    the FIRST symbol (what OpenInsider / research used); a dash class suffix
    becomes the dot form Alpaca uses ("BRK-B" -> "BRK.B")."""
    ticker = (raw or "").strip().upper()
    if ticker in _MISSING_TICKERS:
        return ""
    first = next((t for t in _TICKER_SPLIT_RE.split(ticker) if t), "")
    if first in _MISSING_TICKERS:
        return ""
    if _DASH_CLASS_RE.fullmatch(first):
        first = first.replace("-", ".")
    return first


def _to_eastern(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=ET_TZ)
    return dt.astimezone(ET_TZ)


def _local_name(tag: object) -> str:
    if not isinstance(tag, str):  # comments / processing instructions
        return ""
    return tag.rsplit("}", 1)[-1]


def _strip_namespaces(root: ET.Element) -> None:
    for el in root.iter():
        if isinstance(el.tag, str) and "}" in el.tag:
            el.tag = _local_name(el.tag)


# ---------------------------------------------------------------------------
# Section parsers
# ---------------------------------------------------------------------------


def _parse_owner(el: ET.Element) -> ReportingOwner:
    rel = el.find("reportingOwnerRelationship")
    return ReportingOwner(
        cik=_text(el, "reportingOwnerId/rptOwnerCik"),
        name=_text(el, "reportingOwnerId/rptOwnerName"),
        is_officer=_to_bool(_text(rel, "isOfficer")),
        is_director=_to_bool(_text(rel, "isDirector")),
        is_ten_percent_owner=_to_bool(_text(rel, "isTenPercentOwner")),
        is_other=_to_bool(_text(rel, "isOther")),
        officer_title=_text(rel, "officerTitle"),
    )


def _footnote_ids(el: ET.Element) -> tuple[str, ...]:
    ids: list[str] = []
    for ref in el.iter("footnoteId"):
        fid = (ref.get("id") or "").strip()
        if fid and fid not in ids:
            ids.append(fid)
    return tuple(ids)


def _parse_transaction(el: ET.Element) -> Form4Transaction:
    return Form4Transaction(
        security_title=_text(el, "securityTitle/value"),
        transaction_date=_to_date(_text(el, "transactionDate/value")),
        code=_text(el, "transactionCoding/transactionCode").upper(),
        shares=_to_float(_text(el, "transactionAmounts/transactionShares/value")),
        price=_to_float(_text(el, "transactionAmounts/transactionPricePerShare/value")),
        acquired_disposed=_text(
            el, "transactionAmounts/transactionAcquiredDisposedCode/value"
        ).upper(),
        shares_owned_after=_to_float(
            _text(el, "postTransactionAmounts/sharesOwnedFollowingTransaction/value")
        ),
        direct_indirect=_text(
            el, "ownershipNature/directOrIndirectOwnership/value"
        ).upper(),
        footnote_ids=_footnote_ids(el),
    )


def _parse_footnotes(root: ET.Element) -> dict[str, str]:
    notes: dict[str, str] = {}
    for el in root.findall("footnotes/footnote"):
        fid = (el.get("id") or "").strip()
        if fid:
            notes[fid] = _clean("".join(el.itertext()))
    return notes


def _parse_root(xml_bytes: bytes) -> ET.Element:
    if not isinstance(xml_bytes, (bytes, bytearray)):
        raise Form4ParseError(f"expected bytes, got {type(xml_bytes).__name__}")
    data = bytes(xml_bytes).lstrip()
    if data.startswith(_UTF8_BOM):
        data = data[len(_UTF8_BOM) :].lstrip()
    if not data:
        raise Form4ParseError("empty document")
    if _FORBIDDEN_DECL_RE.search(data):
        raise Form4ParseError("DOCTYPE/ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(data)
    except ET.ParseError as exc:
        raise Form4ParseError(f"malformed XML: {exc}") from exc
    _strip_namespaces(root)
    if root.tag != "ownershipDocument":
        raise Form4ParseError(f"unexpected root element <{root.tag}>")
    return root


def parse_form4_xml(
    xml_bytes: bytes, accession: str, accepted_at: datetime | None = None
) -> Form4Filing:
    """Parse a Form 4 primary XML document.

    ``accepted_at`` is normalised to America/New_York (naive values are assumed
    to already be Eastern time, which is how EDGAR reports acceptance times).
    Documents whose ``documentType`` is not ``4`` are still returned; callers
    filter on :attr:`Form4Filing.document_type`.
    """
    root = _parse_root(xml_bytes)
    owners = tuple(_parse_owner(el) for el in root.findall("reportingOwner"))
    transactions = tuple(
        _parse_transaction(el)
        for el in root.findall("nonDerivativeTable/nonDerivativeTransaction")
    )
    return Form4Filing(
        accession=(accession or "").strip(),
        accepted_at=_to_eastern(accepted_at),
        document_type=_text(root, "documentType"),
        period_of_report=_to_date(_text(root, "periodOfReport")),
        issuer_cik=_text(root, "issuer/issuerCik"),
        issuer_name=_text(root, "issuer/issuerName"),
        ticker=_normalize_ticker(_text(root, "issuer/issuerTradingSymbol")),
        owners=owners,
        transactions=transactions,
        footnotes=MappingProxyType(_parse_footnotes(root)),
        aff_10b5_1=_to_optional_bool(_text(root, "aff10b5One")),
        remarks=_text(root, "remarks"),
    )

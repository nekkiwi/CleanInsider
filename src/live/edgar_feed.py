"""Real-time SEC EDGAR Form 4 ingestion.

Pipeline per poll::

    atom "getcurrent" feed  ->  filter new Form 4 accessions  ->  filing index
    page (accepted time + primary XML link)  ->  Form 4 XML  ->  Form4Filing

SEC fair-access rules: a descriptive ``User-Agent`` with a contact e-mail, at
most 10 requests/second, and back off when throttled (HTTP 429/403) or when
the service is degraded (5xx).
"""

from __future__ import annotations

import html as html_lib
import logging
import random
import re
import threading
import time
import xml.etree.ElementTree as ET
from collections import OrderedDict
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import date, datetime, timezone
from email.utils import parsedate_to_datetime
from html.parser import HTMLParser
from urllib.parse import urljoin, urlsplit

import requests

from src.live.form4 import ET_TZ, Form4Filing, Form4ParseError, parse_form4_xml

__all__ = [
    "DEFAULT_FEED_URL",
    "SEC_BASE_URL",
    "AtomEntry",
    "EdgarClient",
    "EdgarHTTPError",
    "EdgarPoller",
    "FeedParseError",
    "FetchResult",
    "RateLimiter",
    "daily_index_url",
    "filing_index_url",
    "filter_new_form4",
    "parse_atom",
    "parse_daily_form4_index",
    "parse_filing_index",
]

logger = logging.getLogger(__name__)

SEC_BASE_URL = "https://www.sec.gov"
DEFAULT_FEED_URL = (
    "https://www.sec.gov/cgi-bin/browse-edgar?action=getcurrent&type=4"
    "&company=&dateb=&owner=include&count=100&output=atom"
)

_ATOM_NS = "{http://www.w3.org/2005/Atom}"
_UTF8_BOM = b"\xef\xbb\xbf"
_FORBIDDEN_DECL_RE = re.compile(rb"<!\s*(DOCTYPE|ENTITY)", re.IGNORECASE)
_ACC_DASHED = r"(\d{10}-\d{2}-\d{6})"
_SUMMARY_ACC_RE = re.compile(r"AccNo:\s*(?:</b>)?\s*" + _ACC_DASHED, re.IGNORECASE)
_ID_ACC_RE = re.compile(r"accession-number=" + _ACC_DASHED)
_LINK_ACC_RE = re.compile(r"/" + _ACC_DASHED + r"-index")
_LINK_FOLDER_RE = re.compile(r"/data/\d+/(\d{10})(\d{2})(\d{6})/")
_LINK_CIK_RE = re.compile(r"/data/(\d+)/")
_ACCEPTED_RE = re.compile(r"Accepted\s+(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2})")
_TAG_RE = re.compile(r"<[^>]+>")

_RETRYABLE_STATUS = frozenset({403, 408, 429})
_PERMANENT_HTTP_STATUS = frozenset({400, 404, 410})


class FeedParseError(ValueError):
    """The atom feed document as a whole could not be parsed."""


class EdgarHTTPError(RuntimeError):
    """An EDGAR request failed (non-retryable status or retries exhausted)."""

    def __init__(self, url: str, status: int | None, message: str) -> None:
        super().__init__(f"{message} (status={status}, url={url})")
        self.url = url
        self.status = status


# ---------------------------------------------------------------------------
# Atom feed
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AtomEntry:
    accession: str
    title: str
    form_type: str
    index_url: str
    updated: datetime  # tz-aware, America/New_York
    cik: str  # CIK from the link path (reporting owner OR issuer)


def _prepare_xml(xml_bytes: bytes) -> bytes:
    data = bytes(xml_bytes).lstrip()
    if data.startswith(_UTF8_BOM):
        data = data[len(_UTF8_BOM) :].lstrip()
    return data


def _child_text(el: ET.Element, name: str) -> str:
    found = el.find(_ATOM_NS + name)
    if found is None or found.text is None:
        return ""
    return found.text.strip()


def _entry_accession(summary: str, entry_id: str, link: str) -> str | None:
    for regex, text in (
        (_SUMMARY_ACC_RE, summary),
        (_ID_ACC_RE, entry_id),
        (_LINK_ACC_RE, link),
    ):
        match = regex.search(text)
        if match:
            return match.group(1)
    match = _LINK_FOLDER_RE.search(link)
    if match:
        return "-".join(match.groups())
    return None


def _parse_entry(el: ET.Element) -> AtomEntry:
    title = _child_text(el, "title")
    link_el = el.find(_ATOM_NS + "link")
    href = (link_el.get("href") or "").strip() if link_el is not None else ""
    if not href:
        raise ValueError("entry has no link")
    index_url = urljoin(SEC_BASE_URL, href)
    accession = _entry_accession(
        _child_text(el, "summary"), _child_text(el, "id"), index_url
    )
    if accession is None:
        raise ValueError(f"no accession number found (link={index_url})")
    updated_raw = _child_text(el, "updated")
    updated = datetime.fromisoformat(updated_raw.replace("Z", "+00:00"))
    if updated.tzinfo is None:
        updated = updated.replace(tzinfo=ET_TZ)
    category = el.find(_ATOM_NS + "category")
    form_type = (category.get("term") or "").strip() if category is not None else ""
    if not form_type:
        form_type = title.split(" - ", 1)[0].strip()
    cik_match = _LINK_CIK_RE.search(index_url)
    return AtomEntry(
        accession=accession,
        title=title,
        form_type=form_type,
        index_url=index_url,
        updated=updated.astimezone(ET_TZ),
        cik=cik_match.group(1) if cik_match else "",
    )


def parse_atom(xml_bytes: bytes) -> list[AtomEntry]:
    """Parse the EDGAR "getcurrent" atom feed (feed order, newest first).

    Individual malformed entries are skipped with a warning; only an
    unparseable document raises :class:`FeedParseError`.
    """
    data = _prepare_xml(xml_bytes)
    if not data:
        raise FeedParseError("empty feed document")
    if _FORBIDDEN_DECL_RE.search(data):
        raise FeedParseError("DOCTYPE/ENTITY declarations are not allowed")
    try:
        root = ET.fromstring(data)
    except ET.ParseError as exc:
        raise FeedParseError(f"malformed atom XML: {exc}") from exc
    if root.tag != _ATOM_NS + "feed":
        raise FeedParseError(f"unexpected root element <{root.tag}>")
    entries: list[AtomEntry] = []
    for position, el in enumerate(root.findall(_ATOM_NS + "entry")):
        try:
            entries.append(_parse_entry(el))
        except ValueError as exc:  # includes bad isoformat timestamps
            logger.warning("Skipping malformed atom entry #%d: %s", position, exc)
    return entries


def filter_new_form4(
    entries: Iterable[AtomEntry], is_known: Callable[[str], bool]
) -> list[AtomEntry]:
    """Keep original Form 4 entries not yet known, deduped, oldest first.

    ``type=4`` on the feed is a prefix filter, so titles like ``4/A``,
    ``40-F`` or ``424B2`` also appear; only titles starting with ``"4 "`` are
    kept (amendments are excluded on purpose). Each filing is listed twice
    (Reporting + Issuer); the first occurrence wins.
    """
    seen: set[str] = set()
    fresh: list[AtomEntry] = []
    for entry in entries:
        if not entry.title.startswith("4 ") or entry.accession in seen:
            continue
        seen.add(entry.accession)
        if is_known(entry.accession):
            continue
        fresh.append(entry)
    # Feed is newest-first: reverse so ties keep chronological order, then sort.
    return sorted(reversed(fresh), key=lambda e: e.updated)


# ---------------------------------------------------------------------------
# Filing index page
# ---------------------------------------------------------------------------


class _HrefCollector(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.hrefs: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() != "a":
            return
        for name, value in attrs:
            if name.lower() == "href" and value:
                self.hrefs.append(value.strip())


def _is_primary_xml(href: str) -> bool:
    path = urlsplit(href).path
    if not path.lower().endswith(".xml"):
        return False
    # Rendered (human-readable) copies live under xslF345X0N/ style folders.
    return not any(seg.lower().startswith("xsl") for seg in path.split("/")[:-1])


def parse_filing_index(
    html: str, base_url: str = SEC_BASE_URL
) -> tuple[str | None, datetime | None]:
    """Return ``(absolute primary XML url, accepted_at)`` from a ``-index.htm``.

    ``accepted_at`` is tz-aware America/New_York; either element is ``None``
    when it cannot be found.
    """
    collector = _HrefCollector()
    collector.feed(html or "")
    collector.close()
    xml_url = next(
        (urljoin(base_url, h) for h in collector.hrefs if _is_primary_xml(h)), None
    )
    text = html_lib.unescape(_TAG_RE.sub(" ", html or ""))
    accepted_at: datetime | None = None
    match = _ACCEPTED_RE.search(text)
    if match:
        try:
            naive = datetime.strptime(
                " ".join(match.group(1).split()), "%Y-%m-%d %H:%M:%S"
            )
        except ValueError:
            logger.warning("Unparseable Accepted timestamp %r", match.group(1))
        else:
            accepted_at = naive.replace(tzinfo=ET_TZ)
    return xml_url, accepted_at


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------


class RateLimiter:
    """Thread-safe minimum-interval limiter (``max_per_second`` evenly spaced)."""

    def __init__(
        self,
        max_per_second: float = 8,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if max_per_second <= 0:
            raise ValueError("max_per_second must be > 0")
        self._interval = 1.0 / max_per_second
        self._clock = clock
        self._sleep = sleep
        self._lock = threading.Lock()
        self._next_allowed: float | None = None

    def acquire(self) -> None:
        """Block until a request slot is available."""
        with self._lock:
            now = self._clock()
            if self._next_allowed is not None and now < self._next_allowed:
                self._sleep(self._next_allowed - now)
                now = self._next_allowed
            self._next_allowed = now + self._interval


def _parse_retry_after(value: str | None, now: datetime | None = None) -> float | None:
    if not value:
        return None
    value = value.strip()
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:
        return None
    reference = now or datetime.now(when.tzinfo)
    return max(0.0, (when - reference).total_seconds())


class EdgarClient:
    """Rate-limited, retrying GET client for sec.gov."""

    def __init__(
        self,
        user_agent: str,
        session: requests.Session | None = None,
        max_per_second: float = 8,
        max_retries: int = 5,
        timeout: float = 20,
        sleep: Callable[[float], None] = time.sleep,
        backoff_base: float = 1.0,
        backoff_max: float = 60.0,
        rng: Callable[[], float] = random.random,
    ) -> None:
        user_agent = (user_agent or "").strip()
        if "@" not in user_agent:
            raise ValueError(
                "SEC requires a User-Agent of the form '<AppName> <contact email>'"
            )
        if max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        self.user_agent = user_agent
        self.headers = {
            "User-Agent": user_agent,
            "Accept-Encoding": "gzip, deflate",
        }
        self._session = session if session is not None else requests.Session()
        session_headers = getattr(self._session, "headers", None)
        if session_headers is not None:
            session_headers.update(self.headers)
        self._max_retries = max_retries
        self._timeout = timeout
        self._sleep = sleep
        self._backoff_base = backoff_base
        self._backoff_max = backoff_max
        self._rng = rng
        self._limiter = RateLimiter(max_per_second, sleep=sleep)

    def _backoff(self, attempt: int, retry_after: float | None) -> float:
        if retry_after is not None:
            return min(retry_after, self._backoff_max)
        ceiling = min(self._backoff_max, self._backoff_base * (2**attempt))
        return ceiling / 2 + self._rng() * ceiling / 2  # "equal jitter"

    def get(self, url: str) -> bytes:
        """GET ``url`` and return the body, retrying transient failures."""
        last_error = "no attempt made"
        last_status: int | None = None
        for attempt in range(self._max_retries + 1):
            self._limiter.acquire()
            retry_after: float | None = None
            try:
                resp = self._session.get(
                    url, headers=self.headers, timeout=self._timeout
                )
            except (
                requests.ConnectionError,
                requests.Timeout,
                requests.exceptions.ChunkedEncodingError,
            ) as exc:
                last_error, last_status = f"{type(exc).__name__}: {exc}", None
            except requests.RequestException as exc:
                raise EdgarHTTPError(url, None, f"request failed: {exc}") from exc
            else:
                status = resp.status_code
                if 200 <= status < 300:
                    return resp.content
                last_status, last_error = status, f"HTTP {status}"
                if status not in _RETRYABLE_STATUS and status < 500:
                    raise EdgarHTTPError(url, status, "non-retryable HTTP status")
                retry_after = _parse_retry_after(resp.headers.get("Retry-After"))
            if attempt >= self._max_retries:
                break
            delay = self._backoff(attempt, retry_after)
            logger.warning(
                "EDGAR GET %s failed (%s); retry %d/%d in %.2fs",
                url,
                last_error,
                attempt + 1,
                self._max_retries,
                delay,
            )
            self._sleep(delay)
        raise EdgarHTTPError(
            url,
            last_status,
            f"giving up after {self._max_retries} retries: {last_error}",
        )


# ---------------------------------------------------------------------------
# Poller
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FetchResult:
    entry: AtomEntry
    filing: Form4Filing | None
    error: str | None
    # detection latency (monitoring): when the poll that listed this entry got
    # the feed, and when the index page + XML were fetched and parsed
    seen_at: datetime | None = None
    fetched_at: datetime | None = None
    # transient failure the poller will retry on a later poll: the caller must
    # NOT mark the accession as known (that would stop the retry for good)
    retryable: bool = False


class EdgarPoller:
    """Fetch the current Form 4 feed and resolve each new filing to XML.

    Dedupe layers: the caller's ``is_known`` (persistent) plus an in-process
    LRU of accessions already returned. A filing that failed for a transient
    reason (network / throttling after retries) is *not* remembered, so it is
    retried on later polls, up to ``max_attempts_per_filing`` times; permanent
    failures (unparseable XML, missing primary document, 404) are remembered
    immediately so they are reported once.
    """

    def __init__(
        self,
        client: EdgarClient,
        is_known: Callable[[str], bool],
        feed_url: str = DEFAULT_FEED_URL,
        logger: logging.Logger | None = None,
        seen_cache_size: int = 20_000,
        max_attempts_per_filing: int = 3,
        now: Callable[[], datetime] | None = None,
    ) -> None:
        self._client = client
        self._now = now or (lambda: datetime.now(timezone.utc))
        self._is_known = is_known
        self._feed_url = feed_url
        self._log = logger if logger is not None else logging.getLogger(__name__)
        self._seen: OrderedDict[str, None] = OrderedDict()
        self._seen_cache_size = max(1, seen_cache_size)
        self._failures: dict[str, int] = {}
        # first poll that listed a filing still being retried (latency log)
        self._first_seen: dict[str, datetime] = {}
        self._max_attempts = max(1, max_attempts_per_filing)

    def _remember(self, accession: str) -> None:
        self._failures.pop(accession, None)
        self._first_seen.pop(accession, None)
        self._seen[accession] = None
        self._seen.move_to_end(accession)
        while len(self._seen) > self._seen_cache_size:
            self._seen.popitem(last=False)

    def _known(self, accession: str) -> bool:
        if accession in self._seen:
            self._seen.move_to_end(accession)
            return True
        return bool(self._is_known(accession))

    def _record_transient_failure(self, accession: str) -> None:
        count = self._failures.get(accession, 0) + 1
        if count >= self._max_attempts:
            self._log.error(
                "Giving up on %s after %d failed attempts", accession, count
            )
            self._remember(accession)
        else:
            self._failures[accession] = count

    def _fetch_filing(self, entry: AtomEntry) -> Form4Filing:
        index_html = self._client.get(entry.index_url).decode("utf-8", errors="replace")
        xml_url, accepted_at = parse_filing_index(index_html)
        if xml_url is None:
            raise Form4ParseError("no primary XML document in filing index")
        if accepted_at is None:
            self._log.warning(
                "No Accepted time on %s; falling back to feed timestamp",
                entry.index_url,
            )
            accepted_at = entry.updated
        return parse_form4_xml(self._client.get(xml_url), entry.accession, accepted_at)

    def poll_once(self) -> list[FetchResult]:
        """One poll cycle. Feed-level failures raise; per-filing ones don't.

        Raises:
            EdgarHTTPError: the feed itself could not be fetched.
            FeedParseError: the feed document could not be parsed.
        """
        entries = parse_atom(self._client.get(self._feed_url))
        seen_at = self._now()
        new_entries = filter_new_form4(entries, self._known)
        results: list[FetchResult] = []
        for entry in new_entries:
            filing: Form4Filing | None = None
            error: str | None = None
            first_seen = self._first_seen.get(entry.accession, seen_at)
            try:
                filing = self._fetch_filing(entry)
            except Form4ParseError as exc:
                error = f"parse error: {exc}"
                self._log.warning("Form 4 %s unparseable: %s", entry.accession, exc)
                self._remember(entry.accession)
            except EdgarHTTPError as exc:
                error = f"http error: {exc}"
                self._log.warning("Form 4 %s fetch failed: %s", entry.accession, exc)
                if exc.status in _PERMANENT_HTTP_STATUS:
                    self._remember(entry.accession)
                else:
                    self._record_transient_failure(entry.accession)
            except Exception as exc:  # noqa: BLE001 - isolate one bad filing
                error = f"unexpected error: {type(exc).__name__}: {exc}"
                self._log.error(
                    "Unexpected error processing %s", entry.accession, exc_info=True
                )
                self._record_transient_failure(entry.accession)
            else:
                self._remember(entry.accession)
            retryable = error is not None and entry.accession in self._failures
            if retryable:
                self._first_seen.setdefault(entry.accession, first_seen)
            results.append(
                FetchResult(
                    entry=entry,
                    filing=filing,
                    error=error,
                    seen_at=first_seen,
                    fetched_at=self._now(),
                    retryable=retryable,
                )
            )
        return results


# ---------------------------------------------------------------------------
# EDGAR daily index (missed-filing audit, src/live/coverage.py)
# ---------------------------------------------------------------------------
_IDX_FILE_RE = re.compile(r"edgar/data/(\d+)/" + _ACC_DASHED + r"\.txt\s*$")


def daily_index_url(day: date, base_url: str = SEC_BASE_URL) -> str:
    """``form.YYYYMMDD.idx``: every filing of one EDGAR business day, sorted by
    form type; published after the day ends (fetch it the next morning)."""
    q = (day.month - 1) // 3 + 1
    return (
        f"{base_url}/Archives/edgar/daily-index/{day.year}/QTR{q}/"
        f"form.{day.strftime('%Y%m%d')}.idx"
    )


def filing_index_url(cik: str, accession: str, base_url: str = SEC_BASE_URL) -> str:
    folder = accession.replace("-", "")
    return f"{base_url}/Archives/edgar/data/{int(cik)}/{folder}/{accession}-index.htm"


def parse_daily_form4_index(text: str) -> dict[str, str]:
    """Original Form 4 filings (not ``4/A``) in a ``form.*.idx`` file:
    ``{accession: cik}``. Each filing is listed once per filer (issuer and
    reporting owner); the first row wins. Rows are fixed-width with the form
    type first and the archive path (``edgar/data/<cik>/<accession>.txt``) last.
    """
    out: dict[str, str] = {}
    for line in (text or "").splitlines():
        parts = line.split(None, 1)
        if not parts or parts[0] != "4":
            continue
        m = _IDX_FILE_RE.search(line)
        if m and m.group(2) not in out:
            out[m.group(2)] = m.group(1)
    return out

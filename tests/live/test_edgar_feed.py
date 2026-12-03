"""Tests for src.live.edgar_feed (no network: fixtures + fake HTTP session)."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from pathlib import Path

import pytest
import requests

from src.live.edgar_feed import (
    DEFAULT_FEED_URL,
    EdgarClient,
    EdgarHTTPError,
    EdgarPoller,
    FeedParseError,
    RateLimiter,
    _parse_retry_after,
    filter_new_form4,
    parse_atom,
    parse_filing_index,
)
from src.live.form4 import ET_TZ

FIXTURES = Path(__file__).parent / "fixtures" / "edgar"
UA = "CleanInsiderBot admin@example.com"


def _bytes(name: str) -> bytes:
    return (FIXTURES / name).read_bytes()


# --------------------------------------------------------------------------
# Fake HTTP plumbing
# --------------------------------------------------------------------------


class FakeResponse:
    def __init__(self, status_code: int = 200, content: bytes = b"", headers=None):
        self.status_code = status_code
        self.content = content
        self.headers = headers or {}


class FakeSession:
    """Returns queued responses per URL; the last item repeats when exhausted."""

    def __init__(self, routes: dict[str, list]):
        self.routes = {url: list(items) for url, items in routes.items()}
        self.headers: dict[str, str] = {}
        self.calls: list[tuple[str, dict, float]] = []

    def get(self, url, headers=None, timeout=None):
        self.calls.append((url, dict(headers or {}), timeout))
        queue = self.routes.get(url)
        if not queue:
            return FakeResponse(404, b"not found")
        item = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(item, BaseException):
            raise item
        return item

    def count(self, url: str) -> int:
        return sum(1 for c in self.calls if c[0] == url)


class SleepRecorder:
    def __init__(self):
        self.calls: list[float] = []

    def __call__(self, seconds: float) -> None:
        self.calls.append(seconds)

    @property
    def backoffs(self) -> list[float]:
        # ignore the tiny rate-limiter spacing sleeps
        return [s for s in self.calls if s > 0.05]


def _client(session, sleeper=None, **kw) -> EdgarClient:
    kw.setdefault("max_per_second", 1000)
    kw.setdefault("rng", lambda: 0.0)
    return EdgarClient(UA, session=session, sleep=sleeper or SleepRecorder(), **kw)


# --------------------------------------------------------------------------
# Atom feed parsing / filtering
# --------------------------------------------------------------------------


def test_parse_real_atom_snapshot():
    entries = parse_atom(_bytes("atom_form4.xml"))
    assert len(entries) == 100
    first = entries[0]
    assert first.accession == "0002109337-26-000023"
    assert first.title.startswith("4 - WANG CHUN KAI")
    assert first.form_type == "4"
    assert first.cik == "2109337"
    assert first.index_url == (
        "https://www.sec.gov/Archives/edgar/data/2109337/000210933726000023/"
        "0002109337-26-000023-index.htm"
    )
    assert first.updated == datetime(2026, 12, 3, 6, 33, 30, tzinfo=ET_TZ)
    assert all(e.updated.tzinfo is not None for e in entries)
    # prefix filter leaks other forms into the feed
    assert {"424B2", "485BXT", "40-F"} <= {e.form_type for e in entries}


def test_real_snapshot_dual_entries_deduped():
    entries = parse_atom(_bytes("atom_form4.xml"))
    form4 = [e for e in entries if e.title.startswith("4 ")]
    counts = Counter(e.accession for e in form4)
    assert max(counts.values()) >= 2  # Reporting + Issuer listings
    fresh = filter_new_form4(entries, lambda acc: False)
    assert len(fresh) == len(counts) == 29
    assert len({e.accession for e in fresh}) == len(fresh)
    assert [e.updated for e in fresh] == sorted(e.updated for e in fresh)


def test_synthetic_atom_skips_bad_entries(caplog):
    entries = parse_atom(_bytes("atom_synthetic_edge.xml"))
    # 8 entries: one without a link and one with a bad timestamp are skipped
    assert len(entries) == 6
    assert "Skipping malformed atom entry" in caplog.text
    baz = next(e for e in entries if e.title.startswith("4 - Baz"))
    # accession recovered from the link path; relative link made absolute
    assert baz.accession == "0000000606-26-000005"
    assert baz.index_url.startswith("https://www.sec.gov/Archives/")
    assert baz.form_type == "4"  # from title when <category> missing
    qux = next(e for e in entries if e.title.startswith("4 - Qux"))
    assert qux.updated.tzinfo == ET_TZ and qux.updated.hour == 10  # "Z" -> ET


def test_filter_excludes_amendments_and_other_forms_oldest_first():
    entries = parse_atom(_bytes("atom_synthetic_edge.xml"))
    fresh = filter_new_form4(entries, lambda acc: False)
    assert [e.accession for e in fresh] == [
        "0000000606-26-000005",  # 10:01
        "0000000808-26-000007",  # 10:03
        "0000000303-26-000002",  # 10:05 (dual entry, deduped)
    ]
    assert all(not e.title.startswith(("4/A", "40-F")) for e in fresh)
    # first occurrence (Issuer listing) wins the dedupe
    assert fresh[-1].title.startswith("4 - Foo Corp")


def test_filter_skips_known():
    entries = parse_atom(_bytes("atom_synthetic_edge.xml"))
    known = {"0000000808-26-000007"}
    fresh = filter_new_form4(entries, known.__contains__)
    assert [e.accession for e in fresh] == [
        "0000000606-26-000005",
        "0000000303-26-000002",
    ]


@pytest.mark.parametrize(
    "payload",
    [
        b"",
        b"<feed",
        b"<html><body>Too many requests</body></html>",
        b'<?xml version="1.0"?><!DOCTYPE feed [<!ENTITY a "b">]><feed/>',
    ],
)
def test_parse_atom_unparseable_raises(payload):
    with pytest.raises(FeedParseError):
        parse_atom(payload)


# --------------------------------------------------------------------------
# Filing index page
# --------------------------------------------------------------------------


def test_parse_real_filing_index():
    html = (FIXTURES / "index_owls_ceo_purchase.htm").read_text(encoding="utf-8")
    xml_url, accepted = parse_filing_index(html)
    assert xml_url == (
        "https://www.sec.gov/Archives/edgar/data/2025416/000210933726000023/"
        "primary_doc.xml"
    )
    assert accepted == datetime(2026, 12, 3, 6, 33, 30, tzinfo=ET_TZ)
    assert accepted.utcoffset() == timedelta(hours=-5)


def test_parse_real_filing_index_custom_filename():
    html = (FIXTURES / "index_nyc_multi_owner_purchase.htm").read_text(encoding="utf-8")
    xml_url, accepted = parse_filing_index(html)
    assert xml_url is not None and xml_url.endswith("/es260862044_4-arnyc.xml")
    assert "xsl" not in xml_url.lower()
    assert accepted == datetime(2026, 12, 2, 21, 35, 1, tzinfo=ET_TZ)


def test_parse_filing_index_missing_pieces():
    html = (
        '<a href="/Archives/x/xslF345X05/doc.xml">doc.html</a>'
        '<a href="/Archives/x/doc.txt">doc.txt</a>'
    )
    assert parse_filing_index(html) == (None, None)
    assert parse_filing_index("") == (None, None)


def test_parse_filing_index_relative_base():
    html = (
        '<div class="infoHead">Accepted</div>\n<div class="info">2026-07-01 '
        '16:05:09</div><a href="form4.XML">x</a>'
    )
    url, accepted = parse_filing_index(html, base_url="https://www.sec.gov/a/b/")
    assert url == "https://www.sec.gov/a/b/form4.XML"
    assert accepted == datetime(2026, 7, 1, 16, 5, 9, tzinfo=ET_TZ)
    assert accepted.utcoffset() == timedelta(hours=-4)  # EDT


# --------------------------------------------------------------------------
# RateLimiter
# --------------------------------------------------------------------------


def test_rate_limiter_spaces_requests():
    now = [0.0]
    slept: list[float] = []

    def sleep(s: float) -> None:
        slept.append(s)
        now[0] += s

    limiter = RateLimiter(max_per_second=2, clock=lambda: now[0], sleep=sleep)
    for _ in range(3):
        limiter.acquire()
    assert slept == pytest.approx([0.5, 0.5])
    now[0] += 10  # idle period: no sleep needed
    limiter.acquire()
    assert len(slept) == 2


def test_rate_limiter_rejects_bad_rate():
    with pytest.raises(ValueError):
        RateLimiter(max_per_second=0)


# --------------------------------------------------------------------------
# EdgarClient
# --------------------------------------------------------------------------


@pytest.mark.parametrize("ua", ["", "CleanInsiderBot", "   "])
def test_user_agent_requires_email(ua):
    with pytest.raises(ValueError):
        EdgarClient(ua, session=FakeSession({}))


def test_client_sets_headers():
    session = FakeSession({"u": [FakeResponse(200, b"ok")]})
    client = _client(session, timeout=7)
    assert client.get("u") == b"ok"
    url, headers, timeout = session.calls[0]
    assert headers["User-Agent"] == UA
    assert headers["Accept-Encoding"] == "gzip, deflate"
    assert timeout == 7
    assert session.headers["User-Agent"] == UA


def test_retry_on_429_then_success_honours_retry_after():
    session = FakeSession(
        {
            "u": [
                FakeResponse(429, headers={"Retry-After": "7"}),
                FakeResponse(200, b"x"),
            ]
        }
    )
    sleeper = SleepRecorder()
    assert _client(session, sleeper).get("u") == b"x"
    assert session.count("u") == 2
    assert sleeper.backoffs == [7.0]


def test_exponential_backoff_with_jitter_on_5xx_and_403():
    session = FakeSession(
        {
            "u": [
                FakeResponse(503),
                FakeResponse(403),
                FakeResponse(500),
                FakeResponse(200, b"ok"),
            ]
        }
    )
    sleeper = SleepRecorder()
    client = _client(session, sleeper, backoff_base=1.0, rng=lambda: 0.0)
    assert client.get("u") == b"ok"
    # equal jitter with rng=0 -> half of 1, 2, 4
    assert sleeper.backoffs == [0.5, 1.0, 2.0]


def test_backoff_capped_and_jittered():
    session = FakeSession({"u": [FakeResponse(502)] * 3 + [FakeResponse(200, b"")]})
    sleeper = SleepRecorder()
    client = _client(session, sleeper, backoff_base=10, backoff_max=15, rng=lambda: 1.0)
    client.get("u")
    assert sleeper.backoffs == [10.0, 15.0, 15.0]


def test_retry_on_connection_error_and_timeout():
    session = FakeSession(
        {
            "u": [
                requests.ConnectionError("reset"),
                requests.Timeout("slow"),
                FakeResponse(200, b"ok"),
            ]
        }
    )
    assert _client(session).get("u") == b"ok"
    assert session.count("u") == 3


def test_gives_up_after_max_retries():
    session = FakeSession({"u": [FakeResponse(503)]})
    with pytest.raises(EdgarHTTPError) as info:
        _client(session, max_retries=2).get("u")
    assert info.value.status == 503
    assert session.count("u") == 3  # 1 attempt + 2 retries


def test_non_retryable_status_fails_fast():
    session = FakeSession({"u": [FakeResponse(404)]})
    with pytest.raises(EdgarHTTPError) as info:
        _client(session).get("u")
    assert info.value.status == 404
    assert session.count("u") == 1


def test_retry_after_parsing():
    now = datetime(2026, 12, 3, 12, 0, 0, tzinfo=timezone.utc)
    later = format_datetime(now + timedelta(seconds=30), usegmt=True)
    assert _parse_retry_after(later, now=now) == pytest.approx(30)
    assert _parse_retry_after("12") == 12.0
    assert _parse_retry_after("-3") == 0.0
    assert _parse_retry_after("soon") is None
    assert _parse_retry_after(None) is None


def test_huge_retry_after_capped():
    session = FakeSession(
        {"u": [FakeResponse(429, headers={"Retry-After": "9999"}), FakeResponse(200)]}
    )
    sleeper = SleepRecorder()
    _client(session, sleeper, backoff_max=60).get("u")
    assert sleeper.backoffs == [60.0]


# --------------------------------------------------------------------------
# EdgarPoller
# --------------------------------------------------------------------------

BAZ_INDEX = (
    "https://www.sec.gov/Archives/edgar/data/606/000000060626000005/"
    "0000000606-26-000005-index.htm"
)
QUX_INDEX = (
    "https://www.sec.gov/Archives/edgar/data/808/000000080826000007/"
    "0000000808-26-000007-index.htm"
)
FOO_INDEX = (
    "https://www.sec.gov/Archives/edgar/data/202/000000030326000002/"
    "0000000303-26-000002-index.htm"
)
OWLS_XML = (
    "https://www.sec.gov/Archives/edgar/data/2025416/000210933726000023/"
    "primary_doc.xml"
)
BROKEN_XML = "https://www.sec.gov/Archives/edgar/data/808/broken.xml"
QUX_INDEX_HTML = (
    '<div class="infoHead">Accepted</div><div class="info">2026-12-03 10:02:41'
    '</div><a href="/Archives/edgar/data/808/broken.xml">broken.xml</a>'
).encode()


def _poller_routes(foo_responses):
    return {
        DEFAULT_FEED_URL: [FakeResponse(200, _bytes("atom_synthetic_edge.xml"))],
        BAZ_INDEX: [FakeResponse(200, _bytes("index_owls_ceo_purchase.htm"))],
        OWLS_XML: [FakeResponse(200, _bytes("form4_owls_ceo_purchase.xml"))],
        QUX_INDEX: [FakeResponse(200, QUX_INDEX_HTML)],
        BROKEN_XML: [FakeResponse(200, _bytes("form4_synthetic_malformed.xml"))],
        FOO_INDEX: foo_responses,
    }


def test_poller_isolates_bad_filings_and_dedupes_across_polls():
    session = FakeSession(_poller_routes([FakeResponse(500)]))
    client = _client(session, max_retries=1)
    poller = EdgarPoller(client, is_known=lambda acc: False)

    results = poller.poll_once()
    assert [r.entry.accession for r in results] == [
        "0000000606-26-000005",
        "0000000808-26-000007",
        "0000000303-26-000002",
    ]
    ok, bad_xml, http_fail = results

    assert ok.error is None and ok.filing is not None
    assert ok.filing.accession == "0000000606-26-000005"
    assert ok.filing.ticker == "OWLS"
    assert len(ok.filing.purchases()) == 2
    # accepted time comes from the index page, not the feed
    assert ok.filing.accepted_at == datetime(2026, 12, 3, 6, 33, 30, tzinfo=ET_TZ)

    assert bad_xml.filing is None and "parse error" in bad_xml.error
    assert http_fail.filing is None and "http error" in http_fail.error

    # Second poll: successes + permanent failures remembered; transient retried.
    second = poller.poll_once()
    assert [r.entry.accession for r in second] == ["0000000303-26-000002"]
    assert session.count(BAZ_INDEX) == 1
    assert session.count(QUX_INDEX) == 1


def test_poller_gives_up_on_repeated_transient_failure():
    session = FakeSession(_poller_routes([FakeResponse(503)]))
    poller = EdgarPoller(
        _client(session, max_retries=0), lambda acc: False, max_attempts_per_filing=2
    )
    assert len(poller.poll_once()) == 3
    assert [r.entry.accession for r in poller.poll_once()] == ["0000000303-26-000002"]
    assert poller.poll_once() == []


def test_poller_transient_failure_recovers():
    foo = [FakeResponse(503), FakeResponse(200, b"<html>no xml here</html>")]
    session = FakeSession(_poller_routes(foo))
    poller = EdgarPoller(_client(session, max_retries=0), lambda acc: False)
    first = {r.entry.accession: r for r in poller.poll_once()}
    assert "http error" in first["0000000303-26-000002"].error
    (retry,) = poller.poll_once()
    assert "no primary XML" in retry.error


def test_poller_respects_is_known():
    session = FakeSession(_poller_routes([FakeResponse(500)]))
    known = {"0000000808-26-000007", "0000000303-26-000002"}
    poller = EdgarPoller(_client(session), known.__contains__)
    results = poller.poll_once()
    assert [r.entry.accession for r in results] == ["0000000606-26-000005"]
    assert session.count(QUX_INDEX) == 0 and session.count(FOO_INDEX) == 0


def test_poller_unexpected_exception_isolated(monkeypatch):
    import src.live.edgar_feed as mod

    real = mod.parse_form4_xml

    def flaky(xml_bytes, accession, accepted_at=None):
        if accession == "0000000606-26-000005":
            raise KeyError("boom")
        return real(xml_bytes, accession, accepted_at)

    monkeypatch.setattr(mod, "parse_form4_xml", flaky)
    routes = _poller_routes([FakeResponse(500)])
    session = FakeSession(routes)
    results = EdgarPoller(_client(session, max_retries=0), lambda a: False).poll_once()
    assert "unexpected error: KeyError" in results[0].error
    assert len(results) == 3


def test_poller_feed_failure_raises():
    session = FakeSession({DEFAULT_FEED_URL: [FakeResponse(503)]})
    poller = EdgarPoller(_client(session, max_retries=1), lambda acc: False)
    with pytest.raises(EdgarHTTPError):
        poller.poll_once()


def test_poller_feed_garbage_raises():
    session = FakeSession({DEFAULT_FEED_URL: [FakeResponse(200, b"<html>oops")]})
    with pytest.raises(FeedParseError):
        EdgarPoller(_client(session), lambda acc: False).poll_once()


def test_poller_lru_bounded():
    session = FakeSession(_poller_routes([FakeResponse(500)]))
    poller = EdgarPoller(
        _client(session, max_retries=0), lambda acc: False, seen_cache_size=1
    )
    poller.poll_once()
    # Cache holds only the most recently remembered accession, so the
    # earlier successes are fetched again on the next poll.
    second = poller.poll_once()
    assert "0000000606-26-000005" in [r.entry.accession for r in second]

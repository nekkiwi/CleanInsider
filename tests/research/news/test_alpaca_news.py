"""Alpaca news client: pagination, normalization, tz, cache, retry (no network)."""

from __future__ import annotations

import pandas as pd
import pytest

from src.research.news import alpaca_news as N


class FakeResp:
    def __init__(self, status: int, payload: dict | None = None):
        self.status_code = status
        self._p = payload or {}
        self.text = str(self._p)

    def json(self) -> dict:
        return self._p


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls: list[dict] = []

    def get(self, url, headers=None, params=None, timeout=None):
        self.calls.append(dict(params))
        return self.responses.pop(0)


def art(i, created, symbols=("AAPL",), updated=None):
    return {
        "id": i,
        "headline": f"h{i}",
        "summary": "",
        "author": "",
        "created_at": created,
        "updated_at": updated or created,
        "url": "",
        "symbols": list(symbols),
        "source": "fiscal.ai",
    }


def client(responses):
    sess = FakeSession(responses)
    c = N.AlpacaNews(
        per_minute=60000, session=sess, headers={"x": "y"}, sleep=lambda s: None
    )
    return c, sess


def test_pagination_follows_tokens():
    c, sess = client(
        [
            FakeResp(
                200, {"news": [art(1, "2026-05-01T10:01:00Z")], "next_page_token": "A"}
            ),
            FakeResp(
                200, {"news": [art(2, "2026-05-01T11:01:00Z")], "next_page_token": None}
            ),
        ]
    )
    out = c.fetch_window("2026-05-01", "2026-05-02")
    assert [a["id"] for a in out] == [1, 2]
    assert "page_token" not in sess.calls[0]
    assert sess.calls[1]["page_token"] == "A"
    assert sess.calls[0]["limit"] == 50
    assert sess.calls[0]["start"] == "2026-05-01T00:00:00Z"
    assert sess.calls[0]["sort"] == "asc"
    assert "symbols" not in sess.calls[0]


def test_retry_on_429_then_success():
    c, sess = client([FakeResp(429), FakeResp(503), FakeResp(200, {"news": []})])
    assert c.fetch_window("2026-05-01", "2026-05-02") == []
    assert len(sess.calls) == 3
    assert c.n_requests == 3


def test_non_retryable_status_raises():
    c, _ = client([FakeResp(403, {"message": "forbidden"})])
    with pytest.raises(RuntimeError, match="403"):
        c.fetch_window("2026-05-01", "2026-05-02")


def test_normalize_tz_and_columns():
    df = N.normalize(
        [
            art(5, "2026-05-01T15:32:25Z", ("AAPL", "MSFT"), "2026-05-01T16:00:00Z"),
            art(4, "2026-05-01T14:32:34.123Z", ()),
            art(4, "2026-05-01T14:32:34.123Z", ()),
        ]
    )
    assert list(df.columns) == N.COLUMNS
    assert list(df["id"]) == [4, 5]  # deduped, sorted by created_at
    assert str(df["created_at"].dt.tz) == "UTC"
    assert df.loc[1, "n_symbols"] == 2 and df.loc[0, "n_symbols"] == 0
    assert df.loc[1, "updated_at"] - df.loc[1, "created_at"] == pd.Timedelta("27min35s")
    assert df.loc[1, "created_at"].tz_convert("America/New_York").hour == 11


def test_normalize_empty():
    df = N.normalize([])
    assert list(df.columns) == N.COLUMNS and len(df) == 0


def test_fetch_day_caches_and_filters(tmp_path):
    payload = {
        "news": [
            art(1, "2026-05-01T00:00:00Z"),
            art(2, "2026-05-01T23:59:59Z"),
            art(3, "2026-05-02T00:00:00Z"),  # belongs to next day
        ]
    }
    c, sess = client([FakeResp(200, payload)])
    now = pd.Timestamp("2026-06-01", tz="UTC")
    got = N.fetch_day(c, "2026-05-01", root=tmp_path, now=now)
    assert [a["id"] for a in got] == [1, 2]
    assert N.day_path("2026-05-01", tmp_path).exists()
    again = N.fetch_day(c, "2026-05-01", root=tmp_path, now=now)  # cache hit
    assert [a["id"] for a in again] == [1, 2]
    assert len(sess.calls) == 1
    df = N.load_days("2026-04-30", "2026-05-02", root=tmp_path)
    assert list(df["id"]) == [1, 2]


def test_fetch_day_does_not_cache_open_day(tmp_path):
    c, _ = client([FakeResp(200, {"news": [art(1, "2026-05-01T10:00:00Z")]})])
    now = pd.Timestamp("2026-05-01T12:00:00Z")
    assert len(N.fetch_day(c, "2026-05-01", root=tmp_path, now=now)) == 1
    assert not N.day_path("2026-05-01", tmp_path).exists()

"""SEC 8-K calendar: archive parsing, items, tz conversion, prior windows."""

from __future__ import annotations

import json
import zipfile

import pandas as pd
import pytest

from src.research.news import sec_8k as S


def _block(rows):
    keys = [
        "accessionNumber",
        "filingDate",
        "acceptanceDateTime",
        "form",
        "items",
        "primaryDocument",
    ]
    return {k: [r[i] for r in rows] for i, k in enumerate(keys)}


MAIN = {
    "cik": "0000000123",
    "name": "Acme Corp",
    "entityType": "operating",
    "sic": "1234",
    "insiderTransactionForIssuerExists": 1,
    "insiderTransactionForOwnerExists": 0,
    "tickers": ["ACME"],
    "exchanges": ["NYSE"],
    "filings": {
        "recent": _block(
            [
                (
                    "0000000123-24-000002",
                    "2024-07-01",
                    "2024-07-01T20:05:00.000Z",
                    "8-K",
                    "2.02,9.01",
                    "a.htm",
                ),
                (
                    "0000000999-24-000010",
                    "2024-07-02",
                    "2024-07-02T14:00:01.000Z",
                    "4",
                    "",
                    "f4.xml",
                ),
                (
                    "0000000123-24-000003",
                    "2024-07-03",
                    "2024-07-03T12:00:00.000Z",
                    "10-Q",
                    "",
                    "q.htm",
                ),
            ]
        ),
        "files": [{"name": "CIK0000000123-submissions-001.json"}],
    },
}
OVERFLOW = _block(
    [
        (
            "0000000123-15-000001",
            "2015-07-01",
            "2015-07-01T13:30:00.000Z",
            "8-K/A",
            "5.02",
            "b.htm",
        ),
        (
            "0000000123-15-000000",
            "2015-05-29",
            "2015-05-29T13:30:00.000Z",
            "8-K",
            "8.01",
            "old.htm",
        ),
    ]
)
OWNER = {
    "cik": "0000000999",
    "name": "Doe John",
    "insiderTransactionForIssuerExists": 0,
    "insiderTransactionForOwnerExists": 1,
    "tickers": [],
    "exchanges": [],
    "filings": {
        "recent": _block(
            [
                (
                    "0000000999-24-000010",
                    "2024-07-02",
                    "2024-07-02T14:00:01.000Z",
                    "4",
                    "",
                    "f4.xml",
                )
            ]
        ),
        "files": [],
    },
}


@pytest.fixture
def subs_zip(tmp_path):
    zp = tmp_path / "submissions.zip"
    with zipfile.ZipFile(zp, "w") as z:
        z.writestr("CIK0000000123.json", json.dumps(MAIN))
        z.writestr("CIK0000000123-submissions-001.json", json.dumps(OVERFLOW))
        z.writestr("CIK0000000999.json", json.dumps(OWNER))
    return zp


def test_split_items():
    assert S.split_items("2.02,9.01") == ["2.02", "9.01"]
    assert S.split_items(" 5.02 , 5.02,9.01 ") == ["5.02", "9.01"]
    assert S.split_items("") == []
    assert S.split_items(None) == []


def test_cik_from_member():
    assert S.cik_from_member("CIK0000000123.json") == 123
    assert S.cik_from_member("CIK0000000123-submissions-001.json") == 123
    with pytest.raises(ValueError):
        S.cik_from_member("company_tickers.json")


def test_scan_recent_and_overflow(subs_zip):
    news, hits, meta = S.scan_submissions(
        subs_zip, accessions={"0000000999-24-000010"}, n_proc=1, n_chunks=2
    )
    # 8-K from recent + 8-K/A from overflow; the pre-2015-06 8-K and 10-Q dropped
    assert set(news["accession"]) == {"0000000123-24-000002", "0000000123-15-000001"}
    assert set(news["cik"]) == {123}
    # the Form 4 is listed by issuer and owner
    assert sorted(hits["cik"]) == [123, 999]
    assert set(meta["cik"]) == {123, 999}  # overflow files carry no metadata
    assert meta.set_index("cik").at[123, "tickers"] == "ACME"


def test_build_news_table_items_and_flags(subs_zip):
    news, _, _ = S.scan_submissions(subs_zip, n_proc=1, n_chunks=1)
    t = S.build_news_table(news, mode="utc").set_index("accession")
    r = t.loc["0000000123-24-000002"]
    assert r["items"] == ["2.02", "9.01"] and r["item_202"]
    assert t.loc["0000000123-15-000001", "is_amend"]
    assert str(t["acceptance_dt"].dt.tz) == S.ET


def test_parse_acceptance_modes_dst():
    raw = pd.Series(["2024-07-01T20:05:00.000Z", "2024-01-02T20:05:00.000Z", "", None])
    utc = S.parse_acceptance(raw, "utc")
    assert utc[0] == pd.Timestamp("2024-07-01 16:05:00", tz=S.ET)  # EDT, -4h
    assert utc[1] == pd.Timestamp("2024-01-02 15:05:00", tz=S.ET)  # EST, -5h
    assert utc[2:].isna().all()
    et = S.parse_acceptance(raw, "et")
    assert et[0] == pd.Timestamp("2024-07-01 20:05:00", tz=S.ET)
    assert et[3:].isna().all()
    with pytest.raises(ValueError):
        S.parse_acceptance(raw, "bogus")


def test_acceptance_offset_stats_detects_utc():
    hits = pd.DataFrame(
        {
            "cik": [1, 2],
            "accession": ["a", "b"],
            "form": ["4", "4"],
            "acceptance_raw": ["2024-07-01T20:05:00.000Z", "2024-01-02T20:05:00.000Z"],
        }
    )
    events = pd.DataFrame(
        {
            "accession": ["a", "b"],
            "acceptance_dt": pd.to_datetime(
                ["2024-07-01 16:05:00", "2024-01-02 15:05:00"]
            ).tz_localize(S.ET),
        }
    )
    st = S.acceptance_offset_stats(hits, events)
    assert st["exact_utc"] == 1.0 and st["exact_et"] == 0.0
    assert st["offset_hours_dst"] == {4.0: 1.0}
    assert st["offset_hours_std"] == {5.0: 1.0}


def test_event_issuer_cik(subs_zip):
    _, hits, meta = S.scan_submissions(
        subs_zip, accessions={"0000000999-24-000010"}, n_proc=1, n_chunks=1
    )
    events = pd.DataFrame(
        {
            "accession": ["0000000999-24-000010", "missing"],
            "ticker": ["ACME", "XYZ"],
            "company": ["Acme Corp", "Xyz Inc"],
        }
    )
    m = S.event_issuer_cik(events, hits, meta).set_index("accession")
    assert m.at["0000000999-24-000010", "cik"] == 123
    assert m.at["0000000999-24-000010", "method"] == "issuer_flag"
    assert m.at["missing", "method"] == "unmatched"
    assert pd.isna(m.at["missing", "cik"])


def test_event_issuer_cik_ticker_tiebreak():
    hits = pd.DataFrame({"accession": ["x", "x"], "cik": [1, 2]})
    meta = pd.DataFrame(
        {
            "cik": [1, 2],
            "name": ["Parent Holdings", "Target Co"],
            "tickers": ["PAR", "TGT"],
            "insiderTransactionForIssuerExists": [1, 1],
        }
    )
    ev = pd.DataFrame({"accession": ["x"], "ticker": ["TGT"], "company": ["Target"]})
    m = S.event_issuer_cik(ev, hits, meta)
    assert m.loc[0, "cik"] == 2 and m.loc[0, "method"] == "ticker"


def test_prior_news_flags_strictly_before():
    tz = S.ET
    news = pd.DataFrame(
        {
            "cik": [1, 1, 1, 2],
            "acceptance_dt": pd.to_datetime(
                [
                    "2024-07-01 10:00:00",  # 24h before e0 exactly -> inside [t-24h, t)
                    "2024-06-29 12:00:00",  # within 3d of e0
                    "2024-07-02 10:00:00",  # same instant as e0 -> excluded
                    "2024-07-02 09:00:00",  # other cik
                ]
            ).tz_localize(tz),
        }
    )
    events = pd.DataFrame(
        {
            "cik": [1, 3, None],
            "acceptance_dt": pd.to_datetime(
                ["2024-07-02 10:00:00", "2024-07-02 10:00:00", "2024-07-02 10:00:00"]
            ).tz_localize(tz),
        }
    )
    f = S.prior_news_flags(
        events, news, {"24h": pd.Timedelta("24h"), "3d": pd.Timedelta("3D")}
    )
    assert f.loc[0, "n_24h"] == 1 and f.loc[0, "n_3d"] == 2
    assert bool(f.loc[0, "prior_24h"]) and bool(f.loc[0, "prior_3d"])
    assert not f.loc[1, "prior_3d"] and not f.loc[2, "prior_3d"]


def test_form345_issuer_cik(tmp_path):
    zp = tmp_path / "2024q3_form345.zip"
    tsv = (
        "ACCESSION_NUMBER\tFILING_DATE\tISSUERCIK\tISSUERNAME\tISSUERTRADINGSYMBOL\n"
        "a-1\t01-JUL-2024\t0000000123\tACME\tACME\n"
        "b-2\t01-JUL-2024\t0000000456\tOTHER\tOTH\n"
    )
    with zipfile.ZipFile(zp, "w") as z:
        z.writestr("SUBMISSION.tsv", tsv)
    out = S.form345_issuer_cik([zp], ["a-1", "zzz"])
    assert out["accession"].tolist() == ["a-1"]
    assert out["cik_form345"].tolist() == [123]
    assert out["symbol_form345"].tolist() == ["ACME"]

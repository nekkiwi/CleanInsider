"""Offline tests for the Schedule 13D SEC parsers (no network)."""

from __future__ import annotations

import gzip
from datetime import datetime

import pytest

from src.research import sec13d

MASTER_IDX = """\
Description:           Master Index of EDGAR Dissemination Feed
Last Data Received:    March 31, 2025
Comments:              webmaster@sec.gov

CIK|Company Name|Form Type|Date Filed|Filename
--------------------------------------------------------------------------------
1000045|NICHOLAS FINANCIAL INC|SCHEDULE 13D/A|2025-01-03|edgar/data/1000045/0000950170-25-000123.txt
1999999|ACTIVIST  CAPITAL | LP|SCHEDULE 13D/A|2025-01-03|edgar/data/1999999/0000950170-25-000123.txt
1000045|NICHOLAS FINANCIAL INC|SC 13G|2025-01-03|edgar/data/1000045/0000950170-25-000124.txt
1000045|NICHOLAS FINANCIAL INC|SC 13G/A|2025-01-03|edgar/data/1000045/0000950170-25-000125.txt
1000046|OTHER CO|SCHEDULE 13G|2025-01-04|edgar/data/1000046/0000950170-25-000126.txt
1000047|THIRD CO|SC 13D|2025-01-05|edgar/data/1000047/0000950170-25-000127.txt
1000048|FOURTH CO|SC 13D/A|2025-01-05|edgar/data/1000048/0000950170-25-000128.txt
1000049|FIFTH CO|SCHEDULE 13D|2025-01-06|edgar/data/1000049/0000950170-25-000129.txt
1000050|SIXTH CO|4|2025-01-06|edgar/data/1000050/0000950170-25-000130.txt
"""

HEADER = """\
<SEC-DOCUMENT>0000950170-25-000123.txt : 20250103
<SEC-HEADER>0000950170-25-000123.hdr.sgml : 20250103
<ACCEPTANCE-DATETIME>20250103163015
ACCESSION NUMBER:\t\t0000950170-25-000123
CONFORMED SUBMISSION TYPE:\tSCHEDULE 13D/A
PUBLIC DOCUMENT COUNT:\t\t2
FILED AS OF DATE:\t\t20250103
DATE AS OF CHANGE:\t\t20250103
GROUP MEMBERS:\t\tACTIVIST GP LLC
GROUP MEMBERS:\t\tJOHN Q. ACTIVIST

SUBJECT COMPANY:\t

\tCOMPANY DATA:\t
\t\tCOMPANY CONFORMED NAME:\t\t\tNICHOLAS FINANCIAL INC
\t\tCENTRAL INDEX KEY:\t\t\t0001000045
\t\tSTANDARD INDUSTRIAL CLASSIFICATION:\tSHORT-TERM BUSINESS CREDIT INSTITUTIONS [6153]
\t\tIRS NUMBER:\t\t\t\t593019317
\t\tSTATE OF INCORPORATION:\t\t\tA1
\t\tFISCAL YEAR END:\t\t\t0331

\tFILING VALUES:
\t\tFORM TYPE:\t\tSCHEDULE 13D/A
\t\tSEC ACT:\t\t1934 Act
\t\tSEC FILE NUMBER:\t005-50229

\tBUSINESS ADDRESS:\t
\t\tSTREET 1:\t\t26133 US HWY 19 NORTH
\t\tCITY:\t\t\tCLEARWATER
\t\tSTATE:\t\t\tFL
\t\tZIP:\t\t\t33763

FILED BY:\t\t

\tCOMPANY DATA:\t
\t\tCOMPANY CONFORMED NAME:\t\t\tACTIVIST CAPITAL, LP
\t\tCENTRAL INDEX KEY:\t\t\t0001999999
\t\tSTATE OF INCORPORATION:\t\t\tDE

\tFILING VALUES:
\t\tFORM TYPE:\t\tSCHEDULE 13D/A

\tBUSINESS ADDRESS:\t
\t\tSTATE:\t\t\tNY

FILED BY:\t\t

\tCOMPANY DATA:\t
\t\tCOMPANY CONFORMED NAME:\t\t\tACTIVIST GP LLC
\t\tCENTRAL INDEX KEY:\t\t\t0001888888

\tFILING VALUES:
\t\tFORM TYPE:\t\tSCHEDULE 13D/A
</SEC-HEADER>
"""

LEGACY_HTML = """\
<html><body>
<p align="center">SCHEDULE 13D</p>
<p align="center">(Amendment No.&nbsp;2)*</p>
<p align="center">ACME WIDGETS, INC.</p>
<p align="center">(Name of Issuer)</p>
<p align="center">Common Stock, $0.01 par value</p>
<p align="center">00508Y102</p>
<p align="center">(CUSIP Number)</p>
<table>
<tr><td>11</td><td>AGGREGATE AMOUNT BENEFICIALLY OWNED BY EACH REPORTING PERSON</td>
<td>1,234,567</td></tr>
<tr><td>13</td><td>PERCENT OF CLASS REPRESENTED BY AMOUNT IN ROW (11)</td>
<td>7.3%*</td></tr>
<tr><td>14</td><td>TYPE OF REPORTING PERSON (See Instructions)</td><td>PN</td></tr>
</table>
<table>
<tr><td>13</td><td>PERCENT OF CLASS REPRESENTED BY AMOUNT IN ROW (11)</td>
<td>9.85 %</td></tr>
<tr><td>14</td><td>TYPE OF REPORTING PERSON</td><td>IN</td></tr>
</table>
<p><b>Item&nbsp;4.&nbsp;&nbsp;Purpose of Transaction.</b></p>
<p>The Reporting Persons intend to nominate directors &amp; seek board
representation.</p>
<p>They may engage with management.</p>
<p><b>Item 5. Interest in Securities of the Issuer.</b></p>
<p>(a) See rows 11 and 13.</p>
</body></html>
"""

LEGACY_TEXT = """\
                                 SCHEDULE 13D
                    Under the Securities Exchange Act of 1934
                              (Amendment No. )*

CUSIP No. 594918104
  (13)  PERCENT OF CLASS REPRESENTED BY AMOUNT IN ROW (11)
        5.2
  (14)  TYPE OF REPORTING PERSON
        CO

ITEM 4.  PURPOSE OF TRANSACTION

        The shares were acquired for investment purposes.

ITEM 5.  INTEREST IN SECURITIES OF THE ISSUER
        Less relevant.
"""

STRUCTURED_XML = """\
<?xml version="1.0" encoding="UTF-8"?>
<edgarSubmission xmlns="http://www.sec.gov/edgar/schedule13D"
  xmlns:com="http://www.sec.gov/edgar/common">
  <headerData>
    <submissionType>SCHEDULE 13D/A</submissionType>
    <filerInfo><filer><filerCredentials><cik>0001999999</cik>
    </filerCredentials></filer></filerInfo>
  </headerData>
  <formData>
    <coverPageHeader>
      <amendmentNo>3</amendmentNo>
      <securitiesClassTitle>Common Stock</securitiesClassTitle>
      <dateOfEvent>12/30/2024</dateOfEvent>
      <issuerInfo>
        <issuerCIK>0001000045</issuerCIK>
        <issuerCUSIP>65373J209</issuerCUSIP>
        <issuerName>Nicholas Financial Inc</issuerName>
      </issuerInfo>
    </coverPageHeader>
    <reportingPersons>
      <reportingPersonInfo>
        <reportingPersonName>Activist Capital, LP</reportingPersonName>
        <aggregateAmountOwned>700000.00</aggregateAmountOwned>
        <percentOfClass>9.6</percentOfClass>
      </reportingPersonInfo>
      <reportingPersonInfo>
        <reportingPersonName>Activist GP LLC</reportingPersonName>
        <aggregateAmountOwned>800000.00</aggregateAmountOwned>
        <percentOfClass>11.0</percentOfClass>
      </reportingPersonInfo>
    </reportingPersons>
    <items1To7>
      <item4>
        <transactionPurpose>The Reporting Persons sent a letter to the
Board urging a sale of the Issuer &amp; may seek board seats.</transactionPurpose>
      </item4>
    </items1To7>
  </formData>
</edgarSubmission>
"""


def _submission(header: str, docs: list[tuple[str, str, str]]) -> str:
    body = "".join(
        f"<DOCUMENT>\n<TYPE>{t}\n<SEQUENCE>{i}\n<FILENAME>{fn}\n<TEXT>\n{txt}\n"
        "</TEXT>\n</DOCUMENT>\n"
        for i, (t, fn, txt) in enumerate(docs, 1)
    )
    return header + body + "</SEC-DOCUMENT>\n"


# --- index -----------------------------------------------------------------


def test_parse_master_index_keeps_only_13d_forms():
    df = sec13d.parse_master_index(MASTER_IDX)
    assert set(df["form_type"]) == {
        "SC 13D", "SC 13D/A", "SCHEDULE 13D", "SCHEDULE 13D/A",
    }  # fmt: skip
    assert not df["form_type"].str.contains("13G").any()
    assert list(df.columns) == sec13d.INDEX_COLUMNS
    # one accession listed once per entity (subject + filer)
    acc = df[df["accession"] == "0000950170-25-000123"]
    assert sorted(acc["cik"]) == [1000045, 1999999]
    assert acc["path"].iloc[0] == "edgar/data/1000045/0000950170-25-000123.txt"
    assert str(df["date_filed"].iloc[0]) == "2025-01-03"
    assert df["accession"].nunique() == 4


def test_parse_master_index_pipe_in_company_name():
    df = sec13d.parse_master_index(MASTER_IDX)
    row = df[df["cik"] == 1999999].iloc[0]
    assert row["company_name"] == "ACTIVIST  CAPITAL | LP"
    assert row["form_type"] == "SCHEDULE 13D/A"


def test_parse_master_index_all_forms_and_audit():
    assert len(sec13d.parse_master_index(MASTER_IDX, forms=None)) >= 9
    audit = sec13d.form_types_matching(MASTER_IDX)
    assert audit["SC 13D"] == 1 and "SC 13G" not in audit


def test_quarters_and_urls():
    q = sec13d.quarters((2013, 1), (2026, 4))
    assert len(q) == 56 and q[0] == (2013, 1) and q[-1] == (2026, 4)
    assert sec13d.index_url(2025, 1).endswith("/full-index/2025/QTR1/master.idx")
    assert sec13d.submission_url("0001000045", "0000950170-25-000123") == (
        "https://www.sec.gov/Archives/edgar/data/1000045/"
        "000095017025000123/0000950170-25-000123.txt"
    )


# --- header ----------------------------------------------------------------


def test_parse_header_subject_is_not_filer():
    h = sec13d.parse_header(HEADER)
    assert h.accession == "0000950170-25-000123"
    assert h.submission_type == "SCHEDULE 13D/A"
    assert h.filed_as_of == "20250103"
    assert h.acceptance_dt == datetime(2025, 1, 3, 16, 30, 15, tzinfo=sec13d.NY)
    assert h.acceptance_dt.utcoffset().total_seconds() == -5 * 3600
    assert h.subject.cik == 1000045
    assert h.subject.name == "NICHOLAS FINANCIAL INC"
    assert h.subject.sic.endswith("[6153]")
    assert h.subject.state_of_incorporation == "A1"
    assert h.subject.business_state == "FL"
    assert [f.cik for f in h.filers] == [1999999, 1888888]
    assert h.filers[0].name == "ACTIVIST CAPITAL, LP"
    assert h.filers[0].business_state == "NY"
    assert h.group_members == ["ACTIVIST GP LLC", "JOHN Q. ACTIVIST"]
    rec = sec13d.header_record(h)
    assert rec["subject_cik"] == 1000045 and rec["filer_ciks"] == "1999999;1888888"


def test_parse_acceptance_dst_and_bad_values():
    dt = sec13d.parse_acceptance("20240702093001")
    assert dt.utcoffset().total_seconds() == -4 * 3600
    assert sec13d.parse_acceptance("2024070209") is None
    assert sec13d.parse_acceptance("") is None
    assert sec13d.parse_header("no header here").acceptance_dt is None


# --- legacy body -----------------------------------------------------------


def test_legacy_html_fields():
    out = sec13d.parse_legacy(LEGACY_HTML)
    assert out["item4"].startswith("The Reporting Persons intend to nominate")
    assert "directors & seek board" in out["item4"]
    assert "Item 5" not in out["item4"] and "rows 11" not in out["item4"]
    assert out["pct_values"] == [7.3, 9.85]
    assert out["amendment_no"] == 2
    assert out["cusip"] == "00508Y102"


def test_legacy_plain_text_fields():
    out = sec13d.parse_legacy(LEGACY_TEXT)
    assert out["item4"] == "The shares were acquired for investment purposes."
    assert out["pct_values"] == [5.2]
    assert out["amendment_no"] is None  # blank "(Amendment No. )" = original
    assert out["cusip"] == "594918104"


def test_item4_missing_and_percent_edge_cases():
    assert sec13d.extract_item4("Item 3. Source of funds. Cash.") is None
    t = "13. Percent of Class Represented by Amount in Row (11): Less than 1%\n14"
    assert sec13d.extract_percents(t) == [0.0]
    t2 = "PERCENT OF CLASS REPRESENTED BY AMOUNT IN ROW 11\n 150%\n"
    assert sec13d.extract_percents(t2) == []
    assert sec13d.extract_percents("nothing") == []


def test_percent_row9_variant_and_item4_absent_in_amendment():
    t = (
        "13\nPERCENT OF CLASS REPRESENTED BY AMOUNT IN ROW (9)\n4.96%\n14\n"
        "TYPE OF REPORTING PERSON\nPN\n"
        "Item 3. Source of Funds\nAs described in Item 4. below, cash.\n"
        "Item 5. Interest in Securities of the Issuer\n(a) 4.96%\n"
    )
    out = sec13d.parse_legacy(t)
    assert out["pct_values"] == [4.96]
    # an inline cross reference is not an Item 4 heading
    assert out["item4"] is None


def test_amendment_number_cover_only():
    conv = "SCHEDULE 13D\n(Amendment No. 2 to Schedule 13G)\nACME\n(Name of Issuer)\n"
    assert sec13d.extract_amendment_no(conv) is None
    body_ref = (
        "SCHEDULE 13D\n(Amendment No. )\nACME\n(Name of Issuer)\n"
        "Fortress filed a Schedule 13D, as amended by Amendment No. 1 thereto"
    )
    assert sec13d.extract_amendment_no(body_ref) is None
    assert sec13d.extract_amendment_no("(Amendment No. 14)*\n(Name of Issuer)") == 14


def test_cusip_check_digit():
    assert sec13d.cusip_check_digit_ok("594918104")  # MSFT
    assert sec13d.cusip_check_digit_ok("037833100")  # AAPL
    assert not sec13d.cusip_check_digit_ok("594918105")
    assert sec13d.extract_cusip("CUSIP No. 037833 10 0\n") == "037833100"
    assert sec13d.extract_cusip("no identifiers") is None


# --- structured XML --------------------------------------------------------


def test_structured_xml_fields():
    out = sec13d.parse_structured(f"<XML>\n{STRUCTURED_XML}</XML>")
    assert out["item4"].startswith("The Reporting Persons sent a letter")
    assert "sale of the Issuer & may" in out["item4"]
    assert out["pct_values"] == [9.6, 11.0]
    assert out["amendment_no"] == 3
    assert out["cusip"] == "65373J209"


def test_structured_multiple_cusips_and_no_item4():
    xml = (
        STRUCTURED_XML.replace(
            "<issuerCUSIP>65373J209</issuerCUSIP>",
            "<issuerCusips><issuerCusipNumber>12811G306</issuerCusipNumber>"
            "<issuerCusipNumber>12811G405</issuerCusipNumber></issuerCusips>",
        )
        .replace("<item4>", "<!--")
        .replace("</item4>", "-->")
    )
    out = sec13d.parse_structured(f"<XML>\n{xml}</XML>")
    assert out["cusip"] == "12811G306"
    assert out["item4"] is None and out["item4_heading"] is False


def test_structured_bad_xml_returns_empty():
    out = sec13d.parse_structured("<XML><edgarSubmission><broken></XML>")
    assert out["item4"] is None and out["pct_values"] == []
    assert out["amendment_no"] is None and out["cusip"] is None


# --- full submission -------------------------------------------------------


def test_parse_submission_structured():
    text = _submission(
        HEADER,
        [
            ("SCHEDULE 13D/A", "primary_doc.xml", f"<XML>\n{STRUCTURED_XML}</XML>"),
            ("EX-99.1", "ex991.htm", "<html><p>Letter</p></html>"),
        ],
    )
    rec = sec13d.parse_submission(text)
    assert rec["structured"] is True
    assert rec["primary_filename"] == "primary_doc.xml"
    assert rec["subject_cik"] == 1000045 and rec["n_filers"] == 2
    assert rec["pct_max"] == 11.0 and rec["pct_n"] == 2
    assert rec["amendment_no"] == 3 and rec["cusip"] == "65373J209"
    assert rec["item4_len"] > 0


def test_parse_submission_legacy_and_cache_roundtrip(tmp_path):
    header = HEADER.replace("SCHEDULE 13D/A", "SC 13D/A")
    text = _submission(header, [("SC 13D/A", "d1.htm", LEGACY_HTML)])
    acc = "0000950170-25-000123"
    path = sec13d.submission_cache_path(acc, tmp_path)
    path.parent.mkdir(parents=True)
    with gzip.open(path, "wb") as fh:
        fh.write(text.encode())
    loaded = sec13d.load_submission(acc, tmp_path)
    rec = sec13d.parse_submission(loaded)
    assert rec["structured"] is False
    assert rec["pct_max"] == 9.85 and rec["cusip"] == "00508Y102"
    assert rec["item4"].startswith("The Reporting Persons intend")
    assert sec13d.load_submission("0000000000-00-000000", tmp_path) is None


class _FakeClient:
    def __init__(self, fail_404: set[str] = frozenset()):
        self.urls: list[str] = []
        self.fail_404 = fail_404

    def get(self, url: str) -> bytes:
        from src.live.edgar_feed import EdgarHTTPError

        self.urls.append(url)
        if any(a in url for a in self.fail_404):
            raise EdgarHTTPError(url, 404, "not found")
        return b"<SEC-DOCUMENT>x</SEC-DOCUMENT>"


def test_fetch_submissions_is_resumable(tmp_path):
    items = [
        ("0000950170-25-000123", 1000045),
        ("0000950170-25-000123", 1999999),  # same accession, other CIK
        ("0000950170-25-000127", 1000047),
    ]
    client = _FakeClient(fail_404={"0000950170-25-000127"})
    stats = sec13d.fetch_submissions(client, items, tmp_path, tmp_path / "log.txt")
    assert stats == {"cached": 0, "fetched": 1, "missing": 1, "failed": 0}
    assert len(client.urls) == 2
    again = _FakeClient()
    stats2 = sec13d.fetch_submissions(again, items, tmp_path)
    assert stats2["cached"] == 2 and again.urls == []
    assert "done" in (tmp_path / "log.txt").read_text()


def test_make_client_refuses_over_cap():
    with pytest.raises(ValueError):
        sec13d.make_client("Research test@example.com", max_per_second=5)

"""Tests for src.live.form4 (no network; real + synthetic EDGAR fixtures)."""

from __future__ import annotations

import dataclasses
from datetime import date, datetime, timezone
from pathlib import Path

import pytest

from src.live.form4 import (
    ET_TZ,
    Form4Filing,
    Form4ParseError,
    parse_form4_xml,
)

FIXTURES = Path(__file__).parent / "fixtures" / "edgar"


def _load(name: str, accession: str = "0000000000-26-000000", **kw) -> Form4Filing:
    return parse_form4_xml((FIXTURES / name).read_bytes(), accession, **kw)


# --------------------------------------------------------------------------
# Real filings
# --------------------------------------------------------------------------


def test_ceo_open_market_purchase():
    accepted = datetime(2026, 12, 3, 6, 33, 30)
    f = _load(
        "form4_owls_ceo_purchase.xml", "0002109337-26-000023", accepted_at=accepted
    )

    assert f.accession == "0002109337-26-000023"
    assert f.document_type == "4"
    assert f.ticker == "OWLS"
    assert f.issuer_cik == "0002025416"
    assert f.issuer_name == "OBOOK HOLDINGS INC."
    assert f.period_of_report == date(2026, 12, 1)
    assert f.accepted_at == datetime(2026, 12, 3, 6, 33, 30, tzinfo=ET_TZ)
    assert f.accepted_at.utcoffset() is not None

    owner = f.primary_owner
    assert owner is not None
    assert owner.name == "WANG CHUN KAI"
    assert owner.cik == "0002109337"
    assert owner.is_officer and owner.is_director
    assert not owner.is_ten_percent_owner and not owner.is_other
    assert owner.officer_title == "Chief Executive Officer"

    buys = f.purchases()
    assert len(buys) == 2
    first = buys[0]
    assert first.code == "P" and first.acquired_disposed == "A"
    assert first.transaction_date == date(2026, 12, 1)
    assert first.shares == 1925.0
    assert first.price == pytest.approx(2.3572)
    assert first.shares_owned_after == 3201403.0
    assert first.direct_indirect == "D"
    assert first.security_title == "Class A Common Shares"
    assert first.footnote_ids == ("F1",)
    assert first.value == pytest.approx(1925 * 2.3572)
    assert f.purchase_value == pytest.approx(1925 * 2.3572 + 7660 * 2.204)

    assert f.aff_10b5_1 is False
    assert not f.is_10b5_1
    assert "weighted average" in f.footnotes["F1"]


def test_multiple_reporting_owners():
    f = _load("form4_nyc_multi_owner_purchase.xml")
    assert f.ticker == "NYC"
    assert len(f.owners) == 6
    assert f.primary_owner.name == "SCHORSCH NICHOLAS S"
    assert f.owners[1].name == "Bellevue Capital Partners, LLC"
    assert all(o.is_ten_percent_owner for o in f.owners)
    assert all(not o.is_officer and o.officer_title == "" for o in f.owners)
    buys = f.purchases()
    assert len(buys) == 2
    assert buys[0].direct_indirect == "I"
    # footnote refs collected from price AND ownership-nature elements, deduped
    assert buys[0].footnote_ids == ("F1", "F2")


def test_sales_only_filing_has_no_purchases():
    f = _load("form4_keys_sale_gift.xml")
    assert f.ticker == "KEYS"
    assert [t.code for t in f.transactions] == ["S", "G"]
    assert all(t.acquired_disposed == "D" for t in f.transactions)
    assert f.purchases() == ()
    assert f.purchase_value is None


def test_award_is_not_a_purchase():
    f = _load("form4_tvtx_ceo_award.xml")
    assert f.primary_owner.officer_title == "President and CEO"
    assert [(t.code, t.acquired_disposed) for t in f.transactions] == [("A", "A")]
    assert f.purchases() == ()


def test_10b5_1_detected_from_flag_and_footnote():
    f = _load("form4_se_10b5_1_sale.xml")
    assert f.aff_10b5_1 is True
    assert f.is_10b5_1
    assert f.any_footnote_mentions_10b5_1
    # No purchases in this filing, so the purchase-footnote check is False.
    assert not f.purchase_footnotes_mention_10b5_1


def test_aff_flag_spelled_false():
    f = _load("form4_abtc_purchase_aff_false.xml")
    assert f.aff_10b5_1 is False
    assert len(f.purchases()) == 1
    assert f.primary_owner.is_director and not f.primary_owner.is_officer
    assert f.primary_owner.officer_title == ""


# --------------------------------------------------------------------------
# Synthetic edge cases
# --------------------------------------------------------------------------


def test_synthetic_edge_cases():
    f = _load("form4_synthetic_edge_cases.xml")  # starts with BOM + whitespace
    assert f.document_type == "4"
    assert f.period_of_report == date(2026, 11, 30)
    assert f.ticker == "SWDG"
    assert f.issuer_name == "Synthetic Widgets Inc."
    assert f.aff_10b5_1 is None  # element absent
    assert f.remarks == "Synthetic fixture for parser edge cases."

    cfo, trust = f.owners
    assert cfo.is_director and cfo.is_officer  # "true" / "True"
    assert not cfo.is_ten_percent_owner
    assert cfo.officer_title == "Chief Financial Officer"
    assert trust.name == "Doe Family Trust"
    assert not (trust.is_officer or trust.is_director or trust.is_other)
    assert trust.officer_title == ""

    t1, t2, t3 = f.transactions
    assert t1.code == "P"  # lower-case code normalised
    assert t1.transaction_date is None  # element missing
    assert t1.shares == 1234.5  # "1,234.5"
    assert t1.price == 10.0  # " $10.00 "
    assert t1.shares_owned_after == 10000.0
    assert t1.direct_indirect == "D"
    assert t2.shares is None  # "n/a"
    assert t2.price is None  # only a footnoteId
    assert t2.shares_owned_after is None  # empty value
    assert t2.value is None
    assert t2.footnote_ids == ("F2",)
    assert t3.code == "S"

    assert len(f.purchases()) == 2
    assert f.purchase_value == pytest.approx(12345.0)  # None-safe sum
    # F1 (referenced by a purchase) mentions Rule 10b5‑1 (non-breaking hyphen)
    assert f.purchase_footnotes_mention_10b5_1
    assert f.is_10b5_1


@pytest.mark.parametrize("raw", ["NONE", " none ", "", "N/A"])
def test_missing_ticker_normalised_to_empty(raw):
    xml = (
        "<ownershipDocument><documentType>4</documentType>"
        f"<issuer><issuerTradingSymbol>{raw}</issuerTradingSymbol></issuer>"
        "</ownershipDocument>"
    ).encode()
    f = parse_form4_xml(xml, "a")
    assert f.ticker == ""
    assert f.owners == () and f.transactions == ()
    assert f.primary_owner is None
    assert f.purchase_value is None
    assert not f.is_10b5_1


def test_minimal_document_missing_everything_optional():
    f = parse_form4_xml(b"<ownershipDocument/>", "acc")
    assert f.document_type == ""
    assert f.period_of_report is None
    assert f.ticker == "" and f.issuer_cik == ""
    assert dict(f.footnotes) == {}


def test_non_form4_document_type_is_returned_not_rejected():
    f = parse_form4_xml(
        b"<ownershipDocument><documentType>5</documentType></ownershipDocument>", "a"
    )
    assert f.document_type == "5"


def test_namespaced_document_parses():
    xml = (
        b'<ownershipDocument xmlns="urn:example">'
        b"<documentType>4</documentType>"
        b"<issuer><issuerTradingSymbol>ns</issuerTradingSymbol></issuer>"
        b"</ownershipDocument>"
    )
    assert parse_form4_xml(xml, "a").ticker == "NS"


def test_accepted_at_aware_converted_to_eastern():
    utc = datetime(2026, 12, 3, 15, 0, 0, tzinfo=timezone.utc)
    f = parse_form4_xml(b"<ownershipDocument/>", "a", accepted_at=utc)
    assert f.accepted_at.tzinfo == ET_TZ
    assert f.accepted_at.hour == 10
    assert f.accepted_at == utc


def test_filing_is_frozen_and_hashable():
    f = _load("form4_owls_ceo_purchase.xml")
    assert isinstance(hash(f), int)
    assert f == _load("form4_owls_ceo_purchase.xml")
    with pytest.raises(dataclasses.FrozenInstanceError):
        f.ticker = "X"  # type: ignore[misc]
    with pytest.raises(TypeError):
        f.footnotes["F9"] = "x"  # type: ignore[index]


# --------------------------------------------------------------------------
# Rejections
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name",
    [
        "form4_synthetic_malformed.xml",
        "form4_synthetic_doctype_entity.xml",
        "form4_synthetic_wrong_root.xml",
    ],
)
def test_bad_documents_raise(name):
    with pytest.raises(Form4ParseError):
        _load(name)


def test_entity_declaration_rejected_with_clear_message():
    with pytest.raises(Form4ParseError, match="DOCTYPE/ENTITY"):
        _load("form4_synthetic_doctype_entity.xml")


@pytest.mark.parametrize("payload", [b"", b"   \n", b"\xef\xbb\xbf", b"not xml"])
def test_empty_or_garbage_raises(payload):
    with pytest.raises(Form4ParseError):
        parse_form4_xml(payload, "a")


def test_str_input_rejected():
    with pytest.raises(Form4ParseError):
        parse_form4_xml("<ownershipDocument/>", "a")  # type: ignore[arg-type]


def test_parse_error_is_value_error():
    assert issubclass(Form4ParseError, ValueError)

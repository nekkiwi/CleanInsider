"""PREREG_8K §3 text classifiers: every rule branch on synthetic 8-K text."""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.research import classify8k as C  # noqa: E402
from src.research import text8k as T  # noqa: E402

ACC = date(2024, 3, 4)
REG = "ACME WIDGETS INC"


def item502(body: str) -> str:
    return (
        "FORM 8-K\nItem 5.02 Departure of Directors or Certain Officers; Election of "
        "Directors; Appointment of Certain Officers; Compensatory Arrangements of "
        f"Certain Officers.\n{body}\nItem 9.01 Financial Statements and Exhibits.\n"
        "(d) Exhibits\nSIGNATURES\n"
    )


def dep(body: str, ex99: list[str] | None = None, acc: date = ACC) -> C.DepResult:
    return C.classify_departure(item502(body), ex99 or [], acc, REG)


# ============================================================================ text
class TestText:
    def test_html_to_text_blocks_cells_entities(self):
        html = (
            "<html><head><title>x</title></head><body><p>Item&nbsp;5.02<b>Departure"
            "</b> of\nDirectors</p><table><tr><td>A</td><td>B&amp;C</td></tr></table>"
            "<div style='display:none'><ix:header>hidden</ix:header></div></body></html>"
        )
        t = T.to_text(html.encode())
        assert "Item 5.02Departure of Directors" in t
        assert "A B&C" in t
        assert "hidden" not in t and "x" not in t.split("\n")

    def test_plain_sgml_rewraps_lines(self):
        raw = b"ITEM 5.02. DEPARTURE OF DIRECTORS\n\nOn March 1, the Chief\nFinancial Officer resigned.\n"
        t = T.to_text(raw)
        assert "On March 1, the Chief Financial Officer resigned." in t

    @pytest.mark.parametrize(
        "head",
        [
            "Item 5.02 Departure",
            "ITEM 5.02. DEPARTURE",
            "Item 5.02: Departure",
            "Item. 5.02 Departure",
            "Item 5.02Departure",
            "Item 5.02 Departure",
            "5.02 Departure of Directors or Certain Officers",
            "Item 5.05. Departure of Directors or Certain Officers",
        ],
    )
    def test_item_section_heading_variants(self, head):
        text = T.normalise(f"cover\n{head}\nbody line.\nItem 9.01 Exhibits\nx")
        sec = T.item_section(text, "5.02")
        assert sec is not None and "body line." in sec and "9.01" not in sec

    def test_item_section_stops_at_signature_and_absent(self):
        text = "Item 5.02 Departure\nbody.\nSIGNATURES\nPursuant to"
        assert T.item_section(text, "5.02").endswith("body.")
        assert T.item_section("Item 8.01 Other Events\nx", "5.02") is None

    def test_sentences_abbreviations(self):
        s = T.sentences(
            "Mr. J. Doe resigned as CEO of Acme Inc. effective today. Ms. Roe was named."
        )
        assert s == [
            "Mr. J. Doe resigned as CEO of Acme Inc. effective today.",
            "Ms. Roe was named.",
        ]


# ============================================================================ departures
class TestDepartures:
    def test_resign_immediately_interim_successor_is_abrupt(self):
        r = dep(
            "On March 1, 2024, John Doe resigned as Chief Executive Officer of the "
            "Company, effective immediately. The Board appointed Jane Roe, the "
            "Company's Chief Operating Officer, as interim Chief Executive Officer."
        )
        assert r.is_departure and r.role == "CEO" and r.cls == "abrupt"
        assert r.cues["interim_successor"] and r.cues["immediate"]

    def test_retire_with_successor_named_is_planned(self):
        r = dep(
            "On March 1, 2024, Mary Major, the Company's Executive Vice President and "
            "Chief Financial Officer, notified the Company of her intention to retire "
            "effective June 30, 2024. The Board appointed Paul Minor as Chief "
            "Financial Officer, effective July 1, 2024."
        )
        assert r.is_departure and r.role == "CFO" and r.cls == "planned"
        assert r.cues["retire"] and r.cues["successor"] and r.cues["late"]

    def test_ceo_gives_up_president_title_is_not_departure(self):
        r = dep(
            "On March 1, 2024, John Doe, the Company's President and Chief Executive "
            "Officer, stepped down as President. Mr. Doe will continue to serve as "
            "Chief Executive Officer. The Board appointed Ann Lee as President."
        )
        assert not r.is_departure
        assert r.cls != "abrupt" and r.cls != "planned"

    def test_will_continue_to_serve_as_ceo_is_not_departure(self):
        r = dep(
            "John Doe, Chairman and Chief Executive Officer, will retire as Chairman "
            "of the Board at the annual meeting and will continue to serve as Chief "
            "Executive Officer."
        )
        assert not r.is_departure

    def test_resigns_from_board_only_is_not_departure(self):
        r = dep(
            "On March 1, 2024, Susan Smith informed the Company that she will resign "
            "from the Board of Directors, given her appointment as Chief Executive "
            "Officer of Other Corp."
        )
        assert not r.is_departure

    def test_death_is_abrupt(self):
        r = dep(
            "On March 2, 2024, Acme Widgets announced with deep sadness that Robert "
            "Brown, the Company's Chief Executive Officer, passed away on March 1, "
            "2024. The Board appointed Lisa Green as Chief Executive Officer."
        )
        assert r.is_departure and r.role == "CEO" and r.cls == "abrupt"
        assert r.cues["death_health"]

    def test_termination_is_abrupt(self):
        r = dep(
            "On March 1, 2024, the Board terminated the employment of John Doe as "
            "Chief Financial Officer, for cause."
        )
        assert r.is_departure and r.cls == "abrupt" and r.cues["termination"]

    def test_personal_reasons_no_successor_is_abrupt(self):
        r = dep(
            "John Doe, the Company's Chief Financial Officer, resigned to pursue other "
            "opportunities, effective April 30, 2024. The Company has commenced a "
            "search for a successor."
        )
        assert r.is_departure and r.cls == "abrupt" and r.cues["personal"]
        assert not r.cues["successor"]

    def test_effective_within_30_days_no_cue_is_unclear(self):
        r = dep(
            "John Doe, the Company's Chief Financial Officer, informed the Company "
            "that he will resign effective March 25, 2024."
        )
        assert r.is_departure and r.cls == "unclear"

    def test_succession_plan_is_planned(self):
        r = dep(
            "As part of the Company's succession plan, John Doe will step down as "
            "Chief Executive Officer."
        )
        assert r.is_departure and r.cls == "planned"

    def test_advisory_role_through_period_is_planned(self):
        r = dep(
            "John Doe will step down as Chief Financial Officer and will remain with "
            "the Company as a senior advisor through December 31, 2024."
        )
        assert r.is_departure and r.cls == "planned" and r.cues["advisory"]

    def test_appointment_only(self):
        r = dep(
            "On March 1, 2024, the Board appointed Jane Roe as Chief Financial Officer "
            "of the Company, effective March 15, 2024. Ms. Roe, 45, previously served "
            "as Treasurer."
        )
        assert not r.is_departure and r.cls == "appointment" and r.role == "CFO"

    def test_interim_exit(self):
        r = dep(
            "In connection with Ms. Roe's appointment, John Doe, the Company's Interim "
            "Chief Executive Officer, will step down from that role effective March "
            "15, 2024. The Board appointed Jane Roe as Chief Executive Officer."
        )
        assert not r.is_departure and r.cls == "interim_exit" and r.role == "CEO"

    def test_noun_form_departure_of(self):
        r = dep(
            "The Board accepted the resignation of John Doe as Chief Financial "
            "Officer, effective immediately, and named Ann Lee interim Chief "
            "Financial Officer."
        )
        assert r.is_departure and r.role == "CFO" and r.cls == "abrupt"

    def test_name_map_links_heading_role(self):
        r = dep(
            "John Doe, the Company's Chief Financial Officer, has served since 2015. "
            "On March 1, 2024, Mr. Doe notified the Company that he will retire on "
            "December 31, 2024."
        )
        assert r.is_departure and r.role == "CFO" and r.cls == "planned"

    def test_former_and_other_company_roles_ignored(self):
        r = dep(
            "The Board elected Kim Park as a director. Ms. Park retired as Chief "
            "Financial Officer of Globex Corporation in 2019 and is the former Chief "
            "Executive Officer of Initech."
        )
        assert not r.is_departure

    def test_hypothetical_severance_ignored(self):
        r = dep(
            "If Mr. Doe's employment as Chief Executive Officer is terminated by the "
            "Company without cause, he will receive severance equal to two times his "
            "base salary."
        )
        assert not r.is_departure

    def test_leave_of_absence_is_not_departure(self):
        r = dep(
            "John Doe, the Company's Chief Executive Officer, will take a medical "
            "leave of absence. Jane Roe will serve as acting Chief Executive Officer."
        )
        assert not r.is_departure

    def test_both_roles(self):
        r = dep(
            "John Doe resigned as Chief Executive Officer and Mary Major resigned as "
            "Chief Financial Officer, each effective immediately."
        )
        assert r.is_departure and r.role == "CEO+CFO"

    def test_principal_financial_officer(self):
        r = dep(
            "On March 1, 2024, John Doe resigned as Treasurer and principal financial "
            "officer of the Company, effective immediately."
        )
        assert r.is_departure and r.role == "CFO" and r.cls == "abrupt"

    def test_ex99_only_evidence(self):
        r = C.classify_departure(
            item502("The information in Exhibit 99.1 is incorporated by reference."),
            [
                "Acme Widgets announced today that John Doe, Chief Executive Officer, "
                "will retire at the end of 2024."
            ],
            ACC,
            REG,
        )
        assert r.is_departure and r.ex99_only and r.cls == "planned"


# ============================================================================ earnings
class TestEarnings:
    def test_item_202_is_with_earnings(self):
        assert C.earnings_confound(["2.02", "9.01"], ["nothing"]) == (True, 0)

    def test_three_markers(self):
        text = (
            "Net income for the quarter ended March 31 was $5 million, or $0.10 per "
            "diluted share; revenues of $50 million."
        )
        we, n = C.earnings_confound(["8.01"], [text])
        assert we and n == 4

    def test_two_markers_standalone(self):
        we, n = C.earnings_confound(["8.01"], ["Net income and financial results."])
        assert not we and n == 2


# ============================================================================ buybacks
def bb(text: str, ex99: list[str] | None = None, acc: date = ACC) -> C.BbResult:
    return C.classify_buyback(text, ex99 or [], acc)


class TestBuybacks:
    def test_new_500m_authorisation(self):
        r = bb(
            "On March 1, 2024, the Board of Directors of Acme Widgets, Inc. authorized "
            "a share repurchase program of up to $500 million of the Company's "
            "common stock."
        )
        assert r.positive and r.kind == "new"
        assert r.size_usd == 500e6 and r.size_source == "usd"

    def test_increase_by_1bn(self):
        r = bb(
            "The Board of Directors approved an increase of $1 billion to the "
            "Company's existing share repurchase authorization."
        )
        assert r.positive and r.kind == "increase" and r.size_usd == 1e9

    def test_increase_from_to(self):
        r = bb(
            "The Board increased the share repurchase authorization from $500 million "
            "to $1.5 billion."
        )
        assert r.positive and r.kind == "increase" and r.size_usd == 1e9

    def test_executed_only_quarterly_report(self):
        r = bb(
            "During the first quarter, the Company repurchased 1.2 million shares for "
            "$52 million under its share repurchase program authorized by the Board."
        )
        assert not r.positive

    def test_remaining_authorisation_only(self):
        r = bb(
            "The Company has $300 million remaining under its existing share "
            "repurchase program approved by the Board of Directors."
        )
        assert not r.positive

    def test_dutch_auction_tender(self):
        r = bb(
            "The Board of Directors authorized a modified Dutch auction tender offer "
            "to repurchase up to $250 million of the Company's common stock."
        )
        assert not r.positive and r.excluded_by == "tender"

    def test_notes_repurchase(self):
        r = bb(
            "The Board of Directors authorized the repurchase of up to $200 million of "
            "the Company's 4.5% Senior Notes due 2027."
        )
        assert not r.positive and r.excluded_by == "non_common"

    def test_preferred_repurchase(self):
        r = bb(
            "The Board authorized the repurchase of up to $50 million of the Company's "
            "Series A preferred stock."
        )
        assert not r.positive

    def test_asr_under_existing(self):
        r = bb(
            "The Board of Directors approved an accelerated share repurchase agreement "
            "to repurchase $1 billion of common stock under the existing authorization."
        )
        assert not r.positive

    def test_odd_lot(self):
        r = bb(
            "The Board of Directors approved an odd-lot repurchase program for up to "
            "100,000 shares of common stock."
        )
        assert not r.positive and r.excluded_by == "odd_lot"

    def test_share_count_size(self):
        r = bb(
            "The Board of Directors authorized the repurchase of up to 10,000,000 "
            "shares of the Company's common stock."
        )
        assert r.positive and r.size_shares == 1e7 and r.size_source == "shares"

    def test_word_share_count(self):
        r = bb(
            "The Board of Directors authorized a new five million share repurchase plan."
        )
        assert r.positive and r.size_shares == 5e6

    def test_pct_of_outstanding_size(self):
        r = bb(
            "The Board of Directors approved a stock repurchase program for up to 5% "
            "of the Company's outstanding shares."
        )
        assert r.positive and r.size_pct_direct == 5 and r.size_source == "pct"

    def test_size_parsers(self):
        assert C._size("up to $1.5 billion of stock repurchase", False)[0] == 1.5e9
        assert C._size("repurchase 500 million dollars of stock", False)[0] == 500e6
        assert C._size("repurchase of $2,500,000 of shares", False)[0] == 2.5e6

    def test_heading_plus_first_sentence(self):
        r = bb(
            "Share Repurchase Program\nThe Board of Directors approved up to $75 million."
        )
        assert r.positive and r.size_usd == 75e6

    def test_no_size_is_negative(self):
        r = bb("The Board of Directors authorized a share repurchase program.")
        assert not r.positive

    def test_historical_authorisation(self):
        r = bb(
            "On June 4, 2019, the Board of Directors authorized the repurchase of 20 "
            "million common shares under a share repurchase program."
        )
        assert not r.positive and r.excluded_by == "historical"

    def test_option_grant_is_not_buyback(self):
        r = bb(
            "The Compensation Committee of the Board approved the grant of an option "
            "to purchase 222,000 shares of the Company's common stock."
        )
        assert not r.positive

    def test_ex99_only(self):
        r = bb(
            "On March 1, 2024, the Company issued the press release attached as "
            "Exhibit 99.1.",
            [
                "Acme Widgets announced today that its Board of Directors authorized a "
                "new $2 billion share repurchase program."
            ],
        )
        assert r.positive and r.ex99_only

    def test_dividend_increase_not_bb_increase(self):
        r = bb(
            "The Board of Directors approved a $1 billion share repurchase "
            "authorization and a 50% increase of the quarterly dividend."
        )
        assert r.positive and r.kind == "new"


# ============================================================================ size %
class TestSizePct:
    shares = pd.DataFrame(
        {
            "cik": [1, 1, 1, 1],
            "tag": [
                "EntityCommonStockSharesOutstanding",
                "EntityCommonStockSharesOutstanding",
                "CommonStockSharesOutstanding",
                "EntityCommonStockSharesOutstanding",
            ],
            "val": [100e6, 110e6, 90e6, 120e6],
            "end": pd.to_datetime(
                ["2023-10-20", "2024-01-25", "2023-12-31", "2024-04-20"]
            ),
            "filed": pd.to_datetime(
                ["2023-11-01", "2024-02-01", "2024-02-01", "2024-03-04"]
            ),
            "accn": ["a", "b", "b", "c"],
        }
    )

    def test_latest_dei_filed_strictly_before(self):
        # the 2024-03-04 fact is filed on the acceptance date: not usable
        assert C.pit_shares(self.shares, 1, ACC) == (
            110e6,
            "EntityCommonStockSharesOutstanding",
        )

    def test_fallback_us_gaap(self):
        s = self.shares[self.shares["tag"] == "CommonStockSharesOutstanding"]
        assert C.pit_shares(s, 1, ACC) == (90e6, "CommonStockSharesOutstanding")

    def test_no_shares(self):
        assert C.pit_shares(self.shares, 2, ACC) == (None, None)

    def test_size_pct_variants(self):
        usd = C.BbResult(positive=True, size_usd=50e6)
        assert C.size_pct(usd, 100e6, 10.0) == pytest.approx(5.0)
        sh = C.BbResult(positive=True, size_shares=5e6)
        assert C.size_pct(sh, 100e6, 10.0) == pytest.approx(5.0)
        pct = C.BbResult(positive=True, size_pct_direct=7.0)
        assert C.size_pct(pct, None, None) == 7.0
        assert C.size_pct(usd, None, 10.0) is None

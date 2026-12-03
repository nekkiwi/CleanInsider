"""Shared CEO/CFO role logic: research (vectorised) == live (scalar), bit for bit."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.common import insider_roles as R
from src.research.events import role_flags

TITLES = [
    "CEO",
    "Pres, CEO",
    "CFO",
    "CEO, 10%",
    "EVP, CFO",
    "COB, CEO",
    "Co-CEO",
    "Interim CFO",
    "EVP - CFO",
    "Chief Executive Officer",
    "Principal Financial Officer",
    "President and Chief Executive Officer",
    "Chairman & CEO",
    "C.E.O.",
    "CEOs",
    "SVP",
    "Vice President",
    "VP, Finance",
    "Dir",
    "Director",
    "indirect",
    "10%",
    "Ten Percent Owner",
    "President",
    "Vice Pres",
    "EVP",
    "See Remarks",
    "",
    None,
    "Chief Operating Officer",
    "Former CFO",
    "CFO & Treasurer",
    "PEO",
    "ceo/cfo",
    "Senior Vice President and Chief Financial Officer",
    "Executive Vice President",
]


def test_regexes_are_the_research_objects():
    import src.research.events as ev

    assert ev.CEO_RE is R.CEO_RE and ev.CFO_RE is R.CFO_RE


@pytest.mark.parametrize("title", TITLES)
def test_scalar_matches_vectorised(title):
    vec = role_flags(pd.Series([title])).iloc[0].to_dict()
    assert {k: bool(v) for k, v in vec.items()} == R.title_flags(title)
    assert R.is_ceo_cfo(title) == (vec["is_ceo"] or vec["is_cfo"])


def test_known_classifications():
    assert R.is_ceo_cfo("President and Chief Executive Officer")
    assert R.is_ceo_cfo("Co-CEO") and R.is_ceo_cfo("Principal Financial Officer")
    assert not R.is_ceo_cfo("CEOs")  # letter boundary
    assert not R.is_ceo_cfo("C.E.O.")  # research regex has no dotted form
    assert not R.is_ceo_cfo("Chief Operating Officer")
    assert R.is_pres("President") and not R.is_pres("Vice President")


FILINGS = Path("data/research/filings_all.parquet")


@pytest.mark.skipif(not FILINGS.exists(), reason="research data not present")
def test_all_research_titles_bit_identical():
    titles = pd.read_parquet(FILINGS, columns=["title"])["title"].drop_duplicates()
    vec = role_flags(titles.reset_index(drop=True))
    scal = pd.DataFrame([R.title_flags(t) for t in titles])
    pd.testing.assert_frame_equal(vec.astype(bool), scal.astype(bool))

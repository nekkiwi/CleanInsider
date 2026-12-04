"""Fixed headline keyword lexicon."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.research.news.lexicon import (  # noqa: E402
    LEXICON_VERSION,
    NEG_PATTERNS,
    POS_PATTERNS,
    headline_matches,
    headline_score,
    is_move_recap,
)


def test_pattern_counts_fixed():
    assert len(POS_PATTERNS) == 12 and len(NEG_PATTERNS) == 12


@pytest.mark.parametrize(
    "title",
    [
        "XYZ Q3 EPS $0.50 Beats $0.45 Estimate",
        "XYZ Tops Estimates",
        "XYZ Raises Guidance",
        "Goldman Upgrades XYZ To Buy",
        "XYZ Upgraded At UBS",
        "Jefferies Initiates Coverage On XYZ With Buy Rating",
        "XYZ Price Target Raised To $50",
        "XYZ Reports Record Revenue",
        "FDA Approves XYZ Drug",
        "XYZ Wins $1B Navy Contract",
        "XYZ Announces $500M Buyback",
        "XYZ To Be Acquired By ABC",
        "XYZ Declares Special Dividend",
    ],
)
def test_positive(title):
    assert headline_score(title) > 0


@pytest.mark.parametrize(
    "title",
    [
        "XYZ Q3 EPS Misses Estimates",
        "XYZ Lowers Guidance",
        "XYZ Cuts Dividend",
        "Morgan Stanley Downgrades XYZ",
        "Barclays Initiates Coverage On XYZ With Underweight Rating",
        "XYZ PT Lowered To $10",
        "XYZ Announces Public Offering",
        "FDA Issues Complete Response Letter To XYZ",
        "XYZ Announces Voluntary Recall",
        "SEC Investigation Into XYZ",
        "XYZ Halts Production",
        "XYZ Files For Chapter 11",
        "Auditor Raises Going Concern Doubt For XYZ",
    ],
)
def test_negative(title):
    assert headline_score(title) < 0


@pytest.mark.parametrize(
    "title",
    [
        "XYZ Maintains Neutral Rating",
        "Mission Produce Reports Q2",  # 'miss' needs a word boundary
        "Laptops Sales Grow",  # 'tops' needs a word boundary
        "Topshop Opens Store",
        "",
        None,
    ],
)
def test_neutral(title):
    assert headline_score(title) == 0


def test_case_insensitive_and_count_once():
    assert headline_matches("BEATS beats Beat") == (1, 0)


def test_both_matched():
    p, n = headline_matches("XYZ Beats On EPS, Lowers Guidance")
    assert (p, n) == (1, 1)
    assert headline_score("XYZ Beats On EPS, Lowers Guidance") == 0


def test_v1_inflections_and_symmetry():
    assert headline_score("FDA Delays Decision, Rejects XYZ Filing") < 0
    assert headline_score("XYZ Recalls Vehicles") < 0
    assert headline_score("Citi Maintains Buy On XYZ, Raises Price Target To $50") > 0
    assert headline_score("Citi Maintains Buy On XYZ, Lowers Price Target To $40") < 0
    assert headline_score("XYZ Offering Ends Soon For Customers") == 0
    assert LEXICON_VERSION == "v1"


@pytest.mark.parametrize(
    "title,expected",
    [
        ("XYZ Shares Down 11.8% After Q3 Miss", True),
        ("XYZ Jumps 7% On Upgrade", True),
        ("Mid-Day Movers: XYZ, ABC", True),
        ("XYZ Raises Guidance", False),
        ("XYZ Announces $500M Share Repurchase", False),
        ("XYZ Stock Offering Priced", False),
        ("Goldman Upgrades XYZ To Buy", False),
        (None, False),
    ],
)
def test_move_recap(title, expected):
    assert is_move_recap(title) is expected

import pytest

from src.research.activists_13d import (
    ACTIVISTS,
    EXCLUDED_POST_2015,
    TIER_ORDER,
    Activist,
    is_activist,
    match_activist,
)


@pytest.mark.parametrize(
    "name,canonical",
    [
        ("ELLIOTT ASSOCIATES, L.P.", "Elliott Management"),
        ("Elliott International, L.P.", "Elliott Management"),
        ("ELLIOTT INVESTMENT MANAGEMENT L.P.", "Elliott Management"),
        ("SINGER PAUL E", "Elliott Management"),
        ("ICAHN CARL C", "Carl Icahn"),
        ("HIGH RIVER LTD PARTNERSHIP", "Carl Icahn"),
        ("High River Limited Partnership", "Carl Icahn"),
        ("ICAHN ENTERPRISES HOLDINGS L.P.", "Carl Icahn"),
        ("STARBOARD VALUE LP", "Starboard Value / Ramius"),
        ("PERSHING SQUARE CAPITAL MANAGEMENT, L.P.", "Pershing Square"),
        ("TRIAN FUND MANAGEMENT, L.P.", "Trian"),
        ("ValueAct Capital Master Fund, L.P.", "ValueAct"),
        ("THIRD POINT LLC", "Third Point"),
        ("JANA PARTNERS LLC", "JANA Partners"),
        ("CORVEX MANAGEMENT LP", "Corvex"),
        ("LAND & BUILDINGS INVESTMENT MANAGEMENT, LLC", "Land & Buildings"),
        ("BARINGTON COMPANIES EQUITY PARTNERS, L.P.", "Barington Capital"),
        ("GAMCO INVESTORS, INC. ET AL", "GAMCO / Gabelli"),
        ("Children's Investment Master Fund", "The Children's Investment Fund"),
    ],
)
def test_positive_matches(name, canonical):
    a = match_activist(name)
    assert a is not None and a.name == canonical


@pytest.mark.parametrize(
    "name",
    [
        "ELLIOTT COMPANY INC",
        "ELLIOTT BROTHERS STEEL CO",
        "MISSY ELLIOTT TRUST",
        "THIRD POINT REINSURANCE LTD",
        "WESTERN INVESTMENT CO OF AMERICA",
        "STEEL DYNAMICS INC",
        "BLACKROCK INC.",
        "VANGUARD GROUP INC",
        "POLITAN CAPITAL MANAGEMENT LP",
        "MANTLE RIDGE LP",
        "D. E. SHAW & CO., L.P.",
        "STAR BOARD HOLDINGS",
    ],
)
def test_negative_matches(name):
    assert match_activist(name) is None
    assert is_activist([name]) == (False, None, None)


def test_is_activist_tiers():
    assert is_activist(["ICAHN CARL C"]) == (True, "Carl Icahn", "primary")
    # quasi match is reported but not flagged by default
    assert is_activist(["GABELLI FUNDS LLC"]) == (False, "GAMCO / Gabelli", "quasi")
    assert is_activist(["GABELLI FUNDS LLC"], tiers=("primary", "quasi"))[0]
    # uncertain excluded from the primary flag
    flag, canon, tier = is_activist(["SACHEM HEAD CAPITAL MANAGEMENT LP"])
    assert (flag, canon, tier) == (False, "Sachem Head", "uncertain")
    # any primary filer among co-filers wins over a quasi one
    assert is_activist(["GAMCO ASSET MANAGEMENT INC", "STARBOARD VALUE LP"]) == (
        True,
        "Starboard Value / Ramius",
        "primary",
    )
    assert is_activist("TRIAN PARTNERS, L.P.")[0]
    assert is_activist([]) == (False, None, None)


def test_list_is_point_in_time_and_well_formed():
    assert all(a.first_year <= 2015 for a in ACTIVISTS)
    assert all(a.tier in TIER_ORDER for a in ACTIVISTS)
    names = [a.name for a in ACTIVISTS]
    assert len(names) == len(set(names))
    assert len([a for a in ACTIVISTS if a.tier == "primary"]) >= 25
    for excluded, _ in EXCLUDED_POST_2015:
        assert excluded not in names
    with pytest.raises(ValueError):
        Activist("Later Fund", "primary", 2017, "x", (r"\bLATER\b",))


def test_patterns_do_not_cross_match():
    """Each listed activist's own example name hits only that activist."""
    for a in ACTIVISTS:
        hits = [b.name for b in ACTIVISTS if b.matches(a.name.upper())]
        assert set(hits) <= {a.name}, (a.name, hits)

"""Curated list of activist investors for the Schedule 13D research track.

Point-in-time rule: an investor is listed only if its activism was publicly
documented BEFORE 2016-01-01 (``first_year`` <= 2015). Funds that became known as
activists later (Politan, Irenic, Mantle Ridge, D. E. Shaw's activist push, Driver,
Blackwells, ...) are deliberately absent; see ``EXCLUDED_POST_2015``.

Tiers:
  primary    dedicated activist with a well-documented pre-2016 campaign record
  quasi      value / control investors that file 13Ds routinely and campaign only
             occasionally (GAMCO/Gabelli and similar)
  uncertain  pre-2016 activist record plausible but not verified here; excluded
             from the primary list

Patterns are case-insensitive regexes matched against EDGAR filer / reporting-person
names (e.g. "ICAHN CARL C", "ELLIOTT ASSOCIATES, L.P."). They are anchored on
distinctive tokens; bare common words ("ELLIOTT", "THIRD POINT", "WESTERN") are
never enough.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

TIER_ORDER = ("primary", "quasi", "uncertain")


@dataclass(frozen=True)
class Activist:
    name: str
    tier: str
    first_year: int
    basis: str
    patterns: tuple[str, ...]
    _rx: tuple = field(default=(), repr=False, compare=False)

    def __post_init__(self):
        if self.tier not in TIER_ORDER:
            raise ValueError(f"bad tier {self.tier!r}")
        if self.first_year > 2015:
            raise ValueError(f"{self.name}: first_year must be <= 2015")
        rx = tuple(re.compile(p, re.IGNORECASE) for p in self.patterns)
        object.__setattr__(self, "_rx", rx)

    def matches(self, filer_name: str) -> bool:
        s = " ".join(str(filer_name).split())
        return any(r.search(s) for r in self._rx)


def _a(name, tier, year, basis, *patterns) -> Activist:
    return Activist(name, tier, year, basis, tuple(patterns))


ACTIVISTS: tuple[Activist, ...] = (
    # ------------------------------------------------------------------ primary
    _a(
        "Carl Icahn",
        "primary",
        1985,
        "TWA takeover 1985; serial proxy fights since the 1980s",
        r"\bICAHN\b",
        r"\bHIGH RIVER (LIMITED|LTD\.?) PARTNERSHIP",
        r"\bBARBERRY CORP",
        r"\bBECKTON CORP",
    ),
    _a(
        "Elliott Management",
        "primary",
        2010,
        "Iron Mountain and Novell campaigns 2010",
        r"\bELLIOTT ASSOCIATES\b",
        r"\bELLIOTT INTERNATIONAL\b",
        r"\bELLIOTT INVESTMENT MANAGEMENT\b",
        r"\bELLIOTT MANAGEMENT CORP",
        r"\bSINGER,? PAUL E\b",
        r"\bPAUL E\.? SINGER\b",
        r"\bLIVERPOOL (LIMITED|LTD\.?) PARTNERSHIP",
    ),
    _a(
        "Starboard Value / Ramius",
        "primary",
        2005,
        "Ramius Value & Opportunity campaigns from ~2005; Starboard brand 2011",
        r"\bSTARBOARD VALUE\b",
        r"\bRAMIUS VALUE AND OPPORTUNITY\b",
        r"\bRCG STARBOARD\b",
    ),
    _a(
        "Pershing Square",
        "primary",
        2005,
        "Wendy's 2005, Target 2009",
        r"\bPERSHING SQUARE\b",
        r"\bACKMAN,? WILLIAM\b",
        r"\bWILLIAM A\.? ACKMAN\b",
    ),
    _a(
        "Trian",
        "primary",
        2006,
        "Wendy's and Heinz campaigns 2006",
        r"\bTRIAN (FUND|PARTNERS)\b",
        r"\bPELTZ,? NELSON\b",
        r"\bNELSON PELTZ\b",
        r"\bGARDEN,? EDWARD P\b",
    ),
    _a(
        "ValueAct",
        "primary",
        2001,
        "board-seat activism since early 2000s",
        r"\bVALUEACT\b",
        r"\bVALUE ACT CAPITAL\b",
        r"\bUBBEN,? JEFFREY\b",
    ),
    _a(
        "Third Point",
        "primary",
        2005,
        "Star Gas letters 2005; Yahoo 2012",
        r"\bTHIRD POINT (LLC|OFFSHORE|PARTNERS|ULTRA|ADVISORS)\b",
        r"\bLOEB,? DANIEL S\b",
        r"\bDANIEL S\.? LOEB\b",
    ),
    _a(
        "JANA Partners",
        "primary",
        2002,
        "event-driven activism since 2001 founding",
        r"\bJANA (PARTNERS|MASTER FUND|NIRVANA|STRATEGIC)\b",
        r"\bROSENSTEIN,? BARRY\b",
    ),
    _a(
        "Corvex",
        "primary",
        2013,
        "CommonWealth REIT campaign 2013",
        r"\bCORVEX\b",
        r"\bMEISTER,? KEITH\b",
    ),
    _a(
        "Engaged Capital",
        "primary",
        2014,
        "Abercrombie & Fitch stake/campaign 2014",
        r"\bENGAGED CAPITAL\b",
    ),
    _a(
        "Land & Buildings",
        "primary",
        2014,
        "REIT campaigns 2014-15 (e.g. MGM REIT push 2015)",
        r"\bLAND (&|AND) BUILDINGS\b",
        r"\bLITT,? JONATHAN\b",
    ),
    _a(
        "Barington Capital",
        "primary",
        2004,
        "Lancaster Colony 2004; Darden 2013",
        r"\bBARINGTON (CAPITAL|COMPANIES|INVESTMENTS)\b",
        r"\bMITAROTONDA\b",
    ),
    _a(
        "Marcato Capital",
        "primary",
        2014,
        "Life Time Fitness campaign 2014",
        r"\bMARCATO (CAPITAL|INTERNATIONAL|ENCORE)\b",
    ),
    _a(
        "Relational Investors",
        "primary",
        1998,
        "board campaigns since 1990s; Home Depot 2006-07",
        r"\bRELATIONAL INVESTORS\b",
        r"\bWHITWORTH,? RALPH\b",
    ),
    _a(
        "Steel Partners",
        "primary",
        2002,
        "proxy fights since 1990s (e.g. United Industrial 2002)",
        r"\bSTEEL PARTNERS\b",
        r"\bLICHTENSTEIN,? WARREN\b",
    ),
    _a(
        "Biglari",
        "primary",
        2008,
        "Steak n Shake 2008; Cracker Barrel 2011",
        r"\bBIGLARI\b",
    ),
    _a(
        "Greenlight Capital",
        "primary",
        2013,
        "Apple preferred-share campaign 2013",
        r"\bGREENLIGHT CAPITAL\b",
        r"\bEINHORN,? DAVID\b",
        r"\bDME ADVISORS\b",
    ),
    _a(
        "Lone Star Value",
        "primary",
        2014,
        "Hudson Global proxy contest 2014",
        r"\bLONE STAR VALUE\b",
        r"\bEBERWEIN,? JEFFREY\b",
    ),
    _a(
        "Stilwell",
        "primary",
        2001,
        "small-bank proxy campaigns since 2000s",
        r"\bSTILWELL (VALUE|ASSOCIATES|PARTNERS|ACTIVIST)\b",
        r"\bSTILWELL,? JOSEPH\b",
    ),
    _a(
        "PL Capital",
        "primary",
        2000,
        "bank activism since 1990s",
        r"\bPL CAPITAL\b",
        r"\bLASHLEY,? RICHARD\b",
    ),
    _a(
        "Bulldog Investors",
        "primary",
        2000,
        "closed-end-fund activism since 1990s",
        r"\bBULLDOG INVESTORS\b",
        r"\bGOLDSTEIN,? PHILLIP\b",
        r"\bPHILLIP GOLDSTEIN\b",
        r"\bFULL VALUE PARTNERS\b",
    ),
    _a(
        "Clinton Group",
        "primary",
        2012,
        "Wet Seal campaign 2012",
        r"\bCLINTON GROUP\b",
        r"\bCLINTON RELATIONAL\b",
        r"\bCLINTON SPOTLIGHT\b",
    ),
    _a(
        "Harbinger Capital",
        "primary",
        2008,
        "New York Times board fight 2008",
        r"\bHARBINGER CAPITAL PARTNERS\b",
        r"\bHARBINGER GROUP\b",
        r"\bFALCONE,? PHILIP\b",
    ),
    _a(
        "Breeden Capital",
        "primary",
        2007,
        "Applebee's and H&R Block 2007",
        r"\bBREEDEN (CAPITAL|PARTNERS)\b",
    ),
    _a(
        "Pirate Capital",
        "primary",
        2005,
        "proxy campaigns 2005-06 (e.g. James River Group)",
        r"\bPIRATE CAPITAL\b",
    ),
    _a(
        "Shamrock Activist Value Fund",
        "primary",
        2005,
        "Shamrock Holdings activist fund launched mid-2000s",
        r"\bSHAMROCK (PARTNERS )?ACTIVIST VALUE\b",
    ),
    _a(
        "Sandell Asset Management",
        "primary",
        2014,
        "Bob Evans proxy fight 2014",
        r"\bSANDELL ASSET MANAGEMENT\b",
        r"\bCASTLERIGG\b",
    ),
    _a(
        "The Children's Investment Fund",
        "primary",
        2007,
        "CSX proxy fight 2007-08",
        r"\bCHILDREN'?S INVESTMENT (FUND|MASTER FUND)\b",
        r"\bTCI FUND MANAGEMENT\b",
        r"\bHOHN,? CHRISTOPHER\b",
    ),
    _a(
        "Western Investment",
        "primary",
        2005,
        "closed-end-fund proxy contests mid-2000s",
        r"\bWESTERN INVESTMENT (LLC|HEDGED|ACTIVISM|TOTAL RETURN|INSTITUTIONAL)\b",
        r"\bLIPSON,? ARTHUR\b",
    ),
    _a(
        "Crescendo Partners",
        "primary",
        2005,
        "Computer Horizons campaign 2005",
        r"\bCRESCENDO (PARTNERS|INVESTMENTS|ADVISORS)\b",
    ),
    _a(
        "TPG-Axon",
        "primary",
        2012,
        "SandRidge Energy consent solicitation 2012",
        r"\bTPG[- ]AXON\b",
    ),
    # -------------------------------------------------------------------- quasi
    _a(
        "GAMCO / Gabelli",
        "quasi",
        1986,
        "routine 13D filer; occasional proxy fights since 1980s",
        r"\bGAMCO\b",
        r"\bGABELLI\b",
        r"\bGGCP\b",
        r"\bTETON ADVISORS\b",
        r"\bASSOCIATED CAPITAL GROUP\b",
    ),
    _a(
        "Wynnefield Capital",
        "quasi",
        2000,
        "small-cap value 13D filer with occasional campaigns",
        r"\bWYNNEFIELD\b",
    ),
    _a(
        "Southeastern Asset Management",
        "quasi",
        2012,
        "Chesapeake 2012, Dell 2013",
        r"\bSOUTHEASTERN ASSET MANAGEMENT\b",
        r"\bLONGLEAF PARTNERS\b",
    ),
    _a(
        "MHR Fund Management",
        "quasi",
        2009,
        "control-oriented positions (e.g. Lions Gate 2009-10)",
        r"\bMHR (FUND MANAGEMENT|CAPITAL PARTNERS|INSTITUTIONAL|ADVISORS)\b",
        r"\bRACHESKY,? MARK\b",
    ),
    _a(
        "Karpus Investment Management",
        "quasi",
        2005,
        "closed-end-fund activism",
        r"\bKARPUS\b",
    ),
    # ---------------------------------------------------------------- uncertain
    _a(
        "Sachem Head",
        "uncertain",
        2015,
        "founded 2013 by ex-Pershing partner; pre-2016 campaign unverified",
        r"\bSACHEM HEAD\b",
    ),
    _a(
        "Legion Partners",
        "uncertain",
        2014,
        "activist founded 2012; specific pre-2016 campaign unverified",
        r"\bLEGION PARTNERS\b",
    ),
    _a(
        "Blue Harbour",
        "uncertain",
        2010,
        "'friendly' activist founded 2004; campaigns unverified",
        r"\bBLUE HARBOUR\b",
    ),
    _a(
        "Sarissa Capital",
        "uncertain",
        2015,
        "founded 2013 (ex-Icahn); first campaign ~2015-16",
        r"\bSARISSA CAPITAL\b",
        r"\bDENNER,? ALEXANDER\b",
    ),
    _a(
        "Engine Capital",
        "uncertain",
        2015,
        "founded 2013; pre-2016 campaign unverified",
        r"\bENGINE CAPITAL\b",
    ),
    _a(
        "Voce Capital",
        "uncertain",
        2014,
        "founded 2011; pre-2016 campaign unverified",
        r"\bVOCE CAPITAL\b",
    ),
    _a(
        "FrontFour Capital",
        "uncertain",
        2013,
        "founded 2006; pre-2016 campaign unverified",
        r"\bFRONTFOUR\b",
    ),
    _a(
        "Saba Capital",
        "uncertain",
        2015,
        "closed-end-fund activism; start date unverified",
        r"\bSABA CAPITAL\b",
    ),
    _a(
        "Scopia Capital",
        "uncertain",
        2014,
        "pre-2016 public campaign unverified",
        r"\bSCOPIA\b",
    ),
    _a(
        "Raging Capital",
        "uncertain",
        2013,
        "small-cap activist; pre-2016 campaign unverified",
        r"\bRAGING CAPITAL\b",
    ),
    _a(
        "Ancora Advisors",
        "uncertain",
        2015,
        "bank/small-cap activism mostly post-2016",
        r"\bANCORA (ADVISORS|CATALYST|MERLIN|HOLDINGS)\b",
    ),
    _a(
        "Glenview Capital",
        "uncertain",
        2015,
        "activist reputation mostly post-2016 (Tenet 2017)",
        r"\bGLENVIEW CAPITAL\b",
    ),
    _a(
        "Privet Fund",
        "uncertain",
        2012,
        "small-cap activist; campaigns unverified",
        r"\bPRIVET FUND\b",
    ),
    _a(
        "Becker Drapkin",
        "uncertain",
        2011,
        "small-cap activist 2010-14; campaigns unverified",
        r"\bBECKER DRAPKIN\b",
    ),
    _a(
        "Mill Road Capital",
        "uncertain",
        2010,
        "small-cap activist; campaigns unverified",
        r"\bMILL ROAD CAPITAL\b",
    ),
    _a(
        "Lawndale Capital",
        "uncertain",
        2005,
        "small-cap activist; campaigns unverified",
        r"\bLAWNDALE CAPITAL\b",
    ),
    _a(
        "Cannell Capital",
        "uncertain",
        2005,
        "small-cap activist; campaigns unverified",
        r"\bCANNELL CAPITAL\b",
    ),
    _a(
        "Newcastle Partners",
        "uncertain",
        2004,
        "small-cap activist (Mark Schwarz); campaigns unverified",
        r"\bNEWCASTLE PARTNERS\b",
    ),
    _a(
        "Nierenberg / D3 Family Funds",
        "uncertain",
        2005,
        "small-cap activist; campaigns unverified",
        r"\bNIERENBERG\b",
        r"\bD3 FAMILY\b",
    ),
    _a(
        "Cove Street Capital",
        "uncertain",
        2014,
        "small-cap value activist; campaigns unverified",
        r"\bCOVE STREET CAPITAL\b",
    ),
)

# Documented, NOT matched: activism first public after 2015 (look-ahead if used).
EXCLUDED_POST_2015 = (
    ("Politan Capital", "founded 2021"),
    ("Irenic Capital", "founded 2021"),
    ("Mantle Ridge", "founded 2016 (CSX 2017)"),
    ("D. E. Shaw", "activist campaigns from 2018"),
    ("Driver Management", "bank campaigns from 2017"),
    ("Blackwells Capital", "founded 2016"),
    ("Hudson Executive", "founded 2015, campaigns later"),
    ("Eminence Capital", "first public campaign 2016 (Autodesk)"),
)


def by_tier(tier: str) -> list[Activist]:
    return [a for a in ACTIVISTS if a.tier == tier]


def match_activist(filer_name: str) -> Activist | None:
    """Best match (tier priority primary > quasi > uncertain) for one name."""
    for tier in TIER_ORDER:
        for a in ACTIVISTS:
            if a.tier == tier and a.matches(filer_name):
                return a
    return None


def is_activist(
    filer_names, tiers: tuple[str, ...] = ("primary",)
) -> tuple[bool, str | None, str | None]:
    """(flag, canonical, tier) for the filer names of one 13D.

    ``canonical``/``tier`` describe the best match across ALL tiers (priority
    primary > quasi > uncertain), or None if nothing matches; ``flag`` is True only
    when that match's tier is in ``tiers`` (default: primary only)."""
    if isinstance(filer_names, str):
        filer_names = [filer_names]
    best = None
    for n in filer_names:
        a = match_activist(n)
        if a and (
            best is None or TIER_ORDER.index(a.tier) < TIER_ORDER.index(best.tier)
        ):
            best = a
    if best is None:
        return False, None, None
    return best.tier in tiers, best.name, best.tier

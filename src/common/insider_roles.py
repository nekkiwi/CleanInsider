"""Insider role classification shared by research (OpenInsider titles) and the
live daemon (SEC Form 4 ``officerTitle``).

The pre-registered forward test requires the live CEO/CFO test to be the SAME
logic the backtest used, so both ``src.research.events`` and ``src.live.signal``
import these regexes and helpers; never fork them.

Word-boundary role regexes (v1 used bare substrings: 'vp' hit 'svp'-free words,
'dir' hit e.g. 'indirect'; 'cfo' could hit nothing else but keep boundaries).
"""

from __future__ import annotations

import re

CEO_RE = re.compile(r"(?<![a-z])ceo(?![a-z])|chief executive|principal executive", re.I)
CFO_RE = re.compile(r"(?<![a-z])cfo(?![a-z])|chief financial|principal financial", re.I)
PRES_RE = re.compile(r"(?<![a-z])pres(?:ident)?(?![a-z])", re.I)
VICE_RE = re.compile(r"vice\s*pres|(?<![a-z])[es]?vp(?![a-z])", re.I)
DIR_RE = re.compile(r"(?<![a-z])dir(?:ector)?(?![a-z])", re.I)
TEN_RE = re.compile(r"10%|ten percent", re.I)


def _s(title: object) -> str:
    # mirrors pandas ``fillna("").astype(str)`` used by research
    if title is None or (isinstance(title, float) and title != title):
        return ""
    return str(title)


def is_ceo(title: object) -> bool:
    return CEO_RE.search(_s(title)) is not None


def is_cfo(title: object) -> bool:
    return CFO_RE.search(_s(title)) is not None


def is_ceo_cfo(title: object) -> bool:
    """The pre-registered insider test: title matches the CEO or CFO regex."""
    return is_ceo(title) or is_cfo(title)


def is_pres(title: object) -> bool:
    """'President' but not only as part of 'Vice President'."""
    return PRES_RE.search(VICE_RE.sub("", _s(title))) is not None


def title_flags(title: object) -> dict[str, bool]:
    """Scalar twin of ``src.research.events.role_flags`` (same keys)."""
    t = _s(title)
    return {
        "is_ceo": is_ceo(t),
        "is_cfo": is_cfo(t),
        "is_pres": is_pres(t),
        "is_vp": VICE_RE.search(t) is not None,
        "is_dir": DIR_RE.search(t) is not None,
        "is_10pct": TEN_RE.search(t) is not None,
    }

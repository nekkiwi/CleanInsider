"""Fixed headline keyword lexicon (pre-registration candidate; do not tune).

Each pattern is wrapped as ``\\b(?:pattern)\\b`` and matched case-insensitively on
the raw title. A pattern counts once per title however often it matches.
``headline_score = #POS patterns matched - #NEG patterns matched``.

Patterns are taken verbatim from the research brief, including their inflection
coverage (e.g. ``reject`` matches "reject" but not "rejects"/"rejected", and
``recall`` does not match "recalls"); that is a property of the fixed lexicon,
not a bug to fix after looking at data.
"""

from __future__ import annotations

import re

POS_PATTERNS: tuple[str, ...] = (
    r"beats?",
    r"tops",
    r"raises? (guidance|outlook|forecast|dividend)",
    r"upgrades?|upgraded",
    r"(initiates|initiated).{0,40}\b(buy|outperform|overweight)",
    r"(price target|pt) (raised|raises|boosted)",
    r"record (revenue|sales|quarter)",
    r"fda approv\w*",
    r"(wins|awarded|secures) .{0,30}contract",
    r"(buyback|repurchase)",
    r"acquired by|to be acquired",
    r"special dividend",
)

NEG_PATTERNS: tuple[str, ...] = (
    r"miss(es|ed)?",
    r"(cuts?|lowers?|lowered|slashes) "
    r"(guidance|outlook|forecast|dividend|price target|pt)",
    r"downgrades?|downgraded",
    r"(initiates|initiated).{0,40}\b(sell|underperform|underweight)",
    r"(price target|pt) (cut|lowered|lowers)",
    r"(offering|prices .{0,20}offering)",
    r"(fda|crl|complete response) .{0,20}(reject|letter|delay)",
    r"recall",
    r"investigation|subpoena|probe",
    r"(suspends|halts) ",
    r"bankruptcy|chapter 11",
    r"going concern",
)


def _compile(pats: tuple[str, ...]) -> tuple[re.Pattern, ...]:
    return tuple(re.compile(rf"\b(?:{p})\b", re.IGNORECASE) for p in pats)


_POS = _compile(POS_PATTERNS)
_NEG = _compile(NEG_PATTERNS)


def headline_matches(title: str | None) -> tuple[int, int]:
    """(# POS patterns matched, # NEG patterns matched) for one title."""
    if not isinstance(title, str) or not title:
        return 0, 0
    return (
        sum(1 for r in _POS if r.search(title)),
        sum(1 for r in _NEG if r.search(title)),
    )


def headline_score(title: str | None) -> int:
    """#POS - #NEG pattern matches (0 for empty / non-string titles)."""
    p, n = headline_matches(title)
    return p - n

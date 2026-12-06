"""Fixed headline keyword lexicon, version v1 (frozen by ``docs/PREREG_NEWS.md``).

Each pattern is wrapped as ``\\b(?:pattern)\\b`` and matched case-insensitively on
the raw title. A pattern counts once per title however often it matches.
``headline_score = #POS patterns matched - #NEG patterns matched``.

History (outcome-free): v0 was the brief's draft. v1 was fixed after looking only at
per-pattern hit counts and example titles (no prices, no returns):
- symmetric analyst price-target verbs ("Raises Price Target" was unmatched while
  "Lowers Price Target" was matched);
- explicit inflections for reject/recall/probe/investigate;
- "offering" narrowed to equity-issuance phrasings;
- ``is_move_recap`` flags headlines that restate a price move that already
  happened ("Shares Down 11.8% After ..."); the pre-registered test drops them.
Do not change this file while ``docs/PREREG_NEWS.md`` is in force.
"""

from __future__ import annotations

import re

LEXICON_VERSION = "v1"

POS_PATTERNS: tuple[str, ...] = (
    r"beats?",
    r"tops",
    r"(raises?|raised|boosts?|lifts?) (fy\S* |full[- ]year |annual )?"
    r"(guidance|outlook|forecast|dividend)",
    r"upgrades?|upgraded",
    r"(initiates|initiated).{0,40}\b(buy|outperform|overweight)",
    r"(price target|pt) (raised|raises|boosted)"
    r"|(raises?|raised|boosts?|lifts?) (price target|pt)",
    r"record (revenue|sales|quarter)",
    r"fda approv\w*",
    r"(wins|awarded|secures) .{0,30}contract",
    r"(buyback|repurchase)",
    r"acquired by|to be acquired",
    r"special dividend",
)

NEG_PATTERNS: tuple[str, ...] = (
    r"miss(es|ed)?",
    r"(cuts?|lowers?|lowered|slashes) (fy\S* |full[- ]year |annual )?"
    r"(guidance|outlook|forecast|dividend)",
    r"downgrades?|downgraded",
    r"(initiates|initiated).{0,40}\b(sell|underperform|underweight)",
    r"(price target|pt) (cut|lowered|lowers)"
    r"|(cuts?|lowers?|lowered|slashes) (price target|pt)",
    r"(announces|prices|pricing|proposed|files for|launches) .{0,40}offering",
    r"(fda|crl|complete response) .{0,20}(reject\w*|letter|delay\w*)",
    r"recall\w*",
    r"investigat\w*|subpoena\w*|probe\w*",
    r"(suspends|halts) ",
    r"bankruptcy|chapter 11",
    r"going concern",
)

# Headlines that restate an already-happened price move (post-move recaps).
MOVE_RECAP = re.compile(
    r"\b(movers?|mid-?day|session|earlier)\b"
    r"|\b(shares?|stock) (are |is )?(up|down|higher|lower|trading|halted)\b"
    r"|\btrading (up|down|higher|lower)\b"
    r"|\b(up|down|higher|lower|falls?|fell|rises?|rose|jumps?|drops?|slides?|"
    r"gains?|surges?|plunges?|soars?|tumbles?|spikes?|sinks?)\b.{0,12}\d+(\.\d+)?%",
    re.IGNORECASE,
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


def is_move_recap(title: str | None) -> bool:
    """True if the title restates a price move (excluded from the drift test)."""
    return isinstance(title, str) and bool(MOVE_RECAP.search(title))

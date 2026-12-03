"""Source parity: research (OpenInsider) vs SEC Form 4 XML parsed by the live code.

Fixture: 150 research filings accepted 2024-2026 (75 qualifying under the
pre-registered rule, 75 without a CEO/CFO title) with their EDGAR index-page
acceptance time and primary XML, fetched once by
``scripts/research/fetch_source_parity_sample.py``. Offline and fast.
"""

from __future__ import annotations

import gzip
import json
from datetime import datetime
from pathlib import Path

import pytest

from src.common.insider_roles import is_ceo_cfo
from src.live.form4 import parse_form4_xml
from src.live.signal import event_from_filing

FIX = Path(__file__).parent / "fixtures" / "source_parity" / "sample.jsonl.gz"


def _records() -> list[dict]:
    with gzip.open(FIX, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def _compare(rec: dict) -> dict[str, bool]:
    r = rec["research"]
    f = parse_form4_xml(
        rec["xml"].encode("utf-8"),
        rec["accession"],
        datetime.fromisoformat(rec["accepted_at"]),
    )
    ev = event_from_filing(f)
    live_role = ev is not None and bool({"CEO", "CFO"} & set(ev.roles))
    val = f.purchase_value
    return {
        "event": ev is not None,
        "role": live_role == r["ceo_cfo"],
        "role_regex_on_primary_title": is_ceo_cfo(f.owners[0].officer_title)
        == r["ceo_cfo"],
        "value": val is not None
        and abs(val - r["value"]) <= max(1.0, 0.005 * r["value"]),
        "code_p": bool(f.purchases()),
        "ticker": f.ticker == r["ticker"],
        "acceptance": datetime.fromisoformat(rec["accepted_at"])
        == datetime.fromisoformat(r["acceptance_dt"]),
        "primary_owner": f.owners[0].cik.lstrip("0") == r["insider_key"].lstrip("0"),
    }


def test_fixture_shape():
    recs = _records()
    assert len(recs) == 150 and all(r["error"] is None for r in recs)
    groups = [r["group"] for r in recs]
    assert groups.count("qualifying") == 75 and groups.count("not_ceo_cfo") == 75


@pytest.mark.parametrize(
    "field",
    [
        "event",
        "role",
        "role_regex_on_primary_title",
        "value",
        "code_p",
        "ticker",
        "acceptance",
        "primary_owner",
    ],
)
def test_full_agreement(field):
    rows = [(rec["accession"], _compare(rec)[field]) for rec in _records()]
    bad = [acc for acc, ok in rows if not ok]
    assert not bad, f"{field}: {len(bad)}/{len(rows)} disagree: {bad[:10]}"


def test_qualifying_half_all_qualify_live_on_role_and_value():
    for rec in _records():
        if rec["group"] != "qualifying":
            continue
        f = parse_form4_xml(
            rec["xml"].encode("utf-8"),
            rec["accession"],
            datetime.fromisoformat(rec["accepted_at"]),
        )
        ev = event_from_filing(f)
        assert ev is not None and {"CEO", "CFO"} & set(ev.roles), rec["accession"]
        assert (ev.value or 0) >= 10_000, rec["accession"]

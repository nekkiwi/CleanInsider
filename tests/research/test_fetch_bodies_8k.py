"""Submission-text splitter of scripts/research/8k/fetch_bodies.py (no network)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "fetch_bodies_8k", ROOT / "scripts" / "research" / "8k" / "fetch_bodies.py"
)
FB = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(FB)

RAW = b"""<SEC-DOCUMENT>0000000001-24-000001.txt : 20240102
<SEC-HEADER>0000000001-24-000001.hdr.sgml : 20240102
<ACCEPTANCE-DATETIME>20240102163001
ACCESSION NUMBER:\t\t0000000001-24-000001
CONFORMED SUBMISSION TYPE:\t8-K
ITEM INFORMATION:\t\tDeparture of Directors or Certain Officers
</SEC-HEADER>
<DOCUMENT>
<TYPE>8-K
<SEQUENCE>1
<FILENAME>d8k.htm
<DESCRIPTION>8-K
<TEXT>
<html>Item 5.02 The CEO resigned.</html>
</TEXT>
</DOCUMENT>
<DOCUMENT>
<TYPE>EX-99.1
<SEQUENCE>2
<FILENAME>dex991.htm
<DESCRIPTION>PRESS RELEASE
<TEXT>
<html>Press release</html>
</TEXT>
</DOCUMENT>
<DOCUMENT>
<TYPE>EX-10.1
<SEQUENCE>3
<FILENAME>dex101.htm
<TEXT>
<html>Agreement</html>
</TEXT>
</DOCUMENT>
<DOCUMENT>
<TYPE>GRAPHIC
<SEQUENCE>4
<FILENAME>logo.jpg
<TEXT>
begin 644 logo.jpg
</TEXT>
</DOCUMENT>
</SEC-DOCUMENT>
"""


def test_split_submission_header_and_docs():
    header, docs = FB.split_submission(RAW)
    assert header.endswith(b"</SEC-HEADER>")
    assert b"ACCEPTANCE-DATETIME" in header
    assert [d["type"] for d in docs] == ["8-K", "EX-99.1", "EX-10.1", "GRAPHIC"]
    assert docs[0]["filename"] == "d8k.htm"
    assert b"The CEO resigned" in docs[0]["body"]
    assert docs[1]["description"] == "PRESS RELEASE"


def test_keep_doc_primary_ex99_and_matched():
    _, docs = FB.split_submission(RAW)
    kept = [d["filename"] for d in docs if FB.keep_doc(d, set())]
    assert kept == ["d8k.htm", "dex991.htm"]
    kept = [d["filename"] for d in docs if FB.keep_doc(d, {"dex101.htm"})]
    assert kept == ["d8k.htm", "dex991.htm", "dex101.htm"]


def test_priority_table_order_and_tiers():
    ev = pd.DataFrame(
        {
            "accession": list("abcdefg"),
            "form": ["8-K"] * 6 + ["8-K/A"],
            "liquid": [True, True, True, True, True, False, True],
            "liquid_strict": [True, True, True, False, True, False, True],
            "items": ["5.02", "8.01", "2.02,9.01", "5.02", "5.02,5.01", "5.02", "5.02"],
            "is_bb_candidate": [False, True, True, False, False, False, False],
            "is_502": [True, False, False, True, True, True, True],
            "excluded": [False, False, False, False, True, False, False],
            "session": ["ah", "pre", "rth", "rth", "ah", "rth", "rth"],
        }
    )
    p = FB.priority_table(ev).set_index("accession")["priority"].to_dict()
    # a: non-RTH strict 5.02 and b: non-RTH strict 8.01 fall in the 2,000 samples;
    # c: RTH strict 2.02 candidate -> 1; d: liquid-only -> 6; e: excluded -> 7
    assert p == {"a": 2, "b": 2, "c": 1, "d": 6, "e": 7}


def test_priority_table_sample_caps_at_2000():
    n = 2500
    ev = pd.DataFrame(
        {
            "accession": [f"x{i:05d}" for i in range(n)],
            "form": ["8-K"] * n,
            "liquid": [True] * n,
            "liquid_strict": [True] * n,
            "items": ["5.02"] * n,
            "is_bb_candidate": [False] * n,
            "is_502": [True] * n,
            "excluded": [False] * n,
            "session": ["ah"] * n,
        }
    )
    p = FB.priority_table(ev)["priority"].value_counts().to_dict()
    assert p == {2: 2000, 3: 500}
    assert FB.priority_table(ev)["priority"].value_counts().to_dict() == p

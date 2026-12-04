"""Finansinspektionen insynsregister parser (synthetic fixture, fake names)."""

from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from src.research.eu_mar import fi_se

HEADER = (
    "Publiceringsdatum;Emittent;LEI-kod;Anmälningsskyldig;"
    "Person i ledande ställning;Befattning;Närstående;Korrigering;"
    "Beskrivning av korrigering;Är förstagångsrapportering;"
    "Är kopplad till aktieprogram;Karaktär;Instrumenttyp;Instrumentnamn;ISIN;"
    "Transaktionsdatum;Volym;Volymsenhet;Pris;Valuta;Handelsplats;Status;"
)
ROWS = [
    # 0: CEO buy, summer time (CEST, UTC+2), decimal comma
    "2024-06-10 08:15:30;Exempel AB (publ);LEI0000000000000000A1;Anna Test;"
    "Anna Test;Verkställande direktör (VD);;;;Ja;;Förvärv;Aktie;Exempel AB;"
    "SE0000000001;2024-06-07 00:00:00;1500,0;Antal;123,45;SEK;"
    "NASDAQ STOCKHOLM AB;Reviderad;",
    # 1: correction of row 0, published later
    "2024-06-11 09:00:00;Exempel AB (publ);LEI0000000000000000A1;Anna Test;"
    "Anna Test;Verkställande direktör (VD);;Ja;Fel pris;Ja;;Förvärv;Aktie;"
    "Exempel AB;SE0000000001;2024-06-07 00:00:00;1500,0;Antal;123,40;SEK;"
    "NASDAQ STOCKHOLM AB;Aktuell;",
    # 2: related party (holding company) of a CFO, winter time (CET, UTC+1)
    "2024-01-15 16:45:00;Prov Holding AB;LEI0000000000000000B2;Bolag Ett AB;"
    "Bertil Prov;CFO;Ja;;;Ja;;Avyttring;Aktie;Prov Holding;SE0000000002;"
    "2024-01-12 00:00:00;20000,0;Antal;7,5;SEK;FIRST NORTH SWEDEN;Aktuell;",
    # 3: deputy CEO, share-program-linked subscription
    "2024-03-01 21:05:10;Prov Holding AB;LEI0000000000000000B2;Cecilia Fake;"
    "Cecilia Fake;Vice VD;;;;Ja;Ja;Teckning;Option;Prov TO1;SE0000000003;"
    "2024-02-28 00:00:00;1000,0;Antal;0,0;SEK;Utanför handelsplats;Makulerad;",
]


def _csv(rows=ROWS) -> bytes:
    return ("\r\n".join([HEADER, *rows]) + "\r\n").encode("utf-16-le")


@pytest.fixture
def parsed() -> pd.DataFrame:
    return fi_se.parse_transactions(fi_se.read_export(_csv()))


def test_read_export_utf16_and_trailing_separator():
    raw = fi_se.read_export(_csv())
    assert len(raw) == 4
    assert not any(c.startswith("Unnamed") for c in raw.columns)
    assert fi_se.count_rows(_csv()) == 4


def test_read_export_accepts_bom():
    raw = fi_se.read_export(b"\xff\xfe" + _csv())
    assert list(raw.columns)[0] == "Publiceringsdatum"


def test_missing_column_rejected():
    bad = _csv().decode("utf-16-le").replace("ISIN;", "XISIN;", 1)
    with pytest.raises(ValueError, match="ISIN"):
        fi_se.read_export(bad)


def test_decimal_comma_and_value(parsed):
    assert parsed.loc[0, "volume"] == 1500.0
    assert parsed.loc[0, "price"] == pytest.approx(123.45)
    assert parsed.loc[2, "price"] == pytest.approx(7.5)
    assert parsed.loc[0, "value"] == pytest.approx(185175.0)


def test_timestamp_stockholm_tz_and_utc(parsed):
    ts = parsed.loc[0, "published_at"]
    assert str(ts.tz) == "Europe/Stockholm"
    assert (ts.hour, ts.minute, ts.second) == (8, 15, 30)
    assert parsed.loc[0, "published_at_utc"] == pd.Timestamp(
        "2024-06-10 06:15:30", tz="UTC"
    )
    assert parsed.loc[2, "published_at_utc"] == pd.Timestamp(
        "2024-01-15 15:45:00", tz="UTC"
    )
    assert parsed.loc[0, "trade_date"] == date(2024, 6, 7)


def test_nature_normalization(parsed):
    assert parsed["nature"].tolist() == ["BUY", "BUY", "SELL", "SUBSCRIPTION"]
    assert fi_se.normalize_nature(" FÖRVÄRV ") == "BUY"
    assert fi_se.normalize_nature("Något nytt") == "OTHER"
    assert fi_se.normalize_nature("Interntransaktion – Förvärv") == "INTERNAL_IN"
    assert fi_se.normalize_nature("Lån  utlåning") == "LEND_OUT"
    assert fi_se.normalize_nature(None) == "UNKNOWN"


def test_flags(parsed):
    assert parsed["is_correction"].tolist() == [False, True, False, False]
    assert parsed["is_related_party"].tolist() == [False, False, True, False]
    assert parsed["share_program_linked"].tolist() == [False, False, False, True]
    assert parsed["is_first_report"].all()
    assert parsed.loc[3, "status"] == "Makulerad"


@pytest.mark.parametrize(
    "title,expected",
    [
        ("Verkställande direktör (VD)", (True, False)),
        ("VD", (True, False)),
        ("VD och koncernchef", (True, False)),
        ("Koncernchef", (True, False)),
        ("CEO", (True, False)),
        ("President and CEO", (True, False)),
        ("Chief Executive Officer", (True, False)),
        ("Styrelseledamot, VD", (True, False)),
        ("VD och vice ordförande", (True, False)),
        ("CFO", (False, True)),
        ("Finanschef", (False, True)),
        ("Ekonomichef", (False, True)),
        ("Finansdirektör", (False, True)),
        ("Chief Financial Officer", (False, True)),
        ("Vice VD och CFO", (False, True)),
        ("Vice VD", (False, False)),
        ("vVD", (False, False)),
        ("Ställföreträdande VD", (False, False)),
        ("Deputy CEO", (False, False)),
        ("Vice koncernchef", (False, False)),
        ("Vice VD,Ekonomi/finanschef", (False, True)),
        ("Ekonomi/finanschef", (False, True)),
        ("Deputy President & CFO", (False, True)),
        ("tf VD", (True, False)),
        ("Acting CFO", (False, True)),
        ("Interim Ekonomi/finanschef", (False, True)),
        ("VD dotterbolag", (False, False)),
        ("VD i dotterbolag, ingår i koncernledningsgrupp", (False, False)),
        ("VD Norge", (False, False)),
        ("EVP, CEO Example Netherlands", (False, False)),
        ("CFO Skandinavien", (False, False)),
        ("Managing Director Subsidiary", (False, False)),
        ("Managing Director", (True, False)),
        ("VD,Styrelseledamot/suppleant", (True, False)),
        ("VD sekreterare/kontorschef", (False, False)),
        ("Vice VD,VD i dotterbolag", (False, False)),
        ("Region VD", (False, False)),
        ("Regional Managing Director", (False, False)),
        ("Managing Director Example brand", (False, False)),
        ("Styrelseordförande", (False, False)),
        ("Styrelseledamot", (False, False)),
        ("Vice President Sales", (False, False)),
        ("Advokat", (False, False)),
        ("", (False, False)),
        (None, (False, False)),
    ],
)
def test_classify_role(title, expected):
    assert fi_se.classify_role(title) == expected


def test_role_columns(parsed):
    assert parsed["is_ceo"].tolist() == [True, True, False, False]
    assert parsed["is_cfo"].tolist() == [False, False, True, False]


def test_point_in_time_drops_corrections_and_keeps_first(parsed):
    dup = parsed.iloc[[0]].copy()
    dup["published_at"] = dup["published_at"] + pd.Timedelta(days=2)
    pit = fi_se.point_in_time(pd.concat([parsed, dup], ignore_index=True))
    assert not pit["is_correction"].any()
    first = pit[pit["isin"] == "SE0000000001"]
    assert len(first) == 1
    assert first["published_at"].iloc[0] == parsed.loc[0, "published_at"]
    # status is current state: a later-cancelled row stays in the PIT view
    assert "Makulerad" in pit["status"].tolist()


def test_point_in_time_keeps_equal_fills_of_one_publication(parsed):
    fills = pd.concat([parsed.iloc[[2]]] * 2, ignore_index=True)
    assert len(fi_se.point_in_time(fills)) == 2


def test_share_flag_falls_back_to_name():
    t = pd.Series(["Aktie", None, None, "Option", None, None])
    n = pd.Series(["X", "Exempel AB ser. B", "Prov TO2B", "Y", "EXMP BTA", "Köpoption"])
    assert fi_se.share_flag(t, n).tolist() == [True, True, False, False, False, False]


def test_ceo_cfo_buys(parsed):
    pit = fi_se.point_in_time(parsed)
    q = fi_se.ceo_cfo_buys(pit)
    assert q["isin"].tolist() == ["SE0000000001"]
    assert fi_se.ceo_cfo_buys(pit, min_value=200_000).empty
    assert fi_se.ceo_cfo_buys(pit, currency="EUR").empty


def test_chunk_ranges_inclusive():
    r = fi_se.chunk_ranges(date(2024, 1, 1), date(2024, 1, 10), 4)
    assert r == [
        (date(2024, 1, 1), date(2024, 1, 4)),
        (date(2024, 1, 5), date(2024, 1, 8)),
        (date(2024, 1, 9), date(2024, 1, 10)),
    ]


def test_export_params():
    p = fi_se.export_url_params(date(2024, 1, 1), date(2024, 1, 7))
    assert p["Publiceringsdatum.From"] == "2024-01-01"
    assert p["button"] == "export"
    assert "Transaktionsdatum.From" not in p


def test_cached_windows_non_overlapping(tmp_path: Path):
    for d0, d1 in [
        ("2024-01-01", "2024-01-07"),
        ("2024-01-01", "2024-01-03"),
        ("2024-01-08", "2024-01-09"),
    ]:
        (tmp_path / f"insyn_pub_{d0}_{d1}.csv").write_bytes(_csv())
    wins = fi_se.cached_windows(tmp_path)
    assert [(str(a), str(b)) for a, b, _ in wins] == [
        ("2024-01-01", "2024-01-07"),
        ("2024-01-08", "2024-01-09"),
    ]
    assert len(fi_se.load_cached(tmp_path)) == 8


class _FakeSession:
    def __init__(self, sizes):
        self.sizes = sizes  # (from, to) -> rows
        self.headers = {}
        self.calls = []

    def get(self, url, params, timeout):
        key = (params["Publiceringsdatum.From"], params["Publiceringsdatum.To"])
        self.calls.append(key)
        n = self.sizes(key)
        body = _csv([ROWS[2]] * n)

        class R:
            status_code = 200
            content = body
            headers = {"content-type": "text/csv"}

        return R()


def test_download_splits_capped_windows(tmp_path, monkeypatch):
    monkeypatch.setattr(fi_se, "_THROTTLE", fi_se._Throttle(0.0))

    def sizes(key):
        d0, d1 = (date.fromisoformat(k) for k in key)
        days = (d1 - d0).days + 1
        return fi_se.ROW_CAP if days > 2 else 10 * days

    sess = _FakeSession(sizes)
    fi_se.download(
        date(2024, 1, 1),
        date(2024, 1, 6),
        tmp_path,
        sess,
        today=date(2025, 1, 1),
    )
    wins = fi_se.cached_windows(tmp_path)
    assert wins[0][0] == date(2024, 1, 1) and wins[-1][1] == date(2024, 1, 6)
    assert all((b - a).days + 1 <= 2 for a, b, _ in wins)
    n_calls = len(sess.calls)
    # rerun is fully cached
    fi_se.download(date(2024, 1, 1), date(2024, 1, 6), tmp_path, sess)
    assert len(sess.calls) == n_calls

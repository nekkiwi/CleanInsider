"""Finansinspektionen (Sweden) insynsregister: MAR Art. 19 PDMR transactions.

Source: the public search client at https://marknadssok.fi.se/publiceringsklient
("Insynshandel"). The "Exportera" button is a plain GET on the search URL with
``button=export``; it returns the result set as one CSV (no paging):

    GET /Publiceringsklient/sv-SE/Search/Search
        ?SearchFunctionType=Insyn
        &Publiceringsdatum.From=YYYY-MM-DD&Publiceringsdatum.To=YYYY-MM-DD
        [&Transaktionsdatum.From=..&Transaktionsdatum.To=..]
        [&Utgivare=<issuer>&PersonILedandeStällningNamn=<name>]
        &button=export

Both date bounds are inclusive calendar days. The export silently truncates at
:data:`ROW_CAP` (1000) rows, so :func:`download` uses adaptive windows and
splits capped ones. The CSV is UTF-16-LE (no BOM), ``;``-separated with a
trailing ``;`` on every line, decimal comma, and ``Publiceringsdatum`` as
``YYYY-MM-DD HH:MM:SS`` in Stockholm local time (naive; see
``results/eu_mar/fi_se_data.md``). History starts 2016-07-04 (MAR go-live);
there is no pre-MAR data in this client.

Point in time: every published notification stays in the register with its
original ``Publiceringsdatum``. A later correction is a NEW row (``Korrigering =
Ja``, own later timestamp) and flips the original's ``Status`` from ``Aktuell``
to ``Reviderad``; a withdrawal sets ``Makulerad``. ``Status`` therefore is
*current* state and leaks the future: never filter signals on it. Use
:func:`point_in_time` (drop correction rows, keep the first publication).

Personal names (``pdmr``, ``notifier``) are kept only in the local, git-ignored
cache; never commit them.
"""

from __future__ import annotations

import io
import logging
import re
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

log = logging.getLogger(__name__)

BASE_URL = "https://marknadssok.fi.se/Publiceringsklient/sv-SE/Search/Search"
USER_AGENT = "CleanInsider-research/0.1 (academic feasibility study)"
TZ = "Europe/Stockholm"
MAR_START = date(2016, 7, 3)
MIN_INTERVAL_S = 1.0
ROW_CAP = 1000  # the export silently truncates at 1000 rows

# raw CSV column -> tidy column name
COLUMNS = {
    "Publiceringsdatum": "published_raw",
    "Emittent": "issuer",
    "LEI-kod": "lei",
    "Anmälningsskyldig": "notifier",
    "Person i ledande ställning": "pdmr",
    "Befattning": "position",
    "Närstående": "related_party_raw",
    "Korrigering": "correction_raw",
    "Beskrivning av korrigering": "correction_text",
    "Är förstagångsrapportering": "first_report_raw",
    "Är kopplad till aktieprogram": "share_program_raw",
    "Karaktär": "nature_raw",
    "Instrumenttyp": "instrument_type",
    "Instrumentnamn": "instrument_name",
    "ISIN": "isin",
    "Transaktionsdatum": "trade_date_raw",
    "Volym": "volume_raw",
    "Volymsenhet": "volume_unit",
    "Pris": "price_raw",
    "Valuta": "currency",
    "Handelsplats": "venue",
    "Status": "status",
}

# Karaktär (Swedish export labels, as observed 2016-2026) -> normalised nature.
# Only BUY ("Förvärv") is an open-market-style purchase candidate; internal
# transfers ("Interntransaktion – Förvärv") are NOT buys.
NATURE_MAP = {
    "förvärv": "BUY",
    "avyttring": "SELL",
    "teckning": "SUBSCRIPTION",
    "tilldelning": "GRANT",
    "lösen ökning": "EXERCISE_IN",
    "lösen minskning": "EXERCISE_OUT",
    "konvertering ökning": "CONVERSION_IN",
    "konvertering minskning": "CONVERSION_OUT",
    "utbyte ökning": "EXCHANGE_IN",
    "utbyte minskning": "EXCHANGE_OUT",
    "gåva mottagen": "GIFT_IN",
    "gåva lämnad": "GIFT_OUT",
    "arv ökning": "INHERITANCE_IN",
    "arv minskning": "INHERITANCE_OUT",
    "utdelning mottagen": "DIVIDEND_IN",
    "utdelning lämnad": "DIVIDEND_OUT",
    "lån utlåning": "LEND_OUT",
    "lån mottaget": "BORROW",
    "lån återgång ökning": "LOAN_RETURN_IN",
    "lån återgång minskning": "LOAN_RETURN_OUT",
    "pantsättning": "PLEDGE",
    "pantsättning åter": "PLEDGE_RELEASE",
    "utfärdande av instrument": "ISSUE",
    "inlösen egenutfärdat instrument": "REDEMPTION",
    "interntransaktion – förvärv": "INTERNAL_IN",
    "interntransaktion - förvärv": "INTERNAL_IN",
    "interntransaktion – avyttring": "INTERNAL_OUT",
    "interntransaktion - avyttring": "INTERNAL_OUT",
    "koncernintern överföring ökning": "INTERNAL_IN",
    "koncernintern överföring förvärv": "INTERNAL_IN",
    "koncernintern överföring minskning": "INTERNAL_OUT",
    "koncernintern överföring avyttring": "INTERNAL_OUT",
    "arv mottagen": "INHERITANCE_IN",
    "fusion ökning": "MERGER_IN",
    "fusion minskning": "MERGER_OUT",
    "fission ökning": "DEMERGER_IN",
    "fission minskning": "DEMERGER_OUT",
    "bodelning ökning": "MARITAL_SPLIT_IN",
    "bodelning minskning": "MARITAL_SPLIT_OUT",
}

# --- role classification -------------------------------------------------------
# "Befattning" is semi-free text: FI's picklist ("VD", "Verkställande direktör
# (VD)", "Ekonomi/finanschef", "Ekonomichef/finanschef/finansdirektör", "Vice
# VD", "Styrelseledamot/suppleant", ...) plus free English/Swedish titles, often
# comma-joined ("Vice VD,Ekonomi/finanschef"). Decisions (documented in
# results/eu_mar/fi_se_data.md):
#   * CEO = VD / verkställande direktör / CEO / chief executive / koncernchef /
#     managing director; CFO = CFO / chief financial / finanschef /
#     finansdirektör / ekonomichef (the CFO role in Swedish small/mid caps) /
#     ekonomidirektör / finance director.
#   * Deputies are NOT the CEO/CFO: "vice VD", "vVD", "vice koncernchef",
#     "ställföreträdande VD", "deputy CEO", "biträdande ...". "Vice VD och CFO"
#     is a CFO. An unrelated "vice" ("VD och vice ordförande") does not matter.
#   * Interim / acting ("tf VD", "interim CFO") count: they hold the role.
#   * Subsidiary / regional heads do not count: a comma/semicolon-separated
#     segment mentioning dotterbolag / subsidiary / division / a country or
#     region ("VD dotterbolag", "CEO Tele2 Netherlands", "VD Norge") is skipped.
#   * Relatives describing themselves via the PDMR ("Hustru till VD") stay
#     CEO-linked; ``is_related_party`` comes from the Närstående column.
_W = r"(?<![a-zåäöA-ZÅÄÖ])"  # word start
_E = r"(?![a-zåäöA-ZÅÄÖ])"  # word end
CEO_SE_RE = re.compile(
    rf"{_W}vd{_E}|verkställande\s+direktör|{_W}ceo{_E}|chief\s+executive"
    rf"|koncernchef|managing\s+directors?{_E}",
    re.I,
)
CFO_SE_RE = re.compile(
    rf"{_W}cfo{_E}|chief\s+financial|finanschef|finansdirektör|ekonomichef"
    rf"|ekonomidirektör|{_W}finance\s+director",
    re.I,
)
_ROLE = (
    r"(?:vd|verkställande\s+direktör|ceo|cfo|koncernchef|chief\s+\w+\s+officer"
    r"|managing\s+director|finanschef|ekonomichef|finansdirektör)"
)
DEPUTY_RE = re.compile(
    rf"(?:{_W}vice|ställföreträdande|{_W}deputy|biträdande|{_W}assistant)"
    rf"[\s-]+{_ROLE}{_E}|{_W}v\.?\s?vd{_E}",
    re.I,
)
SUBSIDIARY_RE = re.compile(
    r"dotterbolag|subsidiary|affärsområde|division|business\s+unit|region|brand"
    r"|sekreterare|assistent"
    rf"|{_W}(?:i|in)\s+the{_E}"
    rf"|{_W}(?:sverige|sweden|norge|norway|danmark|denmark|finland|tyskland"
    r"|germany|netherlands|nederländerna|holland|uk|usa|norden|nordic|nordics"
    r"|skandinavien|scandinavia|europe|europa|emea|asia|asien|americas|polen"
    rf"|poland|baltikum|baltics|china|kina|india|indien|france|frankrike){_E}",
    re.I,
)
_SEGMENT_RE = re.compile(r"[,;]|\s/\s")

# "Instrumenttyp" is empty for older notifications (the field was added to the
# export later); fall back to the free-text instrument name. Anything that looks
# like a derivative / interim share / right / bond / fund is not a share.
NON_SHARE_NAME_RE = re.compile(
    r"option|warrant|teckningsr|uniträtt|{w}to\s?\d|{w}bta{e}|{w}btu{e}|konvertib"
    r"|obligation|certifikat|{w}fond|swap|{w}cfd{e}|termin|future|{w}right"
    r"|preferens|{w}pref{e}|{w}lån|{w}note{e}|{w}bond".format(
        w=r"(?<![a-zåäöA-ZÅÄÖ])", e=r"(?![a-zåäöA-ZÅÄÖ])"
    ),
    re.I,
)


def share_flag(instrument_type: pd.Series, instrument_name: pd.Series) -> pd.Series:
    """True for ordinary shares: ``Aktie`` type, or (type missing) a name with
    no derivative / interim-share / bond marker."""
    t = instrument_type.fillna("").str.strip().str.lower()
    name_ok = ~instrument_name.fillna("").str.contains(NON_SHARE_NAME_RE)
    return (t == "aktie") | ((t == "") & name_ok)


def _s(x: object) -> str:
    if x is None or (isinstance(x, float) and x != x):
        return ""
    return str(x).replace("\xa0", " ")


def classify_role(position: object) -> tuple[bool, bool]:
    """Return ``(is_ceo, is_cfo)`` for a Swedish/English "Befattning".

    The title is split into comma/semicolon segments; per segment deputy
    phrases are removed, subsidiary/regional segments are skipped, and the
    remaining text is matched against the CEO/CFO patterns.
    """
    ceo = cfo = False
    for seg in _SEGMENT_RE.split(_s(position)):
        seg = DEPUTY_RE.sub(" ", seg)
        if not seg.strip() or SUBSIDIARY_RE.search(seg):
            continue
        ceo = ceo or CEO_SE_RE.search(seg) is not None
        cfo = cfo or CFO_SE_RE.search(seg) is not None
    return ceo, cfo


def normalize_nature(raw: object) -> str:
    t = re.sub(r"\s+", " ", _s(raw)).strip().lower()
    if not t:
        return "UNKNOWN"
    return NATURE_MAP.get(t, "OTHER")


# --- fetching ------------------------------------------------------------------
class _Throttle:
    def __init__(self, min_interval: float) -> None:
        self.min_interval = min_interval
        self._last = 0.0

    def wait(self) -> None:
        dt = time.monotonic() - self._last
        if dt < self.min_interval:
            time.sleep(self.min_interval - dt)
        self._last = time.monotonic()


_THROTTLE = _Throttle(MIN_INTERVAL_S)


def export_url_params(
    pub_from: date,
    pub_to: date,
    trade_from: date | None = None,
    trade_to: date | None = None,
) -> dict[str, str]:
    p = {
        "SearchFunctionType": "Insyn",
        "Publiceringsdatum.From": pub_from.isoformat(),
        "Publiceringsdatum.To": pub_to.isoformat(),
    }
    if trade_from is not None and trade_to is not None:
        p["Transaktionsdatum.From"] = trade_from.isoformat()
        p["Transaktionsdatum.To"] = trade_to.isoformat()
    p["button"] = "export"
    return p


def chunk_ranges(start: date, end: date, days: int) -> list[tuple[date, date]]:
    """Inclusive ``[d0, d1]`` windows covering ``start..end``."""
    out = []
    d0 = start
    while d0 <= end:
        d1 = min(d0 + timedelta(days=days - 1), end)
        out.append((d0, d1))
        d0 = d1 + timedelta(days=1)
    return out


def cache_path(cache_dir: Path, pub_from: date, pub_to: date) -> Path:
    return cache_dir / f"insyn_pub_{pub_from.isoformat()}_{pub_to.isoformat()}.csv"


def decode_export(content: bytes) -> str:
    if content[:2] in (b"\xff\xfe", b"\xfe\xff"):
        text = content.decode("utf-16")
    else:
        text = content.decode("utf-16-le")
    return text.lstrip("﻿")


def _looks_like_export(content: bytes) -> bool:
    try:
        return decode_export(content[:200]).startswith("Publiceringsdatum;")
    except UnicodeDecodeError:
        return False


def count_rows(content: bytes | str) -> int:
    text = content if isinstance(content, str) else decode_export(content)
    return sum(1 for ln in text.splitlines()[1:] if ln.strip())


def get_export(
    params: dict[str, str],
    session: requests.Session | None = None,
    retries: int = 5,
) -> bytes:
    """One throttled export GET with exponential backoff (no caching)."""
    sess = session or requests.Session()
    sess.headers["User-Agent"] = USER_AGENT
    delay = 5.0
    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        _THROTTLE.wait()
        try:
            r = sess.get(BASE_URL, params=params, timeout=300)
            if r.status_code == 200 and _looks_like_export(r.content):
                return r.content
            last_exc = RuntimeError(
                f"unexpected response {r.status_code} {r.headers.get('content-type')}"
            )
        except requests.RequestException as exc:  # reset / timeout
            last_exc = exc
        log.warning("fi_se export failed (attempt %d): %s", attempt, last_exc)
        time.sleep(delay)
        delay *= 2
    raise RuntimeError(f"fi_se export failed: {params}") from last_exc


def _write_atomic(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    tmp.write_bytes(content)
    tmp.replace(path)


def _merge_exports(parts: list[bytes]) -> bytes:
    texts = [decode_export(p) for p in parts]
    lines = texts[0].splitlines()[:1]
    for t in texts:
        lines.extend(ln for ln in t.splitlines()[1:] if ln.strip())
    return ("\r\n".join(lines) + "\r\n").encode("utf-16-le")


def _fetch_day_by_trade_date(
    day: date, session: requests.Session | None, lookback_days: int = 7
) -> bytes:
    """One publication day over the row cap: split it by transaction date."""
    early_end = day - timedelta(days=lookback_days + 1)
    windows = [(date(2000, 1, 1), early_end)]
    windows += chunk_ranges(early_end + timedelta(days=1), day, 1)
    windows.append((day + timedelta(days=1), date(2100, 12, 31)))  # typo'd dates
    parts = []
    for a, b in windows:
        c = get_export(export_url_params(day, day, a, b), session)
        if count_rows(c) >= ROW_CAP:
            log.warning("fi_se %s trade %s..%s still capped; rows lost", day, a, b)
        parts.append(c)
    return _merge_exports(parts)


def fetch_window(
    pub_from: date,
    pub_to: date,
    cache_dir: Path,
    session: requests.Session | None = None,
    today: date | None = None,
) -> bytes | None:
    """Export for publications in ``[pub_from, pub_to]``, cached.

    Returns ``None`` (nothing cached) when the window hits :data:`ROW_CAP` and
    spans several days, so the caller can split it. A single capped day is
    split by transaction date. Windows reaching ``today`` are refetched (still
    filling up); closed windows are fetched exactly once.
    """
    today = today or date.today()
    path = cache_path(cache_dir, pub_from, pub_to)
    if path.exists() and pub_to < today:
        return path.read_bytes()
    content = get_export(export_url_params(pub_from, pub_to), session)
    if count_rows(content) >= ROW_CAP:
        if pub_from < pub_to:
            return None
        content = _fetch_day_by_trade_date(pub_from, session)
    _write_atomic(path, content)
    return content


def download(
    start: date,
    end: date,
    cache_dir: Path,
    session: requests.Session | None = None,
    target_rows: int = 650,
    max_days: int = 31,
    today: date | None = None,
) -> int:
    """Fill the cache for ``start..end`` with adaptive windows below the cap.

    Window length follows the previous window's rows/day so that a request
    returns about ``target_rows``; capped windows are halved. Existing cached
    windows are reused as-is. Returns the number of HTTP windows fetched.
    """
    today = today or date.today()
    cached = {d0: (d1, p) for d0, d1, p in cached_windows(cache_dir)}
    cur, days, fetched = start, 7, 0
    while cur <= end:
        hit = cached.get(cur)
        if hit and hit[0] >= today:
            hit[1].unlink()  # open window: refetch, never keep a stale partial
            del cached[cur]
            hit = None
        if hit and hit[0] <= end:
            content = hit[1].read_bytes()
            span = (hit[0] - cur).days + 1
            cur = hit[0] + timedelta(days=1)
        else:
            nxt = min(cur + timedelta(days=days - 1), end)
            # never overlap a later cached window
            later = [d0 for d0 in cached if cur < d0 <= nxt]
            if later:
                nxt = min(later) - timedelta(days=1)
            content = fetch_window(cur, nxt, cache_dir, session, today)
            fetched += 1
            if content is None:
                days = max(1, ((nxt - cur).days + 1) // 2)
                log.info("fi_se %s..%s capped; retry with %d days", cur, nxt, days)
                continue
            span = (nxt - cur).days + 1
            log.info("fi_se %s..%s rows=%d", cur, nxt, count_rows(content))
            cur = nxt + timedelta(days=1)
        rate = max(count_rows(content) / span, 1.0)
        days = int(min(max(target_rows / rate, 1), max_days))
    return fetched


# --- parsing -------------------------------------------------------------------
def read_export(content: bytes | str) -> pd.DataFrame:
    """Raw export -> DataFrame of strings with the original Swedish headers."""
    text = content if isinstance(content, str) else decode_export(content)
    df = pd.read_csv(
        io.StringIO(text),
        sep=";",
        dtype=str,
        keep_default_na=False,
        na_values=[""],
        quotechar='"',
    )
    df = df.loc[:, [c for c in df.columns if not c.startswith("Unnamed")]]
    missing = set(COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"export missing columns: {sorted(missing)}")
    return df


def _num(s: pd.Series) -> pd.Series:
    t = (
        s.fillna("")
        .astype(str)
        .str.replace("\xa0", "", regex=False)
        .str.replace(" ", "", regex=False)
        .str.replace(",", ".", regex=False)
    )
    return pd.to_numeric(t.replace("", None), errors="coerce")


def _yes(s: pd.Series) -> pd.Series:
    return s.fillna("").astype(str).str.strip().str.lower().isin({"ja", "yes"})


def parse_transactions(raw: pd.DataFrame) -> pd.DataFrame:
    """Typed, tidy frame from :func:`read_export` output."""
    df = raw.rename(columns=COLUMNS)[list(COLUMNS.values())].copy()
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].str.replace("\xa0", " ", regex=False).str.strip()
    naive = pd.to_datetime(df["published_raw"], format="%Y-%m-%d %H:%M:%S")
    # DST fall-back hour is ambiguous in local time; FI publishes in local wall
    # time, so pick the first (summer-time) occurrence deterministically.
    df["published_at"] = naive.dt.tz_localize(
        TZ, ambiguous=True, nonexistent="shift_forward"
    )
    df["published_at_utc"] = df["published_at"].dt.tz_convert("UTC")
    df["trade_date"] = pd.to_datetime(
        df["trade_date_raw"].str.slice(0, 10), format="%Y-%m-%d", errors="coerce"
    ).dt.date
    df["volume"] = _num(df["volume_raw"])
    df["price"] = _num(df["price_raw"])
    df["value"] = df["volume"] * df["price"]
    df["is_related_party"] = _yes(df["related_party_raw"])
    df["is_correction"] = _yes(df["correction_raw"])
    df["is_first_report"] = _yes(df["first_report_raw"])
    df["share_program_linked"] = _yes(df["share_program_raw"])
    df["nature"] = df["nature_raw"].map(normalize_nature)
    roles = df["position"].map(classify_role)
    df["is_ceo"] = roles.str[0].astype(bool)
    df["is_cfo"] = roles.str[1].astype(bool)
    df["isin"] = df["isin"].str.upper()
    df["is_share"] = share_flag(df["instrument_type"], df["instrument_name"])
    keep = [
        "published_at",
        "published_at_utc",
        "issuer",
        "lei",
        "notifier",
        "pdmr",
        "position",
        "is_ceo",
        "is_cfo",
        "is_related_party",
        "is_correction",
        "correction_text",
        "is_first_report",
        "share_program_linked",
        "nature_raw",
        "nature",
        "instrument_type",
        "instrument_name",
        "is_share",
        "isin",
        "trade_date",
        "volume",
        "volume_unit",
        "price",
        "value",
        "currency",
        "venue",
        "status",
    ]
    return df[keep].reset_index(drop=True)


DEDUPE_KEY = [
    "lei",
    "issuer",
    "pdmr",
    "isin",
    "nature_raw",
    "trade_date",
    "volume",
    "price",
]


def point_in_time(df: pd.DataFrame) -> pd.DataFrame:
    """Rows as a real-time reader would have first seen them.

    * drop correction rows (``is_correction``): the original notification was
      already public with its own earlier timestamp;
    * a transaction re-published later (same issuer, PDMR, ISIN, nature, trade
      date, volume, price at a LATER timestamp) is dropped; identical rows
      within the first publication (equal fills) are all kept;
    * ``status`` is ignored on purpose (current state, leaks later revisions).
    """
    out = df.loc[~df["is_correction"]].sort_values("published_at", kind="stable")
    key = out[DEDUPE_KEY].astype(str).agg("|".join, axis=1)
    first = out.groupby(key)["published_at"].transform("min")
    out = out.loc[out["published_at"] == first]
    return out.reset_index(drop=True)


def ceo_cfo_buys(
    df: pd.DataFrame,
    min_value: float = 100_000.0,
    currency: str | None = "SEK",
    include_related: bool = True,
) -> pd.DataFrame:
    """Candidate open-market buys: ``Förvärv`` of shares (:func:`share_flag`) by
    a CEO/CFO (or, if ``include_related``, a closely associated person/entity of
    one), not linked to a share programme, volume unit ``Antal``,
    ``volume * price >= min_value`` in ``currency``.

    Descriptive filter for counting only; NOT a pre-registered rule.
    """
    m = (
        (df["nature"] == "BUY")
        & df["is_share"]
        & (df["volume_unit"].fillna("").str.lower() == "antal")
        & ~df["share_program_linked"]
        & (df["is_ceo"] | df["is_cfo"])
        & (df["value"] >= min_value)
    )
    if currency is not None:
        m &= df["currency"].fillna("").str.upper() == currency
    if not include_related:
        m &= ~df["is_related_party"]
    return df.loc[m]


_CACHE_RE = re.compile(r"insyn_pub_(\d{4}-\d{2}-\d{2})_(\d{4}-\d{2}-\d{2})\.csv$")


def cached_windows(cache_dir: Path) -> list[tuple[date, date, Path]]:
    """Non-overlapping cached windows (first-come by start date, then widest).

    Identical rows inside one window are genuine (two equal fills), so overlap
    is resolved at the window level instead of by row de-duplication.
    """
    wins = []
    for p in cache_dir.glob("insyn_pub_*.csv"):
        m = _CACHE_RE.search(p.name)
        if m:
            d0, d1 = (date.fromisoformat(g) for g in m.groups())
            wins.append((d0, d1, p))
    wins.sort(key=lambda w: (w[0], -(w[1] - w[0]).days))
    out: list[tuple[date, date, Path]] = []
    for w in wins:
        if not out or w[0] > out[-1][1]:
            out.append(w)
    return out


def load_cached(cache_dir: Path) -> pd.DataFrame:
    """Parse every (non-overlapping) cached export window."""
    frames = [read_export(p.read_bytes()) for _, _, p in cached_windows(cache_dir)]
    if not frames:
        raise FileNotFoundError(f"no cached exports in {cache_dir}")
    return parse_transactions(pd.concat(frames, ignore_index=True))

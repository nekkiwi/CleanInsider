"""Row-level OpenInsider purchase scraper (one row per Form 4 filing row).

Unlike the v1 scraper this keeps the full acceptance timestamp (OpenInsider's
"Filing Date" = EDGAR acceptance datetime, America/New_York), the SEC XML link
(-> accession number) and the insider CIK, and never aggregates rows.
"""

from __future__ import annotations

import re
import time
from datetime import date

import pandas as pd
import requests
from bs4 import BeautifulSoup

UA = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"
    )
}
ET = "America/New_York"
_ACC_RE = re.compile(r"/Archives/edgar/data/(\d+)/(\d{18})/")
_INS_RE = re.compile(r"/insider/[^/]*/(\d+)")


def screener_url(start: date, end: date, page: int) -> str:
    ds = (
        f"{start.month}%2F{start.day}%2F{start.year}+-+"
        f"{end.month}%2F{end.day}%2F{end.year}"
    )
    return (
        "http://openinsider.com/screener?pl=&ph=&ll=&lh=&fd=-1&fdr="
        + ds
        + "&td=0&tdr=&fdlyl=&fdlyh=&daysago=&xp=1&vl=10&vh=&ocl=&och=&sic1=-1"
        "&sicl=100&sich=9999&grp=0&nfl=&nfh=&nil=&nih=&nol=&noh=&v2l=&v2h="
        "&oc2l=&oc2h=&sortcol=0&cnt=1000&page=" + str(page)
    )


def _num(s: str) -> float | None:
    s = (s or "").replace("$", "").replace(",", "").replace("+", "").strip()
    if s in ("", "New", ">999%"):
        return None
    s = s.rstrip("%")
    try:
        return float(s)
    except ValueError:
        return None


def parse_page(html: str) -> pd.DataFrame:
    """Parse one screener page into raw row records (strings + links)."""
    soup = BeautifulSoup(html, "html.parser")
    tbl = soup.find("table", {"class": "tinytable"})
    if tbl is None or tbl.find("tbody") is None:
        return pd.DataFrame()
    recs = []
    for tr in tbl.find("tbody").find_all("tr"):
        td = tr.find_all("td")
        if len(td) < 13:
            continue
        a_fd = td[1].find("a")
        href = a_fd.get("href", "") if a_fd else ""
        m = _ACC_RE.search(href)
        a_ins = td[5].find("a")
        mi = _INS_RE.search(a_ins.get("href", "")) if a_ins else None
        recs.append(
            {
                "x_flags": td[0].get_text(strip=True),
                "filing_dt_raw": td[1].get_text(strip=True),
                "trade_date_raw": td[2].get_text(strip=True),
                "ticker": td[3].get_text(strip=True).upper(),
                "company": td[4].get_text(strip=True),
                "insider_name": td[5].get_text(strip=True),
                "insider_cik": mi.group(1) if mi else None,
                "title": td[6].get_text(strip=True),
                "trade_type": td[7].get_text(strip=True),
                "price_raw": td[8].get_text(strip=True),
                "qty_raw": td[9].get_text(strip=True),
                "owned_raw": td[10].get_text(strip=True),
                "down_raw": td[11].get_text(strip=True),
                "value_raw": td[12].get_text(strip=True),
                "sec_url": href,
                "path_cik": m.group(1) if m else None,
                "accession": (
                    f"{m.group(2)[:10]}-{m.group(2)[10:12]}-{m.group(2)[12:]}"
                    if m
                    else None
                ),
            }
        )
    return pd.DataFrame(recs)


def clean_rows(raw: pd.DataFrame) -> pd.DataFrame:
    """Typed columns; acceptance_dt tz-aware ET."""
    if raw.empty:
        return raw
    df = raw.copy()
    df["acceptance_dt"] = pd.to_datetime(
        df["filing_dt_raw"], format="%Y-%m-%d %H:%M:%S", errors="coerce"
    ).dt.tz_localize(ET, ambiguous="NaT", nonexistent="shift_forward")
    df["trade_date"] = pd.to_datetime(df["trade_date_raw"], errors="coerce")
    df["price"] = df["price_raw"].map(_num)
    df["qty"] = df["qty_raw"].map(_num)
    df["owned"] = df["owned_raw"].map(_num)
    df["delta_own_pct"] = df["down_raw"].map(_num)
    df["delta_own_new"] = df["down_raw"].str.strip().eq("New")
    df["value"] = df["value_raw"].map(_num)
    return df


def fetch_range(
    start: date, end: date, session: requests.Session, pause: float = 1.2
) -> tuple[pd.DataFrame, int]:
    """All pages for a filing-date range. Returns (raw rows, n_requests)."""
    frames, page, n_req = [], 1, 0
    while True:
        for attempt in range(5):
            try:
                r = session.get(screener_url(start, end, page), headers=UA, timeout=60)
                n_req += 1
                # a 200 without the results table is a throttle/error page: retry
                if r.status_code == 200 and "tinytable" in r.text:
                    break
            except requests.RequestException:
                pass
            time.sleep(5 * (attempt + 1))
        else:
            raise RuntimeError(f"failed {start}..{end} page {page}")
        df = parse_page(r.text)
        time.sleep(pause)
        if not df.empty:
            frames.append(df)
        if len(df) < 1000:
            break
        page += 1
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return out, n_req

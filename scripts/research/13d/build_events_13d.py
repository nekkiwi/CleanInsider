"""Rebuild the Schedule 13D parsed-filings and event tables from the caches.

Deterministic, no network. Steps:

1. parse every cached submission in ``D13/candidates_13d.parquet`` (built by
   ``select_candidates.py``) -> ``D13/filings_13d_parsed.parquet`` (13D header
   form types only; others are counted and dropped);
2. events (``src.research.events_13d.build_events``) -> ``D13/events_13d.parquet``;
3. outcome-free counts -> ``results/13d/event_counts.md`` (no prices/returns).

Usage: python scripts/research/13d/build_events_13d.py [--skip-parse]
"""

from __future__ import annotations

import argparse
import re
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src.research import bars13d, events_13d, sec13d  # noqa: E402
from src.research.ticker_pit import TickerPIT  # noqa: E402

D13 = Path(bars13d.D13_DIR)
CANDIDATES = D13 / "candidates_13d.parquet"
PARSED = D13 / "filings_13d_parsed.parquet"
EVENTS = D13 / "events_13d.parquet"
REPORT = ROOT / "results" / "13d" / "event_counts.md"
INDEX_START, INDEX_END = date(2016, 1, 4), date(2026, 12, 3)


def parse_all(cand: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    rows, stats = [], {"listed": len(cand), "cached": 0, "missing_404": 0}
    other_forms: dict[str, int] = {}
    for acc in cand["accession"]:
        path = sec13d.submission_cache_path(acc)
        if path.with_suffix(".404").exists():
            stats["missing_404"] += 1
            continue
        text = sec13d.load_submission(acc)
        if text is None:
            continue
        stats["cached"] += 1
        rec = events_13d.parsed_record(sec13d.parse_submission(text))
        rec["accession"] = rec["accession"] or acc
        if rec["form_type"] not in events_13d.FORMS_13D:
            other_forms[rec["form_type"]] = other_forms.get(rec["form_type"], 0) + 1
            continue
        rows.append(rec)
    stats["dropped_non13d_form"] = sum(other_forms.values())
    stats["non13d_forms"] = other_forms
    df = pd.DataFrame(rows)
    df["acceptance_dt"] = pd.to_datetime(df["acceptance_dt"])
    df["subject_cik"] = df["subject_cik"].astype("Int64")
    df["amendment_no"] = df["amendment_no"].astype("Int64")
    df["pct_class"] = df["pct_class"].astype(float)
    df = df.sort_values("accession").reset_index(drop=True)
    return df, stats


_WEAK_NOMINAT_RX = re.compile(
    r"\w+nominat\w*|nominating(?:,)?(?: and)?(?: corporate)?(?: governance)?"
    r"(?: and)?(?: nominating)? committee",
    re.I,
)
_NOMINAT_RX = re.compile(r"nominat\w*", re.I)


def _only_weak_nominate(text) -> bool:
    """`nominat\\w*` hits only inside 'denominat*'-like words or a 'Nominating
    (and Corporate Governance) Committee' name."""
    if not isinstance(text, str):
        return False
    s = " ".join(text.split())
    return bool(_NOMINAT_RX.search(s)) and not _NOMINAT_RX.search(
        _WEAK_NOMINAT_RX.sub(" ", s)
    )


def _n(mask) -> int:
    return int(mask.sum())


def report(
    idx: pd.DataFrame, cand: pd.DataFrame, parsed: pd.DataFrame, ev: pd.DataFrame, ps
) -> str:
    L = ["# Schedule 13D events: outcome-free counts", ""]
    L += [
        "Built by `scripts/research/13d/build_events_13d.py` from the EDGAR index,",
        "fetched submissions, PIT tickers and pre-event daily bars. No returns, price",
        "moves or reactions were computed. Definitions: `src/research/events_13d.py`.",
        "",
        f"Sample window: acceptance {events_13d.SAMPLE_START} .. "
        f"{events_13d.SAMPLE_END}; train < {events_13d.SPLIT_DATE} <= holdout.",
        "",
        "## Exclusions waterfall (accessions)",
        "",
        "| stage | initial 13D | amendment |",
        "|---|---:|---:|",
    ]
    init_forms, am_forms = events_13d.INITIAL_FORMS, events_13d.AMEND_FORMS

    def both(name, a, b):
        L.append(f"| {name} | {a} | {b} |")

    ix = idx.drop_duplicates("accession")
    both(
        f"index, date_filed {INDEX_START}..{INDEX_END}",
        _n(ix["form_type"].isin(init_forms)),
        _n(ix["form_type"].isin(am_forms)),
    )
    both(
        "candidates (PREFILTER liquid; amendments: activist any tier)",
        _n(cand["form_type"].isin(init_forms)),
        _n(cand["form_type"].isin(am_forms)),
    )
    fetched = set(parsed["accession"])  # header 13D forms only
    both(
        "fetched + header form is a 13D type",
        _n(parsed["form_type"].isin(init_forms)),
        _n(parsed["form_type"].isin(am_forms)),
    )
    hdr = ev  # header_ok rows
    both(
        "header ok (acceptance + subject CIK)",
        _n(~hdr["is_amendment"]),
        _n(hdr["is_amendment"]),
    )
    s = hdr[hdr["in_sample"]]
    both("in sample window", _n(~s["is_amendment"]), _n(s["is_amendment"]))
    t = s[s["ticker"].notna()]
    both("PIT ticker for subject", _n(~t["is_amendment"]), _n(t["is_amendment"]))
    q = t[t["liquid"]]
    both("liquid (PRIMARY)", _n(~q["is_amendment"]), _n(q["is_amendment"]))
    k = q[q["dedupe_keep"]]
    both(
        "issuer dedupe (5 trading days)", _n(~k["is_amendment"]), _n(k["is_amendment"])
    )
    L += [
        "",
        f"Fetch: {ps['listed']} listed, {ps['cached']} cached, "
        f"{ps['missing_404']} SEC 404. Dropped non-13D header forms: "
        f"{ps['dropped_non13d_form']} {ps['non13d_forms']}. "
        f"Candidates not fetched: {len(cand) - ps['cached'] - ps['missing_404']}. "
        f"Parsed-but-header-incomplete: {len(fetched) - len(ev)}.",
        "",
    ]

    # --- F x split x session
    L += [
        "## N per hypothesis x split x session",
        "",
        "Session from acceptance (XNYS calendar, `src/live/market_calendar.py`):",
        "pre 04:00-09:30, rth 09:30-close, ah close-20:00, night = otherwise",
        "(incl. non-trading days). `rth_ok` = accepted 09:30 .. close-10 min",
        "(last minute 15:49 / 12:49 early close).",
        "",
        "| F | split | pre | rth | ah | night | total | rth_ok |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for f in ["F0", "F1", "F2", "F3", "F5", "F4"]:
        for sp in ["train", "holdout"]:
            m = ev[ev[f] & (ev["split"] == sp)]
            c = m["session"].value_counts()
            cells = [int(c.get(x, 0)) for x in ["pre", "rth", "ah", "night"]]
            L.append(
                f"| {f} | {sp} | "
                + " | ".join(map(str, cells))
                + f" | {len(m)} | {_n(m['rth_entry_ok'])} |"
            )
    L += [
        "",
        "F0 initial 13D; F1 F0 & activist_primary; F2 F0 & purpose_kw; "
        "F3 F0 & stake>=10%; F5 F1 & purpose_kw; F4 amendment & activist_primary "
        "& Item 4 present & purpose_kw. All: ticker & liquid & dedupe in stream.",
        "",
    ]

    # --- flags
    elig = ev[ev["eligible"]]
    L += ["## Flag counts (eligible = in sample & ticker & liquid, pre-dedupe)", ""]
    L += ["| flag | initial | amendment |", "|---|---:|---:|"]
    for fl in [
        "activist_primary", "activist_any", "purpose_kw", "stake_ge10", "pct_nan",
        "repeat_filer", "item4_present", "rth_entry_ok", "dedupe_keep",
    ]:  # fmt: skip
        a = elig.loc[~elig["is_amendment"], fl]
        b = elig.loc[elig["is_amendment"], fl]
        L.append(f"| {fl} | {_n(a)} / {len(a)} | {_n(b)} / {len(b)} |")
    L += ["", "Purpose patterns matched (eligible initial, pre-dedupe):", ""]
    pi = elig.loc[~elig["is_amendment"], "purpose_matched"]
    for p in events_13d.PURPOSE_PATTERNS:
        L.append(f"- `{p}`: {_n(pi.str.contains(p, regex=False))}")
    # descriptive only (the pattern stays as pre-registered): how many purpose_kw
    # hits rest solely on `nominat\w*` inside "denominat..." / committee names
    for name, sub in (("initial", ~elig["is_amendment"]), ("amendment", None)):
        e = elig[sub] if sub is not None else elig[elig["is_amendment"]]
        weak = e["purpose_matched"].eq("nominate") & e["item4_text"].map(
            _only_weak_nominate
        )
        L.append(
            f"- {name}: purpose_kw only via `nominat\\w*` inside 'denominat*' or "
            f"a 'Nominating ... Committee' name (not tuned away): {_n(weak)} of "
            f"{_n(e['purpose_kw'])}"
        )
    L.append("")

    # --- flooring + parse rates
    sec_nz = ev["acceptance_sec_nonzero"]
    L += [
        "## Timestamp flooring check",
        "",
        f"Acceptance seconds != 0: {_n(sec_nz)} / {len(ev)} = "
        f"{sec_nz.mean():.1%} (all header-ok filings); in-sample eligible: "
        f"{elig['acceptance_sec_nonzero'].mean():.1%}. "
        "Uniform seconds would give ~98.3%.",
        "",
        "## Parse rates (fetched filings with a 13D header form)",
        "",
        "| field | initial | amendment |",
        "|---|---:|---:|",
    ]
    pa = parsed

    def rate(col_mask_fn, name):
        a = pa[~pa["is_amendment"]]
        b = pa[pa["is_amendment"]]
        ra, rb = col_mask_fn(a).mean(), col_mask_fn(b).mean()
        L.append(f"| {name} | {ra:.1%} | {rb:.1%} |")

    rate(lambda d: d["acceptance_dt"].notna(), "acceptance_dt")
    rate(lambda d: d["subject_cik"].notna(), "subject_cik")
    rate(lambda d: d["filer_names"].map(len) > 0, "filer names")
    rate(lambda d: d["item4_present"], "Item 4 text")
    rate(lambda d: d["item4_heading"], "Item 4 heading seen")
    rate(lambda d: d["pct_class"].notna(), "percent of class")
    rate(lambda d: d["cusip"].notna(), "CUSIP")
    rate(lambda d: d["amendment_no"].notna(), "amendment no.")
    rate(lambda d: d["structured"], "structured XML")
    L.append("")
    L.append(
        f"Item 4 present but empty-ish (< 50 chars): "
        f"{_n(pa['item4_present'] & (pa['item4_text'].fillna('').str.len() < 50))}."
    )
    L.append("")
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skip-parse", action="store_true")
    args = ap.parse_args()

    cand = pd.read_parquet(CANDIDATES)
    idx = pd.read_parquet(D13 / "index_13d.parquet")
    idx_w = idx[(idx["date_filed"] >= INDEX_START) & (idx["date_filed"] <= INDEX_END)]
    idx_w = idx_w[idx_w["form_type"].isin(events_13d.FORMS_13D)]

    if args.skip_parse and PARSED.exists():
        parsed = pd.read_parquet(PARSED)
        ps = {
            "listed": len(cand),
            "cached": int(
                sum(sec13d.submission_cache_path(a).exists() for a in cand["accession"])
            ),
            "missing_404": int(
                sum(
                    sec13d.submission_cache_path(a).with_suffix(".404").exists()
                    for a in cand["accession"]
                )
            ),
            "dropped_non13d_form": "n/a (--skip-parse)",
            "non13d_forms": {},
        }
    else:
        parsed, ps = parse_all(cand)
        parsed.to_parquet(PARSED, index=False)
    print(f"parsed {len(parsed)} -> {PARSED}; {ps}")

    from src.live.market_calendar import MarketCalendar

    cal = MarketCalendar(start=date(2012, 1, 1), end=date(2027, 12, 31))
    pit = TickerPIT.load()
    panel = bars13d.panel()
    liq_cache: dict = {}

    def is_liquid(sym, day):
        key = (sym, day)
        if key not in liq_cache:
            liq_cache[key] = bars13d.is_liquid(panel, sym, day, bars13d.PRIMARY)
        return liq_cache[key]

    pairs = events_13d.index_initial_pairs(idx, pit.ticker_at)
    repeat = events_13d.RepeatFiler(pairs)
    ev = events_13d.build_events(
        parsed,
        pit.ticker_at,
        is_liquid,
        events_13d.SessionClassifier(cal),
        repeat,
        cal.trading_days_between,
    )
    ev.to_parquet(EVENTS, index=False)
    print(f"events {len(ev)} -> {EVENTS}; repeat pairs {len(pairs)}")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(report(idx_w, cand, parsed, ev, ps), encoding="utf-8")
    print(f"report -> {REPORT}")


if __name__ == "__main__":
    main()

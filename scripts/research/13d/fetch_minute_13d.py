"""Minute bars for the Schedule 13D study (PREREG_13D) into the 13D bar store.

    python scripts/research/13d/fetch_minute_13d.py draw    # placebo dates only
    python scripts/research/13d/fetch_minute_13d.py plan    # draw + request plan
    python scripts/research/13d/fetch_minute_13d.py fetch   # draw + fetch (Alpaca)

* Event days: every F0 or F4 event whose acceptance date is a trading day
  (ticker + SPY), file layout of ``src.research.bars`` (one file per day, window
  [day 04:00, next trading day 10:30] ET), rooted at ``D13/bars`` via ``bars13d``.
* Placebo days (PREREG_13D section 6, G5): 20 draws per F0/F4 event, drawn
  deterministically BEFORE any fetch and saved to ``D13/placebo_dates_13d.parquet``.
  Placebo = same ticker, same ET wall-clock time, a trading day drawn uniformly
  from the sessions within +/-250 of the event session, excluding +/-21 sessions
  around the event and around any 13D / 13D/A (EDGAR index, ``date_filed``) on
  the subject CIK, passing the PRIMARY liquidity rule at the placebo date, with
  the day-5 exit inside the data (placebo session + 5 <= 2026-12-03). Seed 13 +
  accession digits per event (``study_13d.placebo_rng``). Minute bars are fetched
  only for placebo times whose d5 window can lie inside 04:00-20:00.
Alpaca: <= 90 requests/min, 3 workers. No SEC requests.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.research import bars, bars13d, study_13d  # noqa: E402
from src.research.events_13d import FORMS_13D  # noqa: E402

D13 = Path(bars13d.D13_DIR)
EVENTS = D13 / "events_13d.parquet"
PLACEBO = D13 / "placebo_dates_13d.parquet"
DATA_END = pd.Timestamp("2026-12-03")
ET = "America/New_York"


def study_events() -> pd.DataFrame:
    ev = pd.read_parquet(EVENTS)
    ev = ev[ev["F0"] | ev["F4"]].copy()
    return ev.sort_values("accession").reset_index(drop=True)


def subject_sessions(panel) -> dict[int, np.ndarray]:
    """subject CIK -> sorted session indices of every 13D-family index filing
    (date_filed mapped to the first trading day on/after it)."""
    ix = pd.read_parquet(
        D13 / "index_13d.parquet", columns=["cik", "form_type", "date_filed"]
    )
    ix = ix[ix["form_type"].isin(FORMS_13D)]
    days = pd.to_datetime(ix["date_filed"]).dt.normalize().to_numpy()
    sess = panel.cal.searchsorted(days, "left").astype(np.int64)
    # filings before the calendar start (index from 2013): negative session
    # offsets (business days; holidays ignored) instead of clamping to session 0
    early = days < panel.cal[0].to_datetime64()
    sess[early] = -np.busday_count(
        days[early].astype("datetime64[D]"),
        panel.cal[0].to_datetime64().astype("datetime64[D]"),
    )
    out: dict[int, np.ndarray] = {}
    for cik, s in pd.Series(sess, index=ix["cik"].to_numpy()).groupby(level=0):
        out[int(cik)] = np.unique(s.to_numpy(np.int64))
    return out


def draw_all(panel) -> pd.DataFrame:
    ev = study_events()
    last_ok = int(panel.cal.searchsorted(DATA_END, "right")) - 1 - 5
    subj = subject_sessions(panel)
    rows = []
    for r in ev.itertuples(index=False):
        t0 = r.acceptance_dt
        naive = t0.tz_localize(None)
        tod = naive - naive.normalize()
        center = panel.td_on_or_after(naive.normalize())
        excl = subj.get(int(r.subject_cik), np.empty(0, dtype=np.int64))
        cands = study_13d.placebo_candidates(center, last_ok, excl)

        def liquid(i: int, sym=r.ticker) -> bool:
            return bars13d.is_liquid(panel, sym, panel.cal[i], bars13d.PRIMARY)

        got = study_13d.draw_placebo(cands, liquid, study_13d.placebo_rng(r.accession))
        for k, i in enumerate(got, start=1):
            day = panel.cal[i]
            rows.append(
                {
                    "accession": r.accession,
                    "ticker": r.ticker,
                    "draw": k,
                    "event_session": center,
                    "placebo_session": i,
                    "placebo_day": day,
                    "placebo_ts": (day + tod).tz_localize(ET),
                    "n_candidates": len(cands),
                }
            )
    out = pd.DataFrame(rows)
    out.to_parquet(PLACEBO, index=False)
    short = ev["accession"].map(out.groupby("accession").size()).fillna(0)
    print(
        f"placebo: {len(ev)} events, {len(out)} draws, "
        f"events with < 20 draws: {int((short < 20).sum())} "
        f"(0 draws: {int((short == 0).sum())}) -> {PLACEBO}",
        flush=True,
    )
    return out


def needs_minute(ts: pd.Timestamp) -> bool:
    m = ts.hour * 60 + ts.minute
    return 235 <= m <= 1195


def plan(panel, pl: pd.DataFrame) -> tuple[dict, dict]:
    ev = study_events()
    day_syms: dict[pd.Timestamp, set] = {}
    for r in ev.itertuples(index=False):
        day = r.acceptance_dt.tz_localize(None).normalize()
        if day in panel.pos:
            day_syms.setdefault(day, {"SPY"}).add(r.ticker)
    for r in pl.itertuples(index=False):
        if needs_minute(r.placebo_ts):
            day_syms.setdefault(pd.Timestamp(r.placebo_day), {"SPY"}).add(r.ticker)
    next_td = {d: panel.cal[panel.pos[d] + 1] for d in day_syms}
    # requests still needed (sidecar superset check, as bars.fetch_minute)
    todo_days, todo_syms = 0, 0
    for d, s in day_syms.items():
        side = bars.minute_path(d) + ".syms"
        have = set(open(side).read().split()) if os.path.exists(side) else set()
        need = s - have
        if need:
            todo_days += 1
            todo_syms += len(need)
    print(
        f"minute plan: {len(day_syms)} days, "
        f"{sum(len(s) for s in day_syms.values())} day-symbols; "
        f"todo {todo_days} days / {todo_syms} day-symbols",
        flush=True,
    )
    return day_syms, next_td


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "plan"
    panel = bars13d.panel()  # repoints bars.BAR_DIR to the 13D store
    assert os.path.abspath(bars.BAR_DIR) == os.path.abspath(bars13d.BAR_DIR_13D)
    pl = draw_all(panel)
    if cmd == "draw":
        return
    day_syms, next_td = plan(panel, pl)
    if cmd != "fetch":
        return
    from dotenv import load_dotenv

    load_dotenv(
        os.path.join(os.path.dirname(os.path.abspath(bars13d.DATA_ROOT)), ".env")
    )
    client = bars.AlpacaBars(per_minute=90)
    bars.fetch_minute(day_syms, next_td, batch=60, workers=3, client=client)
    print(f"minute done; Alpaca requests this run: {client.n_requests}", flush=True)


if __name__ == "__main__":
    main()

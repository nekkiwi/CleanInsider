"""Stage 1: point-in-time event set of the extended-hours study (prereg §1).

  CI_DATA_ROOT=<repo>/data python scripts/research/ext_hours/build_events.py

Out: <root>/research_ext_hours/events_ext.parquet (+ funnel.parquet).

Groups (ET, XNYS calendar, half days honoured):
  AH        trading day D, acceptance in [RTH close, AH end - 10 min); order on D.
  PRE       premarket: trading day D, acceptance in [04:00, 09:20); order on D.
            overnight: [AH end - 10 min, 24:00) of a trading day, any time on a
            non-trading day, or [00:00, 04:00); order at 04:00 of the next trading
            day S (S = D for [00:00, 04:00)).
  RTH       reference only: variant A's window [open, close - 10 min).
Excluded: [09:20, 09:30) and [close - 10 min, close).
Issuer cooldown 5 trading days on the order's trading day, pooled over AH + PRE
(RTH reference: within its own set). Guards: prior raw close / insider price in
[0.5, 2]; the latency study's factor-jump guard (|log factor ratio| > 10% between
the order day and the scheduled exit day S1 + 5, factor forward-filled).
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ext_common as C  # noqa: E402
from ext_model import HOLD  # noqa: E402

from src.research.events import dedupe_trading_days  # noqa: E402
from src.research.market import DailyPanel  # noqa: E402

OUT_OF_RTH = ("ah", "premarket", "overnight")


def classify(acc: pd.Timestamp, sess: dict, cal: pd.DatetimeIndex):
    """-> (sub, order_day) ; sub in ah|premarket|overnight|rth|excl_*."""
    d = acc.tz_localize(None).normalize()
    if d in sess:
        op, cl, ah_end = sess[d]
        if acc < d.tz_localize(C.ET) + pd.Timedelta(hours=4):
            return "overnight", d
        if acc < op - pd.Timedelta(minutes=10):
            return "premarket", d
        if acc < op:
            return "excl_pre_gap", d
        if acc < cl - pd.Timedelta(minutes=10):
            return "rth", d
        if acc < cl:
            return "excl_close_gap", d
        if acc < ah_end - pd.Timedelta(minutes=10):
            return "ah", d
    i = int(cal.searchsorted(d, "right"))  # first trading day strictly after d
    return "overnight", (cal[i] if i < len(cal) else pd.NaT)


def main() -> None:
    os.makedirs(C.CACHE, exist_ok=True)
    ev = pd.read_parquet(C.EVENTS_SRC)
    ev = ev[ev["r_liquid_ceocfo"]].copy()
    assert not ev["amended"].any(), "amended filings must never trigger"
    panel = DailyPanel()
    cal = panel.cal
    sess = C.session_table(cal)
    funnel = []

    def log(step, df):
        g = df["sub"].value_counts() if "sub" in df else pd.Series(dtype=int)
        funnel.append({"step": step, "n": len(df), **g.to_dict()})
        print(f"{step:<34} {len(df):>6}  {g.to_dict()}", flush=True)

    funnel.append({"step": "r_liquid_ceocfo", "n": len(ev)})
    cls = [classify(a, sess, cal) for a in ev["acceptance_dt"]]
    ev["sub"] = [c[0] for c in cls]
    ev["order_day"] = [c[1] for c in cls]
    log("classified", ev)
    ev = ev[ev["sub"].isin(OUT_OF_RTH + ("rth",)) & ev["order_day"].notna()].copy()
    log("excluded windows dropped", ev)
    ratio = ev["px_prev"] / ev["price"]
    ev = ev[(ratio >= 0.5) & (ratio <= 2.0)].copy()
    log("price guard [0.5, 2]", ev)
    ev["order_idx"] = ev["order_day"].map(panel.pos).astype(int)
    ext = ev[ev["sub"].isin(OUT_OF_RTH)]
    rth = ev[ev["sub"] == "rth"]
    ev = pd.concat(
        [
            dedupe_trading_days(ext, ext["order_idx"]),
            dedupe_trading_days(rth, rth["order_idx"]),
        ]
    ).sort_values("acceptance_dt")
    log("issuer cooldown 5 td", ev)
    has = np.array([panel.get(t) is not None for t in ev["ticker"]])
    ev = ev[has].copy()
    log("daily bars available", ev)

    ev["group"] = ev["sub"].map(
        {"ah": "AH", "premarket": "PRE", "overnight": "PRE", "rth": "RTH"}
    )
    ev["s1_idx"] = ev["order_idx"] + (ev["sub"] == "ah").astype(int)
    ev["sched_exit_idx"] = ev["s1_idx"] + HOLD
    n_cal = len(cal)
    ev["sched_exit_day"] = [
        cal[j] if j < n_cal else pd.NaT for j in ev["sched_exit_idx"]
    ]
    # session end, reference search start, overnight decision time
    se, sf, dec = [], [], []
    for r in ev.itertuples(index=False):
        op, cl, ah_end = sess[r.order_day]
        prev_cl = sess[cal[r.order_idx - 1]][1] if r.order_idx > 0 else op
        if r.sub == "ah":
            se.append(ah_end)
            sf.append(cl - pd.Timedelta(minutes=1))
        else:
            se.append(op if r.sub in ("premarket", "overnight") else cl)
            sf.append(prev_cl - pd.Timedelta(minutes=1))
        dec.append(
            r.order_day.tz_localize(C.ET) + pd.Timedelta(hours=4)
            if r.sub == "overnight"
            else pd.NaT
        )
    ev["session_end"] = se
    ev["search_from"] = sf
    ev["decision_fixed"] = pd.Series(
        dec, index=ev.index, dtype=f"datetime64[ns, {C.ET}]"
    )

    # factor-jump guard (latency study rule) on [order day, scheduled exit]
    bad = np.zeros(len(ev), dtype=bool)
    for k, (tk, oi, xi) in enumerate(
        zip(ev["ticker"], ev["order_idx"], ev["sched_exit_idx"])
    ):
        if xi >= n_cal:
            continue
        ff = pd.Series(panel.get(tk)["factor"]).ffill().to_numpy()
        fr = ff[xi] / ff[oi]
        bad[k] = not (np.abs(np.log(fr)) <= 0.10)
    ev["factor_guard"] = bad
    # periods: acceptance window AND scheduled exit (latest possible exit) inside
    acc = ev["acceptance_dt"]
    xd = ev["sched_exit_day"]
    is_ = (acc >= C.IS_START) & (acc < C.HO_START) & (xd <= C.IS_EXIT_END)
    ho = (acc >= C.HO_START) & (xd <= C.HO_EXIT_END)
    ev["period"] = np.select([is_, ho], ["IS", "HO"], default="none")
    funnel.append(
        {"step": "factor guard (dropped)", "n": int(bad.sum())}
        | ev[bad]["sub"].value_counts().to_dict()
    )
    funnel.append(
        {
            "step": "no IS/HO period (exit past window)",
            "n": int((ev.period == "none").sum()),
        }
        | ev[ev.period == "none"]["sub"].value_counts().to_dict()
    )
    print(ev.groupby(["group", "sub", "period"]).size().to_string())
    cols = [
        "event_id",
        "ticker",
        "acceptance_dt",
        "acc_date",
        "group",
        "sub",
        "order_day",
        "order_idx",
        "s1_idx",
        "sched_exit_idx",
        "sched_exit_day",
        "session_end",
        "search_from",
        "decision_fixed",
        "px_prev",
        "price",
        "value",
        "factor_guard",
        "period",
    ]
    ev[cols].to_parquet(C.EVENTS_OUT, index=False)
    pd.DataFrame(funnel).to_parquet(C.FUNNEL_OUT, index=False)
    print(f"wrote {len(ev)} events -> {C.EVENTS_OUT}")


if __name__ == "__main__":
    main()

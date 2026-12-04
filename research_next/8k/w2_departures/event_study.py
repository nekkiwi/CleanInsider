"""Daily event study of 8-K Item 5.02 CEO/CFO departures (abnormal = stock - SPY).

Entry-time convention (information is public at EDGAR acceptance, ET):
  PRE  (trading day, before the open)   : prevclose->open  (reference, not tradable)
                                           open->close, open->day5 close  (tradable)
  RTH  (open <= acc < close)             : open->close (upper bound, starts before info)
                                           close->next open, next open->day5 close,
                                           close(d0)->day5 close (MOC entry, tradable)
  AH   (after close / non-trading day)   : close->next open gap (not tradable in RTH)
                                           next open->close, next open->day5 close
'dayN close' = close of the N-th session counting the entry session as day 1.

Costs (one way): base 10 bps + half-spread proxy by 20d median $-volume
(>= $50M: 2 bps, $5-50M: 5 bps, $1-5M: 15 bps, < $1M: 40 bps); x2, x3 stress.
Long net = gross - 2*c ; short net = -gross - 2*c (borrow not modelled).
t-stat: cluster-robust mean, clusters = blocks of entry sessions of the hold length.
In-sample: accepted < 2025-01-01 ; hold-out: accepted >= 2025-01-01 (report only).
"""

from __future__ import annotations

import sys
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from src.live.market_calendar import ET, MarketCalendar  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
HO_START = pd.Timestamp("2025-01-01")
CAL = MarketCalendar(start=date(2016, 1, 1), end=date(2027, 12, 31))

CONFIGS: list[dict] = []


def session_of(acc: datetime) -> tuple[str, date]:
    """Return (session, d0). For AH, d0 is the last session <= acc date (gap base)."""
    a = acc.replace(tzinfo=ET) if acc.tzinfo is None else acc
    d = a.date()
    if CAL.is_trading_day(d):
        if a < CAL.session_open(d):
            return "PRE", d
        if a < CAL.session_close(d):
            return "RTH", d
        return "AH", d
    return "AH", CAL.previous_trading_day(d)


def build_windows(ev: pd.DataFrame, px: pd.DataFrame) -> pd.DataFrame:
    px = px.copy()
    px["date"] = pd.to_datetime(px["date"]).dt.date
    spy = px[px["ticker"] == "SPY"].set_index("date")
    sess = pd.Index(sorted(spy.index))
    pos = {d: i for i, d in enumerate(sess)}
    by_t = {t: g.set_index("date") for t, g in px.groupby("ticker")}
    rows = []
    for r in ev.itertuples():
        t = r.ysym
        if t not in by_t:
            continue
        g = by_t[t]
        s, d0 = session_of(r.accepted_et.to_pydatetime())
        if d0 not in pos:
            continue
        i0 = pos[d0]
        if s == "AH":
            ie = i0 + 1  # entry session
        elif s == "PRE":
            ie = i0
        else:
            ie = i0 + 1  # next-open entry for RTH
        need = [i0 - 1, i0, ie, ie + 4, i0 + 4]
        if min(need) < 21 or max(need) >= len(sess):
            continue
        dd = {k: sess[i] for k, i in {"pm1": i0 - 1, "d0": i0, "e": ie, "e4": ie + 4, "d4": i0 + 4}.items()}
        if any(dd[k] not in g.index for k in dd):
            continue
        hist = g.loc[[x for x in sess[i0 - 20:i0] if x in g.index]]
        if len(hist) < 10:
            continue
        # liquidity strictly before the acceptance date
        pre_day = sess[i0 - 1] if d0 == r.accepted_et.date() else d0
        raw_px = g.loc[pre_day, "raw_close"] if pre_day in g.index else np.nan
        mdv = hist["dollar_vol"].median()

        def ret(tk, a, akey, b, bkey):
            src = g if tk == "x" else spy
            return src.loc[b, bkey] / src.loc[a, akey] - 1.0

        def abn(a, akey, b, bkey):
            return ret("x", a, akey, b, bkey) - ret("s", a, akey, b, bkey)

        w = {}
        if s == "PRE":
            w["gap_ref"] = abn(dd["pm1"], "close", dd["d0"], "open")
            w["entry_to_close"] = abn(dd["d0"], "open", dd["d0"], "close")
            w["entry_to_d5"] = abn(dd["d0"], "open", dd["e4"], "close")
        elif s == "RTH":
            w["open_close_ub"] = abn(dd["d0"], "open", dd["d0"], "close")
            w["close_to_nextopen"] = abn(dd["d0"], "close", dd["e"], "open")
            w["entry_to_d5"] = abn(dd["e"], "open", dd["e4"], "close")  # next open -> day5
            w["moc_to_d5"] = abn(dd["d0"], "close", dd["d4"], "close")
            w["entry_to_close"] = abn(dd["e"], "open", dd["e"], "close")
        else:
            w["gap_ref"] = abn(dd["d0"], "close", dd["e"], "open")
            w["entry_to_close"] = abn(dd["e"], "open", dd["e"], "close")
            w["entry_to_d5"] = abn(dd["e"], "open", dd["e4"], "close")
        # pre-event drift reference (not tradable): close d-5 -> close before acceptance
        w["pre_drift_ref"] = abn(sess[i0 - 5], "close", dd["pm1"] if s != "AH" else dd["d0"], "close")
        # own-stock placebo baseline (pre-event only, sessions i0-260..i0-20): same window
        # shape (open->close same day; open->close 5th day) at 30 random start sessions
        rng = np.random.default_rng(int(r.adsh.replace("-", "")) % (2**32))
        cand = [j for j in range(max(1, i0 - 260), i0 - 20) if sess[j] in g.index and sess[j + 4] in g.index]
        b1 = b5 = np.nan
        if len(cand) >= 30:
            pick = rng.choice(cand, 30, replace=False)
            b1 = np.nanmean(np.clip([abn(sess[j], "open", sess[j], "close") for j in pick], -0.5, 0.5))
            b5 = np.nanmean(np.clip([abn(sess[j], "open", sess[j + 4], "close") for j in pick], -0.5, 0.5))
        base = {"entry_to_close": b1, "entry_to_d5": b5}
        for k, v in w.items():
            rows.append(
                {
                    "adsh": r.adsh, "ticker": t, "session": s, "window": k, "abn": v,
                    "entry_idx": ie if k not in ("moc_to_d5",) else i0,
                    "hold": 5 if k.endswith("d5") else 1,
                    "raw_px": raw_px, "mdv": mdv, "d0": dd["d0"], "base": base.get(k, np.nan),
                }
            )
    return pd.DataFrame(rows)


def half_spread_bps(mdv: float) -> float:
    if mdv >= 50e6:
        return 2.0
    if mdv >= 5e6:
        return 5.0
    if mdv >= 1e6:
        return 15.0
    return 40.0


def cl_t(x: np.ndarray, cl: np.ndarray) -> float:
    n = len(x)
    if n < 3:
        return np.nan
    m = x.mean()
    e = pd.Series(x - m).groupby(cl).sum().values
    g = len(e)
    if g < 2:
        return np.nan
    var = (e**2).sum() / n**2 * g / (g - 1)
    return m / np.sqrt(var) if var > 0 else np.nan


def summarise(d: pd.DataFrame, label: dict, cost_mult: float = 1.0) -> dict:
    x = d["abn"].values * 1e4
    c = (10.0 + d["mdv"].apply(half_spread_bps).values) * cost_mult
    cl = (d["entry_idx"] // d["hold"]).values
    long_net = x - 2 * c
    short_net = -x - 2 * c
    out = dict(label)
    out.update(
        n=len(x),
        mean_bps=x.mean() if len(x) else np.nan,
        median_bps=np.median(x) if len(x) else np.nan,
        t_cl=cl_t(x, cl) if len(x) else np.nan,
        hit_neg=(x < 0).mean() if len(x) else np.nan,
        long_net_bps=long_net.mean() if len(x) else np.nan,
        short_net_bps=short_net.mean() if len(x) else np.nan,
        short_net_t=cl_t(short_net, cl) if len(x) else np.nan,
        cost_rt_bps=2 * c.mean() if len(x) else np.nan,
    )
    if "base" in d and d["base"].notna().any():
        xb = (d["abn"] - d["base"]).values * 1e4
        ok = ~np.isnan(xb)
        out.update(base_bps=np.nanmean(d["base"].values) * 1e4, excess_vs_base_bps=xb[ok].mean(),
                   excess_vs_base_t=cl_t(xb[ok], cl[ok]))
    CONFIGS.append({k: out[k] for k in list(label) + ["n"]} | {"cost_mult": cost_mult})
    return out


def main() -> None:
    sample = pd.read_parquet(HERE / "sample.parquet")
    px = pd.read_parquet(OUT / "prices.parquet")
    ev = sample[sample["role"].isin(["CEO", "CFO"]) & ~sample["type"].isin(["appointment_only", "none", "interim_only"])].copy()
    ev["accepted_et"] = pd.to_datetime(ev["accepted_et"])
    ev["ysym"] = ev["ticker"].str.replace(".", "-", regex=False).str.replace("/", "-", regex=False).str.upper()
    ev = ev.sort_values("accepted_et")
    # dedupe: same ticker within 7 calendar days -> keep first
    keep, last = [], {}
    for r in ev.itertuples():
        lt = last.get(r.ysym)
        if lt is not None and (r.accepted_et - lt).days < 7:
            continue
        last[r.ysym] = r.accepted_et
        keep.append(r.Index)
    ev = ev.loc[keep]
    win = build_windows(ev, px)
    meta_cols = ["adsh", "role", "type", "eff_immediately", "confound_202", "confound_402",
                 "confound_ma", "confound_101", "investigation", "successor_named",
                 "interim_named", "no_disagreement", "accepted_et"]
    win = win.merge(ev[meta_cols], on="adsh", how="left")
    win["period"] = np.where(win["accepted_et"] >= HO_START, "HO", "IS")
    win["liquid"] = (win["raw_px"] >= 10) & (win["mdv"] >= 5e6)
    win["confounded"] = win[["confound_202", "confound_402", "confound_ma"]].any(axis=1)
    win["abrupt"] = win["type"].isin(["abrupt_resignation", "termination"])
    win["grp_type"] = win["type"]
    # data-quality screen: |abnormal| > 100% in any window = split/ticker artefact (counted)
    bad = win.loc[win["abn"].abs() > 1.0, "adsh"].unique()
    print("events dropped for |abn|>100%:", len(bad), "liquid:", win[win.adsh.isin(bad) & win.liquid].adsh.nunique())
    win = win[~win["adsh"].isin(bad)]
    # pooled 'first tradable entry' rows across sessions
    pooled = win[win["window"].isin(["entry_to_close", "entry_to_d5"])].copy()
    pooled["session"] = "ALL"
    win = pd.concat([win, pooled], ignore_index=True)
    win.to_parquet(OUT / "event_windows.parquet")
    pd.Series({"dropped_bad_px": len(bad)}).to_csv(OUT / "event_qc.csv")

    tabs = []
    splits = {
        "all": lambda d: d,
        "abrupt": lambda d: d[d["abrupt"]],
        "planned": lambda d: d[d["type"] == "planned"],
        "death_health": lambda d: d[d["type"] == "death_health"],
        "termination": lambda d: d[d["type"] == "termination"],
        "abrupt_resignation": lambda d: d[d["type"] == "abrupt_resignation"],
        "CEO": lambda d: d[d["role"] == "CEO"],
        "CFO": lambda d: d[d["role"] == "CFO"],
        "eff_imm": lambda d: d[d["eff_immediately"]],
        "not_eff_imm": lambda d: d[~d["eff_immediately"]],
        "clean": lambda d: d[~d["confounded"]],
        "confounded": lambda d: d[d["confounded"]],
        "abrupt_clean": lambda d: d[d["abrupt"] & ~d["confounded"]],
        "investigation": lambda d: d[d["investigation"]],
    }
    for universe in ("all_px", "liquid"):
        base = win if universe == "all_px" else win[win["liquid"]]
        for sname, f in splits.items():
            sub = f(base)
            for (period, sess, w), d in sub.groupby(["period", "session", "window"]):
                for cm in (1.0, 2.0, 3.0):
                    if cm != 1.0 and sname not in ("all", "abrupt", "abrupt_clean"):
                        continue
                    tabs.append(summarise(d, {"universe": universe, "split": sname, "period": period,
                                              "session": sess, "window": w}, cm) | {"cost_mult": cm})
    res = pd.DataFrame(tabs)
    res.to_csv(HERE / "event_tables.csv", index=False, float_format="%.3f")
    cfg = pd.DataFrame(CONFIGS)
    cfg.insert(0, "config_id", range(1, len(cfg) + 1))
    cfg.to_csv(HERE / "configs_tried.csv", index=False)
    print("events with windows:", win["adsh"].nunique(), "configs:", len(cfg))


if __name__ == "__main__":
    main()

"""Daily event study for buyback 8-Ks, split by EDGAR acceptance session.

Session (America/New_York, XNYS calendar incl. half days, src/live/market_calendar):
  PRE : acceptance on a trading day before the open
  RTH : open <= acceptance < close (13:00 on half days)
  AH  : after the close, or on a non-trading day

Entry session E = first session whose *open* is after acceptance (PRE: day 0;
RTH: day 0 + 1; AH: next session). P = last session closed before acceptance.
Day-5 exit = close of E+4 (5 sessions held, mirroring the live time exit).

Windows (abnormal = stock return - SPY return over the same two prices):
  PRE  gap_ref  close(P)  -> open(d0)   reference, not tradable with daily bars
       oc0      open(d0)  -> close(d0)  tradable (enter at the open)
       o_d5     open(d0)  -> close(d0+4)
  RTH  oc0      open(d0)  -> close(d0)  NOT tradable: includes the pre-acceptance
                                        part of the day (proxy/upper bound)
       c0_d5    close(d0) -> close(d0+5) tradable (enter at the day-0 close/MOC)
       cn       close(d0) -> open(d0+1)
       n_d5     open(d0+1)-> close(d0+5)
  AH   gap      close(P)  -> open(N)    not tradable with daily bars
       on       open(N)   -> close(N)
       n_d5     open(N)   -> close(N+4)

Costs (round trip, return units): 2 x (10 bps commission/slippage + half-spread
proxy by 20-day median dollar volume: >=$50M 2 bps, $5-50M 10 bps, $1-5M 25 bps,
<$1M 50 bps); stress x2, x3. Non-tradable windows are reported gross only.

Periods: in-sample 2018-01-01..2024-12-31, hold-out 2025-01-01.. (never tuned).
Every evaluated cell is appended to configs_tried.csv.

  python research_next/8k/w1_buyback/event_study.py
"""

from __future__ import annotations

import sys
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from src.live.market_calendar import MarketCalendar  # noqa: E402

OUT = HERE / "out"
PX = ROOT / "data" / "research_next" / "w1_buyback" / "prices"
HOLDOUT = pd.Timestamp("2025-01-01")
BASE_BPS = 10.0
TRADABLE = {
    ("PRE", "oc0"), ("PRE", "o_d5"),
    ("RTH", "c0_d5"), ("RTH", "cn"), ("RTH", "n_d5"),
    ("AH", "on"), ("AH", "n_d5"),
}
WINDOWS = {
    "PRE": ["gap_ref", "oc0", "o_d5"],
    "RTH": ["oc0", "c0_d5", "cn", "n_d5"],
    "AH": ["gap", "on", "n_d5"],
}

cal = MarketCalendar(start=date(2017, 1, 1), end=date(2027, 12, 31))


def session_of(ts: pd.Timestamp) -> tuple[str, date, date, date]:
    """(session, d0, P, E): d0 = day-0 session, P = last closed session,
    E = first session opening after acceptance."""
    dt = ts.to_pydatetime()
    d = dt.date()
    if cal.is_trading_day(d):
        o, c = cal.session_open(d), cal.session_close(d)
        if dt < o:
            return "PRE", d, cal.previous_trading_day(d), d
        if dt < c:
            return "RTH", d, cal.previous_trading_day(d), cal.next_trading_day(d)
        n = cal.next_trading_day(d)
        return "AH", n, d, n
    n = cal.next_trading_day(d)
    return "AH", n, cal.previous_trading_day(d), n


def half_spread_bps(dvol: float) -> float:
    if not np.isfinite(dvol):
        return 50.0
    if dvol >= 50e6:
        return 2.0
    if dvol >= 5e6:
        return 10.0
    if dvol >= 1e6:
        return 25.0
    return 50.0


def load_px(ticker: str) -> pd.DataFrame | None:
    p = PX / f"{ticker.replace('.', '-').replace('/', '-')}.parquet"
    if not p.exists():
        return None
    return pd.read_parquet(p)


def mcap_shares(ticker, d: date, px: pd.DataFrame, shares: pd.DataFrame):
    s = shares[shares.ticker == ticker]
    if s.empty or px is None:
        return np.nan, np.nan, np.nan
    s = s.assign(asof=pd.to_datetime(s["asof"]))
    ts = pd.Timestamp(d)
    s = s.assign(gap=(s["asof"] - ts).abs()).sort_values("gap").iloc[0]
    sfa = px["split_factor_after"]

    def sfa_at(t):
        sub = sfa[sfa.index <= t]
        return float(sub.iloc[-1]) if len(sub) else float(sfa.iloc[0])

    sh = s["shares"] * sfa_at(s["asof"]) / sfa_at(ts)
    sub = px[px.index <= ts]
    if sub.empty:
        return np.nan, np.nan, np.nan
    return sh, sh * float(sub.raw_close.iloc[-1]), s["gap"].days


def build_events() -> pd.DataFrame:
    df = pd.read_parquet(OUT / "classified.parquet")
    shares_p = PX.parent / "shares.parquet"
    shares = pd.read_parquet(shares_p) if shares_p.exists() else pd.DataFrame(columns=["ticker", "asof", "shares"])
    spy = load_px("SPY")
    rows = []
    for _, r in df.iterrows():
        sess, d0, P, E = session_of(r.accepted_et)
        px = load_px(r.ticker)
        rec = dict(adsh=r.adsh, session=sess, d0=d0, P=P, E=E, has_px=px is not None)
        if px is None:
            rows.append(rec)
            continue
        idx = px.index
        try:
            t0, tP = pd.Timestamp(d0), pd.Timestamp(P)
            e4 = pd.Timestamp(cal.add_trading_days(E, 4))
            d05 = pd.Timestamp(cal.add_trading_days(d0, 5))
            d01 = pd.Timestamp(cal.next_trading_day(d0))
        except Exception:
            rows.append(rec)
            continue
        need = [t0, tP, e4, d05, d01]
        if not all(t in idx for t in need) or not all(t in spy.index for t in need):
            rec["has_px"] = False
            rec["px_gap"] = True
            rows.append(rec)
            continue

        def windows(t0, tP, e4, d05, d01, prefix):
            def ar(a_t, a_f, b_t, b_f):
                s = px.loc[b_t, b_f] / px.loc[a_t, a_f] - 1
                m = spy.loc[b_t, b_f] / spy.loc[a_t, a_f] - 1
                return s - m, s

            W = {}
            if sess == "PRE":
                W["gap_ref"] = ar(tP, "close", t0, "open")
                W["oc0"] = ar(t0, "open", t0, "close")
                W["o_d5"] = ar(t0, "open", e4, "close")
            elif sess == "RTH":
                W["oc0"] = ar(t0, "open", t0, "close")
                W["c0_d5"] = ar(t0, "close", d05, "close")
                W["cn"] = ar(t0, "close", d01, "open")
                W["n_d5"] = ar(d01, "open", d05, "close")
            else:
                W["gap"] = ar(tP, "close", t0, "open")
                W["on"] = ar(t0, "open", t0, "close")
                W["n_d5"] = ar(t0, "open", e4, "close")
            for k, (a, raw) in W.items():
                rec[f"{prefix}ar_{k}"] = a
                if not prefix:
                    rec[f"r_{k}"] = raw

        windows(t0, tP, e4, d05, d01, "")
        # placebo: identical windows 20 sessions before the event (same stock)
        try:
            p0 = cal.sessions_before(d0, 20)[0]
            pE = p0 if sess in ("PRE", "AH") else cal.next_trading_day(p0)
            pt = [pd.Timestamp(p0), pd.Timestamp(cal.previous_trading_day(p0)),
                  pd.Timestamp(cal.add_trading_days(pE, 4)), pd.Timestamp(cal.add_trading_days(p0, 5)),
                  pd.Timestamp(cal.next_trading_day(p0))]
            if all(t in idx for t in pt) and all(t in spy.index for t in pt):
                windows(*pt, "pl_")
        except Exception:
            pass
        hist = px[px.index < t0].tail(20)
        rec["raw_close_P"] = float(px.loc[tP, "raw_close"])
        rec["med_dvol20"] = float((hist.close * hist.volume).median()) if len(hist) else np.nan
        sh, mc, age = mcap_shares(r.ticker, d0, px, shares)
        rec.update(shares_out=sh, mcap=mc, shares_age_days=age)
        rows.append(rec)
    ev = pd.DataFrame(rows)
    out = df.merge(ev, on="adsh", how="left")
    out["liquid"] = (out.raw_close_P >= 10) & (out.med_dvol20 >= 5e6)
    out["hs_bps"] = out.med_dvol20.apply(half_spread_bps)
    out["rt_cost"] = 2 * (BASE_BPS + out.hs_bps) / 1e4
    # amount as share of market cap
    pct = out.amount_pct_text.copy()
    pct = pct.where(pct.notna(), out.amount_usd / out.mcap)
    pct = pct.where(pct.notna(), out.amount_shares / out.shares_out)
    out["amount_pct_mcap"] = pct.where((pct > 0) & (pct < 2))
    out["period"] = np.where(pd.to_datetime(out.d0) >= HOLDOUT, "HO", "IS")
    out["year"] = pd.to_datetime(out.d0).dt.year
    # one event per issuer per day-0 (keep earliest acceptance)
    out = out.sort_values("accepted_et").drop_duplicates(["cik", "d0"], keep="first")
    return out


def clustered_t(x: np.ndarray, groups: np.ndarray) -> float:
    n = len(x)
    if n < 3:
        return np.nan
    e = x - x.mean()
    g = pd.Series(e).groupby(groups).sum().values
    G = len(g)
    if G < 2:
        return np.nan
    var = (G / (G - 1)) * np.sum(g**2) / n**2
    return float(x.mean() / np.sqrt(var)) if var > 0 else np.nan


def stats(x: pd.Series, groups: pd.Series) -> dict:
    x = x.astype(float)
    m = x.notna()
    x, groups = x[m].values, groups[m].values
    n = len(x)
    if n == 0:
        return dict(n=0)
    lo, hi = np.nanpercentile(x, [1, 99]) if n >= 20 else (x.min(), x.max())
    return dict(
        n=n,
        mean_bps=x.mean() * 1e4,
        median_bps=np.median(x) * 1e4,
        mean_w1_bps=np.clip(x, lo, hi).mean() * 1e4,
        t_clu=clustered_t(x, groups),
        hit=(x > 0).mean(),
        n_dates=len(set(groups)),
    )


CLASS_SETS = {
    "ANNOUNCE": ["NEW", "INCREASE", "ASR"],
    "NEW": ["NEW"],
    "INCREASE": ["INCREASE"],
    "ASR": ["ASR"],
    "MENTION": ["MENTION"],
    "OTHER": ["OTHER"],
}


def run(ev: pd.DataFrame) -> pd.DataFrame:
    ev = ev[ev.has_px == True].copy()  # noqa: E712
    ann = ev[ev.cls.isin(CLASS_SETS["ANNOUNCE"])]
    terc = ann.amount_pct_mcap.quantile([1 / 3, 2 / 3]).values if ann.amount_pct_mcap.notna().sum() > 30 else None
    filters = {
        "all": lambda d: d,
        "clean": lambda d: d[~d.confounded],
        "confounded": lambda d: d[d.confounded],
        "liquid": lambda d: d[d.liquid],
        "liquid_clean": lambda d: d[d.liquid & ~d.confounded],
    }
    if terc is not None:
        filters["amt_T1"] = lambda d: d[d.amount_pct_mcap <= terc[0]]
        filters["amt_T2"] = lambda d: d[(d.amount_pct_mcap > terc[0]) & (d.amount_pct_mcap <= terc[1])]
        filters["amt_T3"] = lambda d: d[d.amount_pct_mcap > terc[1]]
    filters["placebo_m20"] = lambda d: d  # same events, windows shifted 20 sessions earlier
    filters["placebo_m20_liquid"] = lambda d: d[d.liquid]
    rows = []
    for period in ["IS", "HO"]:
        for cname, cl in CLASS_SETS.items():
            for fname, f in filters.items():
                if fname.startswith("amt_") and cname in ("MENTION", "OTHER"):
                    continue
                if fname.startswith("placebo") and cname not in ("ANNOUNCE", "MENTION"):
                    continue
                for sess, wins in WINDOWS.items():
                    sub = f(ev[(ev.period == period) & ev.cls.isin(cl) & (ev.session == sess)])
                    for w in wins:
                        col = ("pl_" if fname.startswith("placebo") else "") + f"ar_{w}"
                        if col not in sub:
                            continue
                        x = sub[col]
                        g = sub.d0.astype(str)
                        trad = (sess, w) in TRADABLE
                        for cost in (["gross", "net1x", "net2x", "net3x"] if trad else ["gross"]):
                            mult = {"gross": 0, "net1x": 1, "net2x": 2, "net3x": 3}[cost]
                            st = stats(x - mult * sub.rt_cost, g)
                            rows.append(dict(period=period, cls=cname, filter=fname, session=sess,
                                             window=w, tradable=trad, cost=cost, **st))
    res = pd.DataFrame(rows)
    return res


def main() -> None:
    ev = build_events()
    ev.to_parquet(OUT / "events.parquet")
    cols = ["adsh", "cik", "ticker", "display_name", "file_date", "accepted_et", "session", "d0", "items", "cls",
            "headline_buyback", "conf_earnings", "conf_dividend", "conf_ma", "confounded", "is_10b51",
            "amount_usd", "amount_shares", "amount_pct_text", "mcap", "amount_pct_mcap", "liquid",
            "raw_close_P", "med_dvol20", "has_px", "period"]
    smp = ev[cols].rename(columns={"cls": "class"}).copy()
    smp["accepted_et"] = smp.accepted_et.astype(str)
    smp["d0"] = smp.d0.astype(str)
    smp.to_parquet(HERE / "sample.parquet", index=False)
    res = run(ev)
    res.to_csv(OUT / "event_study_full.csv", index=False)
    cfg = res[res.cost.isin(["gross"])][["period", "cls", "filter", "session", "window", "n"]]
    cfg.to_csv(HERE / "configs_tried.csv", index=False)
    print("events", len(ev), "with prices", int((ev.has_px == True).sum()))  # noqa: E712
    print("cells (class x filter x session x window x period):", len(cfg))
    show = res[(res["filter"] == "all") & (res.cls == "ANNOUNCE") & res.cost.isin(["gross", "net1x"])]
    with pd.option_context("display.width", 200, "display.max_rows", 200):
        print(show.round(2).to_string(index=False))


if __name__ == "__main__":
    main()

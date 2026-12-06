"""Red-team checks of the Swedish PDMR study results (EXPLORATORY).

    python scripts/research/eu_mar/redteam_results.py

Reads only the caches written by ``run_study.py`` and the event-level trade
files of ``analyze_study.py``. Prints markdown blocks and writes small
aggregate CSVs to ``results/eu_mar/redteam_*.csv``. Nothing here changes the
pre-registered verdict; every number is exploratory. No personal names.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_study as A  # noqa: E402
import run_study as R  # noqa: E402

from src.research.eu_mar import events_se as E  # noqa: E402
from src.research.eu_mar import fi_se  # noqa: E402
from src.research.eu_mar import prices as P  # noqa: E402
from src.research.eu_mar import study as S  # noqa: E402

OUT = Path("results") / "eu_mar"
SEED = 20261204
EST_WINDOW = 60  # sessions before the publication date for spread estimators
BUCKETS = [">=200M", "50-200M", "10-50M"]
ASSUMED_ONE_WAY = {">=200M": 10.0, "50-200M": 25.0, "10-50M": 50.0}
IDX_DIV_BPS_PER_SESSION = 3.0 / 252 * 100  # ~3 %/yr OMXSPI dividend yield, bps


def md(df: pd.DataFrame) -> str:
    return A.md_table(df.fillna(""))


def bp(x) -> float:
    return round(float(x) * 1e4, 1) if np.isfinite(x) else np.nan


# --- spread estimators ----------------------------------------------------------------
def abdi_ranaldo(h, low, c) -> float:
    """Abdi-Ranaldo (2017) CHL estimator of the effective spread (fraction):
    s^2 = 4 E[(c_t - eta_t)(c_t - eta_t+1)], logs, eta = mid-range; the
    window mean is floored at 0 before the square root."""
    lh, ll, lc = np.log(h), np.log(low), np.log(c)
    eta = (lh + ll) / 2
    s2 = 4 * (lc[:-1] - eta[:-1]) * (lc[:-1] - eta[1:])
    s2 = s2[np.isfinite(s2)]
    if len(s2) < 20:
        return np.nan
    return float(np.sqrt(max(s2.mean(), 0.0)))


def corwin_schultz(h, low, c) -> float:
    """Corwin-Schultz (2012) high-low estimator with the overnight adjustment;
    two-day estimates floored at 0, then averaged (fraction)."""
    h = h.copy()
    low = low.copy()
    out = []
    k = 3 - 2 * np.sqrt(2)
    for t in range(len(h) - 1):
        h1, l1 = h[t + 1], low[t + 1]
        # overnight adjustment (shift day t+1 range to the prior close)
        if l1 > c[t]:
            h1, l1 = h1 - (l1 - c[t]), c[t]
        elif h1 < c[t]:
            h1, l1 = c[t], l1 + (c[t] - h1)
        if not (low[t] > 0 and l1 > 0):
            continue
        beta = np.log(h[t] / low[t]) ** 2 + np.log(h1 / l1) ** 2
        gamma = np.log(max(h[t], h1) / min(low[t], l1)) ** 2
        alpha = (np.sqrt(2 * beta) - np.sqrt(beta)) / k - np.sqrt(gamma / k)
        s = 2 * (np.exp(alpha) - 1) / (1 + np.exp(alpha))
        out.append(max(s, 0.0))
    return float(np.mean(out)) if len(out) >= 20 else np.nan


def spread_estimates(d: pd.DataFrame, pub_date) -> tuple[float, float]:
    w = d.loc[d.index < pd.Timestamp(pub_date)]
    w = w.loc[
        (w["Volume"] > 0)
        & (w["High"] > 0)
        & (w["Low"] > 0)
        & (w["Close"] > 0)
        & (w["High"] >= w["Low"])
    ].iloc[-EST_WINDOW:]
    if len(w) < 30:
        return np.nan, np.nan
    h, lo, c = (w[k].to_numpy(float) for k in ("High", "Low", "Close"))
    return abdi_ranaldo(h, lo, c), corwin_schultz(h, lo, c)


# --- helpers --------------------------------------------------------------------------------
def summ(df: pd.DataFrame, col: str, label: str) -> dict:
    x = df[col].to_numpy(float)
    m = np.isfinite(x)
    x = x[m]
    if len(x) < 2:
        return {"set": label, "N": len(x)}
    g = S.week_groups(df.loc[m, "entry_date"])
    ct = S.clustered_t(x, g)
    lo, hi = S.block_bootstrap_ci(x, g, n_boot=4000, seed=SEED)
    return {
        "set": label,
        "N": len(x),
        "mean_bps": bp(x.mean()),
        "ci_lo": bp(lo),
        "ci_hi": bp(hi),
        "p_one_sided": round(ct["p"], 3),
        "hit": round(float((x > 0).mean()), 3),
    }


def load_trades() -> dict[str, pd.DataFrame]:
    out = {}
    for k in ("P1", "P2", "P3"):
        t = pd.read_parquet(R.DATA / "study" / f"trades_{k}.parquet")
        t["published_at"] = pd.to_datetime(t["published_at"]).dt.tz_convert(E.TZ)
        out[k] = t
    return out


def hold_sessions(t: pd.DataFrame, ses: E.Sessions) -> np.ndarray:
    a = ses.dates.get_indexer(pd.DatetimeIndex(t["entry_date"]))
    b = ses.dates.get_indexer(pd.DatetimeIndex(t["exit_date"]))
    return b - a + 1


def fetch_1m(symbol: str, cache_dir: Path) -> pd.DataFrame:
    """yfinance 1-minute bars for the last ~29 days in 7-day chunks, cached."""
    import time

    import yfinance as yf

    cache_dir.mkdir(parents=True, exist_ok=True)
    p = cache_dir / f"{P._cache_name(symbol)}.parquet"
    if p.exists():
        return pd.read_parquet(p)
    end = pd.Timestamp.now(tz="UTC").normalize() + pd.Timedelta(days=1)
    parts = []
    for k in range(4):
        e = end - pd.Timedelta(days=7 * k)
        s = e - pd.Timedelta(days=7)
        time.sleep(1.1)
        try:
            df = yf.Ticker(symbol).history(
                start=s.date(), end=e.date(), interval="1m", auto_adjust=False
            )
        except Exception:  # yfinance raises assorted types
            df = pd.DataFrame()
        if df is not None and not df.empty:
            parts.append(df)
    out = pd.concat(parts).sort_index() if parts else pd.DataFrame()
    out = out[~out.index.duplicated()]
    out.to_parquet(p)
    return out


# --- main ---------------------------------------------------------------------------------------
def main() -> None:  # noqa: C901 - linear report script
    pd.set_option("display.width", 200)
    ses = E.Sessions.xsto()
    bars = A.Bars()
    tr = load_trades()
    smap = json.loads(R.MAP_FILE.read_text(encoding="utf-8"))
    idx = P.prepare_daily(
        pd.read_parquet(R.DAILY_DIR / f"{P._cache_name(R.INDEX)}.parquet")
    )
    csv: dict[str, pd.DataFrame] = {}

    # ------------------------------------------------------------------ 1. costs
    print("\n## 1. Cost realism\n")
    for k, t in tr.items():
        ar, cs = [], []
        for e in t.itertuples():
            a, c = spread_estimates(bars.daily(e.symbol), e.pub_date)
            ar.append(a)
            cs.append(c)
        t["ar"] = ar
        t["cs"] = cs
    allt = pd.concat([t.assign(P=k) for k, t in tr.items()], ignore_index=True)
    ev_u = allt.drop_duplicates(["isin", "published_at"])
    rows = []
    for b in BUCKETS:
        g = ev_u.loc[ev_u["bucket"] == b]
        rows.append(
            {
                "bucket": b,
                "events": len(g),
                "AR full spread median": bp(g["ar"].median()),
                "AR mean": bp(g["ar"].mean()),
                "AR share = 0": round(float((g["ar"] == 0).mean()), 2),
                "CS full spread median": bp(g["cs"].median()),
                "CS mean": bp(g["cs"].mean()),
                "implied one-way (AR/2, median)": bp(g["ar"].median() / 2),
                "implied one-way (CS/2, median)": bp(g["cs"].median() / 2),
                "assumed one-way spread": ASSUMED_ONE_WAY[b],
            }
        )
    cost_tab = pd.DataFrame(rows)
    csv["redteam_spread_estimates"] = cost_tab
    print(md(cost_tab))
    seg = []
    for (b, sgm), g in ev_u.groupby(["bucket", "segment"]):
        seg.append(
            {
                "bucket": b,
                "segment": sgm,
                "N": len(g),
                "AR median": bp(g["ar"].median()),
                "CS median": bp(g["cs"].median()),
            }
        )
    print("\nby insider-row venue segment:\n")
    print(md(pd.DataFrame(seg)))

    # scenarios: one-way spread component per trade
    med_ar = ev_u.groupby("bucket")["ar"].median()
    med_cs = ev_u.groupby("bucket")["cs"].median()
    mean_ar = ev_u.groupby("bucket")["ar"].mean()
    # half of the public quoted spreads (Nasdaq Nordic, Jan 2022: large 9.1 bps,
    # small 84.3 bps); the middle bucket is an interpolation, the 10-50M bucket
    # is taken as more liquid than the average small cap
    public_half = pd.Series({">=200M": 5.0, "50-200M": 15.0, "10-50M": 30.0}) / 1e4
    hold = {k: hold_sessions(t, ses) for k, t in tr.items()}
    scen_rows = []
    for k, t in tr.items():
        p3 = k == "P3"
        g = t["gross_ex"].to_numpy(float)
        comm = 2 * S.COMMISSION_BPS / 1e4
        one_ar = t["bucket"].map(med_ar).to_numpy(float) / 2
        one_cs = t["bucket"].map(med_cs).to_numpy(float) / 2
        one_arm = t["bucket"].map(mean_ar).to_numpy(float) / 2
        one_pub = t["bucket"].map(public_half).to_numpy(float)
        one_ar_ev = np.nan_to_num(t["ar"].to_numpy(float), nan=np.nanmedian(one_ar * 2))
        one_ar_ev = one_ar_ev / 2
        entry_mult = S.P3_ENTRY_SPREAD_MULT if p3 else 1.0
        divc = hold[k] * IDX_DIV_BPS_PER_SESSION / 1e4
        scen = {
            "pre-registered (10/25/50 one-way)": g - t["cost"].to_numpy(float),
            "commission + AR/2 per bucket": g - comm - one_ar * (entry_mult + 1),
            "commission + CS/2 per bucket": g - comm - one_cs * (entry_mult + 1),
            "commission + AR/2 bucket mean": g - comm - one_arm * (entry_mult + 1),
            "commission + public half-spread 5/15/30": (
                g - comm - one_pub * (entry_mult + 1)
            ),
            "public half-spread 5/15/30, TR-index proxy": (
                g - comm - one_pub * (entry_mult + 1) - divc
            ),
            "commission + AR/2 per event": g - comm - one_ar_ev * (entry_mult + 1),
            # auctions: P1 open + close auction, P2 close + close auction; P3 pays
            # AR/2 x1.5 on its continuous entry, close auction exit
            "auction legs at commission only": (
                g - comm - (one_ar * entry_mult if p3 else 0.0)
            ),
            "commission + AR/2, TR-index proxy": (
                g - comm - one_ar * (entry_mult + 1) - divc
            ),
        }
        for name, v in scen.items():
            rows_df = t.assign(x=v)
            r = summ(rows_df, "x", f"{k} | {name}")
            r["mean_rt_cost_bps"] = bp(np.nanmean(g - v))
            scen_rows.append(r)
    scen_df = pd.DataFrame(scen_rows)
    csv["redteam_cost_scenarios"] = scen_df
    print("\nexploratory nets:\n")
    print(md(scen_df))
    # bucket-level under AR
    brow = []
    for k in ("P1", "P2"):
        t = tr[k]
        v = (
            t["gross_ex"]
            - 2 * S.COMMISSION_BPS / 1e4
            - t["bucket"].map(med_ar).astype(float)
        )
        for b in BUCKETS:
            m = t["bucket"] == b
            brow.append(summ(t.loc[m].assign(x=v[m]), "x", f"{k} {b} AR costs"))
    print("\nby bucket, commission + AR/2 costs:\n")
    print(md(pd.DataFrame(brow)))
    csv["redteam_cost_by_bucket"] = pd.DataFrame(brow)

    # ------------------------------------------------------------------ 2. timing
    print("\n## 2. Signal timing\n")
    p1 = tr["P1"]
    loc = p1["published_at"]
    eidx = p1["entry_idx"].to_numpy(int)
    opens = ses.opens[eidx]
    mins_before_open = (opens - pd.DatetimeIndex(loc)).total_seconds() / 60
    same_day = pd.DatetimeIndex(loc).tz_localize(None).normalize() == ses.dates[eidx]
    tb = pd.cut(
        np.where(same_day, mins_before_open, np.inf),
        [0, 5, 15, 60, 24 * 60, np.inf],
        right=True,
        labels=["0-5 min", "5-15", "15-60", "1-24h same day", "earlier day"],
    )
    p1["pre_open_bucket"] = tb
    trow = [
        summ(g, "net_ex", f"P1 pub {b} before T1 open")
        for b, g in p1.groupby("pre_open_bucket", observed=True)
    ]
    print(md(pd.DataFrame(trow)))
    lt = p1.loc[~(same_day & (mins_before_open <= 5))]
    print("\nP1 without pubs <= 5 min before the open:")
    print(md(pd.DataFrame([summ(lt, "net_ex", "P1 excl. <=5 min")])))
    # half days
    early = ses.closes.tz_convert(E.TZ).hour < 17
    print(f"\nXSTO sessions with early close (2016-2026): {int(early.sum())}")
    ev_all, _, _ = R.qualifying_events()
    pos = ses.dates.get_indexer(ev_all["pub_date"])
    on_half = (pos >= 0) & np.where(pos >= 0, early[np.maximum(pos, 0)], False)
    hd = ev_all.loc[on_half]
    print(
        "qualifying events published on half days:",
        len(hd),
        hd["timing"].value_counts().to_dict(),
        "latest intraday local time:",
        (
            hd.loc[hd["timing"] == "intraday", "published_at"]
            .dt.strftime("%H:%M")
            .max()
            if len(hd)
            else None
        ),
    )
    p2 = tr["P2"]
    close_t = ses.closes[p2["t0"].to_numpy(int)]
    mins_to_close = (
        close_t - pd.DatetimeIndex(p2["published_at"])
    ).total_seconds() / 60
    print(
        "P2 minutes from publication to the close: min",
        round(float(mins_to_close.min()), 1),
        "| share < 30 min",
        round(float((mins_to_close < 30).mean()), 3),
    )
    print(
        md(
            pd.DataFrame(
                [
                    summ(
                        p2.loc[mins_to_close < 30],
                        "net_ex",
                        "P2 pub < 30 min before close",
                    )
                ]
            )
        )
    )
    p3 = tr["P3"]
    print(
        "P3 entry minutes after pub: min",
        round(float(p3["entry_minutes_after_pub"].min()), 1),
        "median",
        round(float(p3["entry_minutes_after_pub"].median()), 1),
    )
    # 60m bar grid by DST regime
    hrs = []
    for f in sorted(R.H60_DIR.glob("*.parquet"))[:400]:
        h = P.prepare_intraday(pd.read_parquet(f))
        if h.empty:
            continue
        hrs.append(
            pd.DataFrame(
                {
                    "hour": h.index.hour,
                    "minute": h.index.minute,
                    "dst": [bool(x.dst()) for x in h.index],
                }
            )
        )
    hrs = pd.concat(hrs)
    grid = hrs.groupby(["dst", "hour"]).size().unstack(0).fillna(0).astype(int)
    print("\n60m bar start hours (local) by DST flag:\n")
    print(grid.to_string())
    print("non-zero minutes:", int((hrs["minute"] != 0).sum()))

    # ------------------------------------------------------------------ 3. survivorship
    print("\n## 3. Survivorship / mapping\n")
    ev = ev_all.loc[ev_all["cooldown_keep"]].copy()
    ev = A.prepare_events(ev, ses, bars, smap)
    ev["status"] = np.select(
        [ev["priced"], ev["mapped"]], ["priced", "mapped_unpriced"], "unmapped"
    )
    ev["reason"] = ev["isin"].map(lambda i: smap.get(i, {}).get("reason"))
    surv = (
        ev.groupby("status")
        .agg(
            events=("isin", "size"),
            isins=("isin", "nunique"),
            share_main=("segment", lambda s: float((s == "main").mean())),
            share_first_north=("segment", lambda s: float((s == "first_north").mean())),
            share_ooh=("timing", lambda s: float((s == "ooh").mean())),
            median_value_ksek=("value", lambda s: float(s.median() / 1e3)),
            share_value_ge_1M=("value", lambda s: float((s >= 1e6).mean())),
            median_year=("year", "median"),
        )
        .round(3)
        .reset_index()
    )
    print(md(surv))
    mu = ev.loc[ev["status"] == "mapped_unpriced"]
    print("\nmapped-unpriced by reason:", mu["reason"].value_counts().to_dict())
    print("by half:", mu["half"].value_counts().to_dict())
    vr = (
        mu["venue"]
        .fillna("")
        .str.upper()
        .str.extract(
            r"^(NASDAQ STOCKHOLM|FIRST NORTH|SPOTLIGHT|NGM|NORDIC SME|[A-Z]+)"
        )[0]
        .value_counts()
        .head(8)
    )
    print("venue labels:", vr.to_dict())
    csv["redteam_survivorship"] = surv
    priced = ev.loc[ev["priced"]]
    pass_rate = len(tr["P1"]) + len(tr["P2"])
    pass_rate = pass_rate / len(priced)
    brow = []
    for k, tim in (("P1", "ooh"), ("P2", "intraday")):
        n_miss = int(((ev["status"] != "priced") & (ev["timing"] == tim)).sum())
        k_exp = n_miss * pass_rate
        n = len(tr[k])
        m = tr[k]["net_ex"].mean()
        need = (0.0030 * (n + k_exp) - n * m) / k_exp
        brow.append(
            {
                "P": k,
                "N traded": n,
                "net mean bps": bp(m),
                "unpriced events (same timing)": n_miss,
                "expected in universe (x pass rate)": round(k_exp, 0),
                "mean net they would need for pooled +30 bps": bp(need),
            }
        )
    print(f"\npass rate priced -> traded: {pass_rate:.3f}\n")
    print(md(pd.DataFrame(brow)))
    csv["redteam_survivorship_bound"] = pd.DataFrame(brow)

    # VWAP vs trade-day range, all traded events
    reg = pd.read_parquet(R.PARQUET)
    pit = fi_se.point_in_time(reg)
    rows_q, _ = E.filter_rows(pit)
    rows_q = rows_q.assign(
        published_at=rows_q["published_at"].dt.tz_convert(E.TZ),
        trade_date=pd.to_datetime(rows_q["trade_date"]).dt.tz_localize(None),
    )
    td = rows_q.groupby(["isin", "published_at"]).agg(
        td_min=("trade_date", "min"),
        td_max=("trade_date", "max"),
        inst_names=("instrument_name", lambda s: "|".join(sorted(set(map(str, s))))),
        inst_types=("instrument_type", lambda s: "|".join(sorted(set(map(str, s))))),
    )
    tev = pd.concat(
        [tr["P1"].assign(P="P1"), tr["P2"].assign(P="P2")], ignore_index=True
    ).join(td, on=["isin", "published_at"])
    inr, lag = [], []
    for e in tev.itertuples():
        d = bars.daily(e.symbol)
        if pd.isna(e.td_min):
            inr.append(np.nan)
            lag.append(np.nan)
            continue
        w = d.loc[(d.index >= e.td_min.normalize()) & (d.index <= e.td_max.normalize())]
        w = w.loc[w["Volume"] > 0]
        if w.empty:
            inr.append(np.nan)
        else:
            f = (w["raw_close"] / w["Close"]).to_numpy(float)
            lo = float(np.nanmin(w["Low"].to_numpy(float) * f))
            hi = float(np.nanmax(w["High"].to_numpy(float) * f))
            inr.append(lo * 0.98 <= e.vwap <= hi * 1.02)
        lag.append((e.pub_date - e.td_max.normalize()).days)
    tev["vwap_in_range"] = inr
    tev["pub_lag_days"] = lag
    vr_tab = (
        tev.groupby("map_source")["vwap_in_range"]
        .agg(["size", "mean"])
        .round(3)
        .reset_index()
    )
    print("\ninsider VWAP within [Low, High] of the trade date(s) (+-2 %):\n")
    print(md(vr_tab))
    print(
        md(
            pd.DataFrame(
                [
                    summ(
                        tev.loc[tev["vwap_in_range"].eq(True)],
                        "net_ex",
                        "P1+P2 VWAP in range",
                    ),
                    summ(
                        tev.loc[tev["vwap_in_range"].eq(False)],
                        "net_ex",
                        "P1+P2 VWAP outside range",
                    ),
                ]
            )
        )
    )
    print(
        "pub lag (calendar days after last trade date): median",
        tev["pub_lag_days"].median(),
        "p90",
        tev["pub_lag_days"].quantile(0.9),
    )
    rng = np.random.default_rng(SEED)
    pick = tev.iloc[rng.choice(len(tev), 10, replace=False)]
    sc = []
    for e in pick.itertuples():
        meta = P.bars_meta(e.symbol, R.DAILY_DIR)
        sc.append(
            {
                "P": e.P,
                "symbol": e.symbol,
                "route": e.map_source,
                "yahoo name": meta.get("longName") or meta.get("shortName"),
                "name score vs FI issuer": round(
                    max(
                        P.name_score(i, meta.get("longName"))
                        for i in reg.loc[reg["isin"] == e.isin, "issuer"].unique()
                    ),
                    2,
                ),
                "VWAP in day range": e.vwap_in_range,
                "currency": meta.get("currency"),
            }
        )
    print("\nspot check (10 random P1/P2 trades):\n")
    print(md(pd.DataFrame(sc)))
    csv["redteam_spotcheck"] = pd.DataFrame(sc)

    # ------------------------------------------------------------------ 4. currency
    print("\n## 4. Currency\n")
    m_pre = (
        (pit["nature"] == "BUY")
        & pit["is_share"]
        & ~pit["share_program_linked"]
        & E.is_trading_venue(pit["venue"])
        & (pit["is_ceo"] | pit["is_cfo"])
    )
    cur = pit.loc[m_pre, "currency"].fillna("NA").str.upper().value_counts()
    print("CEO/CFO share buys on venues by currency (rows):", cur.to_dict())
    syms = pd.concat(tr.values())["symbol"].unique()
    ccy = pd.Series({s: P.bars_meta(s, R.DAILY_DIR).get("currency") for s in syms})
    print("traded symbols by Yahoo currency:", ccy.value_counts(dropna=False).to_dict())
    nonsek = pit.loc[m_pre & (pit["currency"].fillna("").str.upper() != "SEK")]
    print(
        "non-SEK rows: venues",
        nonsek["venue"].fillna("").str[:30].value_counts().head(6).to_dict(),
    )
    eur_sto = nonsek.loc[
        nonsek["venue"]
        .fillna("")
        .str.upper()
        .str.startswith(("NASDAQ STOCKHOLM", "FIRST NORTH"))
    ]
    print(
        "non-SEK rows on Stockholm venues: ISIN country",
        eur_sto["isin"].str[:2].value_counts().head(6).to_dict(),
        "| distinct ISINs",
        eur_sto["isin"].nunique(),
        "| rows with value >= 100k",
        int((eur_sto["volume"] * eur_sto["price"] >= 1e4).sum()),
        "| top issuers",
        eur_sto["issuer"].value_counts().head(5).to_dict(),
    )

    # ------------------------------------------------------------------ 5. corporate actions
    print("\n## 5. Corporate actions\n")
    bad_name = re.compile(
        r"(?<![a-zåäö])(?:bta|btu|tr|ir|interim\w*|teckningsr\w*|betald\s+tecknad"
        r"|uniträtt|rätt\w*|rights?)(?![a-zåäö])",
        re.I,
    )
    flag = tev["inst_names"].fillna("").str.contains(bad_name)
    print(
        "traded P1/P2 events whose instrument name looks like a right/BTA/interim:",
        int(flag.sum()),
        tev.loc[flag, ["symbol", "inst_names", "inst_types"]]
        .head(10)
        .to_dict("records"),
    )
    print(
        "instrument types of traded events:",
        tev["inst_types"].value_counts().head(8).to_dict(),
    )
    allp = pd.concat([t.assign(P=k) for k, t in tr.items()], ignore_index=True)
    ca = []
    subs = pit.loc[pit["nature"] == "SUBSCRIPTION", ["isin", "published_at"]]
    subs = subs.assign(
        d=subs["published_at"].dt.tz_convert(E.TZ).dt.tz_localize(None).dt.normalize()
    )
    for e in allp.itertuples():
        d = bars.daily(e.symbol)
        w = d.loc[
            (d.index > pd.Timestamp(e.entry_date) - pd.Timedelta(days=1))
            & (d.index <= e.exit_date)
        ]
        prev = d["Close"].shift(1).reindex(w.index)
        gap = (w["Open"] / prev - 1).fillna(0.0)
        div = float(w.get("Dividends", pd.Series(0.0)).fillna(0).gt(0).any())
        spl = float(w.get("Stock Splits", pd.Series(0.0)).fillna(0).ne(0).any())
        s_near = subs.loc[
            (subs["isin"] == e.isin)
            & (subs["d"] >= pd.Timestamp(e.entry_date) - pd.Timedelta(days=60))
            & (subs["d"] <= pd.Timestamp(e.exit_date) + pd.Timedelta(days=60))
        ]
        ca.append(
            {
                "P": e.P,
                "div_in_hold": div,
                "split_in_hold": spl,
                "big_gap_down": float(gap.min() < -0.15) if len(gap) else 0.0,
                "subscription_rows_pm60d": len(s_near) > 0,
                "net_ex": e.net_ex,
                "gross_ex": e.gross_ex,
                "symbol": e.symbol,
                "entry_date": e.entry_date,
            }
        )
    ca = pd.DataFrame(ca)
    cat = ca.groupby("P")[
        ["div_in_hold", "split_in_hold", "big_gap_down", "subscription_rows_pm60d"]
    ].agg(["sum"])
    print(cat.to_string())
    for col in ("div_in_hold", "big_gap_down", "subscription_rows_pm60d"):
        print(
            md(
                pd.DataFrame(
                    [
                        summ(
                            ca.loc[ca[col].astype(bool) & (ca["P"] == k)],
                            "gross_ex",
                            f"{k} {col} gross",
                        )
                        for k in ("P1", "P2")
                    ]
                    + [
                        summ(
                            ca.loc[~ca[col].astype(bool) & (ca["P"] == k)],
                            "net_ex",
                            f"{k} not {col} net",
                        )
                        for k in ("P1", "P2")
                    ]
                )
            )
        )
    print("spot check gap-down / subscription trades:")
    print(
        ca.loc[ca["big_gap_down"].astype(bool) | ca["split_in_hold"].astype(bool)]
        .head(10)
        .to_string()
    )
    # price-guard drops and guard ratio inside the band
    uni = ev.loc[ev["universe"]]
    gd = uni.loc[~uni["guard_price"]]
    ratio = gd["last_raw_close"] / gd["vwap"]
    print(
        "\nprice-guard drops:",
        len(gd),
        "ratio quantiles",
        ratio.quantile([0.1, 0.5, 0.9]).round(2).to_dict(),
    )
    tev["ratio"] = tev["last_raw_close"] / tev["vwap"]
    rb = pd.cut(tev["ratio"], [0.5, 0.9, 1.1, 1.25, 2.0], include_lowest=True)
    print(
        md(
            pd.DataFrame(
                [
                    summ(g, "net_ex", f"close/VWAP {b}")
                    for b, g in tev.groupby(rb, observed=True)
                ]
            )
        )
    )

    # ------------------------------------------------------------------ 6. benchmark
    print("\n## 6. Benchmark\n")
    syms_all = sorted({v["symbol"] for v in smap.values() if v.get("symbol")})
    T = len(ses)
    o_m = np.full((len(syms_all), T), np.nan)
    c_m = np.full((len(syms_all), T), np.nan)
    u_m = np.zeros((len(syms_all), T), bool)
    bk_m = np.full((len(syms_all), T), "", dtype=object)
    for i, s in enumerate(syms_all):
        d = bars.daily(s)
        if d.empty:
            continue
        a = d.reindex(ses.dates)
        o_m[i] = a["adj_open"].to_numpy(float)
        c_m[i] = a["Adj Close"].to_numpy(float)
        turn = (a["Close"] * a["Volume"]).fillna(0.0)
        med = turn.rolling(20, min_periods=15).median().shift(1)
        lrc = a["raw_close"].ffill().shift(1)
        u_m[i] = ((med >= 10e6) & (lrc >= 2.0)).to_numpy()
        bk_m[i] = med.map(S.cost_bucket).to_numpy()
    sym_pos = {s: i for i, s in enumerate(syms_all)}

    def bench(j: int, x: int, kind: str, own: str, bucket: str | None):
        p0 = o_m[:, j] if kind == "open" else c_m[:, j]
        r = c_m[:, x] / p0 - 1
        m = u_m[:, j] & np.isfinite(r)
        if bucket:
            m &= bk_m[:, j] == bucket
        if own in sym_pos:
            m[sym_pos[own]] = False
        r = r[m]
        if len(r) < 10:
            return np.nan, np.nan, 0
        r = np.clip(r, -0.5, 0.5)
        return float(r.mean()), float(np.median(r)), len(r)

    brows = []
    for k, kind in (("P1", "open"), ("P2", "close")):
        t = tr[k]
        j0 = ses.dates.get_indexer(pd.DatetimeIndex(t["entry_date"]))
        x0 = ses.dates.get_indexer(pd.DatetimeIndex(t["exit_date"]))
        bm, bmed, bb = [], [], []
        for j, x, s, b in zip(j0, x0, t["symbol"], t["bucket"]):
            mm, md_, _ = bench(j, x, kind, s, None)
            bm.append(mm)
            bmed.append(md_)
            bb.append(bench(j, x, kind, s, b)[0])
        t["ew_univ"] = bm
        t["med_univ"] = bmed
        t["ew_bucket"] = bb
        t["raw_gross"] = t["ret"]
        t["ex_ew"] = t["ret"] - t["ew_univ"]
        t["ex_med"] = t["ret"] - t["med_univ"]
        t["ex_bucket"] = t["ret"] - t["ew_bucket"]
        for col, lab in (
            ("raw_gross", "raw stock return (gross)"),
            ("gross_ex", "excess vs ^OMXSPI (gross, as reported)"),
            ("ex_ew", "excess vs EW universe mean (gross)"),
            ("ex_med", "excess vs universe median (gross)"),
            ("ex_bucket", "excess vs EW same-turnover-bucket (gross)"),
        ):
            brows.append(summ(t, col, f"{k} {lab}"))
        t["idx_minus_ew"] = t["idx_ret"] - t["ew_univ"]
        brows.append(summ(t, "idx_minus_ew", f"{k} ^OMXSPI minus EW universe"))
    bdf = pd.DataFrame(brows)
    print(md(bdf))
    csv["redteam_benchmark"] = bdf

    # ------------------------------------------------------------------ 7. reaction timing
    print("\n## 7. Reaction timing\n")
    p1 = tr["P1"]
    loc = pd.DatetimeIndex(p1["published_at"])
    pdate = loc.tz_localize(None).normalize()
    is_ses = ses.dates.get_indexer(pdate) >= 0
    hr = loc.hour + loc.minute / 60
    cls = np.select(
        [
            is_ses & (hr >= 17.33) & (hr < 22),
            is_ses & (hr >= 22),
            is_ses & (hr < 9),
            is_ses,
        ],
        [
            "trading day 17:20-22:00",
            "trading day after 22:00",
            "pre-open same day",
            "other",
        ],
        "non-trading day",
    )
    p1["pub_class"] = cls
    gaps = []
    for e in p1.itertuples():
        a = A.aligned(bars.daily(e.symbol), ses)
        j = e.entry_idx
        pc, op, c1 = a["close_adj"][j - 1], a["open_adj"][j], a["close_adj"][j]
        ip, io, ic = idx["Close"].reindex(ses.dates).to_numpy(float)[[j - 1, j, j]]
        io = idx["Open"].reindex(ses.dates).to_numpy(float)[j]
        gaps.append(
            {
                "gap_ex": (op / pc - 1) - (io / ip - 1),
                "day1_ex": (c1 / op - 1) - (ic / io - 1),
            }
        )
    p1 = p1.join(pd.DataFrame(gaps, index=p1.index))
    rt = (
        p1.groupby("pub_class")
        .agg(
            N=("net_ex", "size"),
            gap_excess_bps=("gap_ex", lambda s: bp(s.mean())),
            T1_open_to_close_excess_bps=("day1_ex", lambda s: bp(s.mean())),
            P1_gross_bps=("gross_ex", lambda s: bp(s.mean())),
            P1_net_bps=("net_ex", lambda s: bp(s.mean())),
            share_ge_200M=("bucket", lambda s: round(float((s == ">=200M").mean()), 2)),
        )
        .reset_index()
    )
    print(md(rt))
    csv["redteam_reaction_ooh"] = rt
    # gap capture bound for evening pubs in the >= 200M bucket
    ev_g = p1.loc[(p1["pub_class"] == "trading day 17:20-22:00")]
    print(
        "evening pubs (17:20-22:00): N",
        len(ev_g),
        "| gap+P1 gross (close->T1+4) excess bps",
        bp((ev_g["gap_ex"] + ev_g["gross_ex"]).mean()),
        "| >=200M N",
        int((ev_g["bucket"] == ">=200M").sum()),
        "gap ex bps",
        bp(ev_g.loc[ev_g["bucket"] == ">=200M", "gap_ex"].mean()),
    )
    # intraday: pub-hour bar open -> P3 entry
    p3 = tr["P3"]
    pre, pc_to_bar, mins_in = [], [], []
    for e in p3.itertuples():
        h = bars.h60(e.symbol)
        pb = h.loc[h.index <= e.published_at]
        pb = pb.loc[pb.index.normalize() == e.published_at.normalize()]
        if pb.empty:
            pre.append(np.nan)
            pc_to_bar.append(np.nan)
            mins_in.append(np.nan)
            continue
        bo = float(pb["Open"].iat[-1])
        pre.append(e.entry_px / bo - 1)
        d = bars.daily(e.symbol)
        prev = d.loc[d.index < e.pub_date, "Close"].dropna()
        pc_to_bar.append(bo / float(prev.iat[-1]) - 1 if len(prev) else np.nan)
        mins_in.append((e.published_at - pb.index[-1]).total_seconds() / 60)
    p3["pubbar_to_entry"] = pre
    p3["prevclose_to_pubbar"] = pc_to_bar
    p3["mins_into_bar"] = mins_in
    early_in_bar = p3["mins_into_bar"] <= 15
    print(
        md(
            pd.DataFrame(
                [
                    summ(
                        p3, "prevclose_to_pubbar", "P3 prior close -> pub-hour bar open"
                    ),
                    summ(p3, "pubbar_to_entry", "P3 pub-hour bar open -> entry (raw)"),
                    summ(
                        p3.loc[early_in_bar],
                        "pubbar_to_entry",
                        "  same, pub <= 15 min after bar start",
                    ),
                    summ(
                        p3.loc[~early_in_bar],
                        "pubbar_to_entry",
                        "  same, pub > 15 min after bar start",
                    ),
                    summ(p3, "gross_ex", "P3 entry -> T0+5 (gross excess)"),
                ]
            )
        )
    )
    # Yahoo rights-issue handling: fractional split factors in the cache
    frac = 0
    nsplit = 0
    for f in R.DAILY_DIR.glob("*.parquet"):
        d = pd.read_parquet(f, columns=None)
        if "Stock Splits" not in d:
            continue
        s = d["Stock Splits"].fillna(0)
        s = s[s > 0]
        nsplit += len(s)
        frac += int(
            (
                (np.abs(s - s.round()) > 1e-6)
                & (np.abs(1 / s - (1 / s).round()) > 1e-6)
            ).sum()
        )
    print(
        f"\nsplit events in cache: {nsplit}, fractional (rights-type) factors: {frac}"
    )

    # 1-minute bars around the most recent intraday publications (yfinance
    # serves 1m bars for the last ~30 days only)
    m1_dir = R.DATA / "redteam_rt" / "1m"
    recent = tr["P2"].loc[
        tr["P2"]["published_at"] >= pd.Timestamp("2026-11-05", tz=E.TZ)
    ]
    mrows = []
    for e in recent.itertuples():
        h = fetch_1m(e.symbol, m1_dir)
        if h is None or h.empty:
            continue
        h = P.prepare_intraday(h)
        day = h.loc[h.index.normalize() == e.published_at.normalize()]
        before = day.loc[day.index <= e.published_at - pd.Timedelta(minutes=1)]
        if before.empty:
            continue
        p0 = float(before["Close"].iat[-1])
        rec = {"symbol": e.symbol, "pub": e.published_at}
        for lag in (1, 5, 15, 60):
            after = day.loc[day.index >= e.published_at + pd.Timedelta(minutes=lag)]
            rec[f"+{lag}m"] = (
                float(after["Open"].iat[0]) / p0 - 1 if len(after) else np.nan
            )
        rec["close"] = float(day["Close"].iat[-1]) / p0 - 1
        mrows.append(rec)
    if mrows:
        mr = pd.DataFrame(mrows)
        cols = ["+1m", "+5m", "+15m", "+60m", "close"]
        print(
            f"\n1m bars, last ~30 days, P2 events with data: N = {len(mr)}; mean "
            "raw return from the last 1m close >= 1 min before publication (bps):"
        )
        print(
            md(
                pd.DataFrame(
                    {
                        "to": cols,
                        "mean_bps": [bp(mr[c].mean()) for c in cols],
                        "median_bps": [bp(mr[c].median()) for c in cols],
                        "share>0": [round(float((mr[c] > 0).mean()), 2) for c in cols],
                    }
                )
            )
        )
        csv["redteam_1m_reaction"] = pd.DataFrame(
            {"to": cols, "mean_bps": [bp(mr[c].mean()) for c in cols], "N": len(mr)}
        )

    OUT.mkdir(parents=True, exist_ok=True)
    for name, df in csv.items():
        df.to_csv(OUT / f"{name}.csv", index=False)


if __name__ == "__main__":
    main()

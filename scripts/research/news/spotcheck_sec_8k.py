"""Timestamp spot-check: does the 8-K acceptance stamp lead the price?

Samples RTH (09:45-15:30 ET) 8-Ks of liquid issuers 2018-2026: Item 2.02
(earnings) and a control group of non-2.02 filings (5.02, 8.01, 7.01, 1.01).
Fetches 1-min SIP raw bars (stock + SPY, 04:00-20:00 ET of the filing day; cached
under ``news_dir()/bars_minute/``) and measures, around acceptance t:

* where the largest 30-min |move| in [t-60, t+60] sits (before / straddling /
  after the acceptance minute);
* median |log return| over [t-30, t) vs [t, t+30);
* mean |abnormal 1-min return| (stock - SPY) per minute -60..+60.

Issuers: the CIK -> ticker map comes from the events table (event_cik.parquet:
ticker of the nearest liquid event of the same issuer, within 365 days);
``company_tickers.json`` (current tickers only) is used when no event maps the
CIK and flagged ``ticker_src=company_tickers``. A uniform liquidity screen on the
fetched bars (window $-volume) applies to both.

Writes ``results/news/sec8k_spotcheck_summary.csv`` and
``results/news/sec8k_spotcheck_minute.csv`` in the repo.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from src.research.bars import AlpacaBars  # noqa: E402
from src.research.news.paths import data_root, load_env, news_dir  # noqa: E402

ET = "America/New_York"
CONTROL_ITEMS = {"5.02", "8.01", "7.01", "1.01"}
MIN_WINDOW_DOLLAR_VOL = 2e6  # $ traded in [t-60, t+60]
# uniform-position null for the max-30-min window: ends e in [-31, 60] ->
# 31 pre / 29 straddle / 32 post positions out of 92
NULL_SHARES = "0.337/0.315/0.348"


def sample_filings(n_per_group: int, seed: int) -> pd.DataFrame:
    sd = news_dir() / "sec8k"
    k8 = pd.read_parquet(sd / "sec8k.parquet")
    emap = pd.read_parquet(sd / "event_cik.parquet").dropna(subset=["cik"])
    events = pd.read_parquet(data_root() / "research" / "events.parquet")
    ev = events[events["liquid"]].merge(emap[["accession", "cik"]], on="accession")
    ev = ev[["cik", "ticker", "acceptance_dt"]].sort_values("acceptance_dt")

    k8 = k8[(k8["form"] == "8-K")].copy()
    t = k8["acceptance_dt"]
    mins = t.dt.hour * 60 + t.dt.minute
    k8 = k8[
        (t.dt.year >= 2018)
        & (mins >= 9 * 60 + 45)
        & (mins <= 15 * 60 + 30)
        & (t.dt.dayofweek < 5)
    ]
    # nearest liquid event of the same issuer within 365 days -> ticker
    k8 = k8.sort_values("acceptance_dt")
    k8["cik"] = k8["cik"].astype("int64")
    ev["cik"] = ev["cik"].astype("int64")
    m = pd.merge_asof(
        k8,
        ev.rename(columns={"acceptance_dt": "ev_dt"}),
        left_on="acceptance_dt",
        right_on="ev_dt",
        by="cik",
        direction="nearest",
        tolerance=pd.Timedelta("365D"),
    )
    m["ticker_src"] = np.where(m["ticker"].notna(), "events", None)
    ct = json.loads(
        (data_root() / "research_8k" / "bulk" / "company_tickers.json").read_text()
    )
    ctm = {int(v["cik_str"]): v["ticker"] for v in ct.values()}
    liquid_ciks = set(ev["cik"])
    fb = m["ticker"].isna() & ~m["cik"].isin(liquid_ciks) & m["cik"].map(ctm).notna()
    m.loc[fb, "ticker"] = m.loc[fb, "cik"].map(ctm)
    m.loc[fb, "ticker_src"] = "company_tickers"
    m = m[m["ticker"].notna()]
    is202 = m["items"].map(lambda xs: "2.02" in xs)
    ctrl = ~is202 & m["items"].map(lambda xs: bool(CONTROL_ITEMS & set(xs)))
    rng = np.random.default_rng(seed)
    parts = []
    for grp, mask in (("item_2.02", is202), ("control", ctrl)):
        pool = m[mask & (m["ticker_src"] == "events")]
        extra = m[mask & (m["ticker_src"] == "company_tickers")]
        k = min(n_per_group, len(pool))
        pick = pool.iloc[rng.choice(len(pool), k, replace=False)]
        if k < n_per_group and len(extra):
            k2 = min(n_per_group - k, len(extra))
            pick = pd.concat(
                [pick, extra.iloc[rng.choice(len(extra), k2, replace=False)]]
            )
        parts.append(pick.assign(group=grp))
        print(f"{grp}: pool events={len(pool)} company_tickers={len(extra)}")
    return pd.concat(parts, ignore_index=True)


def bars_path(day: pd.Timestamp, sym: str) -> Path:
    d = news_dir() / "bars_minute" / f"{day:%Y-%m-%d}"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{sym.replace('/', '_')}.parquet"


def fetch_day(client: AlpacaBars, day: pd.Timestamp, syms: list[str]) -> None:
    need = [s for s in syms if not bars_path(day, s).exists()]
    if not need:
        return
    s = (day.tz_localize(ET) + pd.Timedelta(hours=4)).tz_convert("UTC")
    e = (day.tz_localize(ET) + pd.Timedelta(hours=20)).tz_convert("UTC")
    df = client.get(
        need, s.strftime("%Y-%m-%dT%H:%M:%SZ"), e.strftime("%Y-%m-%dT%H:%M:%SZ"), "1Min"
    )
    for sym in need:
        sub = df[df["sym"] == sym] if len(df) else df
        sub.to_parquet(bars_path(day, sym), index=False)  # empty = no bars


def minute_closes(day: pd.Timestamp, sym: str) -> pd.Series:
    df = pd.read_parquet(bars_path(day, sym))
    if df.empty:
        return pd.Series(dtype=float)
    return df.set_index(pd.to_datetime(df["t"], utc=True))["c"].sort_index()


def filing_metrics(row, sym_c: pd.Series, spy_c: pd.Series, vol: pd.Series):
    t0 = row.acceptance_dt.tz_convert("UTC").floor("min")
    grid = pd.date_range(
        t0 - pd.Timedelta("61min"), t0 + pd.Timedelta("60min"), freq="min"
    )
    w = sym_c[
        (sym_c.index >= grid[0] - pd.Timedelta("30min")) & (sym_c.index <= grid[-1])
    ]
    inwin = sym_c[(sym_c.index >= grid[1]) & (sym_c.index <= grid[-1])]
    if len(inwin) < 60:
        return None
    dv = vol.reindex(inwin.index).sum()
    if dv < MIN_WINDOW_DOLLAR_VOL:
        return None
    p = w.reindex(w.index.union(grid)).ffill().reindex(grid)
    q = spy_c.reindex(spy_c.index.union(grid)).ffill().reindex(grid)
    if p.isna().any():
        return None
    lp = np.log(p.to_numpy())
    rel = np.arange(-61, 61)  # grid offsets from t0
    i0 = 61  # index of t0 in grid
    r1 = np.diff(lp)  # return of minute rel[1:]: close(m)/close(m-1)
    rq = np.diff(np.log(q.to_numpy())) if not q.isna().any() else np.zeros_like(r1)
    ar = r1 - rq
    # 30-min windows ending at e (close(e)/close(e-30)), e in [-31, +60]
    ends = np.arange(i0 - 31, len(grid))
    ends = ends[ends - 30 >= 0]
    mv = np.abs(lp[ends] - lp[ends - 30])
    e_best = ends[int(np.argmax(mv))] - i0
    # window [e-30, e] in close terms covers minutes (e-29..e); pre if e <= -1
    pos = "pre" if e_best <= -1 else ("post" if e_best - 29 >= 0 else "straddle")
    return {
        "pos": pos,
        "abs_pre30": abs(lp[i0 - 1] - lp[i0 - 31]),
        "abs_post30": abs(lp[i0 + 29] - lp[i0 - 1]),
        "ar": ar,
        "ar_rel": rel[1:],
        "dollar_vol": dv,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    load_env()
    smp = sample_filings(a.n, a.seed)
    smp["day"] = smp["acceptance_dt"].dt.tz_localize(None).dt.normalize()
    client = AlpacaBars(per_minute=60)
    jobs = smp.groupby("day")["ticker"].apply(lambda s: sorted(set(s) | {"SPY"}))
    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(lambda kv: fetch_day(client, kv[0], kv[1]), jobs.items()))
    print(f"bars: {client.n_requests} requests")

    recs, ars = [], []
    for row in smp.itertuples(index=False):
        sym = minute_closes(row.day, row.ticker)
        spy = minute_closes(row.day, "SPY")
        if sym.empty:
            continue
        raw = pd.read_parquet(bars_path(row.day, row.ticker))
        vol = raw.set_index(pd.to_datetime(raw["t"], utc=True))
        vol = (vol["v"] * vol["vw"]).sort_index()
        mt = filing_metrics(row, sym, spy, vol)
        if mt is None:
            continue
        recs.append(
            {
                "group": row.group,
                "ticker_src": row.ticker_src,
                "pos": mt["pos"],
                "abs_pre30": mt["abs_pre30"],
                "abs_post30": mt["abs_post30"],
                # [t-60, t+60] entirely inside 09:30-16:00
                "full_rth": dt.time(10, 30)
                <= row.acceptance_dt.time()
                <= dt.time(15, 0),
            }
        )
        ars.append(
            pd.DataFrame(
                {
                    "group": row.group,
                    "rel_min": mt["ar_rel"],
                    "abs_ar": np.abs(mt["ar"]),
                }
            )
        )
    fr = pd.DataFrame(recs)
    out = ROOT / "results" / "news"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    scopes = [(g, "all", d) for g, d in fr.groupby("group")] + [
        (g, "full_rth", d[d["full_rth"]]) for g, d in fr.groupby("group")
    ]
    for g, scope, d in scopes:
        rows.append(
            {
                "group": g,
                "scope": scope,
                "n_sampled": int((smp["group"] == g).sum()),
                "n_used": len(d),
                "n_company_tickers": int((d["ticker_src"] == "company_tickers").sum()),
                "share_max30_pre": round((d["pos"] == "pre").mean(), 4),
                "share_max30_straddle": round((d["pos"] == "straddle").mean(), 4),
                "share_max30_post": round((d["pos"] == "post").mean(), 4),
                "null_share_pre_straddle_post": NULL_SHARES,
                "median_abs_ret_pre30_bps": round(d["abs_pre30"].median() * 1e4, 2),
                "median_abs_ret_post30_bps": round(d["abs_post30"].median() * 1e4, 2),
                "share_post_gt_pre": round(
                    (d["abs_post30"] > d["abs_pre30"]).mean(), 4
                ),
            }
        )
    summ = pd.DataFrame(rows)
    summ.to_csv(out / "sec8k_spotcheck_summary.csv", index=False)
    am = pd.concat(ars, ignore_index=True)
    mm = am.groupby(["rel_min", "group"])["abs_ar"].mean().mul(1e4).round(3).unstack()
    mm.columns = [f"mean_abs_ar_bps_{c}" for c in mm.columns]
    mm.to_csv(out / "sec8k_spotcheck_minute.csv")
    print(summ.T.to_string())
    print(mm.loc[-5:10].to_string())


if __name__ == "__main__":
    main()

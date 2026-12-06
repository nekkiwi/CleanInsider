"""SIP minute-bar spot check of Alpaca news timestamps.

    python scripts/research/news/spotcheck_alpaca_news.py [--n 400] [--seed 11]

Samples single-symbol articles on liquid names (DailyPanel: raw close >= $5, 20d
median $-vol >= $5M before the day) stamped 10:01-15:30 ET on trading days, plus a
placebo per article (same symbol, same ET clock time, random other trading day with
no article for that symbol). Fetches 1-min SIP raw bars (cached per day under
``news_dir()/bars_minute``) and compares |abnormal log return| over the 30 minutes
before vs after the stamp. Writes aggregate CSVs to results/news/alpaca_spot_*.csv.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.research import bars as B
from src.research.market import DailyPanel
from src.research.news import spotcheck as S
from src.research.news.paths import data_root, load_env, news_dir

ET = "America/New_York"
RESULTS = ROOT / "results" / "news"
LO = pd.Timedelta(hours=10, minutes=1)
HI = pd.Timedelta(hours=15, minutes=30)


def bar_cache() -> Path:
    p = news_dir() / "bars_minute"
    p.mkdir(parents=True, exist_ok=True)
    return p


def fetch_day_bars(client, day: pd.Timestamp, syms: set[str]) -> pd.DataFrame:
    """1-min raw SIP bars 08:59-16:31 ET of ``day`` for ``syms`` (cached, additive)."""
    fp = bar_cache() / f"{day:%Y-%m-%d}.parquet"
    side = fp.with_suffix(".syms")
    have = set(side.read_text().split()) if side.exists() else set()
    need = sorted(set(syms) - have)
    old = pd.read_parquet(fp) if fp.exists() else None
    if need:
        s = (day.tz_localize(ET) + pd.Timedelta(hours=8, minutes=59)).tz_convert("UTC")
        e = (day.tz_localize(ET) + pd.Timedelta(hours=16, minutes=31)).tz_convert("UTC")
        frames = [
            client.get(
                need[i : i + 20],
                s.strftime("%Y-%m-%dT%H:%M:%SZ"),
                e.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "1Min",
                "raw",
            )
            for i in range(0, len(need), 20)
        ]
        new = pd.concat([f for f in frames if len(f)] or [frames[0]], ignore_index=True)
        new = new[["sym", "t", "c", "v"]] if len(new) else new
        old = new if old is None else pd.concat([old, new], ignore_index=True)
        old.to_parquet(fp, index=False)
        side.write_text("\n".join(sorted(have | set(need))))
    if old is None or not len(old):
        return pd.DataFrame(columns=["sym", "t", "c", "v"])
    old = old.copy()
    old["t"] = pd.to_datetime(old["t"], utc=True).dt.tz_convert(ET)
    return old


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--per-minute", type=int, default=90)
    a = ap.parse_args()
    B.BAR_DIR = str(data_root() / "bars")  # read-only daily store of the main checkout

    df = pd.read_parquet(news_dir() / "alpaca" / "news_all.parquet")
    df = df[df["n_symbols"] == 1].copy()
    df["sym"] = df["symbols"].str[0]
    df["t_et"] = df["created_at"].dt.tz_convert(ET)
    df["day"] = df["t_et"].dt.tz_localize(None).dt.normalize()
    tod = df["t_et"] - df["t_et"].dt.floor("D")
    panel = DailyPanel()
    store = {p.stem for p in (data_root() / "bars" / "daily_raw").glob("*.parquet")}
    news_days = set(zip(df["sym"], df["day"]))
    cand = df[
        (tod >= LO)
        & (tod < HI)
        & df["sym"].isin(store)
        & df["day"].map(panel.is_td)
        & (df["day"] < panel.cal[-1])
    ]
    print(
        f"single-symbol articles {len(df)}; RTH 10:01-15:30 on trading days with "
        f"symbol in daily store {len(cand)} ({cand['sym'].nunique()} symbols)"
    )
    rng = np.random.default_rng(a.seed)
    order = rng.permutation(len(cand))
    cal = panel.cal[(panel.cal >= df["day"].min()) & (panel.cal < panel.cal[-1])]
    picked, placebo, used = [], [], set()
    for i in order:
        r = cand.iloc[i]
        key = (r["sym"], r["day"])
        if key in used:
            continue
        px, mdv = panel.liquidity_before(r["sym"], r["day"])
        if not (px >= 5 and mdv >= 5e6):
            continue
        # placebo: same symbol + clock time on a random other trading day w/o news
        pday = None
        for _ in range(50):
            d = cal[int(rng.integers(len(cal)))]
            if (r["sym"], d) not in news_days and d != r["day"]:
                pday = d
                break
        if pday is None:
            continue
        used.add(key)
        picked.append({"id": r["id"], "sym": r["sym"], "day": r["day"], "t": r["t_et"]})
        pt = (pday + (r["t_et"] - r["t_et"].normalize())).tz_localize(ET)
        placebo.append({"id": r["id"], "sym": r["sym"], "day": pday, "t": pt})
        if len(picked) >= a.n:
            break
    print(f"sampled {len(picked)} articles + {len(placebo)} placebos")

    need: dict[pd.Timestamp, set[str]] = {}
    for x in picked + placebo:
        need.setdefault(x["day"], set()).update({x["sym"], "SPY"})
    load_env()
    client = B.AlpacaBars(per_minute=a.per_minute)
    day_bars = {}
    for k, (d, syms) in enumerate(sorted(need.items())):
        day_bars[d] = fetch_day_bars(client, d, syms)
        if k % 50 == 0:
            print(f"bars {k}/{len(need)} days, req={client.n_requests}", flush=True)
    print(f"bar days {len(need)}, requests {client.n_requests}")

    def run(items):
        out = []
        for x in items:
            bd = day_bars[x["day"]]
            s = bd[bd["sym"] == x["sym"]].set_index("t")["c"]
            m = bd[bd["sym"] == "SPY"].set_index("t")["c"]
            if not len(s) or not len(m):
                continue
            res = S.window_metrics(s, m, x["t"])
            if res is not None:
                out.append(res)
        return out

    art, plc = run(picked), run(placebo)
    summ = pd.DataFrame(
        [
            {"set": "articles", **S.summarize(art)},
            {"set": "placebo", **S.summarize(plc)},
        ]
    )
    RESULTS.mkdir(parents=True, exist_ok=True)
    summ.round(4).to_csv(RESULTS / "alpaca_spot_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(summ.round(4).T.to_string())

    ca, cp = S.event_curve(art), S.event_curve(plc)
    curve = ca.merge(cp, on="k", suffixes=("_art", "_plc"))
    curve["diff_mean_bps"] = (
        curve["mean_abs_abn_bps_art"] - curve["mean_abs_abn_bps_plc"]
    )
    curve.round(3).to_csv(RESULTS / "alpaca_spot_event_curve.csv", index=False)
    b = curve.assign(bucket=(curve["k"] // 5) * 5).groupby("bucket")[
        ["mean_abs_abn_bps_art", "mean_abs_abn_bps_plc", "diff_mean_bps"]
    ]
    print("\n5-min buckets (mean |abn 1m ret| bps):\n" + b.mean().round(2).to_string())


if __name__ == "__main__":
    main()

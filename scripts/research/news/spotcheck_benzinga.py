"""SIP minute-bar spot check of Benzinga (Kaggle archive) headline stamps.

    python scripts/research/news/spotcheck_benzinga.py [--n 500] [--seed 21]

Same design and metrics as ``spotcheck_alpaca_news.py`` (whose cached bar fetcher
it reuses): single-ticker, non-roundup headlines 2016-01-01..2020-06-10 stamped
10:00-15:30 ET on trading days, ticker in the daily store and liquid by DailyPanel
(raw close >= $5, 20d median $-vol >= $5M before the day), one headline per
(ticker, day), plus one placebo each (same ticker, same ET clock time, random
trading day without any Benzinga headline on that ticker). Two samples: "all" and
"hard" (title matches a hard-news regex). Metrics are UNSIGNED (|abnormal return|
before vs after the stamp); no sentiment conditioning. Writes aggregate CSVs to
results/news/benzinga_spot_*.csv.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from spotcheck_alpaca_news import fetch_day_bars  # noqa: E402

from src.research import bars as B  # noqa: E402
from src.research.market import DailyPanel  # noqa: E402
from src.research.news import spotcheck as S  # noqa: E402
from src.research.news.benzinga import ET, load_benzinga  # noqa: E402
from src.research.news.paths import data_root, load_env  # noqa: E402

RESULTS = ROOT / "results" / "news"
LO = pd.Timedelta(hours=10)
HI = pd.Timedelta(hours=15, minutes=30)
START, END = pd.Timestamp("2016-01-01"), pd.Timestamp("2020-06-10")
HARD_RE = (
    r"(?i)\b(?:earnings|eps|guidance|fda|acquir\w*|merger|halt\w*|upgrad\w*"
    r"|downgrad\w*|offering)\b"
)


def sample(cand, panel, news_days, cal, n, rng):
    """Liquid (ticker, day)-unique headlines with a placebo day each."""
    picked, placebo, used = [], [], set()
    for i in rng.permutation(len(cand)):
        r = cand.iloc[i]
        key = (r["ticker"], r["day"])
        if key in used:
            continue
        px, mdv = panel.liquidity_before(r["ticker"], r["day"])
        if not (px >= 5 and mdv >= 5e6):
            continue
        pday = None
        for _ in range(50):
            d = cal[int(rng.integers(len(cal)))]
            if (r["ticker"], d) not in news_days and d != r["day"]:
                pday = d
                break
        if pday is None:
            continue
        used.add(key)
        t = r["published_et"]
        picked.append({"sym": r["ticker"], "day": r["day"], "t": t})
        pt = (pday + (t - t.normalize())).tz_localize(ET)
        placebo.append({"sym": r["ticker"], "day": pday, "t": pt})
        if len(picked) >= n:
            break
    return picked, placebo


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--seed", type=int, default=21)
    ap.add_argument("--per-minute", type=int, default=90)
    a = ap.parse_args()
    B.BAR_DIR = str(data_root() / "bars")  # read-only daily store of the main checkout

    df = load_benzinga()
    df["day"] = df["published_et"].dt.tz_localize(None).dt.normalize()
    news_days = set(zip(df["ticker"], df["day"]))  # any headline, roundups included
    panel = DailyPanel()
    store = {p.stem for p in (data_root() / "bars" / "daily_raw").glob("*.parquet")}
    tod = df["published_et"] - df["published_et"].dt.floor("D")
    base = df[
        ~df["is_roundup"]
        & (df["n_tickers_same_title_30min"] == 1)
        & (df["day"] >= START)
        & (df["day"] <= END)
        & (tod >= LO)
        & (tod < HI)
        & df["ticker"].isin(store)
    ]
    base = base[base["day"].map(panel.is_td) & (base["day"] < panel.cal[-1])]
    hard = base[base["title"].str.contains(HARD_RE, regex=True)]
    print(
        f"candidates: all {len(base)} ({base['ticker'].nunique()} tickers), "
        f"hard-news {len(hard)} ({hard['ticker'].nunique()} tickers)"
    )
    cal = panel.cal[(panel.cal >= START) & (panel.cal <= END)]
    rng = np.random.default_rng(a.seed)
    sets = {}
    sets["all"], sets["all_placebo"] = sample(base, panel, news_days, cal, a.n, rng)
    sets["hard"], sets["hard_placebo"] = sample(hard, panel, news_days, cal, a.n, rng)
    print({k: len(v) for k, v in sets.items()})

    need: dict[pd.Timestamp, set[str]] = {}
    for items in sets.values():
        for x in items:
            need.setdefault(x["day"], set()).update({x["sym"], "SPY"})
    load_env()
    client = B.AlpacaBars(per_minute=a.per_minute)
    day_bars = {}
    for k, (d, syms) in enumerate(sorted(need.items())):
        day_bars[d] = fetch_day_bars(client, d, syms)
        if k % 100 == 0:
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

    rows = {k: run(v) for k, v in sets.items()}
    summ = pd.DataFrame([{"set": k, **S.summarize(v)} for k, v in rows.items()])
    RESULTS.mkdir(parents=True, exist_ok=True)
    summ.round(4).to_csv(RESULTS / "benzinga_spot_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(summ.round(4).T.to_string())

    curve = None
    for k, v in rows.items():
        c = S.event_curve(v)[["k", "mean_abs_abn_bps", "median_abs_abn_bps", "n"]]
        c = c.rename(columns={col: f"{col}_{k}" for col in c.columns if col != "k"})
        curve = c if curve is None else curve.merge(c, on="k")
    for k in ("all", "hard"):
        curve[f"diff_mean_bps_{k}"] = (
            curve[f"mean_abs_abn_bps_{k}"] - curve[f"mean_abs_abn_bps_{k}_placebo"]
        )
    curve.round(3).to_csv(RESULTS / "benzinga_spot_event_curve.csv", index=False)
    cols = [c for c in curve.columns if c.startswith(("mean_abs", "diff_"))]
    near = curve[(curve["k"] >= -5) & (curve["k"] <= 10)]
    print("\nper minute -5..+10 (mean |abn 1m ret| bps):")
    print(near[["k", *cols]].round(2).to_string(index=False))
    b = curve.assign(bucket=(curve["k"] // 5) * 5).groupby("bucket")[cols]
    print("\n5-min buckets:\n" + b.mean().round(2).to_string())


if __name__ == "__main__":
    main()

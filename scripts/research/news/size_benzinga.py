"""Outcome-free sizing counts on the Benzinga archive (counts only, no returns).

    python scripts/research/news/size_benzinga.py [--examples 10]

(a) r_liquid_ceocfo insider events 2016-01-04..2020-06-10: how many are covered
    (acceptance >= ticker coverage_start + window, <= archive end) and how many of
    those have >= 1 non-roundup Benzinga headline in the prior 24 h / 72 h
    (:func:`src.research.news.benzinga.prior_news`), by year and by session.
(b) Standalone headline-drift universe 2016-01-01..2020-06-10: single-ticker,
    non-roundup headlines stamped 09:30-15:30 ET on a trading day, ticker in the
    daily store and liquid (raw close >= $10, 20d median $-vol >= $5M before the
    day), first such headline of the ticker that day, no headline of any kind on
    the ticker in the prior 60 min; per year, plus fixed-lexicon class counts.

Writes count tables to results/news/benzinga_sizing_*.csv. Example titles (lexicon
sanity) go to stdout only, never to tracked files.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.research import bars as B  # noqa: E402
from src.research.market import DailyPanel  # noqa: E402
from src.research.news.benzinga import (  # noqa: E402
    coverage_table,
    load_benzinga,
    prior_news,
)
from src.research.news.lexicon import (  # noqa: E402
    LEXICON_VERSION,
    NEG_PATTERNS,
    POS_PATTERNS,
    headline_matches,
    is_move_recap,
)
from src.research.news.paths import data_root, news_dir  # noqa: E402

RESULTS = ROOT / "results" / "news"
LO = pd.Timedelta(hours=9, minutes=30)
HI = pd.Timedelta(hours=15, minutes=30)


def size_events(news: pd.DataFrame) -> pd.DataFrame:
    ev = pd.read_parquet(data_root() / "research" / "events.parquet")
    ev = ev[ev["r_liquid_ceocfo"]]
    d = ev["acceptance_dt"].dt.tz_localize(None).dt.normalize()
    ev = ev[(d >= "2016-01-04") & (d <= "2020-06-10")].copy()
    cov = coverage_table(news)
    nr = news[~news["is_roundup"]]
    for h in (24, 72):
        p = prior_news(ev, nr, h, coverage=cov)
        ev[f"cov_{h}"] = p["n_prior"].notna()
        ev[f"prior_{h}"] = p["has_prior"].fillna(False).astype(bool)
    ev["year"] = ev["acceptance_dt"].dt.year.astype(str)
    ev["in_archive"] = ev["ticker"].isin(cov.index)

    def agg(g):
        out = {"n_events": len(g), "ticker_in_archive": int(g["in_archive"].sum())}
        for h in (24, 72):
            c = int(g[f"cov_{h}"].sum())
            k = int(g[f"prior_{h}"].sum())
            out[f"covered_{h}h"] = c
            out[f"with_prior_{h}h"] = k
            out[f"share_prior_{h}h"] = round(k / c, 4) if c else np.nan
        return pd.Series(out)

    tabs = [
        ev.groupby("year").apply(agg, include_groups=False).assign(by="year"),
        ev.groupby("session").apply(agg, include_groups=False).assign(by="session"),
        agg(ev).to_frame("all").T.assign(by="all"),
    ]
    out = pd.concat(tabs).rename_axis("key").reset_index()
    for c in out.columns:
        if c.startswith(("n_", "ticker_", "covered_", "with_")):
            out[c] = out[c].astype(int)
    return out[["by", "key", *[c for c in out.columns if c not in ("by", "key")]]]


def drift_universe(news: pd.DataFrame, panel: DailyPanel) -> tuple[pd.DataFrame, dict]:
    df = news.copy()
    df["day"] = df["published_et"].dt.tz_localize(None).dt.normalize()
    tod = df["published_et"] - df["published_et"].dt.floor("D")
    stats = {}
    m = (
        (df["day"] >= "2016-01-01")
        & (df["day"] <= "2020-06-10")
        & ~df["is_roundup"]
        & (df["n_tickers_same_title_30min"] == 1)
        & (tod >= LO)
        & (tod <= HI)
    )
    m &= df["day"].map(panel.is_td)
    base = df[m]
    stats["single_nonroundup_rth_td"] = len(base)
    store = {p.stem for p in (data_root() / "bars" / "daily_raw").glob("*.parquet")}
    in_store = base["ticker"].isin(store)
    stats["lost_not_in_store"] = int((~in_store).sum())
    stats["lost_not_in_store_tickers"] = int(base.loc[~in_store, "ticker"].nunique())
    base = base[in_store]

    # no headline of any kind on the ticker in [t - 60 min, t)
    by = {
        k: np.sort(g.to_numpy(dtype="datetime64[ns]"))
        for k, g in df["published_utc"].groupby(df["ticker"])
    }
    t = base["published_utc"].to_numpy(dtype="datetime64[ns]")
    quiet = np.ones(len(base), dtype=bool)
    hour = np.timedelta64(60, "m")
    for tk, pos in base.groupby("ticker").indices.items():
        arr = by[tk]
        tt = t[pos]
        quiet[pos] = np.searchsorted(arr, tt, "left") == np.searchsorted(
            arr, tt - hour, "left"
        )
    # first eligible headline of the ticker that day
    base = base.assign(quiet=quiet).sort_values(
        ["ticker", "published_utc"], kind="stable"
    )
    first = ~base.duplicated(["ticker", "day"])
    quiet = base["quiet"]
    stats["after_store"] = len(base)
    stats["first_of_day"] = int(first.sum())
    stats["first_and_quiet60"] = int((first & quiet).sum())
    sel = base[first & quiet].copy()

    liq = np.zeros(len(sel), dtype=bool)
    for tk, pos in sel.groupby("ticker").indices.items():
        days = sel["day"].iloc[pos]
        for j, d in zip(pos, days, strict=True):
            px, mdv = panel.liquidity_before(tk, d)
            liq[j] = bool(px >= 10 and mdv >= 5e6)
        panel.drop(tk)
    sel = sel[liq]
    stats["liquid"] = len(sel)
    return sel, stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--examples", type=int, default=10)
    ap.add_argument("--seed", type=int, default=5)
    a = ap.parse_args()
    B.BAR_DIR = str(data_root() / "bars")
    pd.set_option("display.width", 220)
    pd.set_option("display.max_colwidth", 140)
    RESULTS.mkdir(parents=True, exist_ok=True)

    news = load_benzinga()
    ev_tab = size_events(news)
    ev_tab.to_csv(RESULTS / "benzinga_sizing_prior_news.csv", index=False)
    print("(a) r_liquid_ceocfo events, prior non-roundup headlines\n")
    print(ev_tab.to_string(index=False))

    panel = DailyPanel()
    sel, stats = drift_universe(news, panel)
    recap = sel["title"].map(is_move_recap)
    stats["lost_move_recap"] = int(recap.sum())
    sel = sel[~recap].copy()
    stats["final_ex_recap"] = len(sel)
    print("\n(b) funnel:", stats)
    pn = sel["title"].map(headline_matches)
    sel["n_pos"] = pn.str[0]
    sel["n_neg"] = pn.str[1]
    sel["score"] = sel["n_pos"] - sel["n_neg"]
    sel["year"] = sel["day"].dt.year
    sel["is_pos"] = sel["score"] > 0
    sel["is_neg"] = sel["score"] < 0
    sel["is_both"] = (sel["n_pos"] > 0) & (sel["n_neg"] > 0)
    sel["is_any"] = (sel["n_pos"] > 0) | (sel["n_neg"] > 0)
    spec = {
        "n_headlines": ("score", "size"),
        "n_tickers": ("ticker", "nunique"),
        "score_pos": ("is_pos", "sum"),
        "score_neg": ("is_neg", "sum"),
        "both_matched": ("is_both", "sum"),
        "any_match": ("is_any", "sum"),
    }
    tab = sel.groupby("year").agg(**spec)
    tab.loc["all"] = sel.assign(year="all").groupby("year").agg(**spec).iloc[0]
    tab = tab.reset_index()
    funnel = pd.DataFrame(
        [{"year": f"funnel:{k}", "n_headlines": v} for k, v in stats.items()]
    )
    pd.concat([tab, funnel], ignore_index=True).to_csv(
        RESULTS / f"benzinga_sizing_drift_{LEXICON_VERSION}.csv", index=False
    )
    print("\n(b) per year, lexicon classes\n" + tab.to_string(index=False))

    # per-pattern hit counts (lexicon sanity; counts only)
    pat_rows = []
    for side, pats in (("POS", POS_PATTERNS), ("NEG", NEG_PATTERNS)):
        for p in pats:
            hit = sel["title"].str.contains(rf"\b(?:{p})\b", case=False, regex=True)
            pat_rows.append({"side": side, "pattern": p, "n_match": int(hit.sum())})
    for label, p in (
        ("probe: raises price target (not in POS)", r"raises (?:price )?target"),
        ("probe: lowers price target", r"lowers (?:price )?target"),
        ("probe: maintains (analyst note)", r"maintains"),
    ):
        hit = sel["title"].str.contains(rf"\b(?:{p})\b", case=False, regex=True)
        pat_rows.append({"side": "probe", "pattern": label, "n_match": int(hit.sum())})
    pat = pd.DataFrame(pat_rows)
    pat.to_csv(
        RESULTS / f"benzinga_sizing_lexicon_patterns_{LEXICON_VERSION}.csv", index=False
    )
    print("\nper-pattern matches in (b)\n" + pat.to_string(index=False))

    out = news_dir() / "benzinga" / f"drift_universe_{LEXICON_VERSION}.parquet"
    sel.drop(columns=["title"]).to_parquet(out)
    rng = np.random.default_rng(a.seed)
    classes = {
        "score>0": sel["score"] > 0,
        "score<0": sel["score"] < 0,
        "both": (sel["n_pos"] > 0) & (sel["n_neg"] > 0),
    }
    for name, msk in classes.items():
        s = sel.loc[msk, "title"]
        k = min(a.examples, len(s))
        idx = rng.choice(len(s), size=k, replace=False) if k else []
        print(f"\nexamples {name} ({len(s)}):")
        for i in idx:
            print("  -", s.iloc[int(i)])


if __name__ == "__main__":
    main()

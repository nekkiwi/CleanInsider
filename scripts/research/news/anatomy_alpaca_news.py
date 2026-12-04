"""Timestamp anatomy of the cached Alpaca news (run after fetch_alpaca_news.py).

    python scripts/research/news/anatomy_alpaca_news.py [N_PRNEWSWIRE_PAGES=200]

Histograms of created_at minute-of-hour / second-of-minute / ET hour, burst
structure, and the lag of insider-buying headlines behind the SEC acceptance time of
matching Form 4 events (events.parquet). Writes aggregate CSVs only.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import pandas as pd

from src.research.news.paths import data_root, news_dir

ET = "America/New_York"
RESULTS = ROOT / "results" / "news"

INSIDER_RE = (
    r"(?i)\b(?:insider|director|ceo|cfo|chair(?:man|woman)?|officer|president|"
    r"executive|chief|founder)\b.{0,80}\b(?:buys?|bought|purchas\w*|acquires?|"
    r"acquired|adds?|increases? (?:stake|holding))\b"
)
NOT_INSIDER_RE = r"(?i)repurchas|buyback|power purchase|purchase agreement|to acquire"
EARNINGS_RE = r"(?i)\b(?:reports?|announces?|posts?)\b.{0,60}\b(?:results|earnings)\b"


def q(s: pd.Series, qs=(0.1, 0.25, 0.5, 0.75, 0.9)) -> dict:
    return {f"q{int(x * 100)}": float(s.quantile(x)) for x in qs}


def main(wire_n: int = 200) -> None:
    df = pd.read_parquet(news_dir() / "alpaca" / "news_all.parquet")
    RESULTS.mkdir(parents=True, exist_ok=True)
    c = df["created_at"]
    et = c.dt.tz_convert(ET)
    n = len(df)
    print(f"articles {n}")

    moh = c.dt.minute.value_counts().reindex(range(60), fill_value=0)
    som = c.dt.second.value_counts().reindex(range(60), fill_value=0)
    hod = et.dt.hour.value_counts().reindex(range(24), fill_value=0)
    pd.DataFrame(
        {"minute": moh.index, "n": moh.values, "share": moh.values / n}
    ).to_csv(RESULTS / "alpaca_minute_of_hour.csv", index=False)
    pd.DataFrame(
        {"second": som.index, "n": som.values, "share": som.values / n}
    ).to_csv(RESULTS / "alpaca_second_of_minute.csv", index=False)
    pd.DataFrame(
        {"hour_et": hod.index, "n": hod.values, "share": hod.values / n}
    ).to_csv(RESULTS / "alpaca_hour_et.csv", index=False)
    top = (moh / n).sort_values(ascending=False).head(8).round(4)
    print("top minutes-of-hour (share):", top.to_dict())
    batch_min = c.dt.minute.isin([0, 1, 2, 30, 31, 32])
    print(f"share in minutes {{0,1,2,30,31,32}}: {batch_min.mean():.4f} (uniform 0.1)")
    # position inside a 30-minute slot, in seconds
    slot_s = (c.dt.minute % 30) * 60 + c.dt.second
    print(
        "seconds into 30-min slot: "
        + str(q(slot_s.astype(float), (0.01, 0.05, 0.5, 0.95, 0.99)))
    )
    print("ET hour shares:", (hod / n).round(3).to_dict())

    # burst structure: articles per exact created_at second, gaps between bursts
    per_sec = c.value_counts()
    print(
        f"distinct created_at seconds {len(per_sec)}; articles/second "
        f"mean {per_sec.mean():.2f}, max {per_sec.max()}"
    )
    slot = c.dt.floor("30min")
    span = (
        df.assign(slot=slot).groupby("slot")["created_at"].agg(["min", "max", "size"])
    )
    first = (span["min"] - span.index).dt.total_seconds()
    width = (span["max"] - span["min"]).dt.total_seconds()
    print(
        f"30-min slots with news {len(span)}; first article offset (s) {q(first)}; "
        f"burst width (s) {q(width)}"
    )
    id_mono = df.sort_values("created_at")["id"].is_monotonic_increasing
    print(f"id monotonic in created_at: {id_mono}")

    # which ET half-hour slots carry the volume (weekdays)
    wk = et.dt.dayofweek < 5
    slot_et = (et.dt.hour * 100 + (et.dt.minute // 30) * 30)[wk]
    n_wd = et[wk].dt.normalize().nunique()
    st = slot_et.value_counts().sort_index()
    st_df = pd.DataFrame(
        {"hhmm_et_slot": st.index, "n": st.values, "per_weekday": st.values / n_wd}
    )
    st_df.to_csv(RESULTS / "alpaca_slot_et.csv", index=False)
    top_slots = st_df.sort_values("n", ascending=False).head(8)
    print(
        "top weekday ET slots (share): "
        + str(
            dict(zip(top_slots["hhmm_et_slot"], (top_slots["n"] / wk.sum()).round(3)))
        )
    )
    rth_slots = st_df[st_df["hhmm_et_slot"].between(930, 1530)]
    print(
        "RTH slots articles/weekday: "
        + str(dict(zip(rth_slots["hhmm_et_slot"], rth_slots["per_weekday"].round(1))))
    )
    mon = df.assign(
        month=c.dt.strftime("%Y-%m"),
        batched=batch_min,
        slot_s=slot_s,
    ).groupby("month")
    mon_df = pd.DataFrame(
        {
            "n": mon.size(),
            "share_min_0_2_30_32": mon["batched"].mean().round(4),
            "median_s_into_slot": mon["slot_s"].median(),
        }
    )
    mon_df.to_csv(RESULTS / "alpaca_monthly_anatomy.csv")
    print("monthly:\n" + mon_df.to_string())

    # insider-buying headlines vs Form 4 acceptance
    ev = pd.read_parquet(data_root() / "research" / "events.parquet")
    ev = ev[ev["acceptance_dt"] >= pd.Timestamp("2026-04-20", tz=ET)]
    acc = (
        ev[["ticker", "acceptance_dt"]]
        .assign(acc_utc=ev["acceptance_dt"].dt.tz_convert("UTC"))
        .sort_values("acc_utc")
    )
    hl = df["headline"]
    m_ins = hl.str.contains(INSIDER_RE) & ~hl.str.contains(NOT_INSIDER_RE)
    sub = df[m_ins].copy()
    sub["ticker"] = sub["symbols"].str[0]
    sub = sub.sort_values("created_at")
    mt = pd.merge_asof(
        sub[["id", "created_at", "ticker"]],
        acc[["ticker", "acc_utc"]],
        left_on="created_at",
        right_on="acc_utc",
        by="ticker",
        direction="backward",
        tolerance=pd.Timedelta(days=7),
    )
    mt = mt.dropna(subset=["acc_utc"])
    lag = (mt["created_at"] - mt["acc_utc"]).dt.total_seconds() / 60.0
    print(
        f"\ninsider-buy headlines {int(m_ins.sum())}; matched to a Form 4 purchase "
        f"acceptance (same ticker, <=7d before) {len(mt)}"
    )
    rows = []
    if len(mt):
        rows.append({"set": "insider_headline_vs_form4", "n": len(mt), **q(lag)})
        for lim in (30, 60, 240, 1440):
            print(f"  share lag <= {lim} min: {(lag <= lim).mean():.3f}")
        mt_et = mt["acc_utc"].dt.tz_convert(ET)
        rth = (mt_et.dt.hour * 60 + mt_et.dt.minute).between(570, 959)
        if rth.sum():
            rows.append(
                {
                    "set": "insider_headline_vs_form4_rth_accept",
                    "n": int(rth.sum()),
                    **q(lag[rth]),
                }
            )
        print("  lag quantiles (min):", {k: round(v, 1) for k, v in q(lag).items()})
        print(
            "  rth-accepted lag quantiles (min):",
            {k: round(v, 1) for k, v in q(lag[rth]).items()} if rth.sum() else None,
        )

    # earnings headlines: ET time-of-day around the 16:00 / pre-open release slots
    m_er = hl.str.contains(EARNINGS_RE)
    er = et[m_er]
    er_min = er.dt.hour * 60 + er.dt.minute
    print(
        f"\nearnings-result headlines {int(m_er.sum())}; share ET 16:00-16:29 "
        f"{er_min.between(960, 989).mean():.3f}, 16:30-16:59 {er_min.between(990, 1019).mean():.3f}, "
        f"07:00-07:29 {er_min.between(420, 449).mean():.3f}, 08:00-08:29 "
        f"{er_min.between(480, 509).mean():.3f}"
    )
    erh = (er.dt.hour * 100 + (er.dt.minute // 30) * 30).value_counts().sort_index()
    pd.DataFrame({"hhmm_et_slot": erh.index, "n": erh.values}).to_csv(
        RESULTS / "alpaca_earnings_slot_et.csv", index=False
    )

    # url date vs created date (ET) for wire URLs that embed a date
    url = df["url"]
    d1 = url.str.extract(r"/(20\d{2})/(\d{2})/(\d{2})/")
    d2 = url.str.extract(r"/news/home/(20\d{2})(\d{2})(\d{2})\d+/")
    d = d1.fillna(d2)
    has = d.notna().all(axis=1)
    ud = pd.to_datetime(d[has][0] + "-" + d[has][1] + "-" + d[has][2], errors="coerce")
    cd = et[has].dt.tz_localize(None).dt.normalize()
    dd = (cd - ud).dt.days
    print(
        f"\nurls with embedded date {int(has.sum())} ({has.mean():.3f}); created(ET) "
        f"minus url date in days: {dd.value_counts().sort_index().head(6).to_dict()}"
    )
    rows.append(
        {"set": "url_date_lag_days", "n": int(dd.notna().sum()), **q(dd.dropna())}
    )

    # PR Newswire: the release page carries datePublished with a UTC offset
    wl = wire_lags(df, wire_n)
    if len(wl):
        lag_w = wl["lag_min"]
        rows.append(
            {"set": "prnewswire_created_minus_published_min", "n": len(wl), **q(lag_w)}
        )
        print(
            f"\nPR Newswire sample {len(wl)}: created_at - datePublished (min) "
            f"{ {k: round(v, 1) for k, v in q(lag_w).items()} }; share <= 15 min "
            f"{(lag_w <= 15).mean():.3f}, <= 30 {(lag_w <= 30).mean():.3f}, "
            f"<= 60 {(lag_w <= 60).mean():.3f}, < 0 {(lag_w < 0).mean():.3f}"
        )
        pub_et = wl["published"].dt.tz_convert(ET)
        rth_pub = (pub_et.dt.hour * 60 + pub_et.dt.minute).between(570, 959)
        if rth_pub.sum():
            rows.append(
                {
                    "set": "prnewswire_lag_min_published_in_rth",
                    "n": int(rth_pub.sum()),
                    **q(lag_w[rth_pub]),
                }
            )
            print(
                f"  published in RTH ({int(rth_pub.sum())}): "
                f"{ {k: round(v, 1) for k, v in q(lag_w[rth_pub]).items()} }"
            )
    pd.DataFrame(rows).to_csv(RESULTS / "alpaca_lag_summary.csv", index=False)


def wire_lags(df: pd.DataFrame, n: int, seed: int = 7) -> pd.DataFrame:
    """created_at minus PR Newswire datePublished for a fixed random sample.

    Pages are fetched once (~1 req/s) and only (id, published) is cached.
    """
    import re
    import time

    import requests

    fp = news_dir() / "alpaca" / "prnewswire_published.parquet"
    have = (
        pd.read_parquet(fp)
        if fp.exists()
        else pd.DataFrame(columns=["id", "published"])
    )
    pool = df[df["url"].str.contains(r"prnewswire\.", regex=True)]
    samp = pool.sample(min(n, len(pool)), random_state=seed)
    todo = samp[~samp["id"].isin(have["id"])]
    got = []
    for _, r in todo.iterrows():
        pub = None
        try:
            h = requests.get(
                r["url"], headers={"User-Agent": "Mozilla/5.0 research"}, timeout=30
            )
            mm = re.search(r'"datePublished"\s*:\s*"([^"]+)"', h.text)
            pub = mm.group(1) if (h.status_code == 200 and mm) else None
        except requests.RequestException:
            pass
        got.append({"id": int(r["id"]), "published": pub})
        time.sleep(1.0)
    if got:
        have = pd.concat([have, pd.DataFrame(got)], ignore_index=True)
        have.to_parquet(fp, index=False)
    m = samp[["id", "created_at"]].merge(have, on="id").dropna(subset=["published"])
    m = m[m["published"].str.contains(r"T.*(?:Z|[+-]\d{2}:?\d{2})$", regex=True)].copy()
    m["published"] = pd.to_datetime(m["published"], utc=True, format="ISO8601")
    m["lag_min"] = (m["created_at"] - m["published"]).dt.total_seconds() / 60.0
    return m


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 200)

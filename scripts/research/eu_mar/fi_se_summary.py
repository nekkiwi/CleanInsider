"""Aggregate, name-free summary of the FI insynsregister cache (no returns).

Reads the raw export cache (or the parsed parquet) and prints markdown tables:
row counts, CEO/CFO open-market buy counts per year, publication-hour and
weekday histograms (Stockholm time), trade -> publication lag in business days,
share published inside the Nasdaq Stockholm session, ISIN / currency mix and
how corrections / revisions appear. Never prints personal names.

    python scripts/research/eu_mar/fi_se_summary.py --data-dir <dir> [--explore]
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import exchange_calendars as xcals
import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
from src.research.eu_mar import fi_se  # noqa: E402

DEFAULT_DATA_DIR = Path("data") / "research_eu_mar" / "fi_se"


def _md(s: pd.Series | pd.DataFrame, name: str | None = None) -> str:
    """Minimal markdown table (no tabulate dependency)."""
    df = s.to_frame(name or s.name or "n") if isinstance(s, pd.Series) else s
    cols = [str(df.index.name or "")] + [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]

    def fmt(v: object) -> str:
        if isinstance(v, float) and v.is_integer() and abs(v) >= 1:
            return str(int(v))
        return str(v)

    for idx, row in df.iterrows():
        lines.append("| " + " | ".join([str(idx)] + [fmt(v) for v in row]) + " |")
    return "\n".join(lines)


def session_bucket(ts: pd.Series) -> pd.Series:
    """XSTO bucket of a tz-aware timestamp: pre_open / session / post_close /
    non_trading_day (regular session 09:00-17:30, half days close 13:00)."""
    cal = xcals.get_calendar("XSTO")
    sched = cal.schedule
    opens = pd.Series(sched["open"].values, index=sched.index.date)
    closes = pd.Series(sched["close"].values, index=sched.index.date)
    utc = ts.dt.tz_convert("UTC")
    d = ts.dt.date  # Stockholm local date
    o = pd.to_datetime(d.map(opens), utc=True)
    c = pd.to_datetime(d.map(closes), utc=True)
    lab = np.select(
        [o.isna(), utc < o, utc < c],
        ["non_trading_day", "pre_open", "session"],
        default="post_close",
    )
    return pd.Series(lab, index=ts.index)


def correction_lag(df: pd.DataFrame) -> pd.Series:
    """Calendar days from the first non-correction row to its correction
    (matched on issuer LEI, PDMR, ISIN, trade date)."""
    key = ["lei", "pdmr", "isin", "trade_date"]
    orig = df.loc[~df["is_correction"]].groupby(key)["published_at"].min().rename("t0")
    corr = df.loc[df["is_correction"], key + ["published_at"]].join(orig, on=key)
    return (corr["published_at"] - corr["t0"]).dt.total_seconds() / 86400


def business_lag(trade: pd.Series, pub: pd.Series) -> pd.Series:
    """Weekday count from trade date to publication date (0 = same day)."""
    ok = trade.notna()
    t = pd.to_datetime(trade[ok]).values.astype("datetime64[D]")
    p = pub[ok].dt.tz_localize(None).values.astype("datetime64[D]")
    out = pd.Series(np.nan, index=trade.index)
    out[ok] = np.busday_count(t, p)
    return out


def lag_table(lag: pd.Series) -> pd.Series:
    bins = [-np.inf, -1, 0, 1, 2, 3, 5, 10, 30, np.inf]
    labels = ["<0 (bad)", "0", "1", "2", "3", "4-5", "6-10", "11-30", ">30"]
    return pd.cut(lag, bins=bins, labels=labels).value_counts(sort=False)


def summarize(df: pd.DataFrame) -> str:
    out: list[str] = []
    pit = fi_se.point_in_time(df)
    out.append(f"rows total: {len(df)}; point-in-time rows: {len(pit)}")
    out.append(f"published: {df['published_at'].min()} .. {df['published_at'].max()}")
    out.append(
        f"distinct ISINs: {df['isin'].nunique()}; issuers (LEI): "
        f"{df['lei'].nunique()}"
    )
    yr = df["published_at"].dt.year
    out.append(
        "\n### rows per publication year\n" + _md(yr.value_counts().sort_index())
    )
    out.append("\n### Status\n" + _md(df["status"].value_counts(dropna=False)))
    out.append(
        "\n### Korrigering x Status\n"
        + _md(pd.crosstab(df["is_correction"], df["status"].fillna("NA")))
    )
    out.append("\n### nature (normalised)\n" + _md(df["nature"].value_counts()))
    out.append(
        "\n### instrument type (top 10)\n"
        + _md(df["instrument_type"].value_counts().head(10))
    )
    out.append("\n### currency mix\n" + _md(df["currency"].value_counts().head(10)))
    sec0 = (df["published_at"].dt.second == 0).mean()
    mmss0 = (df["published_at"].dt.second == 0) & (df["published_at"].dt.minute == 0)
    out.append(
        f"\nshare of timestamps with ss == 00: {sec0:.3f}; with mm:ss == 00:00: "
        f"{mmss0.mean():.4f}"
    )
    typed = df.loc[df["instrument_type"].notna(), "published_at"]
    out.append(
        f"Instrumenttyp populated from {typed.min()}; share empty overall "
        f"{df['instrument_type'].isna().mean():.3f}; is_share rows {df['is_share'].sum()}"
    )
    cl = correction_lag(df)
    out.append(
        f"correction rows {int(df['is_correction'].sum())}, matched to an earlier "
        f"original {int(cl.notna().sum())}; days after original: median "
        f"{cl.median():.1f}, p90 {cl.quantile(0.9):.1f}; corrections published "
        f"BEFORE the matched original: {int((cl < 0).sum())}"
    )
    n_dup = len(df.loc[~df["is_correction"]]) - len(pit)
    out.append(f"non-correction exact re-publications dropped by PIT dedupe: {n_dup}")

    # --- CEO/CFO open-market buys (descriptive, not the rule) -----------------
    q_all = fi_se.ceo_cfo_buys(pit)
    q_own = fi_se.ceo_cfo_buys(pit, include_related=False)
    # one "event" = issuer x PDMR-name x publication timestamp (multi-fill
    # notifications are several rows published together)
    ev = q_all.drop_duplicates(["lei", "issuer", "pdmr", "published_at"])
    tab = pd.DataFrame(
        {
            "rows_incl_related": q_all["published_at"].dt.year.value_counts(),
            "rows_own_account": q_own["published_at"].dt.year.value_counts(),
            "events_incl_related": ev["published_at"].dt.year.value_counts(),
            "distinct_issuers": q_all.groupby(q_all["published_at"].dt.year)[
                "lei"
            ].nunique(),
        }
    ).sort_index()
    tab = tab.fillna(0).astype(int)
    out.append(
        "\n### CEO/CFO open-market share buys >= 100k SEK (PIT), per year\n" + _md(tab)
    )
    out.append(
        f"\nCEO rows {int(q_all['is_ceo'].sum())}, CFO rows "
        f"{int(q_all['is_cfo'].sum())}"
    )

    # --- timing ---------------------------------------------------------------
    for label, d in (("all PIT rows", pit), ("CEO/CFO buy events", ev)):
        hrs = d["published_at"].dt.hour.value_counts().sort_index()
        share = (hrs / hrs.sum()).round(3)
        out.append(
            f"\n### publication hour (Stockholm), {label}\n"
            + _md(pd.DataFrame({"n": hrs, "share": share}))
        )
        wd = d["published_at"].dt.day_name().value_counts()
        out.append(f"\n### weekday, {label}\n" + _md(wd))
        sb = session_bucket(d["published_at"]).value_counts(normalize=True)
        out.append(
            f"\n### XSTO session bucket (09:00-17:30, half days 13:00), {label}\n"
            + _md(sb.round(3))
        )
        lag = business_lag(d["trade_date"], d["published_at"])
        out.append(
            f"\n### trade -> publication lag (weekdays), {label}\n"
            + _md(lag_table(lag))
            + f"\n\nmedian {lag.median():.1f}, p75 {lag.quantile(0.75):.1f}, "
            f"p90 {lag.quantile(0.9):.1f}, share <= 3: {(lag <= 3).mean():.3f}"
        )
    return "\n".join(out)


def explore(df: pd.DataFrame) -> str:
    """Position titles (job titles only, no names) and their role flags."""
    t = (
        df.groupby("position", dropna=False)
        .agg(n=("issuer", "size"), ceo=("is_ceo", "first"), cfo=("is_cfo", "first"))
        .sort_values("n", ascending=False)
    )
    return (
        "### top positions\n"
        + _md(t.head(80))
        + "\n\n### CEO/CFO-flagged positions\n"
        + _md(t[t.ceo | t.cfo].head(150))
        + "\n\n### nature_raw\n"
        + _md(df["nature_raw"].value_counts(dropna=False))
    )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--explore", action="store_true")
    args = ap.parse_args(argv)
    pq = args.data_dir / "transactions.parquet"
    df = (
        pd.read_parquet(pq) if pq.exists() else fi_se.load_cached(args.data_dir / "raw")
    )
    print(explore(df) if args.explore else summarize(df))


if __name__ == "__main__":
    main()

"""Red-team checks of the Schedule 13D study (``docs/PREREG_13D.md``).

    python scripts/research/13d/red_team_13d.py edgar     # <= 12 SEC index pages
    python scripts/research/13d/red_team_13d.py analyze   # local data only

``edgar``: EDGAR ``-index.htm`` "Accepted" / "Filing Date" vs the header
ACCEPTANCE-DATETIME for a deterministic sample (lead top trades, filings accepted
after 17:30 ET, night, RTH), cached gz under ``D13/index_pages``; 1 req/s.

``analyze`` (no network): independent recompute of the primary F0/F1 numbers and
the exploratory lead from ``D13/trades_13d.parquet``; ticker -> price-series
validation (DERA Form 3/4/5 P/S prices vs the Alpaca raw close of the mapped
symbol); effect of dropping mis-mapped events; lead robustness (concentration,
by year, costs, top-k removal); same-ticker placebo for the lead config;
pre-acceptance drift; hand-check of 5 trades from the raw minute / daily bars.
Prints everything; ``results/13d/red_team.md`` is written by hand from it.
"""

from __future__ import annotations

import math
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.research import bars13d  # noqa: E402
from src.research import study_13d as S  # noqa: E402
from src.research.backtest_v2 import rth_remainder  # noqa: E402
from src.research.bars import load_minute  # noqa: E402

ET = "America/New_York"
D13 = Path(bars13d.D13_DIR)
DATA = Path(bars13d.DATA_ROOT)
HOLDOUT = pd.Timestamp("2022-01-01")
CONFIGS = [
    ("F0", "d5_pskip", "oco5"),
    ("F1", "d5_pskip", "oco5"),
    ("F1", "d1_pskip", "h5"),
    ("F1", "next_open", "oco5"),
    ("F1", "d1_pskip", "oco8"),
]
# Mis-mapped symbols found by the price check below and confirmed by hand: Alpaca
# serves the CURRENT holder's history for a symbol that later moved to another
# issuer by ticker change (AXON = Axon Enterprise, CZR = Eldorado, GEN = Gen
# Digital, SGI = Somnigroup/Tempur, HZN, OSG), so the subject's pre-reuse prices
# are another company's.
BAD_SYMBOL_BEFORE = {
    "AXON": "2021-03-01",
    "CZR": "2020-07-20",
    "GEN": "2022-11-07",
    "SGI": "2025-02-01",
    "HZN": "2020-01-01",
    "OSG": "2024-08-01",
}
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_rows", 200)
pd.set_option("display.max_colwidth", 36)


# ------------------------------------------------------------------ helpers
def cl_t(x, b) -> tuple[float, float]:
    x = np.asarray(x, float)
    n = len(x)
    if n < 2:
        return (float(x.mean()) if n else float("nan")), float("nan")
    r = pd.Series(x - x.mean()).groupby(np.asarray(b)).sum()
    v = float((r**2).sum()) / n**2
    return float(x.mean()), float(x.mean() / math.sqrt(v)) if v > 0 else float("nan")


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    ev = pd.read_parquet(D13 / "events_13d.parquet")
    tr = pd.read_parquet(D13 / "trades_13d.parquet")
    meta = ev.set_index("accession")[
        ["acceptance_dt", "session", "subject_name", "subject_cik"] + list(S.HYPS)
    ]
    tr = tr.join(meta, on="accession")
    tr["ho"] = tr["acceptance_dt"].dt.tz_localize(None) >= HOLDOUT
    tr["net_ex"] = tr.gross - tr.c_in - tr.c_out - tr.spy_ret
    tr["blk"] = tr.entry_idx // 5
    return ev, tr


def split_line(s: pd.DataFrame, cm: float = 1.0) -> str:
    x = s.gross - cm * (s.c_in + s.c_out) - s.spy_ret
    out = []
    for nm, m in (("train", ~s.ho), ("holdout", s.ho), ("full", s.ho | ~s.ho)):
        mu, t = cl_t(x[m], s.blk[m])
        out.append(f"{nm} n={int(m.sum())} {mu * 1e4:+.1f} bps t={t:.2f}")
    return " | ".join(out)


def cfg(tr: pd.DataFrame, h: str, en: str, ex: str) -> pd.DataFrame:
    return tr[tr[h] & (tr.entry == en) & (tr.exit == ex) & tr.guard_ok].copy()


# ------------------------------------------------------------------ edgar
def stage_edgar() -> None:
    from src.live.edgar_feed import parse_filing_index
    from src.research import sec13d

    ev, tr = load()
    ev = ev[ev.F0 | ev.F4].copy()
    hm = ev.acceptance_dt.dt.hour * 60 + ev.acceptance_dt.dt.minute
    lead = cfg(tr, "F1", "d1_pskip", "h5").nlargest(4, "net_ex").accession.tolist()
    late = ev[(hm >= 1050) & (ev.session == "ah")].sort_values("accession")
    night = ev[(ev.session == "night") & (hm >= 1200)].sort_values("accession")
    rth = ev[ev.session == "rth"].sort_values("accession")
    pre = ev[ev.session == "pre"].sort_values("accession")
    pick = lead + late.accession.iloc[::40].tolist()[:3]
    pick += night.accession.iloc[:2].tolist() + rth.accession.iloc[:1].tolist()
    pick += pre.accession.iloc[:1].tolist()
    pick = list(dict.fromkeys(pick))[:12]
    client, sess = sec13d.make_client(sec13d.user_agent(), max_per_second=1.0)
    cache = D13 / "index_pages"
    rows = []
    for acc in pick:
        e = ev[ev.accession == acc].iloc[0]
        path = cache / f"{acc}-index.htm.gz"
        if path.exists():
            html = sec13d.read_gz(path).decode("utf-8", "replace")
        else:
            url = (
                f"https://www.sec.gov/Archives/edgar/data/{int(e.subject_cik)}/"
                f"{acc.replace('-', '')}/{acc}-index.htm"
            )
            html = client.get(url).decode("utf-8", "replace")
            sec13d._atomic_write_gz(path, html.encode("utf-8"))
            time.sleep(1.0)
        _, acc_at = parse_filing_index(html)
        txt = re.sub(r"<[^>]+>", " ", html)
        m = re.search(r"Filing Date\s+(\d{4}-\d{2}-\d{2})", txt)
        rows.append(
            {
                "accession": acc,
                "ticker": e.ticker,
                "session": e.session,
                "header": e.acceptance_dt.strftime("%Y-%m-%d %H:%M:%S"),
                "index_accepted": (
                    acc_at.strftime("%Y-%m-%d %H:%M:%S") if acc_at else None
                ),
                "match": acc_at is not None
                and acc_at.replace(tzinfo=None) == e.acceptance_dt.tz_localize(None),
                "filing_date": m.group(1) if m else None,
                "filed_as_of": e.filed_as_of,
            }
        )
    print(pd.DataFrame(rows).to_string())
    print(f"SEC requests this run: {sess.n_requests}")


# ------------------------------------------------------------------ analyze
def bad_events(ev: pd.DataFrame) -> set[str]:
    out = set()
    for r in ev.itertuples():
        cut = BAD_SYMBOL_BEFORE.get(r.ticker)
        if cut and r.acceptance_dt.tz_localize(None) < pd.Timestamp(cut):
            out.add(r.accession)
    return out


def price_check(ev: pd.DataFrame, panel) -> pd.DataFrame:
    """Last <= 5 DERA P/S prices of the subject CIK (filed before the event,
    730 d) vs the Alpaca raw close of the mapped ticker on the trade date."""
    f = pd.read_parquet(
        DATA / "research" / "hyp" / "form345_ps.parquet",
        columns=["ISSUERCIK", "TRANS_DATE", "TRANS_PRICEPERSHARE", "FILING_DATE"],
    )
    f["cik"] = pd.to_numeric(f.ISSUERCIK, errors="coerce")
    f["td"] = pd.to_datetime(f.TRANS_DATE, errors="coerce")
    f["fd"] = pd.to_datetime(f.FILING_DATE, errors="coerce")
    f["px"] = pd.to_numeric(f.TRANS_PRICEPERSHARE, errors="coerce")
    f = f[(f.px > 0) & f.td.notna() & f.cik.notna()].sort_values("fd")
    by = {c: g for c, g in f.groupby("cik")}
    rows = []
    for r in ev.itertuples():
        day = r.acceptance_dt.tz_localize(None).normalize()
        g = by.get(r.subject_cik)
        d = panel.get(r.ticker)
        n = ok = 0
        if g is not None and d is not None:
            g = g[(g.fd < day) & (g.fd >= day - pd.Timedelta(days=730))].tail(5)
            for q in g.itertuples():
                j = panel.td_before(q.td + pd.Timedelta(days=1))
                if j >= 0 and np.isfinite(d["rc"][j]):
                    n += 1
                    ok += int(0.6 <= q.px / d["rc"][j] <= 1.6)
        rows.append({"accession": r.accession, "n_chk": n, "n_ok": ok})
    return pd.DataFrame(rows)


def lead_report(s: pd.DataFrame, name: str) -> None:
    s = s.sort_values("net_ex")
    print(f"\n== {name}: {split_line(s)}")
    print(
        f"   median {s.net_ex.median() * 1e4:+.0f} bps, hit {(s.net_ex > 0).mean():.2f}"
    )
    for cm in (2, 3):
        print(f"   costs x{cm}: {split_line(s, cm)}")
    tot = s.net_ex.sum()
    for k in (1, 3, 5):
        rest = s.drop(s.net_ex.nlargest(k).index)
        mu, t = cl_t(rest.net_ex, rest.blk)
        print(f"   drop top-{k}: {mu * 1e4:+.1f} bps t={t:.2f} (n={len(rest)})")
    print(
        f"   top-5 trades share of summed net excess: {s.net_ex.nlargest(5).sum() / tot:.2f}"
    )
    tk = s.groupby("ticker").net_ex.sum().sort_values(ascending=False)
    print(
        f"   top-3 tickers share: {tk.head(3).sum() / tot:.2f} {tk.head(3).round(3).to_dict()}"
    )
    y = s.acceptance_dt.dt.year
    by = s.groupby(y).net_ex.agg(["size", "mean"])
    print(
        "   by year:", {int(k): (int(a), round(b * 1e4)) for k, (a, b) in by.iterrows()}
    )
    print(f"   positive years: {(by['mean'] > 0).sum()} of {len(by)}")
    for yy in (2020, 2022):
        z = s[y != yy]
        mu, t = cl_t(z.net_ex, z.blk)
        print(f"   ex-{yy}: {mu * 1e4:+.1f} bps t={t:.2f}")
    rth = s[s.kind.isin(["rth", "open"])]
    mu, t = cl_t(rth.net_ex, rth.blk)
    print(f"   RTH/open fills only: n={len(rth)} {mu * 1e4:+.1f} bps t={t:.2f}")
    print(
        "   by session:",
        s.groupby("session").net_ex.agg(["size", "mean"]).round(4).to_dict("index"),
    )
    print(
        f"   same-day pairs: {(s.acceptance_dt.dt.date.value_counts() > 1).sum()}, blocks {s.blk.nunique()}"
    )
    w = s.win_dollars.dropna()
    if len(w):
        print(
            f"   5-min window $vol median {w.median():,.0f} p25 {w.quantile(.25):,.0f}; "
            f"$10k<=10%: {(1e4 <= .1 * w).mean():.2f}; $100k<=10%: {(1e5 <= .1 * w).mean():.2f}"
        )
    print(
        s[
            [
                "ticker",
                "acceptance_dt",
                "session",
                "kind",
                "exit_reason",
                "gross",
                "net_ex",
            ]
        ]
        .tail(5)
        .to_string()
    )


def lead_placebo(ev: pd.DataFrame, entry: str, exit_: str) -> pd.DataFrame:
    """Same-ticker placebo (existing pre-drawn dates) for one F1 config."""
    import run_13d_study as R  # noqa: E402

    c = R.Ctx()
    f1 = set(ev.loc[ev.F1, "accession"])
    pl = pd.read_parquet(D13 / "placebo_dates_13d.parquet")
    pl = pl[pl.accession.isin(f1)]
    rows = []
    for day, g in pl.groupby("placebo_day"):
        by = R._by_sym(day)
        for r in g.itertuples(index=False):
            _, t = R.trade_rows(
                c,
                {"accession": r.accession, "draw": r.draw},
                r.placebo_ts,
                r.ticker,
                by.get(r.ticker),
                by.get("SPY"),
                (entry,),
                (exit_,),
            )
            rows += t
    return pd.DataFrame(rows)


def pre_drift(ev: pd.DataFrame, panel) -> pd.DataFrame:
    """Raw return from the last bar ending <= t-30 min to p0 (last bar ending
    <= t), same acceptance day 04:00-20:00, for F0 events (leak check)."""
    out = []
    use = ev[ev.F0 & ev.session.isin(["pre", "rth", "ah"])]
    days = use.acceptance_dt.dt.tz_localize(None).dt.normalize()
    for day, g in use.groupby(days):
        mb = load_minute(day)
        if mb is None or not len(mb):
            continue
        for r in g.itertuples():
            b = mb[mb.sym == r.ticker].sort_values("t").reset_index(drop=True)
            b = S.day_bars(b, day)
            p0, _ = S.px_ending_by(b, r.acceptance_dt)
            pm, _ = S.px_ending_by(b, r.acceptance_dt - pd.Timedelta(minutes=30))
            pp, _ = S.px_ending_by(b, r.acceptance_dt + pd.Timedelta(minutes=5))
            out.append(
                {
                    "accession": r.accession,
                    "session": r.session,
                    "F1": r.F1,
                    "pre30": p0 / pm - 1 if np.isfinite(pm) else np.nan,
                    "post5": pp / p0 - 1 if np.isfinite(p0) else np.nan,
                }
            )
    return pd.DataFrame(out)


def hand_check(tr: pd.DataFrame, panel) -> None:
    """Recompute entry VWAP, exit and SPY leg for 5 trades from raw bars."""
    picks = pd.concat(
        [
            cfg(tr, "F1", "d1_pskip", "h5").nlargest(2, "net_ex"),
            cfg(tr, "F0", "d5_pskip", "oco5").sort_values("accession").iloc[[10, 100]],
            cfg(tr, "F0", "d5_pskip", "oco5").query("kind == 'ext'").iloc[[5]],
        ]
    )
    spy = panel.get("SPY")
    for r in picks.itertuples():
        day = r.entry_ts.tz_localize(None).normalize()
        mb = load_minute(day)
        b = mb[mb.sym == r.ticker].sort_values("t")
        w = b[(b.t >= r.entry_ts) & (b.t < r.entry_ts + pd.Timedelta(minutes=5))]
        vwap = (w.vw * w.v).sum() / w.v.sum()
        d = panel.get(r.ticker)
        k = r.entry_idx
        e_adj = vwap * d["factor"][k]
        if r.exit_reason == "time":
            x = d["ac"][r.exit_idx]
        elif r.exit_reason in ("tp", "sl"):
            x = e_adj * (1 + (0.05 if r.exit_reason == "tp" else -0.05))
            if r.exit == "oco8":
                x = e_adj * (1 + (0.08 if r.exit_reason == "tp" else -0.08))
        else:
            x = d["ao"][r.exit_idx]
        sb = mb[mb.sym == "SPY"]
        sw = sb[(sb.t >= r.entry_ts) & (sb.t < r.entry_ts + pd.Timedelta(minutes=5))]
        s_e = (sw.vw * sw.v).sum() / sw.v.sum() * spy["factor"][k]
        s_ret = spy["ac"][r.exit_idx] / s_e - 1
        rem = rth_remainder(b.reset_index(drop=True), _fill_like(r, vwap))
        print(
            f"{r.ticker} {r.entry} {r.exit} {r.entry_ts:%Y-%m-%d %H:%M} kind={r.kind} "
            f"reason={r.exit_reason} | e_adj {r.e_adj:.4f} vs {e_adj:.4f} | "
            f"x_adj {r.x_adj:.4f} vs {x:.4f} | spy {r.spy_ret:+.4f} vs {s_ret:+.4f} | "
            f"rem_hi/lo {rem}"
        )


def _fill_like(r, px):
    from src.research.backtest_v2 import Fill

    return Fill(px, r.entry_idx, r.entry_ts, r.c_in, r.kind, False, r.after_close)


def stage_analyze() -> None:
    ev, tr = load()
    panel = bars13d.panel()

    print(
        "=== 1. independent recompute (guard_ok, net_ex = gross - c_in - c_out - spy)"
    )
    for h, en, ex in CONFIGS:
        print(f"{h} {en} {ex}: {split_line(cfg(tr, h, en, ex))}")

    print("\n=== 2. timestamps")
    use = ev[ev.F0 | ev.F4]
    print(f"seconds == 0 share (F0|F4): {(~use.acceptance_sec_nonzero).mean():.3f}")
    hm = use.acceptance_dt.dt.hour * 60 + use.acceptance_dt.dt.minute
    late = use.F0 & (hm >= 1050) & (use.session == "ah")
    print(
        f"F0 AH accepted >= 17:30: {int(late.sum())}; filed_as_of = next day: "
        f"{(use[late].filed_as_of != use[late].acceptance_dt.dt.strftime('%Y%m%d')).mean():.2f}"
    )
    rp = pd.read_parquet(D13 / "reaction_13d.parquet").merge(
        use[["accession", "session", "F0", "F1"]].assign(late=late), on="accession"
    )
    ah = rp[rp.F0 & (rp.session == "ah")]
    print("F0 AH reaction (mean SPY-excess bps) by accepted >= 17:30:")
    print(
        (
            ah.groupby("late")[["ex_m1", "ex_m5", "ex_m30", "ex_next_open"]].mean()
            * 1e4
        ).round(1)
    )
    dr = pre_drift(ev, panel)
    print("pre-acceptance 30-min drift vs post 5-min move (raw, bps):")
    print((dr.groupby(["F1", "session"])[["pre30", "post5"]].mean() * 1e4).round(1))
    print(dr.groupby(["F1", "session"]).size())

    print("\n=== 3. ticker -> price-series validation")
    pc = price_check(use, panel)
    pc["bad"] = (pc.n_chk > 0) & (pc.n_ok < pc.n_chk / 2)
    print(
        f"events {len(pc)}, with DERA price checks {(pc.n_chk > 0).sum()}, "
        f"flagged {pc.bad.sum()} (incl. IPO/SPAC $10 purchases, preferred, B-shares)"
    )
    bad = bad_events(use)
    print(f"confirmed mis-mapped events (symbol history = later holder): {len(bad)}")
    print(
        use[use.accession.isin(bad)][
            ["ticker", "subject_name", "acceptance_dt", "F0", "F1", "F4"]
        ].to_string()
    )
    for h, en, ex in CONFIGS:
        s = cfg(tr, h, en, ex)
        hit = s[s.accession.isin(bad)]
        print(
            f"{h} {en} {ex}: mis-mapped trades {len(hit)} "
            f"({hit.net_ex.round(4).tolist()}); without: {split_line(s[~s.accession.isin(bad)])}"
        )

    print("\n=== 4. coverage")
    fl = pd.read_parquet(D13 / "fills_13d.parquet")
    no_min = int((~fl[fl.entry == "d5_pskip"].has_minute).sum())
    print(f"F0|F4 events w/o any acceptance-day minute bar: {no_min}")
    print("filled vs unfilled reaction path (mean SPY-excess bps), F1 only:")
    for en in ("d5_pskip", "d1_pskip"):
        f = fl[fl.entry == en][["accession", "filled"]]
        z = rp[rp.F1].merge(f, on="accession")
        print(
            en,
            (
                z.groupby("filled")[
                    ["ex_m5", "ex_m60", "ex_next_open", "ex_day1", "ex_day5"]
                ].mean()
                * 1e4
            )
            .round(0)
            .to_dict("index"),
            z.groupby("filled").size().to_dict(),
        )

    print("\n=== 5. F0 primary diagnostics (train vs holdout)")
    p = cfg(tr, "F0", "d5_pskip", "oco5")
    print(
        p.groupby(["ho", "kind"])
        .agg(
            n=("net_ex", "size"),
            net_ex=("net_ex", "mean"),
            gross=("gross", "mean"),
            spy=("spy_ret", "mean"),
        )
        .round(4)
    )
    print(
        p.groupby(["ho", "exit_reason"])
        .agg(n=("net_ex", "size"), gross=("gross", "mean"))
        .round(4)
    )
    q = p[~p.ho]
    mu, t = cl_t(q.gross - q.spy_ret, q.blk)
    print(
        f"F0 train GROSS excess {mu * 1e4:+.1f} bps t={t:.2f}; median net {q.net_ex.median() * 1e4:+.1f}"
    )
    rr = rp[rp.F0 & (rp.session == "rth")]
    print(
        "F0 RTH reaction m5 / day5 (bps):",
        round(rr.ex_m5.mean() * 1e4, 1),
        round(rr.ex_day5.mean() * 1e4, 1),
    )

    print("\n=== 6. hand-check of 5 trades")
    hand_check(tr, panel)

    print("\n=== 7. lead robustness")
    for h, en, ex in CONFIGS[2:]:
        lead_report(cfg(tr, h, en, ex), f"{h} {en} {ex}")

    stage_placebo(ev, tr)


def stage_placebo(ev: pd.DataFrame | None = None, tr: pd.DataFrame | None = None):
    if ev is None or tr is None:
        ev, tr = load()
    print("\n=== 8. same-ticker placebo for the lead (F1 d1_pskip h5)")
    plt = lead_placebo(ev, "d1_pskip", "h5")
    plt = plt[plt.guard_ok]
    plt["net_ex"] = plt.gross - plt.c_in - plt.c_out - plt.spy_ret
    per = plt.groupby("draw").net_ex.mean() * 1e4
    act = cfg(tr, "F1", "d1_pskip", "h5").net_ex.mean() * 1e4
    print(
        f"placebo trades {len(plt)} over {plt.draw.nunique()} draws "
        f"(avg {len(plt) / max(plt.draw.nunique(), 1):.1f}/draw); per-draw mean bps: "
        f"mean {per.mean():.1f} p95 {per.quantile(.95):.1f} max {per.max():.1f}; actual {act:.1f}"
    )
    print(
        f"pooled placebo mean {plt.net_ex.mean() * 1e4:.1f} bps; draws >= actual: {(per >= act).sum()}"
    )
    print(f"per-draw n: {plt.groupby('draw').size().describe().round(1).to_dict()}")
    # size-matched: means of n_actual trades resampled from the pooled placebo
    n_act = len(cfg(tr, "F1", "d1_pskip", "h5"))
    rng = np.random.default_rng(S.SEED)
    x = plt.net_ex.to_numpy()
    bm = x[rng.integers(0, len(x), size=(10_000, n_act))].mean(1) * 1e4
    print(
        f"size-matched (n={n_act}) placebo means: p95 {np.quantile(bm, .95):.1f} "
        f"p99 {np.quantile(bm, .99):.1f}; P(mean >= actual) = {(bm >= act).mean():.4f}"
    )
    top = plt.nlargest(5, "net_ex")[["ticker", "entry_ts", "kind", "gross", "net_ex"]]
    print(top.to_string())
    print(
        f"placebo pooled by kind: {plt.groupby('kind').net_ex.agg(['size', 'mean']).round(4).to_dict('index')}"
    )


if __name__ == "__main__":
    arg = sys.argv[1:] or ["analyze"]
    if arg[0] == "edgar":
        stage_edgar()
    elif arg[0] == "analyze":
        stage_analyze()
    elif arg[0] == "placebo":
        bars13d.panel()  # repoint the minute store before any load
        stage_placebo()
    else:
        sys.exit(__doc__)

"""Pre-registered news test (``docs/PREREG_NEWS.md``, commit 2d51357).

    python scripts/research/news/run_news_test.py bars   # H2 minute bars (cached)
    python scripts/research/news/run_news_test.py run    # H1 + H2, CSVs + report

H1: prior company news (8-K 72 h / 24 h, Benzinga 72 h) as a filter on the latency
study's liquid CEO/CFO trades (d5_fall entry, h5 exit, costs x1), difference in
mean net excess D=1 - D=0. H2: Benzinga headline drift (lexicon v1), VWAP entry
[t+5, t+10) min, exits h5 close and same-day close, net of 7 bps one-way.
Family K = 7, Holm on holdout p-values, verdict as section 4 of the prereg.

Writes small aggregate CSVs ``results/news/test_*.csv`` and
``results/news/report.md``. No headline text is written anywhere; titles are only
held in memory to classify analyst actions and to re-verify the frozen scores.
Minute bars with VWAP go to ``news_dir()/bars_minute_vw/`` (git-ignored).
"""

from __future__ import annotations

import argparse
import importlib.util
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.research import bars as B  # noqa: E402
from src.research.backtest_v2 import (  # noqa: E402
    RTH_COST,
    event_stats,
    fixed_exit,
    vwap_entry,
)
from src.research.market import DailyPanel  # noqa: E402
from src.research.news import stats as S  # noqa: E402
from src.research.news.benzinga import (  # noqa: E402
    coverage_table,
    load_benzinga,
    prior_news,
)
from src.research.news.lexicon import (  # noqa: E402
    LEXICON_VERSION,
    NEG_PATTERNS,
    POS_PATTERNS,
    headline_score,
)
from src.research.news.paths import data_root, load_env, news_dir  # noqa: E402

ET = "America/New_York"
RESULTS = ROOT / "results" / "news"
DATA_END = pd.Timestamp("2026-12-02")  # latency study's data end (exits)
LAT_HOLDOUT = pd.Timestamp("2026-05-23", tz=ET)  # latency study split (sanity only)
H1_START, H1_END = pd.Timestamp("2016-01-04"), pd.Timestamp("2026-11-24")
H1AB_HOLDOUT = pd.Timestamp("2021-01-01")
H1C_END = pd.Timestamp("2020-06-10")
H1C_HOLDOUT = pd.Timestamp("2019-01-01")
H2_START, H2_END = pd.Timestamp("2016-01-01"), pd.Timestamp("2020-06-10")
H2_HOLDOUT = pd.Timestamp("2019-01-01")
BLOCK = 5  # non-overlapping blocks of 5 entry trading days
ALPHA = 0.05
H1_MIN_EFFECT = 0.0050
H2_MIN_EFFECT = 0.0025
EXPECTED_UNIVERSE = (30242, 4058, 3757)
FAMILY = ["H1a", "H1b", "H1c", "H2a", "H2b", "H2c", "H2d"]
H2_SPECS = {  # id: (side, hold in trading days after the entry day)
    "H2a": (1, 5),
    "H2b": (-1, 5),
    "H2c": (1, 0),
    "H2d": (-1, 0),
}
# Analyst-action headline type (descriptive split only): the lexicon's own analyst
# patterns (rating changes, initiations, price-target moves), no new words.
ANALYST_PATS = [
    p
    for p in POS_PATTERNS + NEG_PATTERNS
    if any(k in p for k in ("upgrade", "downgrade", "initiat", "price target"))
]

IMPLEMENTATION_NOTES = """
## 4. Implementation choices where the prereg is silent (conservative reading)

1. **Standard errors / p-values.** CR1 cluster-robust SE (factor
   G/(G-1)·(N-1)/(N-K), slightly larger than CR0) and a t(G-1) reference for p. The
   sanity reproduction uses the latency study's own CR0 `event_stats`.
2. **Blocks** = `entry_idx // 5` on the trading calendar (the latency study's
   cluster key for h5), assigned by the entry day.
3. **Bootstrap.** Percentile CI; each resample draws G blocks with replacement; a
   fresh generator seeded 20261204 per hypothesis and period; resamples without a
   D=1 or D=0 trade are discarded (none occurred; `boot_invalid` in
   `test_family.csv`).
4. **"Same-minute stamps excluded"** is applied to all three flags: a news item
   counts iff `a - h < p < floor_minute(a)`. For the 8-K flag this is stricter than
   `sec_8k.prior_news_flags` (`[a - h, a)`).
5. **8-K originals** = `form == "8-K"` (no 8-K/A, no 6-K); issuer CIK from
   `event_cik.parquet` (all 4,652 H1 events matched, method `issuer_flag`).
6. **H1c coverage**: `benzinga.prior_news` with coverage computed on the full
   archive (incl. roundups), counting non-roundup headlines only, plus the explicit
   bound acceptance date <= 2020-06-10.
7. **H1 sample** = the latency study's trade set for `r_liquid_ceocfo` /
   `d5_fall` / `h5` (minute-coverage filter, factor-jump guard, issuer dedupe via
   `rule_events` imported from `run_latency_study.py`), restricted to acceptance
   2016-01-04..2026-11-24 (nothing fell outside).
8. **Pass conditions 3 and 4** (economic size, costs x2) are evaluated on the
   holdout estimate; "same sign in discovery" = sign(discovery estimate) ==
   sign(holdout estimate).
9. **INCONCLUSIVE bar**: H1a (two-sided, no predicted sign) needs the same sign in
   both periods; H2a needs the predicted sign (> 0) in both periods; plus holdout
   |t| >= 1.5.
10. **H2 entry** = `backtest_v2.vwap_entry` (delay 5 min, 5-min window, >= $100k in
    the window), times that day's factor (adj/raw close); SPY VWAP in the same
    window (no $ gate), prior-close fallback as in the latency study. A trade whose
    window was not fully inside RTH would have been dropped (none occurred, so the
    7 bps RTH cost applies to every H2 trade). Exits: `fixed_exit` with hold 5 / 0
    on the adjusted close (delisting -> last valid close).
11. **No factor-jump guard for H2** (not in the prereg); the guarded numbers are
    shown as a sensitivity row only.
12. **H2 bars**: new cache `news_dir()/bars_minute_vw/` (1-min SIP raw bars
    09:25-15:50 ET with `vw`), because the spot-check cache has no VWAP column.
13. **H2 universe check**: 30,242 rows, 4,058 score > 0, 3,757 score < 0; titles
    joined back by ticker + stamp + normalised title and re-scored with lexicon v1:
    100 % identical.
14. **Headline type** (descriptive): "analyst action" = the title matches one of
    the lexicon's six analyst patterns (upgrade, downgrade, initiation with
    rating, price-target raise/cut); no new words.
15. **Alpaca/fiscal.ai split** (descriptive): events accepted 2026-05-01..2026-11-24,
    an article tagged with the ticker in `(a - 72 h, floor_minute(a))` by
    `created_at` (a batch stamp, often hours late).

## 5. Limitations

- Declared in advance (prereg section 6): Benzinga per-ticker cap (H2 tilted to
  mid caps; H1c only for covered events), H2 tickers limited to the insider bar
  store (mild selection on a future attribute), the 2020 crash inside the H2
  holdout, spot-check bars overlapping some H2 windows (unsigned).
- Short H2 trades assume zero borrow fee and no locate failures (optimistic).
- H1c holdout is small (516 events, 68 blocks); H2 holdouts have ~73 blocks, so
  the clustered SEs carry real small-sample uncertainty.
- 8-K acceptance follows the wire release; a filing accepted shortly before the
  Form 4 may describe news that was public earlier, which this flag cannot date.
- The H1 family reuses the burned latency-study sample: the pooled mean was known;
  only the split by prior news is new.
"""


# ======================================================================= bars
def bar_cache() -> Path:
    p = news_dir() / "bars_minute_vw"
    p.mkdir(parents=True, exist_ok=True)
    return p


def fetch_day_bars_vw(client, day: pd.Timestamp, syms: set[str]) -> pd.DataFrame:
    """1-min raw SIP bars 09:25-15:50 ET of ``day`` with VWAP (cached, additive).

    Same layout as ``spotcheck_alpaca_news.fetch_day_bars`` (one parquet per day +
    a ``.syms`` side file of requested symbols) but keeps ``vw`` for VWAP fills.
    """
    fp = bar_cache() / f"{day:%Y-%m-%d}.parquet"
    side = fp.with_suffix(".syms")
    have = set(side.read_text().split()) if side.exists() else set()
    need = sorted(set(syms) - have)
    old = pd.read_parquet(fp) if fp.exists() else None
    if need and client is not None:
        s = (day.tz_localize(ET) + pd.Timedelta(hours=9, minutes=25)).tz_convert("UTC")
        e = (day.tz_localize(ET) + pd.Timedelta(hours=15, minutes=50)).tz_convert("UTC")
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
        new = new[["sym", "t", "c", "v", "vw"]] if len(new) else new
        old = new if old is None else pd.concat([old, new], ignore_index=True)
        old.to_parquet(fp, index=False)
        side.write_text("\n".join(sorted(have | set(need))))
    if old is None or not len(old):
        return pd.DataFrame(columns=["sym", "t", "c", "v", "vw"])
    old = old.copy()
    old["t"] = pd.to_datetime(old["t"], utc=True).dt.tz_convert(ET)
    return old


def h2_universe() -> pd.DataFrame:
    u = pd.read_parquet(
        news_dir() / "benzinga" / f"drift_universe_{LEXICON_VERSION}.parquet"
    )
    got = (len(u), int((u["score"] > 0).sum()), int((u["score"] < 0).sum()))
    if got != EXPECTED_UNIVERSE:
        raise RuntimeError(f"drift universe {got} != frozen {EXPECTED_UNIVERSE}")
    return u


def stage_bars(per_minute: int) -> None:
    u = h2_universe()
    s = u[u["score"] != 0]
    need = {d: set(g) | {"SPY"} for d, g in s.groupby("day")["ticker"]}
    load_env()
    client = B.AlpacaBars(per_minute=per_minute)
    for k, (d, syms) in enumerate(sorted(need.items())):
        fetch_day_bars_vw(client, d, syms)
        if k % 50 == 0:
            print(f"bars {k}/{len(need)} days, req={client.n_requests}", flush=True)
    print(f"bar days {len(need)}, requests {client.n_requests}")


# ======================================================================= helpers
def _latency_module():
    fp = ROOT / "scripts" / "research" / "run_latency_study.py"
    spec = importlib.util.spec_from_file_location("run_latency_study", fp)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def prior_counts(
    ev_key: pd.Series,
    ev_t: pd.Series,
    news_key: pd.Series,
    news_t: pd.Series,
    hours: float,
) -> pd.Series:
    """#news with the same key stamped in (t - hours, floor_minute(t)).

    Strictly before the acceptance and same-minute stamps excluded (prereg
    section 2). NaN where the event key is missing.
    """
    w = np.timedelta64(int(pd.Timedelta(hours=hours).value), "ns")
    t = pd.to_datetime(ev_t).dt.tz_convert("UTC")
    cut = t.dt.floor("min")
    by = {
        k: np.sort(g.to_numpy(dtype="datetime64[ns]"))
        for k, g in pd.to_datetime(news_t).dt.tz_convert("UTC").groupby(news_key)
    }
    out = pd.Series(np.nan, index=ev_key.index)
    ok = ev_key.notna()
    for k, idx in ev_key[ok].groupby(ev_key[ok]).groups.items():
        arr = by.get(k)
        if arr is None:
            out.loc[idx] = 0.0
            continue
        a = t.loc[idx].to_numpy(dtype="datetime64[ns]")
        c = cut.loc[idx].to_numpy(dtype="datetime64[ns]")
        hi = np.searchsorted(arr, c, "left")  # p < floor_minute(a)
        lo = np.searchsorted(arr, a - w, "right")  # p > a - h
        out.loc[idx] = np.maximum(hi - lo, 0).astype(float)
    return out


def cell(x: pd.DataFrame, y: str = "y", gross: str = "gross", net: str = "net"):
    """N, gross/net/outcome means (bps), median, hit rate, x2-cost mean."""
    if not len(x):
        return {"n": 0}
    return {
        "n": len(x),
        "gross_bps": x[gross].mean() * 1e4,
        "net_bps": x[net].mean() * 1e4,
        "mean_bps": x[y].mean() * 1e4,
        "median_bps": x[y].median() * 1e4,
        "hit": float((x[y] > 0).mean()),
        "mean_x2_bps": x[y + "2"].mean() * 1e4,
    }


# ======================================================================= H1
def build_h1(panel: DailyPanel) -> tuple[pd.DataFrame, dict]:
    lat = _latency_module()
    rd = data_root() / "research"
    ev = pd.read_parquet(rd / "events.parquet")
    tr = pd.read_parquet(rd / "trades_long.parquet")
    cov = pd.read_parquet(rd / "minute_coverage.parquet")
    ok_ids = set(cov.loc[cov["has_minute"], "event_id"])
    ev = ev[ev["liquid"]]
    meta = ev.set_index("event_id")[
        ["ticker", "acceptance_dt", "session", "acc_date", "accession"]
    ]
    tr = tr[(tr["mode"] == "d5_fall") & (tr["exit"] == "h5")]
    tr = tr[tr["event_id"].isin(ok_ids)].join(meta, on="event_id")
    # factor-jump guard exactly as run_latency_study.stage_analyze (row-wise)
    fr = np.ones(len(tr))
    for sym, ix in tr.groupby("ticker").indices.items():
        d = panel.get(sym)
        ff = pd.Series(d["factor"]).ffill().to_numpy()
        fr[ix] = ff[tr["exit_idx"].values[ix]] / ff[tr["entry_idx"].values[ix]]
        panel.drop(sym)
    bad = ~(np.abs(np.log(fr)) <= 0.10)
    tr = tr[~bad]
    er = lat.rule_events(ev, "r_liquid_ceocfo")
    er = er[er["event_id"].isin(ok_ids)]
    h = tr[tr["event_id"].isin(set(er["event_id"]))].copy()
    h["net"] = h["gross"] - h["c_in"] - h["c_out"]
    h["y"] = h["net"] - h["spy_ret"]
    h["y2"] = h["gross"] - 2 * (h["c_in"] + h["c_out"]) - h["spy_ret"]
    h["block"] = h["entry_idx"] // BLOCK
    h["year"] = h["acceptance_dt"].dt.year
    info = {"factor_guard_rows_d5_h5": int(bad.sum()), "rule_events": len(er)}
    return h.reset_index(drop=True), info


def sanity(h: pd.DataFrame) -> pd.DataFrame:
    ref = pd.read_csv(ROOT / "results" / "latency_event_stats.csv")
    ref = ref[
        (ref["rule"] == "r_liquid_ceocfo")
        & (ref["mode"] == "d5_fall")
        & (ref["exit"] == "h5")
        & (ref["cost_mult"] == 1)
        & (ref["dim"] == "all")
    ].set_index("split")
    rows = []
    for split, m in (
        ("IS", h["acceptance_dt"] < LAT_HOLDOUT),
        ("HO", h["acceptance_dt"] >= LAT_HOLDOUT),
    ):
        st = event_stats(h.loc[m, "y"], h.loc[m, "block"])
        r = ref.loc[split]
        rows.append(
            {
                "split": split,
                "n": st["n"],
                "ex_mean_bps": st["mean_bps"],
                "ex_t_cl": st.get("t_cl"),
                "ref_n": int(r["ex_n"]),
                "ref_ex_mean_bps": r["ex_mean_bps"],
                "ref_ex_t_cl": r["ex_t_cl"],
            }
        )
    st = event_stats(h["y"], h["block"])
    rows.append(
        {
            "split": "pooled",
            "n": st["n"],
            "ex_mean_bps": st["mean_bps"],
            "ex_t_cl": st["t_cl"],
        }
    )
    out = pd.DataFrame(rows)
    out["match"] = (out["n"] == out["ref_n"]) & (
        (out["ex_mean_bps"] - out["ref_ex_mean_bps"]).abs() < 0.01
    )
    out["match"] = out["match"].where(out["ref_n"].notna())
    out["ref_n"] = out["ref_n"].astype("Int64")
    return out


def h1_flags(h: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    nd = news_dir()
    emap = pd.read_parquet(nd / "sec8k" / "event_cik.parquet")
    k8 = pd.read_parquet(nd / "sec8k" / "sec8k.parquet")
    k8 = k8[k8["form"] == "8-K"].dropna(subset=["acceptance_dt"])
    h = h.merge(emap[["accession", "cik", "method"]], on="accession", how="left")
    info = {
        "h1ab_no_cik": int(h["cik"].isna().sum()),
        "h1ab_cik_method": h["method"].value_counts(dropna=False).to_dict(),
    }
    key = h["cik"].astype("float")
    for hrs, nm in ((72, "D_H1a"), (24, "D_H1b")):
        n = prior_counts(
            key, h["acceptance_dt"], k8["cik"].astype(float), k8["acceptance_dt"], hrs
        )
        h[nm] = (n > 0).where(n.notna())
    k202 = k8[k8["item_202"]]
    n202 = prior_counts(
        key, h["acceptance_dt"], k202["cik"].astype(float), k202["acceptance_dt"], 72
    )
    h["H1a_item202"] = (n202 > 0).where(n202.notna())
    # Benzinga (H1c): coverage from the full archive, non-roundup headlines only
    news = load_benzinga()
    cov = coverage_table(news)
    nr = news[~news["is_roundup"]]
    p = prior_news(h, nr, 72, coverage=cov)
    d = p["has_prior"].astype("float")
    d[h["acc_date"] > H1C_END] = np.nan
    h["D_H1c"] = d
    info["h1c_covered"] = int(h["D_H1c"].notna().sum())
    info["h1c_in_span"] = int((h["acc_date"] <= H1C_END).sum())
    return h, info


def alpaca_flag(h: pd.DataFrame) -> pd.Series:
    a = pd.read_parquet(
        news_dir() / "alpaca" / "news_all.parquet", columns=["created_at", "symbols"]
    )
    a = a.explode("symbols").dropna(subset=["symbols"])
    n = prior_counts(h["ticker"], h["acceptance_dt"], a["symbols"], a["created_at"], 72)
    m = (h["acc_date"] >= "2026-05-01") & (h["acc_date"] <= H1_END)
    return (n > 0).where(m)


# ======================================================================= H2
def build_h2(panel: DailyPanel) -> tuple[pd.DataFrame, dict]:
    u = h2_universe()
    # re-verify the frozen scores from titles (in memory only)
    news = load_benzinga()[["ticker", "published_utc", "title_norm", "title"]]
    u = u.merge(news, on=["ticker", "published_utc", "title_norm"], how="left")
    if u["title"].isna().any() or len(u) != EXPECTED_UNIVERSE[0]:
        raise RuntimeError("title join back failed")
    rescore = u["title"].map(headline_score)
    if not (rescore == u["score"]).all():
        raise RuntimeError("lexicon v1 rescore differs from the frozen universe")
    rx = re.compile("|".join(rf"\b(?:{p})\b" for p in ANALYST_PATS), re.IGNORECASE)
    u["analyst"] = u["title"].map(lambda s: bool(rx.search(s)))
    u = u.drop(columns=["title"])
    s = u[u["score"] != 0].copy()
    s["side"] = np.where(s["score"] > 0, 1, -1)
    cal, pos = panel.cal, panel.pos
    last_idx = int(cal.searchsorted(DATA_END, "right")) - 1
    spy = panel.get("SPY")
    rows, skip = [], {
        "no_daily": 0,
        "no_bar_or_lt_100k": 0,
        "not_rth": 0,
        "no_factor": 0,
    }
    skip_exit = {0: 0, 5: 0}
    n_no_minute = 0  # subset of no_bar_or_lt_100k: no minute bar that day at all
    for day, g in s.groupby("day"):
        mb = fetch_day_bars_vw(None, day, set())
        by = {}
        if len(mb):
            mb = mb.sort_values(["sym", "t"])
            by = {k: x.reset_index(drop=True) for k, x in mb.groupby("sym")}
        spy_b = by.get("SPY")
        for r in g.itertuples(index=False):
            d = panel.get(r.ticker)
            if d is None:
                skip["no_daily"] += 1
                continue
            f = vwap_entry(by.get(r.ticker), r.published_et, 5, pos)
            if f is None:
                skip["no_bar_or_lt_100k"] += 1
                n_no_minute += r.ticker not in by
                continue
            if f.kind != "rth":
                skip["not_rth"] += 1
                continue
            if not np.isfinite(d["factor"][f.day_idx]):
                skip["no_factor"] += 1
                continue
            sf = vwap_entry(spy_b, f.ts, 0, pos, min_dollars=0.0)
            spy_px = sf.price if sf is not None else np.nan
            if not np.isfinite(spy_px):
                spy_px = (
                    spy["rc"][f.day_idx - 1]
                    * spy["factor"][f.day_idx - 1]
                    / spy["factor"][f.day_idx]
                )
            spy_e = spy_px * spy["factor"][f.day_idx]
            e_adj = f.price * d["factor"][f.day_idx]
            ff = pd.Series(d["factor"]).ffill().to_numpy()
            for hold in (0, 5):
                res = fixed_exit(f, d, hold, last_idx)
                if res is None:
                    skip_exit[hold] += 1
                    continue
                x_idx, x_adj = res
                rows.append(
                    {
                        "ticker": r.ticker,
                        "published_et": r.published_et,
                        "day": day,
                        "score": r.score,
                        "side": r.side,
                        "analyst": r.analyst,
                        "hold": hold,
                        "entry_idx": f.day_idx,
                        "stock_ret": x_adj / e_adj - 1,
                        "spy_ret": spy["ac"][x_idx] / spy_e - 1,
                        "c_in": f.cost,
                        "c_out": RTH_COST,
                        "factor_jump": bool(
                            abs(np.log(ff[x_idx] / ff[f.day_idx])) > 0.10
                        ),
                    }
                )
        for tk in g["ticker"].unique():
            panel.drop(tk)
    t = pd.DataFrame(rows)
    t["gross"] = t["side"] * (t["stock_ret"] - t["spy_ret"])
    t["net"] = t["gross"] - t["c_in"] - t["c_out"]
    t["y"] = t["net"]
    t["y2"] = t["gross"] - 2 * (t["c_in"] + t["c_out"])
    t["block"] = t["entry_idx"] // BLOCK
    t["year"] = t["day"].dt.year
    info = {
        "universe": len(u),
        "pos": int((u["score"] > 0).sum()),
        "neg": int((u["score"] < 0).sum()),
        "signed": len(s),
        **{f"skip_{k}": v for k, v in skip.items()},
        **{f"skip_exit_h{k}": v for k, v in skip_exit.items()},
        "skip_no_minute_bar_at_all": n_no_minute,
        "analyst_patterns": len(ANALYST_PATS),
    }
    return t, info


# ======================================================================= tests
def h1_frames(h: pd.DataFrame) -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    """id -> (discovery frame, holdout frame) with column D."""
    out = {}
    span = (h["acc_date"] >= H1_START) & (h["acc_date"] <= H1_END)
    for hid in ("H1a", "H1b", "H1c"):
        x = h[span & h[f"D_{hid}"].notna()].copy()
        x["D"] = x[f"D_{hid}"].astype(float)
        cut = H1C_HOLDOUT if hid == "H1c" else H1AB_HOLDOUT
        out[hid] = (x[x["acc_date"] < cut], x[x["acc_date"] >= cut])
    return out


def h2_frames(t: pd.DataFrame) -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    out = {}
    span = (t["day"] >= H2_START) & (t["day"] <= H2_END)
    for hid, (side, hold) in H2_SPECS.items():
        x = t[span & (t["side"] == side) & (t["hold"] == hold)]
        out[hid] = (x[x["day"] < H2_HOLDOUT], x[x["day"] >= H2_HOLDOUT])
    return out


def test_h1(x: pd.DataFrame) -> dict:
    r = S.diff_test(x["y"], x["D"], x["block"])
    r2 = S.diff_test(x["y2"], x["D"], x["block"])
    ci = S.block_bootstrap_ci(
        x["y"].to_numpy(), x["block"].to_numpy(), x["D"].to_numpy()
    )
    c1, c0 = cell(x[x["D"] == 1]), cell(x[x["D"] == 0])
    return {
        "n": r["n"],
        "n1": r["n1"],
        "n0": r["n0"],
        "est_bps": r["diff"] * 1e4,
        "se_bps": r["se"] * 1e4,
        "t": r["t"],
        "p_two": r["p_two"],
        "p_one": np.nan,
        "p_family": r["p_two"],
        "ci_lo_bps": ci["lo"] * 1e4,
        "ci_hi_bps": ci["hi"] * 1e4,
        "boot_invalid": ci["n_invalid"],
        "est_x2_bps": r2["diff"] * 1e4,
        "n_clusters": r.get("n_clusters"),
        "D1_gross_bps": c1.get("gross_bps"),
        "D1_net_bps": c1.get("net_bps"),
        "D1_mean_bps": c1.get("mean_bps"),
        "D1_median_bps": c1.get("median_bps"),
        "D1_hit": c1.get("hit"),
        "D0_gross_bps": c0.get("gross_bps"),
        "D0_net_bps": c0.get("net_bps"),
        "D0_mean_bps": c0.get("mean_bps"),
        "D0_median_bps": c0.get("median_bps"),
        "D0_hit": c0.get("hit"),
    }


def test_h2(x: pd.DataFrame) -> dict:
    r = S.mean_test(x["y"], x["block"])
    ci = S.block_bootstrap_ci(x["y"].to_numpy(), x["block"].to_numpy())
    c = cell(x)
    return {
        "n": r["n"],
        "est_bps": r["mean"] * 1e4,
        "se_bps": r["se"] * 1e4,
        "t": r["t"],
        "p_two": r["p_two"],
        "p_one": r["p_one"],
        "p_family": r["p_one"],
        "ci_lo_bps": ci["lo"] * 1e4,
        "ci_hi_bps": ci["hi"] * 1e4,
        "boot_invalid": ci["n_invalid"],
        "est_x2_bps": c.get("mean_x2_bps"),
        "n_clusters": r.get("n_clusters"),
        "gross_bps": c.get("gross_bps"),
        "net_bps": c.get("net_bps"),
        "median_bps": c.get("median_bps"),
        "hit": c.get("hit"),
    }


def family_table(frames: dict) -> pd.DataFrame:
    rows = []
    for hid in FAMILY:
        disc, ho = frames[hid]
        fn = test_h1 if hid.startswith("H1") else test_h2
        for period, x in (("discovery", disc), ("holdout", ho)):
            rows.append({"id": hid, "period": period, **fn(x)})
    tab = pd.DataFrame(rows)
    ho = tab["period"] == "holdout"
    tab.loc[ho, "p_holm"] = S.holm(tab.loc[ho, "p_family"].to_numpy())
    for c in ("n", "n1", "n0", "n_clusters", "boot_invalid"):
        tab[c] = tab[c].astype("Int64")
    return tab


def decide(tab: pd.DataFrame) -> tuple[pd.DataFrame, str, list[str]]:
    d = tab[tab["period"] == "discovery"].set_index("id")
    h = tab[tab["period"] == "holdout"].set_index("id")
    rows, why = [], []
    for hid in FAMILY:
        is_h1 = hid.startswith("H1")
        c1 = bool(h.at[hid, "p_holm"] < ALPHA)
        c2 = bool(np.sign(d.at[hid, "est_bps"]) == np.sign(h.at[hid, "est_bps"]) != 0)
        if is_h1:
            c3 = bool(abs(h.at[hid, "est_bps"]) >= H1_MIN_EFFECT * 1e4)
            c4 = True
        else:
            c3 = bool(h.at[hid, "est_bps"] >= H2_MIN_EFFECT * 1e4)
            c4 = bool(h.at[hid, "est_x2_bps"] > 0)
        rows.append(
            {
                "id": hid,
                "holm_p_lt_05": c1,
                "same_sign_discovery": c2,
                "economic_size": c3,
                "x2_cost_positive": c4 if not is_h1 else np.nan,
                "pass": c1 and c2 and c3 and c4,
            }
        )
    gate = pd.DataFrame(rows).set_index("id")
    if gate["pass"].any():
        return (
            gate,
            "GO",
            [f"{i} passes all four conditions" for i in gate.index[gate["pass"]]],
        )
    # INCONCLUSIVE: a primary with a consistent (H1a, two-sided) / predicted (H2a,
    # > 0) sign in both periods and holdout |t| >= 1.5 (conservative reading).
    for hid in ("H1a", "H2a"):
        sd, sh = np.sign(d.at[hid, "est_bps"]), np.sign(h.at[hid, "est_bps"])
        consistent = sd == sh != 0 if hid == "H1a" else (sd > 0 and sh > 0)
        big = abs(h.at[hid, "t"]) >= 1.5
        why.append(
            f"{hid}: discovery sign {sd:+.0f}, holdout sign {sh:+.0f}, "
            f"holdout t {h.at[hid, 't']:.2f} -> "
            f"{'meets' if consistent and big else 'does not meet'} the INCONCLUSIVE bar"
        )
        if consistent and big:
            return gate, "INCONCLUSIVE", why
    return gate, "NO-GO", why


# ======================================================================= descriptives
def descriptives(h: pd.DataFrame, t: pd.DataFrame) -> pd.DataFrame:
    rows = []

    def add(hyp, dim, grp, x):
        rows.append({"hyp": hyp, "dim": dim, "group": str(grp), **cell(x)})

    fr1 = h1_frames(h)
    for hid in ("H1a", "H1b", "H1c"):
        x = pd.concat(fr1[hid])
        for dv in (1.0, 0.0):
            xd = x[x["D"] == dv]
            lab = f"D={int(dv)}"
            add(hid, "cell", lab, xd)
            for y, g in xd.groupby("year"):
                add(hid, f"year:{lab}", y, g)
            for ss, g in xd.groupby("session"):
                add(hid, f"session:{lab}", ss, g)
    x = pd.concat(fr1["H1a"])
    add("H1a", "item202", "D=1 with Item 2.02", x[x["H1a_item202"] == 1])
    add(
        "H1a",
        "item202",
        "D=1 other 8-K only",
        x[(x["D"] == 1) & (x["H1a_item202"] == 0)],
    )
    add("H1a", "item202", "D=0", x[x["D"] == 0])
    al = h[h["D_alpaca"].notna()]
    for dv in (1.0, 0.0):
        add("alpaca_72h", "cell", f"D={int(dv)}", al[al["D_alpaca"] == dv])
    fr2 = h2_frames(t)
    for hid in H2_SPECS:
        x = pd.concat(fr2[hid])
        add(hid, "cell", "all", x)
        for y, g in x.groupby("year"):
            add(hid, "year", y, g)
        for a, g in x.groupby("analyst"):
            add(hid, "headline_type", "analyst action" if a else "other", g)
        add(
            hid,
            "sensitivity",
            "excl factor jump >10% (not a gate)",
            x[~x["factor_jump"]],
        )
    return pd.DataFrame(rows)


# ======================================================================= report
def _f(v, nd=1):
    if isinstance(v, str):
        return v
    if v is None or v is pd.NA or (isinstance(v, float) and not np.isfinite(v)):
        return "-"
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if isinstance(v, (int, np.integer)):
        return f"{v:,}"
    return f"{v:,.{nd}f}"


def md_table(df: pd.DataFrame, cols: list[str], nd: dict | None = None) -> str:
    nd = nd or {}
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(_f(r[c], nd.get(c, 1)) for c in cols) + " |")
    return "\n".join(out)


def write_report(san, tab, gate, verdict, why, desc, info) -> None:
    ho = tab[tab["period"] == "holdout"].copy()
    di = tab[tab["period"] == "discovery"].copy()
    nd3 = {
        "t": 2,
        "p_two": 4,
        "p_one": 4,
        "p_holm": 4,
        "D1_hit": 3,
        "D0_hit": 3,
        "hit": 3,
    }
    h1c = ["id", "n", "n1", "n0", "D1_gross_bps", "D1_mean_bps", "D1_median_bps"]
    h1c += ["D1_hit", "D0_gross_bps", "D0_mean_bps", "D0_median_bps", "D0_hit"]
    h1c += ["est_bps", "t", "p_two", "p_holm", "ci_lo_bps", "ci_hi_bps", "est_x2_bps"]
    h2c = [
        "id",
        "n",
        "gross_bps",
        "net_bps",
        "median_bps",
        "hit",
        "t",
        "p_one",
        "p_two",
    ]
    h2c += ["p_holm", "ci_lo_bps", "ci_hi_bps", "est_x2_bps"]
    is1 = ho["id"].str.startswith("H1")
    d1 = di["id"].str.startswith("H1")
    L = []
    L.append("# News test: results of the pre-registered study\n")
    L.append(
        "Pre-registration: `docs/PREREG_NEWS.md` (commit 2d51357, written before any "
        "return below was computed). Code: `scripts/research/news/run_news_test.py`, "
        "`src/research/news/stats.py`. Aggregates: `results/news/test_*.csv`.\n"
    )
    L.append(
        "> **The verdict section of this report will be reviewed by a red team.** "
        "Numbers are produced mechanically by the script; the verdict follows "
        "section 4 of the prereg with no discretion.\n"
    )
    L.append("## 0. Sanity reproduction (burned number, not a test)\n")
    L.append(
        "Latency study, rule `r_liquid_ceocfo`, entry `d5_fall`, exit `h5`, costs x1, "
        "net excess vs SPY, t clustered by 5-trading-day blocks (CR0, as there). "
        "Reference: `results/latency_event_stats.csv`.\n"
    )
    L.append(
        md_table(
            san,
            [
                "split",
                "n",
                "ex_mean_bps",
                "ex_t_cl",
                "ref_n",
                "ref_ex_mean_bps",
                "ref_ex_t_cl",
                "match",
            ],
            {"ex_mean_bps": 2, "ex_t_cl": 3, "ref_ex_mean_bps": 2, "ref_ex_t_cl": 3},
        )
        + "\n"
    )
    L.append("## 1. Family of K = 7 (configs tried = exactly these 7)\n")
    L.append(
        "Outcome units: bps per trade. H1 = difference in mean net excess D=1 minus "
        "D=0 (two-sided). H2 = mean net outcome (side x (stock TR - SPY TR) - 7 bps "
        "one-way x2), one-sided p in the predicted direction (> 0) used for Holm; "
        "two-sided shown. t: OLS with CR1 cluster-robust SE, clusters = "
        "non-overlapping blocks of 5 entry trading days, t(G-1) reference. CI: 95% "
        "percentile block bootstrap (10,000 resamples of the blocks, seed 20261204). "
        "Holm over the 7 holdout p-values. `est_x2`: same statistic at costs x2. "
        "H1 columns: `D1_gross` = mean raw stock return before costs (not excess), "
        "`D1_mean` / `D1_median` / `D1_hit` = net excess (the outcome); same for D0. "
        "H2 columns: `gross` = side x excess before costs, `net` = outcome.\n"
    )
    L.append(
        "### H1 holdout (H1a/b: 2021-01-01..2026-11-24; H1c: 2019-01-01..2020-06-10)\n"
    )
    L.append(md_table(ho[is1], h1c, nd3) + "\n")
    L.append(
        "### H1 discovery (H1a/b: 2016-01-04..2020-12-31; H1c: 2016-01-04..2018-12-31)\n"
    )
    L.append(md_table(di[d1], [c for c in h1c if c != "p_holm"], nd3) + "\n")
    L.append("### H2 holdout (2019-01-01..2020-06-10)\n")
    L.append(md_table(ho[~is1], h2c, nd3) + "\n")
    L.append("### H2 discovery (2016-01-01..2018-12-31)\n")
    L.append(md_table(di[~d1], [c for c in h2c if c != "p_holm"], nd3) + "\n")
    L.append("### Pass conditions (section 4)\n")
    g = gate.reset_index()
    L.append(
        md_table(
            g,
            [
                "id",
                "holm_p_lt_05",
                "same_sign_discovery",
                "economic_size",
                "x2_cost_positive",
                "pass",
            ],
        )
        + "\n"
    )
    L.append("## 2. Verdict (section 4) -- to be red-teamed\n")
    L.append(f"**{verdict}**\n")
    for w in why:
        L.append(f"- {w}")
    L.append("")
    L.append("## 3. Reported regardless (section 5; not gates)\n")
    L.append(
        "Bps per trade; `mean` = outcome (H1 net excess, H2 net), `x2` = costs x2.\n"
    )
    cols = [
        "hyp",
        "dim",
        "group",
        "n",
        "gross_bps",
        "net_bps",
        "mean_bps",
        "median_bps",
        "hit",
        "mean_x2_bps",
    ]
    sel = desc[~desc["dim"].str.startswith("year")]
    L.append(md_table(sel, cols, {"hit": 3}) + "\n")
    L.append("### Per-year means (bps per trade, n in parentheses; both periods)\n")
    yr = desc[desc["dim"].str.startswith("year")].copy()
    yr["col"] = yr["hyp"] + yr["dim"].str.replace("year", "").str.replace(":", " ")
    yr["v"] = [f"{m:,.0f} ({n})" for m, n in zip(yr["mean_bps"], yr["n"], strict=True)]
    pv = yr.pivot(index="group", columns="col", values="v").fillna("-")
    pv = pv.reset_index().rename(columns={"group": "year"})
    L.append(md_table(pv, list(pv.columns)) + "\n")
    L.append(IMPLEMENTATION_NOTES)
    L.append("### Data funnel\n")
    for k, v in info.items():
        L.append(f"- `{k}`: {v}")
    L.append("")
    (RESULTS / "report.md").write_text("\n".join(L), encoding="utf-8")


# ======================================================================= main
def stage_run() -> None:
    B.BAR_DIR = str(data_root() / "bars")
    RESULTS.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    panel = DailyPanel()
    h, info1 = build_h1(panel)
    san = sanity(h)
    print(san.to_string(index=False), flush=True)
    h, info_f = h1_flags(h)
    h["D_alpaca"] = alpaca_flag(h)
    t, info2 = build_h2(panel)
    frames = {**h1_frames(h), **h2_frames(t)}
    tab = family_table(frames)
    gate, verdict, why = decide(tab)
    desc = descriptives(h, t)
    n_sig = int(((t["hold"] == 5)).sum())
    info = {**info1, **info_f, **info2, "h2_trades_h5": n_sig}
    info["h2_share_skipped_liquidity"] = round(
        info2["skip_no_bar_or_lt_100k"] / info2["signed"], 4
    )
    san.to_csv(RESULTS / "test_sanity.csv", index=False)
    tab.to_csv(RESULTS / "test_family.csv", index=False)
    gate.reset_index().to_csv(RESULTS / "test_gate.csv", index=False)
    desc.to_csv(RESULTS / "test_descriptives.csv", index=False)
    pd.Series(info, dtype=object).rename("value").to_csv(
        RESULTS / "test_funnel.csv", index_label="key"
    )
    write_report(san, tab, gate, verdict, why, desc, info)
    print(tab.to_string(index=False))
    print(gate.to_string())
    print("VERDICT", verdict, why)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["bars", "run"])
    ap.add_argument("--per-minute", type=int, default=90)
    a = ap.parse_args()
    if a.stage == "bars":
        B.BAR_DIR = str(data_root() / "bars")
        stage_bars(min(a.per_minute, 90))
    else:
        stage_run()


if __name__ == "__main__":
    main()

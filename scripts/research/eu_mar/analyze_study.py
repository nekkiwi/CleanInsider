"""Offline analysis for run_study.py (``analyze``): events -> trades -> report.

Reads only caches written by ``run_study.py fetch``. Writes
``results/eu_mar/evidence.md`` plus aggregate CSVs, and an event-level trade
file into the git-ignored data dir (for the red-team review).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import run_study as R

from src.research.eu_mar import events_se as E
from src.research.eu_mar import prices as P
from src.research.eu_mar import study as S

log = logging.getLogger("eu_mar.analyze")

OUT = Path("results") / "eu_mar"
HALF_SPLIT = pd.Timestamp("2021-07-01")
P1_HOLD = 4  # exit = close of T1 + 4
P2_HOLD = 5  # exit = close of T0 + 5
N_PLACEBO = 200
PLACEBO_MIN, PLACEBO_MAX = 10, 250
P3_SCALE_BAND = (0.67, 1.5)  # 60m entry price vs the T0 daily close (data check)


# --- loading ----------------------------------------------------------------------------
class Bars:
    def __init__(self) -> None:
        self._d: dict[str, pd.DataFrame] = {}
        self._h: dict[str, pd.DataFrame] = {}

    def daily(self, sym: str) -> pd.DataFrame:
        if sym not in self._d:
            p = R.DAILY_DIR / f"{P._cache_name(sym)}.parquet"
            raw = pd.read_parquet(p) if p.exists() else pd.DataFrame()
            self._d[sym] = P.prepare_daily(raw)
        return self._d[sym]

    def h60(self, sym: str) -> pd.DataFrame | None:
        if sym not in self._h:
            p = R.H60_DIR / f"{P._cache_name(sym)}.parquet"
            self._h[sym] = (
                P.prepare_intraday(pd.read_parquet(p)) if p.exists() else None
            )
        return self._h[sym]


def half_label(d) -> str:
    return (
        "H1 2016-07..2021-06" if pd.Timestamp(d) < HALF_SPLIT else "H2 2021-07..2026-11"
    )


# --- event-level preparation --------------------------------------------------------------
def prepare_events(ev: pd.DataFrame, ses: E.Sessions, bars: Bars, smap: dict):
    """Attach mapping, coverage, universe and guard fields to every event."""
    recs = []
    for r in ev.itertuples():
        m = smap.get(r.isin, {})
        sym = m.get("symbol")
        rec = {
            "mapped": bool(m.get("mapped")),
            "figi_source": m.get("figi_source"),
            "map_source": m.get("source"),
            "symbol": sym,
            "n_valid": 0,
            "median_turnover": np.nan,
            "last_raw_close": np.nan,
        }
        if sym:
            d = bars.daily(sym)
            if not d.empty:
                rec.update(E.pre_event_stats(d, r.pub_date, ses))
        recs.append(rec)
    out = ev.join(pd.DataFrame(recs, index=ev.index))
    out["priced"] = out["symbol"].notna() & (out["n_valid"] > 0)
    out["universe"] = [
        E.in_universe({"n_valid": a, "median_turnover": b, "last_raw_close": c})
        for a, b, c in zip(
            out["n_valid"], out["median_turnover"], out["last_raw_close"]
        )
    ]
    out["thin_universe"] = [
        a >= E.UNIVERSE_MIN_VALID
        and 3e6 <= b < E.UNIVERSE_MIN_TURNOVER
        and c >= E.UNIVERSE_MIN_PRICE
        for a, b, c in zip(
            out["n_valid"], out["median_turnover"], out["last_raw_close"]
        )
    ]
    out["guard_price"] = [
        E.price_guard_ok(c, v) for c, v in zip(out["last_raw_close"], out["vwap"])
    ]
    out["half"] = out["pub_date"].map(half_label)
    out["year"] = out["pub_date"].dt.year
    out["bucket"] = out["median_turnover"].map(S.cost_bucket)
    out["role"] = np.select(
        [out["any_ceo"] & out["any_cfo"], out["any_ceo"]], ["both", "CEO"], "CFO"
    )
    return out


def make_trade(
    e,
    ses,
    bars,
    idx,
    use_prev_close,
    kind,
    entry_idx,
    exit_idx,
    p3=False,
    entry_price=None,
    idx_entry_level=None,
) -> dict:
    """One trade: stock leg, adjustment guard, index leg, costs."""
    d = bars.daily(e.symbol)
    t = S.stock_trade(d, ses, entry_idx, exit_idx, kind, entry_price)
    if not t["ok"]:
        return t
    if E.adjustment_artifact(d, t["entry_date"], t["exit_date"]):
        return {"ok": False, "reason": "adjustment_artifact"}
    if idx_entry_level is not None:
        x = pd.Timestamp(t["exit_date"])
        ok = x in idx.index and idx_entry_level > 0
        ir = float(idx.loc[x, "Close"] / idx_entry_level - 1.0) if ok else np.nan
    else:
        ikind = "open" if kind == "open" else "close"
        ir = S.index_return(idx, t["entry_date"], t["exit_date"], ikind, use_prev_close)
    if not np.isfinite(ir):
        return {"ok": False, "reason": "no_index"}
    c1 = S.round_trip_cost(e.median_turnover, p3=p3)
    c2 = S.round_trip_cost(e.median_turnover, p3=p3, mult=2.0)
    t.update(
        idx_ret=ir,
        gross_ex=t["ret"] - ir,
        cost=c1,
        net_ex=t["ret"] - ir - c1,
        net_raw=t["ret"] - c1,
        net_ex_x2=t["ret"] - ir - c2,
    )
    return t


def p3_trade(e, ses, bars, idx, idx60) -> dict:
    """P3: open of the first 60m bar starting >= publication + 5 min on T0; the
    index leg starts at the index 60m bar with the same start."""
    h = bars.h60(e.symbol)
    if h is None or h.empty:
        return {"ok": False, "reason": "no_60m_data"}
    if h.index.min().tz_localize(None).normalize() > e.pub_date:
        return {"ok": False, "reason": "before_60m_history"}
    start, px = S.p3_entry_bar(h, e.published_at, ses.closes[e.t0])
    if start is None:
        return {"ok": False, "reason": "no_60m_bar_after_pub"}
    d = bars.daily(e.symbol)
    d0 = ses.dates[e.t0]
    if d0 not in d.index or not np.isfinite(d.loc[d0, "Close"]):
        return {"ok": False, "reason": "no_entry_bar"}
    ratio = px / d.loc[d0, "Close"]
    if not (P3_SCALE_BAND[0] <= ratio <= P3_SCALE_BAND[1]):
        return {"ok": False, "reason": "p3_scale_mismatch"}
    if idx60 is None or start not in idx60.index:
        return {"ok": False, "reason": "no_index_60m_bar"}
    t = make_trade(
        e,
        ses,
        bars,
        idx,
        False,
        "price",
        e.t0,
        e.t0 + P2_HOLD,
        p3=True,
        entry_price=px,
        idx_entry_level=float(idx60.loc[start, "Open"]),
    )
    if t["ok"]:
        t["entry_bar"] = start
        t["entry_minutes_after_pub"] = (start - e.published_at).total_seconds() / 60
    return t


# --- aligned arrays for placebo / paths ------------------------------------------------------
def aligned(d: pd.DataFrame, ses: E.Sessions) -> dict[str, np.ndarray]:
    a = d.reindex(ses.dates)
    vol = a["Volume"].to_numpy(float)
    return {
        "open_adj": a["adj_open"].to_numpy(float),
        "close_adj": a["Adj Close"].to_numpy(float),
        "vol_ok": np.nan_to_num(vol, nan=0.0) > 0,
    }


def index_aligned(idx: pd.DataFrame, ses: E.Sessions, use_prev_close: bool):
    a = idx.reindex(ses.dates)
    close = a["Close"].to_numpy(float)
    open_ = a["Open"].to_numpy(float)
    prev_close = pd.Series(close).ffill().shift(1).to_numpy()
    return {"close": close, "open": prev_close if use_prev_close else open_}


# --- report helpers ----------------------------------------------------------------------------
def bps(x: float) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{x * 1e4:+.0f}"


def pct(x: float) -> str:
    return "n/a" if x is None or not np.isfinite(x) else f"{100 * x:.1f} %"


def fmt_p(p: float) -> str:
    if p is None or not np.isfinite(p):
        return "n/a"
    return f"{p:.3f}" if p >= 0.001 else f"{p:.1e}"


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def sec_row(label: str, df: pd.DataFrame, seed: int, n_boot: int = 2000) -> dict:
    if len(df) == 0:
        return {"subset": label, "N": 0}
    s = S.summarize(df, seed=seed, n_boot=n_boot)
    return {
        "subset": label,
        "N": s["N"],
        "gross_bps": round(s["gross_mean"] * 1e4, 1),
        "net_bps": round(s["net_mean"] * 1e4, 1),
        "ci_lo_bps": round(s["ci_lo"] * 1e4, 1) if np.isfinite(s["ci_lo"]) else np.nan,
        "ci_hi_bps": round(s["ci_hi"] * 1e4, 1) if np.isfinite(s["ci_hi"]) else np.nan,
        "p_one_sided": s["p"],
        "hit": round(s["hit"], 3),
    }


def sec_md(rows: list[dict]) -> str:
    df = pd.DataFrame(rows)
    if df.empty:
        return "(none)"
    df = df.fillna("n/a")
    if "p_one_sided" in df:
        df["p_one_sided"] = [fmt_p(p) if p != "n/a" else p for p in df["p_one_sided"]]
    return md_table(df)


def deviations(routes: dict) -> list[str]:
    """Fixed text: every place where the run had to interpret the PREREG."""
    r = ", ".join(f"{k} {v}" for k, v in routes.items())
    return [
        "**Report file.** PREREG names `results/eu_mar/report.md`; the study "
        "report is this file (`evidence.md`) as requested by the study lead.",
        "**Venue filter.** Besides `Utanför handelsplats`, rows whose venue says "
        "OTC / off-exchange / no market are not trading venues (3 qualifying rows: "
        "2 `OFF-EXCHANGE TRANSACTIONS`, 1 `OTC MARKETS`). Systematic internalisers "
        "and MTFs are kept (they are named venues, not `Utanför handelsplats`).",
        "**Volume unit.** Rows with `Volymsenhet = Belopp` (an amount, not a share "
        "count; 59 otherwise-qualifying rows) are dropped, because the PREREG "
        "event value Σ volume × price needs a share count.",
        "**Cooldown.** 'Any earlier qualifying event, traded or not' is read as "
        "every earlier event that passed steps 1-4, including events that the "
        "cooldown itself dropped (chains of buys keep extending the block). An "
        "event in the same entry session as an earlier one (distance 0) is "
        "dropped. The cooldown runs before the price-based universe, so events "
        "outside the universe still block later ones.",
        "**Universe validity.** A session is valid if its yfinance bar exists "
        "with a close and a volume; zero-volume sessions count as valid with "
        "turnover 0 (lowers the median: conservative). Turnover = split-adjusted "
        "Close × split-adjusted Volume = raw SEK turnover.",
        "**ISIN to ticker.** PREREG: OpenFIGI exchange code `SS`, cross-checked "
        "by name. Many ISINs that were replaced (Swedish issuers get a new ISIN "
        "at splits / redemption programmes) or delisted no longer carry an `SS` "
        "line, which would silently drop big caps before their ISIN change. "
        "Fallbacks, in order: the home ticker on Bloomberg's pan-European "
        "composite lines (EO/XS/E1/...), a Yahoo ISIN search `.ST` hit, and a "
        "successor ISIN of the same issuer (LEI) and share class from the "
        "register (assigned only if all successors resolve to one symbol). "
        "Every route needs a Yahoo name match (score >= 0.5 against the FI "
        "issuer or OpenFIGI name), then a final check that the Yahoo name matches "
        "one of the FI issuer names reported for that ISIN (3 ISINs rejected, "
        "e.g. a mistyped ISIN that OpenFIGI maps to another company; 1 was a "
        "genuine rename, dropped conservatively), and the [0.5, 2] price guard. Priced events by "
        f"route: {r}. Section 4 reports the primary trades split by route.",
        "**Coverage metric.** 'Price coverage of mapped events' = events (after "
        "the cooldown) whose ISIN OpenFIGI maps and that have `.ST` bars before "
        "publication / events whose ISIN OpenFIGI maps. Coverage of all events by "
        "any route is shown next to it.",
        "**No fill.** A trade whose entry session has no bar, no volume or no "
        "price is dropped (counted under trade-level drops). Exit on a missing "
        "bar uses the last close at or before the exit session.",
        "**P3 index leg.** PREREG says 'same window as the trade'; the index "
        "entry level is the `^OMXSPI` 60-minute bar open with the same bar start "
        "(a trade without that bar is dropped).",
        "**P3 data check.** The 60m entry price must lie within [0.67, 1.5] × "
        "the T0 daily close (same split basis); outside means a data mismatch "
        "and the trade is dropped.",
        "**P3 'both halves'.** P3 lies entirely in the second half; the GO "
        "criterion 'positive in both halves' is applied to every calendar year "
        "(the PREREG's P3 split), which is stricter.",
        "**Hit rate / gross.** Hit rate = share of trades with net excess > 0; "
        "'gross mean' = mean excess before costs.",
        "**Placebo (S9).** Placebo dates are not re-screened for the universe, "
        "the event's own cost is charged, and entries with zero volume are "
        "skipped.",
        "**Red team.** The GO rule's last condition (red-team review) has not "
        "been run; a numeric GO is reported as 'pending red-team review'.",
    ]


# --- main -----------------------------------------------------------------------------------------
def run(args) -> None:  # noqa: C901 - linear report script
    seed = args.seed
    ev, funnel, ses = R.qualifying_events()
    smap = json.loads(R.MAP_FILE.read_text(encoding="utf-8"))
    bars = Bars()
    idx = P.prepare_daily(
        pd.read_parquet(R.DAILY_DIR / f"{P._cache_name(R.INDEX)}.parquet")
    )
    idx60_p = R.H60_DIR / f"{P._cache_name(R.INDEX)}.parquet"
    idx60 = P.prepare_intraday(pd.read_parquet(idx60_p)) if idx60_p.exists() else None

    # benchmark Open quality (PREREG 1)
    q_open = P.index_open_quality(idx, "2016-07-01", "2026-12-03")
    use_prev_close = bool(q_open > 0.20)
    log.info(
        "index open bad share %.3f -> prev-close fallback %s", q_open, use_prev_close
    )

    n_before_cd = len(ev)
    ev = ev.loc[ev["cooldown_keep"]].copy()
    funnel.append(("after issuer cooldown (5 sessions)", len(ev)))
    ev = prepare_events(ev, ses, bars, smap)

    # coverage (PREREG 6: mapped events with .ST prices)
    ev["mapped_priced"] = ev["mapped"] & ev["priced"]

    def _cov(col: str) -> pd.DataFrame:
        c = (
            ev.groupby(col)
            .agg(
                events=("isin", "size"),
                mapped=("mapped", "sum"),
                mapped_and_priced=("mapped_priced", "sum"),
                priced_any_route=("priced", "sum"),
            )
            .reset_index()
        )
        c["priced_of_mapped"] = c["mapped_and_priced"] / c["mapped"]
        c["priced_of_all"] = c["priced_any_route"] / c["events"]
        return c

    cov, covh = _cov("year"), _cov("half")
    coverage_ok = bool((covh["priced_of_mapped"] >= 0.70).all())

    funnel.append(("OpenFIGI mapped the ISIN", int(ev["mapped"].sum())))
    funnel.append(("with .ST daily prices before publication", int(ev["priced"].sum())))
    u = ev.loc[ev["priced"]]
    funnel.append((">= 15 valid sessions of 20", int((u["n_valid"] >= 15).sum())))
    funnel.append(
        (
            "+ median turnover >= SEK 10M",
            int(((u["n_valid"] >= 15) & (u["median_turnover"] >= 10e6)).sum()),
        )
    )
    funnel.append(("+ last raw close >= SEK 2 (universe)", int(u["universe"].sum())))
    uni = ev.loc[ev["universe"]]
    funnel.append(
        ("+ price guard [0.5, 2] vs insider VWAP", int(uni["guard_price"].sum()))
    )
    final_ev = uni.loc[uni["guard_price"]]

    # --- primary trades
    trades = {"P1": [], "P2": [], "P3": []}
    drops: dict[str, dict[str, int]] = {"P1": {}, "P2": {}, "P3": {}}
    for e in final_ev.itertuples():
        if e.timing == "ooh":
            t = make_trade(
                e,
                ses,
                bars,
                idx,
                use_prev_close,
                "open",
                e.entry_idx,
                e.entry_idx + P1_HOLD,
            )
            key = "P1"
        else:
            t = make_trade(
                e, ses, bars, idx, use_prev_close, "close", e.t0, e.t0 + P2_HOLD
            )
            key = "P2"
        if t["ok"]:
            trades[key].append({**e._asdict(), **t})
        else:
            drops[key][t["reason"]] = drops[key].get(t["reason"], 0) + 1
        if e.timing == "intraday" and e.pub_date >= R.H60_FROM:
            t3 = p3_trade(e, ses, bars, idx, idx60)
            if t3["ok"]:
                trades["P3"].append({**e._asdict(), **t3})
            else:
                drops["P3"][t3["reason"]] = drops["P3"].get(t3["reason"], 0) + 1
    tr = {k: pd.DataFrame(v) for k, v in trades.items()}
    tr["P3"]["half"] = tr["P3"]["year"].astype(str) if len(tr["P3"]) else []

    # --- primary statistics
    prim = {}
    for k in ("P1", "P2", "P3"):
        prim[k] = S.summarize(tr[k], seed=seed) if len(tr[k]) else {"N": 0}
    holm_p = S.holm([prim[k].get("p", np.nan) for k in ("P1", "P2", "P3")])
    for k, hp in zip(("P1", "P2", "P3"), holm_p):
        prim[k]["p_holm"] = hp
        prim[k]["early_share"] = (
            float(tr[k]["early_end"].mean()) if len(tr[k]) else np.nan
        )

    # --- decision rule (mechanical)
    crit = {}
    for k in ("P1", "P2", "P3"):
        s = prim[k]
        if s["N"] == 0:
            crit[k] = {"all": False}
            continue
        halves = {h: v for h, v in s.items() if h.startswith("half:")}
        c = {
            "holm_sig": bool(np.isfinite(s["p_holm"]) and s["p_holm"] < 0.05),
            "mean>=30bps": s["net_mean"] >= 0.0030,
            "N_min": s["N"] >= (80 if k == "P3" else 150),
            "pos_all_halves": bool(halves) and all(v > 0 for v in halves.values()),
            "x2>0": s["x2_mean"] > 0,
        }
        c["all"] = all(c.values())
        crit[k] = c
    go_cands = [k for k in ("P1", "P2") if crit[k]["all"]]
    nogo_a = all(prim[k].get("net_mean", -1) <= 0.0010 for k in ("P1", "P2", "P3"))
    nogo_b = all(
        (not np.isfinite(prim[k].get("ci_hi", np.nan))) or prim[k]["ci_hi"] < 0.0030
        for k in ("P1", "P2", "P3")
    )
    if go_cands and coverage_ok:
        verdict = (
            f"GO (pending red-team review): {', '.join(go_cands)} pass every "
            "numeric criterion"
        )
    elif nogo_a or nogo_b:
        why = []
        if nogo_a:
            why.append("every primary mean net excess <= +10 bps")
        if nogo_b:
            why.append("every 95 % CI upper bound < +30 bps")
        verdict = "NO-GO: " + "; ".join(why)
    else:
        why = []
        if go_cands and not coverage_ok:
            why.append(
                f"{', '.join(go_cands)} pass but price coverage < 70 % in a half"
            )
        if crit["P3"]["all"] and not go_cands:
            why.append("only P3 passes (short intraday history)")
        if not why:
            why.append(
                "no hypothesis meets every GO criterion, NO-GO thresholds not met"
            )
        verdict = "INCONCLUSIVE: " + "; ".join(why)

    # --- secondary analyses
    both = pd.concat(
        [tr["P1"].assign(P="P1"), tr["P2"].assign(P="P2")], ignore_index=True
    )
    sec: dict[str, list[dict]] = {}
    sec["S1"] = [
        sec_row(f"{p} {b}", g, seed) for (p, b), g in both.groupby(["P", "bucket"])
    ]
    sec["S2"] = [
        sec_row(f"{p} {r}", g, seed) for (p, r), g in both.groupby(["P", "role"])
    ]
    sec["S3"] = [
        sec_row(f"{p} value >= 1M", g.loc[g["value"] >= 1e6], seed)
        for p, g in both.groupby("P")
    ] + [
        sec_row(f"{p} value < 1M", g.loc[g["value"] < 1e6], seed)
        for p, g in both.groupby("P")
    ]
    sec["S4"] = [
        sec_row(f"{p} {'related-only' if r else 'own (any own row)'}", g, seed)
        for (p, r), g in both.groupby(["P", "all_related"])
    ]
    sec["S6"] = [
        sec_row(f"{p} {y}", g, seed) for (p, y), g in both.groupby(["P", "year"])
    ]
    sec["S8"] = [
        sec_row(f"{p} {s}", g, seed) for (p, s), g in both.groupby(["P", "segment"])
    ]

    # S7: thin universe SEK 3-10M at 125 bps (P1 / P2 rules)
    thin = ev.loc[ev["thin_universe"] & ev["guard_price"]]
    s7 = {"P1": [], "P2": []}
    for e in thin.itertuples():
        if e.timing == "ooh":
            t = make_trade(
                e,
                ses,
                bars,
                idx,
                use_prev_close,
                "open",
                e.entry_idx,
                e.entry_idx + P1_HOLD,
            )
            k = "P1"
        else:
            t = make_trade(
                e, ses, bars, idx, use_prev_close, "close", e.t0, e.t0 + P2_HOLD
            )
            k = "P2"
        if t["ok"]:
            s7[k].append({**e._asdict(), **t})
    sec["S7"] = [
        sec_row(f"{k} thin 3-10M @125 bps", pd.DataFrame(v), seed)
        for k, v in s7.items()
    ]

    # S5 reaction windows + path, S9 placebo, S10 one-day hold (aligned arrays)
    ia = index_aligned(idx, ses, use_prev_close)
    ia_open_true = idx.reindex(ses.dates)["Open"].to_numpy(float)
    cache_al: dict[str, dict] = {}

    def al(sym):
        if sym not in cache_al:
            cache_al[sym] = aligned(bars.daily(sym), ses)
        return cache_al[sym]

    s5 = {"intraday_prev_to_T0close": [], "ooh_gap": [], "p3_pre": [], "p3_post": []}
    paths = {"P1": [], "P2": []}
    s10 = []
    for e in tr["P1"].itertuples():
        a = al(e.symbol)
        j = e.entry_idx
        pc, op = a["close_adj"][j - 1], a["open_adj"][j]
        if np.isfinite(pc) and np.isfinite(op):
            ig = (
                ia["open"][j] / ia["close"][j - 1] - 1
                if np.isfinite(ia["close"][j - 1])
                else np.nan
            )
            ig_true = ia_open_true[j] / ia["close"][j - 1] - 1
            s5["ooh_gap"].append((op / pc - 1, op / pc - 1 - ig, op / pc - 1 - ig_true))
        cum = [a["close_adj"][j + k] / op - 1 for k in range(P1_HOLD + 1)]
        icum = [ia["close"][j + k] / ia["open"][j] - 1 for k in range(P1_HOLD + 1)]
        paths["P1"].append([c - i for c, i in zip(cum, icum)])
        # S10: T1 open -> T1 close
        r1 = a["close_adj"][j] / op - 1
        i1 = ia["close"][j] / ia["open"][j] - 1
        if np.isfinite(r1) and np.isfinite(i1):
            s10.append(
                {
                    "entry_date": e.entry_date,
                    "half": e.half,
                    "gross_ex": r1 - i1,
                    "net_ex": r1 - i1 - e.cost,
                    "net_raw": r1 - e.cost,
                    "net_ex_x2": r1 - i1 - 2 * e.cost,
                }
            )
    for e in tr["P2"].itertuples():
        a = al(e.symbol)
        j = e.t0
        pc, c0 = a["close_adj"][j - 1], a["close_adj"][j]
        if np.isfinite(pc) and np.isfinite(c0):
            ir = ia["close"][j] / ia["close"][j - 1] - 1
            s5["intraday_prev_to_T0close"].append((c0 / pc - 1, c0 / pc - 1 - ir))
        cum = [a["close_adj"][j + k] / c0 - 1 for k in range(1, P2_HOLD + 1)]
        icum = [ia["close"][j + k] / ia["close"][j] - 1 for k in range(1, P2_HOLD + 1)]
        paths["P2"].append([c - i for c, i in zip(cum, icum)])
    for e in tr["P3"].itertuples():
        a = al(e.symbol)
        j = e.t0
        d = bars.daily(e.symbol)
        f = d.loc[ses.dates[j], "adj_factor"]
        pe = e.entry_px * f
        pc, c0 = a["close_adj"][j - 1], a["close_adj"][j]
        h = idx60
        i_e = (
            h.loc[e.entry_bar, "Open"]
            if h is not None and e.entry_bar in h.index
            else np.nan
        )
        ipc, ic0 = ia["close"][j - 1], ia["close"][j]
        s5["p3_pre"].append((pe / pc - 1, pe / pc - 1 - (i_e / ipc - 1)))
        s5["p3_post"].append((c0 / pe - 1, c0 / pe - 1 - (ic0 / i_e - 1)))

    # S9 placebo
    rng = np.random.default_rng(seed + 9)
    offs = np.concatenate(
        [
            np.arange(-PLACEBO_MAX, -PLACEBO_MIN + 1),
            np.arange(PLACEBO_MIN, PLACEBO_MAX + 1),
        ]
    )
    plac = {}
    for k, hold, kind in (("P1", P1_HOLD, "open"), ("P2", P2_HOLD, "close")):
        t = tr[k]
        if t.empty:
            continue
        mat = np.full((len(t), N_PLACEBO), np.nan)
        for i, e in enumerate(t.itertuples()):
            a = al(e.symbol)
            base = e.entry_idx if k == "P1" else e.t0
            o = rng.choice(offs, size=N_PLACEBO)
            j = base + o
            ok = (j >= 1) & (j + hold < len(ses))
            jj = np.where(ok, j, 1)
            jx = np.where(ok, j + hold, 1)
            if kind == "open":
                p0, i0 = a["open_adj"][jj], ia["open"][jj]
            else:
                p0, i0 = a["close_adj"][jj], ia["close"][jj]
            p1, i1 = a["close_adj"][jx], ia["close"][jx]
            r = p1 / p0 - 1 - (i1 / i0 - 1) - e.cost
            r[~(ok & a["vol_ok"][jj])] = np.nan
            mat[i] = r
        means = np.nanmean(mat, axis=0)
        actual = prim[k]["net_mean"]
        plac[k] = {
            "actual_bps": actual * 1e4,
            "placebo_mean_bps": float(np.mean(means)) * 1e4,
            "placebo_p5_bps": float(np.quantile(means, 0.05)) * 1e4,
            "placebo_p95_bps": float(np.quantile(means, 0.95)) * 1e4,
            "share_placebo_ge_actual": float(np.mean(means >= actual)),
            "placebo_obs_per_draw": float(np.mean(np.sum(np.isfinite(mat), axis=0))),
        }

    # --- write outputs
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(funnel, columns=["step", "n"]).to_csv(
        OUT / "study_funnel.csv", index=False
    )
    cov.to_csv(OUT / "study_coverage_by_year.csv", index=False)
    prim_df = pd.DataFrame(
        {k: {kk: vv for kk, vv in v.items()} for k, v in prim.items()}
    ).T
    prim_df.to_csv(OUT / "study_primary.csv")
    sec_all = pd.DataFrame(
        [dict(r, analysis=k) for k, rows in sec.items() for r in rows]
    )
    sec_all.to_csv(OUT / "study_secondary.csv", index=False)
    path_df = pd.DataFrame(
        {k: np.nanmean(np.array(v, float), axis=0) * 1e4 for k, v in paths.items() if v}
    )
    path_df.index = [f"day {i + 1}" for i in range(len(path_df))]
    path_df.to_csv(OUT / "study_s5_path_bps.csv")
    data_out = R.DATA / "study"
    data_out.mkdir(parents=True, exist_ok=True)
    for k, t in tr.items():
        cols = [c for c in t.columns if c not in ("issuer", "venue")]
        t[cols].to_parquet(data_out / f"trades_{k}.parquet")

    # --- markdown
    L: list[str] = []
    w = L.append
    w("# EU MAR Sweden: pre-registered PDMR purchase study, evidence\n")
    w(
        "Run of `docs/PREREG_EU_MAR.md` (committed 8d927ac before any return was "
        "computed). Code: `src/research/eu_mar/{events_se,prices,study}.py`, "
        "`scripts/research/eu_mar/run_study.py` (+ `analyze_study.py`), tests "
        "`tests/research/eu_mar/`. Data: FI insynsregister (parsed 2026-12-04), "
        "yfinance daily/60m bars and OpenFIGI fetched 2026-12-04. All numbers are "
        "per-event means; bps = 0.01 %. No personal names are reported.\n"
    )
    w("## 1. Funnel\n")
    fdf = pd.DataFrame(funnel, columns=["step", "n"])
    w(md_table(fdf))
    w("")
    w(
        f"Cooldown dropped {n_before_cd - int(ev.shape[0])} of {n_before_cd} qualifying events. "
        f"Mapping source of priced events: "
        + ", ".join(
            f"{k} {v}"
            for k, v in ev.loc[ev["priced"], "map_source"].value_counts().items()
        )
        + ".\n"
    )
    fin = final_ev
    w(
        f"Final event set (universe + price guard): {len(fin)} events "
        f"({int((fin['timing'] == 'ooh').sum())} OOH, {int((fin['timing'] == 'intraday').sum())} intraday). "
        f"Trades: P1 N = {len(tr['P1'])}, P2 N = {len(tr['P2'])}, P3 N = {len(tr['P3'])}.\n"
    )
    w("Trade-level drops after the event funnel:\n")
    for k in ("P1", "P2", "P3"):
        w(
            f"- {k}: "
            + (", ".join(f"{r} {n}" for r, n in sorted(drops[k].items())) or "none")
        )
    w("")
    w("## 2. Price coverage\n")
    w(
        "Coverage = events (after cooldown) whose ISIN OpenFIGI maps AND that have a "
        "`.ST` daily history with at least one bar in the 20 sessions before "
        "publication, divided by mapped events. PREREG rule: < 70 % in either half "
        "caps the verdict at INCONCLUSIVE.\n"
    )
    ch = covh.copy()
    ch["priced_of_mapped"] = ch["priced_of_mapped"].map(pct)
    ch["priced_of_all"] = ch["priced_of_all"].map(pct)
    w(md_table(ch))
    w("")
    cy = cov.copy()
    cy["priced_of_mapped"] = cy["priced_of_mapped"].map(pct)
    cy["priced_of_all"] = cy["priced_of_all"].map(pct)
    w(md_table(cy))
    w("")
    w(f"Coverage rule satisfied: **{coverage_ok}**.\n")
    w("## 3. Benchmark and data checks\n")
    w(
        f"- `^OMXSPI` daily Open missing or equal to the previous close on "
        f"{pct(q_open)} of sessions 2016-07..2026-12 -> prior-close fallback for "
        f"open entries: **{use_prev_close}**."
    )
    w(
        "- Excess returns use the price index (no dividends): flattered by about "
        "5 bps per week (stated, not corrected)."
    )
    w(
        "- yfinance `Close`/`Open` with `auto_adjust=False` are split-adjusted, not "
        "dividend-adjusted (verified: INVE-B.ST 4:1 split 2021-05-19, Close 186.25 "
        "-> 184.46 across the split with Stock Splits = 4; ERIC-B.ST 1:5 reverse split "
        "2008-06-02, Stock Splits = 0.2). Raw close is rebuilt as Close x product of "
        "later split ratios; volume is split-adjusted too, so Close x Volume is the "
        "raw SEK turnover."
    )
    w(
        "- 60m bars: stamps are bar start, Europe/Stockholm, first bar 09:00; "
        "P3 entry = open of the first bar starting >= publication + 5 min and "
        "before the session close (XSTO, half days close 13:00)."
    )
    w("")
    w("## 4. Primary results (PREREG section 3, one-sided, Holm over P1-P3)\n")
    rows = []
    for k in ("P1", "P2", "P3"):
        s = prim[k]
        if s["N"] == 0:
            rows.append({"": k, "N": 0})
            continue
        halves = "; ".join(
            f"{h[5:]}: {bps(v)} (N {s['halfN:' + h[5:]]})"
            for h, v in s.items()
            if h.startswith("half:")
        )
        rows.append(
            {
                "": k,
                "N": s["N"],
                "weeks": s["weeks"],
                "gross excess": bps(s["gross_mean"]),
                "net excess": bps(s["net_mean"]),
                "95 % CI (week bootstrap)": f"[{bps(s['ci_lo'])}, {bps(s['ci_hi'])}]",
                "p (week-clustered t)": fmt_p(s["p"]),
                "Holm p": fmt_p(s["p_holm"]),
                "median": bps(s["median"]),
                "hit": pct(s["hit"]),
                "SD": bps(s["sd"]),
                "raw net": bps(s["raw_net_mean"]),
                "costs x2": bps(s["x2_mean"]),
                "early end": pct(s["early_share"]),
                "by half (P3: by year)": halves,
            }
        )
    w(md_table(pd.DataFrame(rows).fillna("")))
    w("")
    w(
        "Robustness, not part of the decision rule: the same trades split by "
        "mapping route (pre-registered OpenFIGI `SS` line vs other routes: "
        "composite ticker, Yahoo ISIN search, successor ISIN).\n"
    )
    rob = []
    for k in ("P1", "P2", "P3"):
        if len(tr[k]):
            ss = tr[k]["map_source"] == "figi_SS"
            rob.append(sec_row(f"{k} OpenFIGI SS", tr[k].loc[ss], seed))
            rob.append(sec_row(f"{k} other routes", tr[k].loc[~ss], seed))
    w(sec_md(rob))
    w("")
    if len(tr["P3"]):
        mins = tr["P3"]["entry_minutes_after_pub"]
        w(
            f"P3 entry delay after publication: median {mins.median():.0f} min, "
            f"p90 {mins.quantile(0.9):.0f} min (60m bar grid).\n"
        )
    w("## 5. Decision rule (PREREG section 6, applied mechanically)\n")
    crow = []
    for k in ("P1", "P2", "P3"):
        c = crit[k]
        crow.append({"": k, **{kk: ("yes" if vv else "no") for kk, vv in c.items()}})
    w(md_table(pd.DataFrame(crow).fillna("")))
    w("")
    w(
        f"- NO-GO (a) every mean net excess <= +10 bps: {nogo_a}; "
        f"(b) every CI upper bound < +30 bps: {nogo_b}."
    )
    w(f"- Coverage >= 70 % in both halves: {coverage_ok}.")
    w(f"\n**Verdict: {verdict}.**\n")
    w(
        "A GO additionally needs the red-team review (timestamp, look-ahead, "
        "survivorship, currency, corporate actions); it has not run yet.\n"
    )
    w("## 6. Secondary analyses (EXPLORATORY: no correction, never a basis for GO)\n")
    w(
        "Net excess in bps; CI from a 2,000-resample week bootstrap; one-sided "
        "week-clustered p. P1 = OOH events (T1 open -> T1+4 close), P2 = intraday "
        "events (T0 close -> T0+5 close).\n"
    )
    names = {
        "S1": "S1 turnover / cost bucket",
        "S2": "S2 CEO vs CFO (event role)",
        "S3": "S3 event value >= SEK 1M",
        "S4": "S4 own account vs related-party-only events",
        "S6": "S6 by publication year",
        "S7": "S7 thinner universe SEK 3-10M at 125 bps spread",
        "S8": "S8 trading venue of the insider rows: Main Market vs First North",
    }
    for k in ("S1", "S2", "S3", "S4"):
        w(f"### {names[k]}\n")
        w(sec_md(sec[k]))
        w("")
    w("### S5 reaction windows (gross, means)\n")

    def m3(v, i):
        a = np.array([x[i] for x in v], float)
        return bps(np.nanmean(a)) if len(a) else "n/a"

    s5rows = [
        {
            "window": "intraday events (P2 set): prior close -> T0 close",
            "N": len(s5["intraday_prev_to_T0close"]),
            "raw": m3(s5["intraday_prev_to_T0close"], 0),
            "excess": m3(s5["intraday_prev_to_T0close"], 1),
        },
        {
            "window": "OOH events (P1 set): last close -> T1 open (overnight gap)",
            "N": len(s5["ooh_gap"]),
            "raw": m3(s5["ooh_gap"], 0),
            "excess": m3(s5["ooh_gap"], 2) + " (vs index Open)",
        },
        {
            "window": "P3 subsample: prior close -> P3 entry (60m bar open)",
            "N": len(s5["p3_pre"]),
            "raw": m3(s5["p3_pre"], 0),
            "excess": m3(s5["p3_pre"], 1),
        },
        {
            "window": "P3 subsample: P3 entry -> T0 close",
            "N": len(s5["p3_post"]),
            "raw": m3(s5["p3_post"], 0),
            "excess": m3(s5["p3_post"], 1),
        },
    ]
    w(md_table(pd.DataFrame(s5rows)))
    w("")
    w("Cumulative gross excess from entry (bps), mean path:\n")
    pdf = path_df.round(1).reset_index().rename(columns={"index": "close of"})
    w(md_table(pdf))
    w("")
    w(
        "P1 day 1 = close of T1 (entry at T1 open); P2 day k = close of T0 + k "
        "(entry at T0 close)."
    )
    w("")
    for k in ("S6", "S7", "S8"):
        w(f"### {names[k]}\n")
        w(sec_md(sec[k]))
        w("")
    w(
        "### S9 placebo (same ISINs, 200 random dates +-10..250 sessions, same timing class, exit and cost)\n"
    )
    pl = pd.DataFrame(plac).T.round(3).reset_index().rename(columns={"index": ""})
    w(md_table(pl))
    w("")
    w(
        "Placebo dates are not re-screened for the universe; the event's own cost "
        "is charged. `share_placebo_ge_actual` = share of the 200 placebo means at "
        "or above the actual mean.\n"
    )
    w("### S10 one-day hold (P1 events: T1 open -> T1 close, P1 costs)\n")
    w(sec_md([sec_row("P1 one-day", pd.DataFrame(s10), seed)]))
    w("")
    routes = ev.loc[ev["priced"], "map_source"].value_counts().to_dict()
    w("## 7. Deviations and interpretations (most conservative reading)\n")
    for item in deviations(routes):
        w(f"- {item}")
    w("")
    (OUT / "evidence.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    log.info("verdict: %s", verdict)
    print(verdict)
    for k in ("P1", "P2", "P3"):
        s = prim[k]
        print(
            k,
            {
                kk: (round(vv, 5) if isinstance(vv, float) else vv)
                for kk, vv in s.items()
            },
        )

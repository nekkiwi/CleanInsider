"""Pre-registered long-horizon insider hypotheses H1-H6 (docs/PREREG_HYPOTHESES.md).

Usage (repo root):
  python scripts/research/hypotheses.py features   # point-in-time event features
  python scripts/research/hypotheses.py run        # configs + placebos -> results/

Inputs: data/research/events.parquet, data/raw/openinsider_rows.parquet,
data/research/filings_all.parquet, data/research/hyp/{form345_ps,
shares_outstanding}.parquet (scripts/research/hyp_fetch_data.py), Alpaca daily bars,
stooq IWM/IWN. Outputs: data/research/hyp/*.parquet, results/hypotheses_*.csv.
"""

from __future__ import annotations

import os
import re
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
from src.research.hyp_engine import (  # noqa: E402
    Market,
    build_trades,
    cagr_mdd,
    dsr_prob,
    event_level,
    next_open_idx,
    nw_alpha,
    sharpe,
    simulate,
)
from src.research.market import DailyPanel  # noqa: E402

HYP = os.path.join("data", "research", "hyp")
RES = "results"
IS_END = pd.Timestamp("2026-05-22")
HO_START = pd.Timestamp("2026-05-23")
SUBS = [
    ("2016-20", "2016-01-04", "2020-12-31"),
    ("2021-23", "2021-01-01", "2023-12-31"),
    ("2024-26", "2024-01-01", "2026-05-22"),
]
N_TRIALS = 1620 + 32
N_PLACEBO = int(os.environ.get("HYP_N_PLACEBO", "100"))
ONLY = os.environ.get("HYP_ONLY", "")
COO_RE = re.compile(r"(?<![a-z])coo(?![a-z])|chief operating", re.I)
UNIVERSES = {"liquid": (5.0, 1e6), "strict": (10.0, 5e6)}


# ============================================================== features
def h2_labels(ev: pd.DataFrame) -> pd.Series:
    """CMP 2012 routine/opportunistic from SEC Form 3/4/5 P/S history, PIT."""
    f = pd.read_parquet(
        os.path.join(HYP, "form345_ps.parquet"),
        columns=["RPTOWNERCIK", "TRANS_DATE", "FILING_DATE"],
    ).dropna()
    f["owner"] = pd.to_numeric(f["RPTOWNERCIK"], errors="coerce")
    f = f.dropna(subset=["owner"])
    f["ym"] = f["TRANS_DATE"].dt.year * 12 + f["TRANS_DATE"].dt.month - 1
    f = f.groupby(["owner", "ym"], as_index=False)["FILING_DATE"].min()
    hist = {
        int(o): (g["ym"].to_numpy(), g["FILING_DATE"].to_numpy())
        for o, g in f.groupby("owner")
    }
    owner = pd.to_numeric(ev["insider_key"], errors="coerce")
    acc_day = ev["acc_date"].to_numpy()
    year = ev["acc_date"].dt.year.to_numpy()
    lab = np.full(len(ev), "none", dtype=object)
    for i, o in enumerate(owner.to_numpy()):
        if not np.isfinite(o) or int(o) not in hist:
            continue
        ym, fd = hist[int(o)]
        known = ym[fd < acc_day[i]]
        months = [set(known[known // 12 == year[i] - k] % 12) for k in (1, 2, 3)]
        if not all(months):
            continue
        lab[i] = "routine" if months[0] & months[1] & months[2] else "opportunistic"
    return pd.Series(lab, index=ev.index)


def market_cap(ev: pd.DataFrame, mk: Market, j: np.ndarray, tk: np.ndarray):
    """Point-in-time market cap: latest XBRL shares fact FILED before the
    acceptance date (dei first, us-gaap fallback), period end within 400 days,
    split-adjusted to the signal date, times the last raw close."""
    sh = pd.read_parquet(os.path.join(HYP, "shares_outstanding.parquet"))
    sh = sh.dropna(subset=["tag", "val", "filed", "end"])
    sh = sh[sh["unit"] == "shares"]
    sh["filed"] = pd.to_datetime(sh["filed"])
    sh["end"] = pd.to_datetime(sh["end"])
    sh["pri"] = np.where(sh["tag"] == "EntityCommonStockSharesOutstanding", 0, 1)
    by_cik = {int(c): g.sort_values(["filed", "end"]) for c, g in sh.groupby("cik")}
    cal = mk.cal
    out = np.full(len(ev), np.nan)
    ciks = pd.to_numeric(ev["path_cik"], errors="coerce").to_numpy()
    days = ev["acc_date"].to_numpy()
    for i in range(len(ev)):
        c = ciks[i]
        if not np.isfinite(c) or int(c) not in by_cik or j[i] < 0:
            continue
        g = by_cik[int(c)]
        d = days[i]
        ok = (g["filed"].to_numpy() < d) & (
            g["end"].to_numpy() >= d - np.timedelta64(400, "D")
        )
        if not ok.any():
            continue
        cand = g[ok]
        best = cand[cand["pri"] == cand["pri"].min()].iloc[-1]
        shares = float(best["val"])
        # split adjustment between the fact's period end and the signal date
        ke = int(cal.searchsorted(best["end"], "right")) - 1
        ratio = 1.0
        if 0 <= ke < len(cal):
            fe, fj = mk.factor[tk[i], ke], mk.factor[tk[i], j[i]]
            if np.isfinite(fe) and np.isfinite(fj) and fe > 0:
                r = fj / fe
                if abs(r - 1) > 0.2:
                    ratio = r
        px = mk.rc[tk[i], j[i]]
        if shares > 0 and np.isfinite(px):
            out[i] = shares * ratio * px
    return out


def trailing_median_threshold(ev: pd.DataFrame, mcap: np.ndarray, td: np.ndarray):
    """Median market cap of liquid-universe events in the previous 252 trading
    days (strictly earlier trading days), per event."""
    liq = ev["u_liquid"].to_numpy() & np.isfinite(mcap)
    d_ev, v_ev = td[liq], mcap[liq]
    o = np.argsort(d_ev)
    d_ev, v_ev = d_ev[o], v_ev[o]
    thr = {}
    for d in np.unique(td):
        lo = np.searchsorted(d_ev, d - 252, "left")
        hi = np.searchsorted(d_ev, d, "left")
        thr[d] = np.median(v_ev[lo:hi]) if hi - lo >= 100 else np.nan
    return np.array([thr[d] for d in td])


def build_features() -> None:
    t_start = time.time()
    ev = pd.read_parquet(os.path.join("data", "research", "events.parquet"))
    rows = pd.read_parquet(os.path.join("data", "raw", "openinsider_rows.parquet"))
    rows["inf_own"] = rows["down_raw"].fillna("").str.strip().isin(["New", ">999%"])
    rows["insider_key"] = rows["insider_cik"].fillna(rows["insider_name"].str.upper())
    agg = rows.groupby(["accession", "insider_key"], as_index=False).agg(
        inf_own=("inf_own", "max"), path_cik=("path_cik", "first")
    )
    ev = ev.merge(agg, on=["accession", "insider_key"], how="left")
    ev = ev[ev["has_bars"] & ~ev["amended"]].reset_index(drop=True)
    for u, (p, a) in UNIVERSES.items():
        ev[f"u_{u}"] = (ev["px_prev"] >= p) & (ev["adv20"] >= a)
    ev = ev[ev["u_liquid"]].reset_index(drop=True)  # strict is a subset
    ev["guard_px"] = (ev["px_prev"] / ev["price"]).between(0.5, 2.0)
    ev["officer"] = (
        ev["is_ceo"]
        | ev["is_cfo"]
        | ev["is_pres"]
        | ev["title"].fillna("").str.contains(COO_RE)
    )
    ev["down"] = np.where(ev["inf_own"].fillna(False), np.inf, ev["delta_own_pct"])
    panel = DailyPanel()
    tickers = sorted(ev["ticker"].unique())
    mk = Market(panel, tickers)
    cal = mk.cal
    tk = ev["ticker"].map(mk.tid).to_numpy()
    j = cal.searchsorted(ev["acc_date"].to_numpy(), "left") - 1  # last td < acc date
    ev["j_prev"] = j
    ev["entry"] = next_open_idx(ev["acceptance_dt"], cal)
    ev["dip60"] = mk.dip60(tk, j)
    ev["beta"] = mk.beta[tk, np.maximum(j, 0)]
    ev["h2"] = h2_labels(ev)
    ev["mcap"] = market_cap(ev, mk, j, tk)
    ev["mcap_thr"] = trailing_median_threshold(ev, ev["mcap"].to_numpy(), j)
    ev.to_parquet(os.path.join(HYP, "hyp_events.parquet"), index=False)
    cov = np.isfinite(ev["mcap"]).mean()
    print(f"events {len(ev)}; mcap coverage {cov:.1%}; {time.time() - t_start:.0f}s")
    print(ev["h2"].value_counts().to_string())


# ============================================================== configs
def configs() -> list[dict]:
    c = []
    for role in ("officer", "all"):
        for h in (63, 126):
            c.append({"id": f"H1_{role}_h{h}", "hyp": "H1", "role": role, "hold": h})
    for h in (21, 63):
        c.append({"id": f"H2_opp_h{h}", "hyp": "H2", "hold": h})
    for thr in (10, 25):
        for h in (21, 63):
            c.append({"id": f"H3_down{thr}_h{h}", "hyp": "H3", "thr": thr, "hold": h})
    for thr in (-0.20, -0.30):
        for h in (21, 63):
            c.append(
                {
                    "id": f"H4_dip{int(-thr * 100)}_h{h}",
                    "hyp": "H4",
                    "thr": thr,
                    "hold": h,
                }
            )
    c.append({"id": "H5_small_h63", "hyp": "H5", "hold": 63})
    c.append({"id": "H6_combo_h63", "hyp": "H6", "hold": 63})
    return c


def select(ev: pd.DataFrame, cfg: dict) -> np.ndarray:
    h = cfg["hyp"]
    if h == "H1":
        return (
            ev["officer"].to_numpy()
            if cfg["role"] == "officer"
            else np.ones(len(ev), bool)
        )
    opp = (ev["h2"] == "opportunistic").to_numpy()
    if h == "H2":
        return opp
    if h == "H3":
        return (ev["down"] >= cfg["thr"]).to_numpy()
    if h == "H4":
        return (ev["dip60"] <= cfg["thr"]).to_numpy()
    if h == "H5":
        return (ev["mcap"] < ev["mcap_thr"]).to_numpy()
    if h == "H6":
        return opp & ((ev["down"] >= 10) | (ev["dip60"] <= -0.20)).to_numpy()
    raise ValueError(h)


def portfolio_metrics(sim: dict, mk: Market, iwm: pd.Series | None) -> dict:
    r, hd = sim["ret"], sim["hedged"]
    spy = pd.Series(mk.spy_r, mk.cal).reindex(r.index)
    a, t, b = nw_alpha(r.to_numpy(), spy.to_numpy())
    cagr, mdd = cagr_mdd(r)
    out = {
        "sharpe": sharpe(r),
        "spy_sharpe": sharpe(spy),
        "sharpe_hedged": sharpe(hd),
        "cagr": cagr,
        "maxdd": mdd,
        "alpha_ann": a,
        "alpha_t": t,
        "beta": b,
        "avg_pos": float(sim["npos"].mean()),
        "avg_gross": float(sim["gross"].mean()),
        "n_trades": sim["n_trades"],
        "cap_median_pct": sim["cap_median"] * 100,
        "dsr": dsr_prob(hd, N_TRIALS),
        "dsr_raw": dsr_prob(r, N_TRIALS),
    }
    for name, lo, hi in SUBS:
        m = (r.index >= lo) & (r.index <= hi)
        out[f"alpha_{name}"] = nw_alpha(r[m].to_numpy(), spy[m].to_numpy())[0]
        out[f"sharpe_{name}"] = sharpe(r[m])
    if iwm is not None:
        x = iwm.reindex(r.index).to_numpy()
        out["alpha_iwm_ann"], out["alpha_iwm_t"], _ = nw_alpha(r.to_numpy(), x)
    return out


def load_etf(name: str) -> pd.Series:
    fp = os.path.join(
        "data", "stooq_database", "us", "nyse etfs", "1", f"{name}.us.txt"
    )
    s = pd.read_csv(fp)
    s.index = pd.to_datetime(s["<DATE>"].astype(str))
    return s["<CLOSE>"].pct_change()


# ============================================================== placebos
def placebo_a(
    rng: np.random.Generator,
    mk: Market,
    tk: np.ndarray,
    entry: np.ndarray,
    hold: int,
    uni: tuple[float, float],
    ban: np.ndarray,
    dip_thr: float | None,
    lo_idx: int,
    is_idx: int,
    n_cand: int = 40,
    offset_lo: int = -250,
) -> tuple[np.ndarray, np.ndarray]:
    """Insider-free random entry days on the same stock (±250 td): the first of
    `n_cand` uniform draws that satisfies every condition (else the event is
    dropped from this draw)."""
    n = len(tk)
    raw = entry[:, None] + rng.integers(offset_lo, 251, size=(n, n_cand))
    in_rng = (raw >= lo_idx) & (raw <= is_idx - hold)
    cand = np.clip(raw, lo_idx, is_idx - hold)
    T = tk[:, None]
    px = mk.px_before[T, cand]
    adv = mk.adv_before[T, cand]
    ok = in_rng & (px >= uni[0]) & (adv >= uni[1]) & np.isfinite(mk.ro[T, cand])
    art = mk.art_cum[T, cand + hold] - mk.art_cum[T, cand - 1]
    ok &= art == 0
    ok &= mk.last_valid[T] >= cand + hold
    if dip_thr is not None:
        with np.errstate(invalid="ignore"):
            dip = mk.ac[T, cand - 1] / mk.ac[T, cand - 61] - 1
        ok &= dip <= dip_thr
    ok &= ~ban[T, cand]
    first = np.argmax(ok, axis=1)
    has = ok[np.arange(n), first]
    return np.flatnonzero(has), cand[np.arange(n), first][has]


def placebo_post(rng, mk, e_is, hold, uni, banned, dip_thr, lo_idx, is_idx):
    keep, days = placebo_a(
        rng,
        mk,
        e_is["tk"].to_numpy(),
        e_is["entry"].to_numpy(),
        hold,
        uni,
        banned,
        dip_thr,
        lo_idx,
        is_idx,
        offset_lo=22,
    )
    tkp = e_is["tk"].to_numpy()[keep]
    trp = build_trades(
        mk, tkp, days, hold, mk.adv_before[tkp, days], mk.beta[tkp, days - 1]
    )
    trp = trp.iloc[rng.permutation(len(trp))]
    if not len(trp):
        return np.nan
    return sharpe(simulate(trp, mk, int(trp["entry"].min()), is_idx)["hedged"])


def run() -> None:
    t_start = time.time()
    ev = pd.read_parquet(os.path.join(HYP, "hyp_events.parquet"))
    panel = DailyPanel()
    mk = Market(panel, sorted(ev["ticker"].unique()))
    cal = mk.cal
    is_idx = int(cal.searchsorted(IS_END, "right")) - 1
    last_idx = len(cal) - 1
    lo_idx = 61
    ev["tk"] = ev["ticker"].map(mk.tid)
    acc_day = ev["acc_date"]
    ev["is"] = acc_day <= IS_END
    ev["ho"] = acc_day >= HO_START
    ev = ev.sort_values("acceptance_dt").reset_index(drop=True)
    iwm = load_etf("iwm")
    # tickers' purchase-filing entry days (any insider, all filings) for P-A bans
    fa = pd.read_parquet(os.path.join("data", "research", "filings_all.parquet"))
    fa = fa[fa["ticker"].isin(mk.tid)]
    fa_entry = next_open_idx(fa["acceptance_dt"], cal)
    m = len(cal)
    marks = np.zeros((len(mk.tickers), m + 1), dtype=np.int32)
    fa_tk = fa["ticker"].map(mk.tid).to_numpy()
    okf = fa_entry < m
    np.add.at(marks, (fa_tk[okf], np.maximum(fa_entry[okf] - 21, 0)), 1)
    np.add.at(marks, (fa_tk[okf], np.minimum(fa_entry[okf] + 22, m)), -1)
    banned = np.cumsum(marks, axis=1)[:, :m] > 0
    h5_cov = float(np.isfinite(ev.loc[ev["u_liquid"], "mcap"]).mean())
    drop_h5 = h5_cov < 0.70
    print(f"H5 PIT market-cap coverage {h5_cov:.1%} -> {'DROP' if drop_h5 else 'run'}")
    rng = np.random.default_rng(20261204)
    rows, placebo_rows, extra = [], [], []
    for uni_name, uni in UNIVERSES.items():
        u_mask = ev[f"u_{uni_name}"].to_numpy() & ev["guard_px"].to_numpy()
        for cfg in configs():
            if (cfg["hyp"] == "H5" and drop_h5) or (ONLY and ONLY not in cfg["id"]):
                continue
            hold = cfg["hold"]
            sel = u_mask & select(ev, cfg)
            res = {"config": cfg["id"], "hyp": cfg["hyp"], "universe": uni_name}
            for split, smask, t0, t1 in (
                ("IS", ev["is"].to_numpy(), None, is_idx),
                ("HO", ev["ho"].to_numpy(), None, last_idx),
            ):
                e = ev[sel & smask]
                tr = build_trades(
                    mk,
                    e["tk"].to_numpy(),
                    e["entry"].to_numpy(),
                    hold,
                    e["adv20"].to_numpy(),
                    e["beta"].to_numpy(),
                )
                tr["pos"] = e.index.to_numpy()[tr["pos"].to_numpy()]
                start = int(tr["entry"].min()) if len(tr) else t1
                if split == "IS":
                    sim = simulate(tr, mk, start, t1)
                    res.update(portfolio_metrics(sim, mk, iwm))
                    res["n_signals"] = int(len(e))
                    res.update(event_level(tr[tr["exit"] <= is_idx], hold))
                    is_tr = tr
                    is_sim = sim
                    # sensitivities (not gates)
                    for tag, kw in (
                        ("cost2", {"cost_mult": 2.0}),
                        ("delist30", {"delist_haircut": 0.30}),
                    ):
                        tr2 = build_trades(
                            mk,
                            e["tk"].to_numpy(),
                            e["entry"].to_numpy(),
                            hold,
                            e["adv20"].to_numpy(),
                            e["beta"].to_numpy(),
                            **kw,
                        )
                        s2 = simulate(tr2, mk, start, t1)
                        res[f"sharpe_{tag}"] = sharpe(s2["ret"])
                        res[f"alpha_t_{tag}"] = portfolio_metrics(s2, mk, None)[
                            "alpha_t"
                        ]
                elif len(tr):
                    sim = simulate(tr, mk, start, t1)
                    m = portfolio_metrics(sim, mk, None)
                    tot = float((1 + sim["ret"]).prod() - 1)
                    spy_tot = float(
                        (1 + pd.Series(mk.spy_r, cal).iloc[start : t1 + 1]).prod() - 1
                    )
                    res.update(
                        {
                            "ho_n_signals": int(len(e)),
                            "ho_trades": m["n_trades"],
                            "ho_total_ret": tot,
                            "ho_spy_ret": spy_tot,
                            "ho_sharpe": m["sharpe"],
                            "ho_alpha_ann": m["alpha_ann"],
                        }
                    )
                    ho_ev = event_level(tr[tr["exit"] <= last_idx], hold)
                    res["ho_ev_n"] = ho_ev.get("ev_n", 0)
                    res["ho_ev_mean_bps"] = ho_ev.get("ev_mean_bps", np.nan)
            # ---- placebos (IS)
            obs = res["sharpe_hedged"]
            e_is = ev[sel & ev["is"].to_numpy()]
            dip_thr = cfg.get("thr") if cfg["hyp"] == "H4" else None
            pa, pb, pa_post = [], [], []
            base_pool = np.flatnonzero(u_mask & ev["is"].to_numpy())
            for _ in range(N_PLACEBO):
                keep, days = placebo_a(
                    rng,
                    mk,
                    e_is["tk"].to_numpy(),
                    e_is["entry"].to_numpy(),
                    hold,
                    uni,
                    banned,
                    dip_thr,
                    lo_idx,
                    is_idx,
                )
                tkp = e_is["tk"].to_numpy()[keep]
                trp = build_trades(
                    mk,
                    tkp,
                    days,
                    hold,
                    mk.adv_before[tkp, days],
                    mk.beta[tkp, days - 1],
                )
                trp = trp.iloc[rng.permutation(len(trp))]
                if len(trp):
                    sp = simulate(trp, mk, int(trp["entry"].min()), is_idx)
                    pa.append(sharpe(sp["hedged"]))
                if len(pa_post) < N_PLACEBO // 2:
                    # diagnostic (not pre-registered): post-event dates only,
                    # avoiding the pre-purchase decline insiders buy into
                    pa_post.append(
                        placebo_post(
                            rng, mk, e_is, hold, uni, banned, dip_thr, lo_idx, is_idx
                        )
                    )
                if not (cfg["hyp"] == "H1" and cfg.get("role") == "all"):
                    pick = rng.choice(base_pool, size=len(e_is), replace=False)
                    eb = ev.loc[np.sort(pick)]
                    trb = build_trades(
                        mk,
                        eb["tk"].to_numpy(),
                        eb["entry"].to_numpy(),
                        hold,
                        eb["adv20"].to_numpy(),
                        eb["beta"].to_numpy(),
                    )
                    sb = simulate(trb, mk, int(trb["entry"].min()), is_idx)
                    pb.append(sharpe(sb["hedged"]))
            pa, pb = np.array(pa), np.array(pb)
            res["pa_n"] = len(pa)
            res["pa_median"] = float(np.nanmedian(pa)) if len(pa) else np.nan
            res["pa_p95"] = float(np.nanpercentile(pa, 95)) if len(pa) else np.nan
            res["pa_frac_ge"] = float(np.mean(pa >= obs)) if len(pa) else np.nan
            res["pa_post_p95"] = (
                float(np.nanpercentile(pa_post, 95)) if pa_post else np.nan
            )
            res["pa_post_median"] = float(np.nanmedian(pa_post)) if pa_post else np.nan
            res["pb_median"] = float(np.nanmedian(pb)) if len(pb) else np.nan
            res["pb_p95"] = float(np.nanpercentile(pb, 95)) if len(pb) else np.nan
            res["pb_frac_ge"] = float(np.mean(pb >= obs)) if len(pb) else np.nan
            for v in pa:
                placebo_rows.append((uni_name, cfg["id"], "A", v))
            for v in pb:
                placebo_rows.append((uni_name, cfg["id"], "B", v))
            res.update(criteria(res))
            rows.append(res)
            yr = is_sim["ret"].groupby(is_sim["ret"].index.year)
            for y, g in yr:
                extra.append(
                    {
                        "universe": uni_name,
                        "config": cfg["id"],
                        "year": y,
                        "ret": float((1 + g).prod() - 1),
                        "spy": float(
                            (1 + pd.Series(mk.spy_r, cal).reindex(g.index)).prod() - 1
                        ),
                        "trades": int(
                            (
                                (is_tr["entry"] >= cal.get_loc(g.index[0]))
                                & (is_tr["entry"] <= cal.get_loc(g.index[-1]))
                            ).sum()
                        ),
                    }
                )
            print(
                f"[{time.time() - t_start:5.0f}s] {uni_name:7s} {cfg['id']:18s} "
                f"SR {res['sharpe']:.2f} hSR {obs:.2f} a_t {res['alpha_t']:.2f} "
                f"DSR {res['dsr']:.2f} PA95 {res['pa_p95']:.2f} "
                f"PB95 {res['pb_p95']:.2f} -> {res['verdict']}",
                flush=True,
            )
            pd.DataFrame(rows).to_csv(
                os.path.join(RES, "hypotheses_configs.csv"), index=False
            )
    pd.DataFrame(rows).to_csv(os.path.join(RES, "hypotheses_configs.csv"), index=False)
    pd.DataFrame(
        placebo_rows, columns=["universe", "config", "placebo", "sharpe_h"]
    ).to_csv(os.path.join(RES, "hypotheses_placebo.csv"), index=False)
    pd.DataFrame(extra).to_csv(os.path.join(RES, "hypotheses_by_year.csv"), index=False)
    tenb5(ev, mk, is_idx)


def criteria(r: dict) -> dict:
    subs_pos = sum(r.get(f"alpha_{n}", np.nan) > 0 for n, _, _ in SUBS)
    c1 = r["sharpe"] >= 0.8 and r["sharpe"] > r["spy_sharpe"]
    c2 = r["alpha_t"] >= 2.0
    c3 = subs_pos >= 2
    c4 = r["dsr"] >= 0.9
    c5 = r["sharpe_hedged"] > r["pa_p95"] and (
        not np.isfinite(r["pb_p95"]) or r["sharpe_hedged"] > r["pb_p95"]
    )
    c6 = r["cap_median_pct"] <= 5.0
    v = (
        "PASS"
        if all([c1, c2, c3, c4, c5, c6])
        else ("LOG-WORTHY" if (c2 and c3 and c5) else "FAIL")
    )
    return {
        "c1_sharpe": c1,
        "c2_alpha_t": c2,
        "c3_subperiods": c3,
        "subs_pos": subs_pos,
        "c4_dsr": c4,
        "c5_placebo": c5,
        "c6_capacity": c6,
        "verdict": v,
    }


def tenb5(ev: pd.DataFrame, mk: Market, is_idx: int) -> None:
    """Descriptive only: 10b5-1 flag (2023-04+) for H1-officer-63, liquid."""
    f = pd.read_parquet(
        os.path.join(HYP, "form345_ps.parquet"),
        columns=["ACCESSION_NUMBER", "AFF10B5ONE"],
    ).dropna()
    flag = (
        f.assign(v=f["AFF10B5ONE"].astype(str).str.lower().isin(["1", "true"]))
        .groupby("ACCESSION_NUMBER")["v"]
        .max()
    )
    e = ev[
        ev["u_liquid"]
        & ev["guard_px"]
        & ev["officer"]
        & (ev["acc_date"] >= "2023-04-01")
        & ev["accession"].isin(flag.index)
    ]
    tr = build_trades(
        mk,
        e["tk"].to_numpy(),
        e["entry"].to_numpy(),
        63,
        e["adv20"].to_numpy(),
        e["beta"].to_numpy(),
    )
    tr["flag"] = e["accession"].map(flag).to_numpy()[tr["pos"].to_numpy()]
    tr = tr[tr["exit"] <= len(mk.cal) - 1]
    out = tr.groupby("flag")["net_ex"].agg(["count", "mean", "median"])
    out[["mean", "median"]] *= 1e4
    out.to_csv(os.path.join(RES, "hypotheses_10b5_1.csv"))
    print(out.to_string())


if __name__ == "__main__":
    {"features": build_features, "run": run}[sys.argv[1]]()

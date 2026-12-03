"""Expected in-sample stats for variant B (TP +4% / SL -4%) and the paired A-vs-B
difference, for docs/PREREGISTRATION_B.md.

Same frozen trade construction as variant A's expectations (RTH-accepted liquid
CEO/CFO filings, cooldown-deduped, entry = VWAP of minute bars in
[ceil(acceptance + 5 min), +5 min), conservative daily-bar TP/SL, 7 bps/side,
factor guard). IN-SAMPLE ONLY: events accepted on/after 2026-05-23 (hold-out) are
dropped BEFORE any trade is built. With tp/sl = +-5% it reproduces variant A's
published numbers (64.0 / 373.1 bps, Sharpe 1.23).

    python scripts/research/variant_b_expectations.py   # from the repo root
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
from src.research.backtest_v2 import (  # noqa: E402
    RTH_COST,
    perf_stats,
    rth_remainder,
    simulate_portfolio,
    tpsl_exit,
    vwap_entry,
)
from src.research.bars import load_minute  # noqa: E402
from src.research.events import dedupe_trading_days  # noqa: E402
from src.research.market import DailyPanel  # noqa: E402

ET = "America/New_York"
RD = os.path.join("data", "research")
HOLDOUT = pd.Timestamp("2026-05-23", tz=ET)
IS_START = pd.Timestamp("2016-01-04")
PERIODS = [
    ("2016-2020", "2016-01-01", "2021-01-01"),
    ("2021-2023", "2021-01-01", "2024-01-01"),
    ("2024-2026", "2024-01-01", "2026-05-23"),
]
VARIANTS = {"A": (0.05, -0.05), "B": (0.04, -0.04)}
LOOKS = [40, 80, 120, 160, 200]
MU1 = 0.0035  # half the IS mean rounded as in A (A 32.0 -> 35, B 31.6 -> 35 bps)


def build_trades(p: DailyPanel) -> pd.DataFrame:
    last_idx = int(p.cal.searchsorted(pd.Timestamp("2026-12-02"), "right")) - 1
    spy = p.get("SPY")
    ev = pd.read_parquet(os.path.join(RD, "events.parquet"))
    ev = ev[ev["liquid"]]
    e = ev[ev["r_liquid_ceocfo"]]
    er = dedupe_trading_days(e, e["td_idx"])
    er = er[(er["session"] == "rth") & (er["acceptance_dt"] < HOLDOUT)]
    rows = []
    for day, g in er.groupby("acc_date"):
        mb = load_minute(day)
        if mb is None:
            continue
        mb = mb.sort_values(["sym", "t"])
        by = {s: x.reset_index(drop=True) for s, x in mb.groupby("sym")}
        for r in g.itertuples(index=False):
            d, b = p.get(r.ticker), by.get(r.ticker)
            if d is None or b is None:
                continue
            f = vwap_entry(b, r.acceptance_dt, 5, p.pos, min_dollars=0.0)
            if f is None or f.kind != "rth" or not np.isfinite(d["factor"][f.day_idx]):
                continue
            sf = vwap_entry(by.get("SPY"), f.ts, 0, p.pos, min_dollars=0.0)
            if sf is None:
                continue
            hi, lo = rth_remainder(b, f)
            e_adj = f.price * d["factor"][f.day_idx]
            spy_e = sf.price * spy["factor"][f.day_idx]
            for v, (tp, sl) in VARIANTS.items():
                res = tpsl_exit(f, d, last_idx, tp=tp, sl=sl, rem_hi=hi, rem_lo=lo)
                if res is None:
                    continue
                x_idx, x_adj, why = res
                rows.append(
                    (v, r.event_id, r.ticker, r.acceptance_dt, f.day_idx, f.ts, x_idx)
                    + (e_adj, x_adj, x_adj / e_adj - 1, spy["ac"][x_idx] / spy_e - 1)
                    + (1.0, f.cost, RTH_COST, False, why)
                )
    cols = "variant event_id ticker acceptance_dt entry_idx entry_ts exit_idx e_adj"
    cols += " x_adj gross spy_ret beta c_in c_out after_close exit_reason"
    tr = pd.DataFrame(rows, columns=cols.split())
    # data-quality guard: drop |log factor ratio| > 10% over the holding window
    fr = np.ones(len(tr))
    for sym, ix in tr.groupby("ticker").indices.items():
        ff = pd.Series(p.get(sym)["factor"]).ffill().to_numpy()
        fr[ix] = ff[tr["exit_idx"].values[ix]] / ff[tr["entry_idx"].values[ix]]
    tr = tr[np.abs(np.log(fr)) <= 0.10].copy()
    tr["sym"] = tr["ticker"]
    assert (tr["acceptance_dt"] < HOLDOUT).all()
    return tr


def net_excess(t: pd.DataFrame) -> pd.Series:
    return t["gross"] - (t["c_in"] + t["c_out"]) - t["spy_ret"]


def portfolio(p: DailyPanel, t: pd.DataFrame) -> pd.DataFrame:
    res = simulate_portfolio(
        t,
        len(p.cal),
        p.get("SPY")["ac"],
        slot=0.10,
        gross_cap=1.0,
        ac_lookup=lambda s: p.get(s)["ac"],
    )
    res.index = p.cal
    return res[res.index < HOLDOUT.tz_localize(None)]


def stop_rule_oc(ne: np.ndarray, bounds: list[float], rng) -> list[str]:
    out = []
    for lab, shift in (("no edge", -ne.mean()), ("35 bps", MU1 - ne.mean()), ("IS", 0)):
        x = ne + shift
        stops, passes = 0, 0
        for _ in range(20000):
            s = rng.choice(x, LOOKS[-1], replace=True)
            if any(s[:n].mean() < bd for n, bd in zip(LOOKS, bounds)):
                stops += 1
            elif s.mean() / (s.std(ddof=1) / math.sqrt(len(s))) >= 1.645:
                passes += 1
        out.append(f"   {lab}: P(stop)={stops / 2e4:.3f} P(pass)={passes / 2e4:.3f}")
    return out


def main() -> None:
    p = DailyPanel()
    tr = build_trades(p)
    months = (HOLDOUT.tz_localize(None) - IS_START).days / 30.44
    rng = np.random.default_rng(1)
    for v in VARIANTS:
        g = tr[tr["variant"] == v]
        ne = net_excess(g)
        r = portfolio(p, g)
        ps = perf_stats(r["ret"])
        sd = ne.std(ddof=1)
        bounds = [round((MU1 - 1.2816 * sd / math.sqrt(n)) * 1e4) / 1e4 for n in LOOKS]
        print(
            f"{v}: n={len(g)} /month={len(g) / months:.2f} mean={ne.mean() * 1e4:.1f} "
            f"sd={sd * 1e4:.1f} median={ne.median() * 1e4:.1f} "
            f"hit={(ne > 0).mean():.3f} sharpe={ps['sharpe']:.2f} "
            f"cagr={ps['cagr']:.4f} maxdd={ps['maxdd']:.4f}"
        )
        for lab, a, b in PERIODS:
            rp = r[(r.index >= a) & (r.index < b)]
            print(f"   {lab}: sharpe={perf_stats(rp['ret']).get('sharpe'):.2f}")
        print("   boundaries (bps):", [round(x * 1e4) for x in bounds])
        print("\n".join(stop_rule_oc(ne.to_numpy(), bounds, rng)))
    a = tr[tr["variant"] == "A"].set_index("event_id")
    b = tr[tr["variant"] == "B"].set_index("event_id")
    ids = a.index.intersection(b.index)
    d = (net_excess(b) - net_excess(a)).loc[ids]
    sd = d.std(ddof=1)
    print(
        f"paired B-A: n={len(d)} mean={d.mean() * 1e4:.2f} sd={sd * 1e4:.1f} "
        f"t={d.mean() / (sd / math.sqrt(len(d))):.2f}"
    )
    for n in (100, 200):
        print(f"   N={n}: SE={sd / math.sqrt(n) * 1e4:.1f} bps")


if __name__ == "__main__":
    main()

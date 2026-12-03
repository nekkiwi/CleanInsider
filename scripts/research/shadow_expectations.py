"""In-sample expectations for the SHADOW variants under the live shadow
evaluator's own conventions (src/live/shadow.py), for docs/PREREGISTRATION_B.md
and docs/PREREGISTRATION_C.md.

Same frozen trade set as variant A's expectations (RTH-accepted liquid CEO/CFO
filings, cooldown-deduped, IN-SAMPLE ONLY: events accepted on/after 2026-05-23
are dropped before any trade is built). Per trade:

* entry = d5 VWAP of the minute bars in [ceil(acceptance + 5 min), +5 min) plus
  the 7 bps entry cost (the live entry fill includes the spread); entry "fill
  time" = end of that window; planned exit = 5th session (calendar-aware).
* exits walked on RAW SIP 1-minute bars by ``shadow.shadow_exit`` (RTH-only
  triggers, stop first, stop fills min(stop, open) - 7 bps, TP at the limit,
  time exit = open of the first RTH bar at close - 10 min, - 7 bps). Variant A
  itself (+-5%) is modelled the same way (no realised fills exist in-sample).
* net excess vs SPY = ``prereg.trade_excess`` (SPY 1-min bar price at the entry
  and exit times; price return, as the live tracker).
* data guard: drop trades whose adjustment factor moves > 10% inside the
  5-session window (splits break raw-price levels).

Bars are fetched once per trade (symbol + SPY, one request) and cached under
data/research/shadow_is_bars/ (git-ignored).

    python scripts/research/shadow_expectations.py   # from the repo root
"""

from __future__ import annotations

import math
import os
import pickle
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
from src.live.ab_compare import AB_LOOKS  # noqa: E402
from src.live.market_calendar import MarketCalendar, to_et  # noqa: E402
from src.live.market_data import IntradayBar  # noqa: E402
from src.live.prereg import trade_excess  # noqa: E402
from src.live.shadow import (  # noqa: E402
    ATrade,
    _Sessions,
    shadow_exit,
    time_exit_moment,
)
from src.research.backtest_v2 import (  # noqa: E402
    perf_stats,
    simulate_portfolio,
    vwap_entry,
)
from src.research.bars import AlpacaBars, load_minute  # noqa: E402
from src.research.events import dedupe_trading_days  # noqa: E402
from src.research.market import DailyPanel  # noqa: E402

ET = "America/New_York"
RD = os.path.join("data", "research")
CACHE = os.path.join(RD, "shadow_is_bars")
HOLDOUT = pd.Timestamp("2026-05-23", tz=ET)
IS_START = pd.Timestamp("2016-01-04")
PERIODS = [
    ("2016-2020", "2016-01-01", "2021-01-01"),
    ("2021-2023", "2021-01-01", "2024-01-01"),
    ("2024-2026", "2024-01-01", "2026-05-23"),
]
VARIANTS = {"A": (0.05, -0.05), "B": (0.04, -0.04), "C": (0.04, -0.03)}
LOOKS = [40, 80, 120, 160, 200]
MU1 = 0.0035  # half the IS mean, rounded as in A/B (-> 35 bps)
EXIT_MIN = 10
HOLD = 5


def build_entries(p: DailyPanel, cal: MarketCalendar) -> list[dict]:
    ev = pd.read_parquet(os.path.join(RD, "events.parquet"))
    ev = ev[ev["liquid"]]
    e = ev[ev["r_liquid_ceocfo"]]
    er = dedupe_trading_days(e, e["td_idx"])
    er = er[(er["session"] == "rth") & (er["acceptance_dt"] < HOLDOUT)]
    out = []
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
            j = f.day_idx + HOLD
            ff = pd.Series(d["factor"]).ffill().to_numpy()
            if j >= len(ff) or abs(math.log(ff[j] / ff[f.day_idx])) > 0.10:
                continue
            fill_t = (f.ts + pd.Timedelta(minutes=5)).to_pydatetime()
            sess = to_et(fill_t).date()
            if not cal.is_trading_day(sess) or to_et(fill_t) >= cal.session_close(sess):
                sess = cal.next_trading_day(sess)
            out.append(
                dict(
                    event_id=r.event_id,
                    sym=r.ticker,
                    acc=r.acceptance_dt,
                    entry_idx=f.day_idx,
                    fill_t=fill_t,
                    entry=float(f.price) * (1 + f.cost),
                    planned=cal.add_trading_days(sess, HOLD),
                )
            )
    return out


def _bars(df: pd.DataFrame, sym: str) -> list[IntradayBar]:
    x = df[df["sym"] == sym]
    return [
        IntradayBar(t.to_pydatetime(), o, h, low, c, v, vw)
        for t, o, h, low, c, v, vw in zip(
            x["t"], x["o"], x["h"], x["l"], x["c"], x["v"], x["vw"]
        )
    ]


def fetch_all(entries: list[dict], cal: MarketCalendar) -> dict:
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, "bars.pkl")
    have: dict = pickle.load(open(path, "rb")) if os.path.exists(path) else {}
    todo = [e for e in entries if e["event_id"] not in have]
    print(f"bars cached {len(have)}, to fetch {len(todo)}", flush=True)
    if todo:
        api = AlpacaBars(per_minute=180)

        def one(e: dict):
            t_exit = time_exit_moment(cal, e["planned"], EXIT_MIN)
            start = pd.Timestamp(e["fill_t"]).floor("min") - pd.Timedelta(minutes=5)
            end = pd.Timestamp(t_exit).floor("min") + pd.Timedelta(minutes=2)
            df = api.get(
                [e["sym"], "SPY"],
                start.tz_convert("UTC").isoformat(),
                end.tz_convert("UTC").isoformat(),
                timeframe="1Min",
            )
            return e["event_id"], df

        with ThreadPoolExecutor(4) as ex:
            futs = [ex.submit(one, e) for e in todo]
            for k, fu in enumerate(as_completed(futs), 1):
                eid, df = fu.result()
                have[eid] = df
                if k % 100 == 0:
                    pickle.dump(have, open(path, "wb"))
                    print(f"  fetched {k}/{len(todo)}", flush=True)
        pickle.dump(have, open(path, "wb"))
    return have


def evaluate(entries: list[dict], bars: dict, cal: MarketCalendar) -> pd.DataFrame:
    sess = _Sessions(cal)
    rows = []
    for e in entries:
        df = bars.get(e["event_id"])
        if df is None or df.empty:
            continue
        path, spy = _bars(df, e["sym"]), _bars(df, "SPY")
        if not path or not spy:
            continue
        spy_fn = lambda s, a, b, spy=spy: [x for x in spy if a <= x.ts < b]  # noqa
        t_exit = time_exit_moment(cal, e["planned"], EXIT_MIN)
        tr = ATrade(
            e["event_id"],
            None,
            e["sym"],
            1.0,
            e["entry"],
            e["fill_t"],
            e["planned"],
            e["entry"],
            t_exit + timedelta(days=30),  # no A fill in-sample: never parity
            "sl",
        )
        far = t_exit + timedelta(days=1)
        rec = {"event_id": e["event_id"], "sym": e["sym"], "entry_idx": e["entry_idx"]}
        ok = True
        for v, (tp, sl) in VARIANTS.items():
            x = shadow_exit(
                tr,
                path,
                tp,
                sl,
                cal,
                exit_minutes_before_close=EXIT_MIN,
                data_until=far,
                sessions=sess,
            )
            if x is None:
                ok = False
                break
            sc = trade_excess(spy_fn, e["fill_t"], e["entry"], x.time, x.price)
            if sc is None:
                ok = False
                break
            rec.update(
                {
                    f"{v}_ne": sc[2],
                    f"{v}_raw": x.price / e["entry"] - 1,
                    f"{v}_reason": x.reason + ("_gap" if x.gap else ""),
                    f"{v}_exit": x.price,
                    f"{v}_exit_day": to_et(x.time).date(),
                    f"{v}_hold": cal.trading_days_between(
                        to_et(e["fill_t"]).date(), to_et(x.time).date()
                    ),
                }
            )
        if ok:
            rows.append(rec)
    return pd.DataFrame(rows)


def portfolio(p: DailyPanel, t: pd.DataFrame, v: str) -> pd.DataFrame:
    pos = {pd.Timestamp(d): i for i, d in enumerate(p.cal)}
    f = np.array([p.get(s)["factor"][i] for s, i in zip(t["sym"], t["entry_idx"])])
    e_raw = t[f"{v}_exit"].to_numpy() / (1 + t[f"{v}_raw"].to_numpy())
    tr = pd.DataFrame(
        {
            "entry_idx": t["entry_idx"].to_numpy(),
            "entry_ts": t["entry_idx"].to_numpy(),
            "exit_idx": [pos[pd.Timestamp(d)] for d in t[f"{v}_exit_day"]],
            "e_adj": e_raw * f,
            "x_adj": t[f"{v}_exit"].to_numpy() * f,
            "c_in": 0.0,
            "c_out": 0.0,
            "after_close": False,
            "sym": t["sym"].to_numpy(),
            "beta": 1.0,
        }
    )
    res = simulate_portfolio(
        tr, len(p.cal), p.get("SPY")["ac"], 0.10, 1.0, lambda s: p.get(s)["ac"]
    )
    res.index = p.cal
    return res[res.index < HOLDOUT.tz_localize(None)]


def oc(ne: np.ndarray, bounds: list[float], rng) -> list[str]:
    out = []
    for lab, shift in (("no edge", -ne.mean()), ("35 bps", MU1 - ne.mean()), ("IS", 0)):
        x = ne + shift
        stops = passes = 0
        for _ in range(20000):
            s = rng.choice(x, LOOKS[-1], replace=True)
            if any(s[:n].mean() < bd for n, bd in zip(LOOKS, bounds)):
                stops += 1
            elif s.mean() / (s.std(ddof=1) / math.sqrt(len(s))) >= 1.645:
                passes += 1
        out.append(f"   {lab}: P(stop)={stops / 2e4:.3f} P(pass)={passes / 2e4:.3f}")
    return out


def paired_power(d: np.ndarray, shift: float, rng, n_sim: int = 20000) -> float:
    x = d - d.mean() + shift
    hits = 0
    for _ in range(n_sim):
        s = rng.choice(x, AB_LOOKS[-1][0], replace=True)
        for n, crit in AB_LOOKS:
            m, sd = s[:n].mean(), s[:n].std(ddof=1)
            if sd > 0 and abs(m / (sd / math.sqrt(n))) >= crit:
                hits += 1
                break
    return hits / n_sim


def main() -> None:
    p = DailyPanel()
    cal = MarketCalendar(start=date(2015, 6, 1), end=date(2027, 12, 31))
    entries = build_entries(p, cal)
    print(f"entries: {len(entries)}", flush=True)
    bars = fetch_all(entries, cal)
    t = evaluate(entries, bars, cal)
    t.to_parquet(os.path.join(RD, "shadow_is_trades.parquet"))
    months = (HOLDOUT.tz_localize(None) - IS_START).days / 30.44
    rng = np.random.default_rng(1)
    for v in VARIANTS:
        ne = t[f"{v}_ne"]
        r = portfolio(p, t, v)
        ps = perf_stats(r["ret"])
        sd = ne.std(ddof=1)
        mix = t[f"{v}_reason"].value_counts(normalize=True).round(3).to_dict()
        print(
            f"{v}: n={len(t)} /month={len(t) / months:.2f} mean={ne.mean() * 1e4:.1f} "
            f"sd={sd * 1e4:.1f} median={ne.median() * 1e4:.1f} "
            f"hit={(ne > 0).mean():.3f} raw={t[f'{v}_raw'].mean() * 1e4:.1f} "
            f"hold={t[f'{v}_hold'].mean():.2f} sharpe={ps['sharpe']:.2f} "
            f"cagr={ps['cagr']:.4f} maxdd={ps['maxdd']:.4f}"
        )
        print(f"   exits: {mix}")
        for lab, a, b in PERIODS:
            rp = r[(r.index >= a) & (r.index < b)]
            print(f"   {lab}: sharpe={perf_stats(rp['ret']).get('sharpe'):.2f}")
        bounds = [round((MU1 - 1.2816 * sd / math.sqrt(n)) * 1e4) / 1e4 for n in LOOKS]
        exact = [(MU1 - 1.2816 * sd / math.sqrt(n)) * 1e4 for n in LOOKS]
        print("   boundaries (bps):", [round(x * 1e4) for x in bounds])
        print("   exact:", [f"{x:+.1f}" for x in exact])
        print("\n".join(oc(ne.to_numpy(), bounds, rng)))
    for v in ("B", "C"):
        d = (t[f"{v}_ne"] - t["A_ne"]).to_numpy()
        sd = d.std(ddof=1)
        same = float(np.mean(np.abs(d) < 1e-12))
        corr = float(np.corrcoef(t[f"{v}_ne"], t["A_ne"])[0, 1])
        print(
            f"paired {v}-A: n={len(d)} mean={d.mean() * 1e4:.2f} sd={sd * 1e4:.1f} "
            f"t={d.mean() / (sd / math.sqrt(len(d))):.2f} identical={same:.3f} "
            f"corr={corr:.3f}"
        )
        for n in (100, 200):
            print(f"   N={n}: SE={sd / math.sqrt(n) * 1e4:.1f} bps")
        print(
            f"   MDD 80% (design, both looks) at N=200: {3.0889 * sd / math.sqrt(200) * 1e4:.1f} bps;"
            f" stop at N=100 alone: {(3.1826 + 0.8416) * sd / 10 * 1e4:.1f} bps"
        )
        print(
            f"   bootstrap power true d=+30 bps: {paired_power(d, 0.003, rng):.3f}; "
            f"true d=0 (size): {paired_power(d, 0.0, rng):.3f}"
        )


if __name__ == "__main__":
    main()

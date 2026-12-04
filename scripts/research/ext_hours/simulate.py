"""Stage 2: per-event fills and exits for every pre-registered configuration.

  CI_DATA_ROOT=<repo>/data python scripts/research/ext_hours/simulate.py

In : <root>/research_ext_hours/events_ext.parquet, SIP minute + daily bar store.
Out: <root>/research_ext_hours/trades_ext.parquet (one row per event x config;
     gross returns before costs, SPY total return over the same window) and
     minute_coverage.parquet.

Configs: AH & PRE: k in {0,25,50,100} x N in {10,60,session end}, L=2, $10k
(the K=24 grid); primary (k=50, N=60) also at L=5 and at $50k (sensitivities);
NO = next-open counterfactual; RTH reference: k=25, N=10, L=2.
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ext_common as C  # noqa: E402
import ext_model as M  # noqa: E402

from src.research.bars import load_minute  # noqa: E402
from src.research.market import DailyPanel  # noqa: E402


def configs_for(group: str) -> list[tuple[int, int | None, int, float, str]]:
    """(k, N, L, notional, tag)."""
    if group == "RTH":
        return [(25, 10, M.LATENCY_MIN, M.NOTIONAL, "rthref")]
    out = [
        (k, n, M.LATENCY_MIN, M.NOTIONAL, "grid") for k in M.K_GRID for n in M.N_GRID
    ]
    k0, n0 = M.PRIMARY
    out.append((k0, n0, 5, M.NOTIONAL, "L5"))
    out.append((k0, n0, M.LATENCY_MIN, 50_000.0, "usd50k"))
    return out


def bar_arrays(b: pd.DataFrame | None):
    if b is None or not len(b):
        return None
    t_ns = b["t"].dt.tz_convert("UTC").dt.tz_localize(None).values.astype(np.int64)
    return {
        "t": t_ns,
        "o": b["o"].to_numpy(float),
        "h": b["h"].to_numpy(float),
        "l": b["l"].to_numpy(float),
        "c": b["c"].to_numpy(float),
        "v": b["v"].to_numpy(float),
    }


def remainder_hl(a: dict, after_i: int, close_ts: pd.Timestamp):
    """Raw high/low of bars starting after bar ``after_i`` and before the close."""
    lo = after_i + 1
    hi = int(np.searchsorted(a["t"], close_ts.value, "left"))
    if hi <= lo:
        return float("nan"), float("nan")
    return float(a["h"][lo:hi].max()), float(a["l"][lo:hi].min())


def main() -> None:
    ev = pd.read_parquet(C.EVENTS_OUT)
    panel = DailyPanel()
    cal = panel.cal
    last_idx = len(cal) - 1
    sess = C.session_table(cal)
    spy = panel.get("SPY")
    rows, cov = [], []
    t0 = time.time()
    for n_day, (day, g) in enumerate(ev.groupby("acc_date")):
        mb = load_minute(day)
        by = {}
        if mb is not None and len(mb):
            mb = mb.sort_values(["sym", "t"])
            by = {s: x.reset_index(drop=True) for s, x in mb.groupby("sym")}
        sa = bar_arrays(by.get("SPY"))
        for r in g.itertuples(index=False):
            a = bar_arrays(by.get(r.ticker))
            cov.append((r.event_id, mb is not None, a is not None))
            if a is None:
                continue
            d = panel.get(r.ticker)
            F = int(r.order_idx)
            s1 = int(r.s1_idx)
            fF = d["factor"][F]
            base = {"event_id": r.event_id, "group": r.group, "sub": r.sub}
            # ---- next-open counterfactual (AH & PRE)
            if r.group != "RTH":
                o_raw = d["ro"][s1] if s1 <= last_idx else np.nan
                ex = None
                if np.isfinite(o_raw) and np.isfinite(d["factor"][s1]):
                    e = o_raw * d["factor"][s1]
                    ex = M.oco_exit(
                        d["ao"], d["ah"], d["al"], d["ac"], s1, e, last_idx, s1, "nogap"
                    )
                if ex is not None:
                    spy_e = spy["ro"][s1] * spy["factor"][s1]
                    rows.append(
                        base
                        | {
                            "cfg": "NO",
                            "k": -1,
                            "N": -1,
                            "L": 0,
                            "notional": np.nan,
                            "target": 1,
                            "shares": 1,
                            "frac": 1.0,
                            "reason": "filled",
                            "ref": np.nan,
                            "ref_src": "",
                            "limit": o_raw,
                            "fill_ts": pd.NaT,
                            "exit_idx": ex.idx,
                            "exit_reason": ex.reason,
                            "early": ex.early,
                            "e_adj": e,
                            "x_adj": ex.price,
                            "gross": ex.price / e - 1,
                            "spy_ret": spy["ac"][ex.idx] / spy_e - 1,
                        }
                    )
            # ---- extended-hours (or RTH reference) limit orders
            ref_cache, exit_cache = {}, {}
            close_F = sess[cal[F]][1]
            for k, n_min, lat, notional, tag in configs_for(r.group):
                if r.sub == "overnight":
                    dec = r.decision_fixed
                else:
                    dec = r.acceptance_dt + pd.Timedelta(minutes=lat)
                if lat not in ref_cache:
                    ref_cache[lat] = M.reference_price(
                        a["t"], a["c"], dec, r.search_from, r.px_prev
                    )
                ref, src = ref_cache[lat]
                limit = ref * (1 + k / 1e4)
                cancel = M.cancel_time(dec, n_min, r.session_end)
                fr = M.simulate_fill(
                    a["t"], a["l"], a["v"], dec, cancel, limit, notional
                )
                row = base | {
                    "cfg": tag,
                    "k": k,
                    "N": -1 if n_min is None else n_min,
                    "L": lat,
                    "notional": notional,
                    "target": fr.target,
                    "shares": fr.shares,
                    "frac": fr.frac,
                    "reason": fr.reason,
                    "ref": ref,
                    "ref_src": src,
                    "limit": limit,
                    "fill_ts": pd.NaT,
                    "exit_idx": -1,
                    "exit_reason": "",
                    "early": False,
                    "e_adj": np.nan,
                    "x_adj": np.nan,
                    "gross": np.nan,
                    "spy_ret": np.nan,
                }
                if fr.shares > 0 and np.isfinite(fF):
                    e = limit * fF
                    if r.group == "RTH":
                        hi, lo = remainder_hl(a, fr.last_i, close_F)
                        ex = M.oco_exit(
                            d["ao"],
                            d["ah"],
                            d["al"],
                            d["ac"],
                            s1,
                            e,
                            last_idx,
                            F,
                            (hi * fF, lo * fF),
                        )
                    else:
                        key = (lat, k)
                        if key not in exit_cache:
                            exit_cache[key] = M.oco_exit(
                                d["ao"],
                                d["ah"],
                                d["al"],
                                d["ac"],
                                s1,
                                e,
                                last_idx,
                                F,
                                "gap",
                            )
                        ex = exit_cache[key]
                    fill_ts = pd.Timestamp(int(a["t"][fr.first_i]), tz="UTC")
                    row["fill_ts"] = fill_ts.tz_convert(C.ET)
                    if ex is not None:
                        spy_px = (
                            M.px_before(sa["t"], sa["c"], fill_ts)
                            if sa is not None
                            else np.nan
                        )
                        if np.isfinite(spy_px):
                            spy_e = spy_px * spy["factor"][F]
                        else:  # last SPY close before the fill
                            spy_e = spy["ac"][F if r.sub == "ah" else F - 1]
                        row.update(
                            exit_idx=ex.idx,
                            exit_reason=ex.reason,
                            early=ex.early,
                            e_adj=e,
                            x_adj=ex.price,
                            gross=ex.price / e - 1,
                            spy_ret=spy["ac"][ex.idx] / spy_e - 1,
                        )
                    else:
                        row["reason"] = "no_exit"
                elif fr.shares > 0:
                    row["reason"] = "no_factor"
                rows.append(row)
        if n_day % 250 == 0:
            print(f"day {n_day}  rows={len(rows)}  {time.time() - t0:.0f}s", flush=True)
    tr = pd.DataFrame(rows)
    tr.to_parquet(C.TRADES_OUT, index=False)
    pd.DataFrame(cov, columns=["event_id", "has_file", "has_bars"]).to_parquet(
        C.MINCOV_OUT, index=False
    )
    print(f"wrote {len(tr)} rows -> {C.TRADES_OUT}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()

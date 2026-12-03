"""R2: build point-in-time filing-level events with liquidity + rule flags.

Output: data/research/events.parquet (one row per (accession, insider) purchase
filing accepted >= 2016-01-04, before rule-specific dedupe), plus
data/research/filings_all.parquet (all years, pre-liquidity).
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())
from src.research.events import add_cluster, build_filings, session_of  # noqa: E402
from src.research.market import DailyPanel  # noqa: E402

OUT_DIR = os.path.join("data", "research")
START = pd.Timestamp("2016-01-04", tz="America/New_York")
MIN_PRICE, MIN_ADV = 10.0, 5e6


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    rows = pd.read_parquet(os.path.join("data", "raw", "openinsider_rows.parquet"))
    f = add_cluster(build_filings(rows))
    f.to_parquet(os.path.join(OUT_DIR, "filings_all.parquet"), index=False)
    print(f"filings all years: {len(f)}")
    ev = f[f["acceptance_dt"] >= START].copy()
    panel = DailyPanel()
    cal = panel.cal
    ev["acc_date"] = ev["acceptance_dt"].dt.tz_localize(None).dt.normalize()
    ev["session"] = session_of(ev["acceptance_dt"], set(cal))
    ev["td_idx"] = cal.searchsorted(ev["acc_date"], "left")  # acc day or next td
    nxt = cal.searchsorted(ev["acc_date"], "right")
    ev = ev[nxt < len(cal)].copy()
    ev["next_td"] = cal[cal.searchsorted(ev["acc_date"], "right")]
    px = np.full(len(ev), np.nan)
    adv = np.full(len(ev), np.nan)
    has_bars = np.zeros(len(ev), bool)
    ev = ev.reset_index(drop=True)
    for tk, idx in ev.groupby("ticker").indices.items():
        d = panel.get(tk, cache=False)
        if d is None:
            continue
        has_bars[idx] = True
        for i in idx:
            px[i], adv[i] = _liq(panel, d, ev.at[i, "acc_date"])
    ev["has_bars"] = has_bars
    ev["px_prev"] = px
    ev["adv20"] = adv
    # amended filings (4/A, OpenInsider flag 'A') re-report old trades: never triggers
    ev["amended"] = ev["x_flags"].fillna("").str.contains("A")
    ev["liquid"] = (
        (ev["px_prev"] >= MIN_PRICE) & (ev["adv20"] >= MIN_ADV) & ~ev["amended"]
    )
    ev["r_primary"] = ev["liquid"] & ev["ceo_cfo"] & (ev["cluster"] >= 2)
    ev["r_liquid_all"] = ev["liquid"]
    ev["r_liquid_ceocfo"] = ev["liquid"] & ev["ceo_cfo"]
    ev["r_liquid_cluster2"] = ev["liquid"] & (ev["cluster"] >= 2)
    ev["event_id"] = np.arange(len(ev))
    ev.to_parquet(os.path.join(OUT_DIR, "events.parquet"), index=False)
    print(
        f"events >=2016: {len(ev)}  with bars: {has_bars.sum()}  liquid: "
        f"{ev['liquid'].sum()}"
    )
    for c in ["r_primary", "r_liquid_all", "r_liquid_ceocfo", "r_liquid_cluster2"]:
        print(c, int(ev[c].sum()))
    print(ev[ev["liquid"]].groupby("session").size().to_string())


def _liq(panel: DailyPanel, d: dict, day, lookback: int = 20):
    j = panel.td_before(day)
    if j < 0:
        return np.nan, np.nan
    lo = max(0, j - lookback + 1)
    dv, c = d["dollar_vol"][lo : j + 1], d["rc"][lo : j + 1]
    if np.isfinite(dv).sum() < 15 or not np.isfinite(c[-1]):
        return np.nan, np.nan
    return float(c[-1]), float(np.nanmedian(dv))


if __name__ == "__main__":
    main()

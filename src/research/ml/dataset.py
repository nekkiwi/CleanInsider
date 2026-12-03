"""Event universe, frozen-execution labels and features for the ML challenger.

Universes (all: liquid = raw close >= $10 and 20d median $vol >= $5M before the
acceptance date, non-amended, open-market purchase filings >= $10k):
  * U1   : ANY insider role. Issuer cooldown 5 trading days applied over all
           qualifying (liquid, any-role) filings in all sessions, point-in-time,
           then restricted to RTH acceptance (mirrors how the frozen rule applies
           its cooldown: "any qualifying filing blocks, filled or not").
  * RULE : the frozen rule exactly as in the skeptic's s7_rth_nogate.py: liquid
           CEO/CFO filings, cooldown over liquid CEO/CFO filings (all sessions),
           then RTH.  A CEO/CFO event can be in RULE but not U1 (blocked in U1 by
           an earlier non-CEO/CFO filing) and vice versa.

Label (frozen execution, identical to the rule's backtest): entry = VWAP of
minute bars in [ceil(t_acc + 5 min), +5 min), any volume > 0, window inside RTH;
exit = TP +5% / SL -5% within 5 trading days with conservative daily-bar fills
(remainder of entry day from minute bars, SL first); cost 7 bps each way;
net_ex = gross - c_in - c_out - SPY return over the same entry/exit; trades
whose split-factor ratio moves > 10% are dropped (same guard as the rule).
"""

from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd

from src.research.backtest_v2 import RTH_COST, rth_remainder, tpsl_exit, vwap_entry
from src.research.bars import load_minute
from src.research.events import dedupe_trading_days
from src.research.market import DailyPanel
from src.research.ml.features import FEATURE_COLS, event_features, other_officer_flag

ET = "America/New_York"
RD = os.path.join("data", "research")
OUT_PATH = os.path.join(RD, "ml", "challenger_dataset.parquet")
HOLDOUT_START = pd.Timestamp("2026-05-23", tz=ET)
DATA_END = pd.Timestamp("2026-12-02")
ENTRY_DELAY_MIN = 5


def select_universes(ev: pd.DataFrame) -> pd.DataFrame:
    """Return liquid events flagged in_u1 / in_rule (only rows in either)."""
    liq = ev[ev["liquid"]]
    u1 = dedupe_trading_days(liq, liq["td_idx"])
    u1 = u1[u1["session"] == "rth"]
    rl = liq[liq["r_liquid_ceocfo"]]
    rule = dedupe_trading_days(rl, rl["td_idx"])
    rule = rule[rule["session"] == "rth"]
    ids = set(u1["event_id"]) | set(rule["event_id"])
    out = liq[liq["event_id"].isin(ids)].copy()
    out["in_u1"] = out["event_id"].isin(set(u1["event_id"]))
    out["in_rule"] = out["event_id"].isin(set(rule["event_id"]))
    return out.sort_values("acceptance_dt").reset_index(drop=True)


def _insider_key(rows: pd.DataFrame) -> pd.Series:
    cik = rows["insider_cik"]
    cik = cik.where(cik.isna(), cik.astype(str).str.replace(r"\.0$", "", regex=True))
    return cik.fillna(rows["insider_name"].str.upper())


def owned_after(rows: pd.DataFrame) -> pd.DataFrame:
    """Shares owned after the filing's transactions, per (accession, ticker, key)."""
    r = rows.dropna(subset=["acceptance_dt", "ticker"]).copy()
    r["insider_key"] = _insider_key(r)
    r["accession"] = r["accession"].fillna(
        r["acceptance_dt"].astype(str) + "|" + r["ticker"]
    )
    return (
        r.groupby(["accession", "ticker", "insider_key"], as_index=False)["owned"]
        .max()
        .rename(columns={"owned": "owned_after"})
    )


def _factor_ok(d: dict, entry_idx: int, exit_idx: int) -> bool:
    ff = pd.Series(d["factor"]).ffill().to_numpy()
    r = ff[exit_idx] / ff[entry_idx]
    return bool(np.isfinite(r) and abs(np.log(r)) <= 0.10)


def build(verbose: bool = True) -> pd.DataFrame:
    t0 = time.time()
    p = DailyPanel()
    cal, pos = p.cal, p.pos
    last_idx = int(cal.searchsorted(DATA_END, "right")) - 1
    spy = p.get("SPY")
    ev = pd.read_parquet(os.path.join(RD, "events.parquet"))
    uv = select_universes(ev)
    rows = pd.read_parquet(os.path.join("data", "raw", "openinsider_rows.parquet"))
    oa = owned_after(rows)
    uv = uv.merge(oa, on=["accession", "ticker", "insider_key"], how="left")
    uv["is_other_officer"] = other_officer_flag(
        uv["title"], uv["is_ceo"], uv["is_cfo"], uv["is_pres"]
    ).to_numpy()
    if verbose:
        print(
            f"universe rows={len(uv)} U1={uv.in_u1.sum()} RULE={uv.in_rule.sum()} "
            f"owned_after missing={uv.owned_after.isna().sum()}",
            flush=True,
        )
    # filing history (2009+), naive ET datetimes, sorted
    fa = pd.read_parquet(os.path.join(RD, "filings_all.parquet"))
    fa = fa.dropna(subset=["acceptance_dt"])
    fa["t"] = fa["acceptance_dt"].dt.tz_convert(ET).dt.tz_localize(None)
    fa = fa.sort_values("t")
    by_ins = {
        k: g["t"].to_numpy("datetime64[ns]") for k, g in fa.groupby("insider_key")
    }
    by_iss = {
        k: (g["t"].to_numpy("datetime64[ns]"), g["insider_key"].to_numpy())
        for k, g in fa.groupby("ticker")
    }
    empty_t = np.array([], dtype="datetime64[ns]")
    feats, labels = [], []
    for n_day, (day, g) in enumerate(uv.groupby("acc_date")):
        mb = load_minute(day)
        by = {}
        if mb is not None:
            mb = mb.sort_values(["sym", "t"])
            by = {s: x.reset_index(drop=True) for s, x in mb.groupby("sym")}
        sb = by.get("SPY")
        for r in g.itertuples(index=False):
            d = p.get(r.ticker)
            j = p.td_before(r.acc_date)
            b = by.get(r.ticker)
            ti = by_ins.get(r.insider_key, empty_t)
            it, ik = by_iss.get(r.ticker, (empty_t, np.array([])))
            evd = r._asdict()
            f = event_features(evd, d, spy, j, b, ti, it, ik)
            f["event_id"] = r.event_id
            feats.append(f)
            lab = _label(r, d, b, sb, spy, pos, last_idx)
            if lab is not None:
                labels.append(lab)
        if verbose and n_day % 250 == 0:
            print(f"  day {n_day} {day:%Y-%m-%d} t={time.time() - t0:.0f}s", flush=True)
    F = pd.DataFrame(feats)
    L = pd.DataFrame(
        labels,
        columns=[
            "event_id",
            "entry_idx",
            "entry_ts",
            "exit_idx",
            "e_adj",
            "x_adj",
            "gross",
            "spy_ret",
            "beta",
            "c_in",
            "c_out",
            "after_close",
            "exit_reason",
        ],
    )
    keep = [
        "event_id",
        "ticker",
        "acceptance_dt",
        "acc_date",
        "insider_key",
        "title",
        "in_u1",
        "in_rule",
        "value",
        "cluster",
    ]
    out = (
        uv[keep].merge(F, on="event_id", how="left").merge(L, on="event_id", how="left")
    )
    out["net"] = out["gross"] - out["c_in"] - out["c_out"]
    out["net_ex"] = out["net"] - out["spy_ret"]
    out["has_label"] = out["net_ex"].notna()
    out["holdout"] = out["acceptance_dt"] >= HOLDOUT_START
    out["sym"] = out["ticker"]
    out["week"] = out["entry_idx"] // 5
    if verbose:
        print(
            f"done: rows={len(out)} labelled={out.has_label.sum()} "
            f"t={time.time() - t0:.0f}s",
            flush=True,
        )
    return out


def _label(r, d, b, sb, spy, pos, last_idx):
    """Frozen execution for one event (port of skeptic s7_rth_nogate, d5)."""
    if d is None or b is None:
        return None
    f = vwap_entry(b, r.acceptance_dt, ENTRY_DELAY_MIN, pos, min_dollars=0.0)
    if f is None or f.kind != "rth" or not np.isfinite(d["factor"][f.day_idx]):
        return None
    sf = vwap_entry(sb, f.ts, 0, pos, min_dollars=0.0)
    if sf is None:
        return None
    rem = rth_remainder(b, f)
    res = tpsl_exit(f, d, last_idx, rem_hi=rem[0], rem_lo=rem[1])
    if res is None:
        return None
    x_idx, x_adj, why = res
    if not _factor_ok(d, f.day_idx, x_idx):
        return None
    e_adj = f.price * d["factor"][f.day_idx]
    spy_e = sf.price * spy["factor"][f.day_idx]
    return (
        r.event_id,
        f.day_idx,
        f.ts,
        x_idx,
        e_adj,
        x_adj,
        x_adj / e_adj - 1,
        spy["ac"][x_idx] / spy_e - 1,
        1.0,
        f.cost,
        RTH_COST,
        False,
        why,
    )


def load(path: str = OUT_PATH) -> pd.DataFrame:
    return pd.read_parquet(path)


__all__ = ["FEATURE_COLS", "build", "load", "select_universes", "HOLDOUT_START"]

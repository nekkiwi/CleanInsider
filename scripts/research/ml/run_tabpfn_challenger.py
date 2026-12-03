"""Pre-registered TabPFN challenger vs the frozen CEO/CFO rule.

Stages (run from repo root; each is resumable, outputs under results/ml/):
  python scripts/research/ml/run_tabpfn_challenger.py scores  --models LR LGBM TabPFN TabPFN_reg
  python scripts/research/ml/run_tabpfn_challenger.py placebo --seeds 1 2 3 4 5
  python scripts/research/ml/run_tabpfn_challenger.py leakcheck
  python scripts/research/ml/run_tabpfn_challenger.py eval
  python scripts/research/ml/run_tabpfn_challenger.py holdout   # only if eval triggered it
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.getcwd())

from src.research.market import DailyPanel  # noqa: E402
from src.research.ml import evaluate as E  # noqa: E402
from src.research.ml import walkforward as W  # noqa: E402
from src.research.ml.dataset import load  # noqa: E402

OUT = os.path.join("results", "ml")
SC = os.path.join(OUT, "scores")
MAIN_MODELS = ["LR", "LGBM", "TabPFN"]
SUPP_MODELS = ["TabPFN_reg"]
POLICIES = ["P1", "P2"]
SHARPE_MARGIN = 0.20
COUNT_MULT = 1.3


def _log_to(path):
    def log(msg):
        print(msg, flush=True)
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(msg + "\n")

    return log


def score_path(model, shuffle=None):
    return os.path.join(
        SC,
        (
            f"{model}.parquet"
            if shuffle is None
            else f"placebo_{model}_s{shuffle}.parquet"
        ),
    )


def stage_scores(models, shuffle_seeds=None):
    os.makedirs(SC, exist_ok=True)
    df = load()
    df = df[~df["holdout"]]  # hold-out untouched until the end
    cal = DailyPanel().cal
    log = _log_to(os.path.join(OUT, "run_log.txt"))
    for m in models:
        for s in shuffle_seeds or [None]:
            fp = score_path(m, s)
            if os.path.exists(fp):
                log(f"skip existing {fp}")
                continue
            sc = W.run_model(df, m, cal, seed=0, shuffle_seed=s, log=log)
            sc.to_parquet(fp, index=False)
            log(f"wrote {fp} rows={len(sc)}")


def stage_leakcheck(n_sample: int = 300, seed: int = 0):
    """Real-data leakage check: recompute features for sampled events after
    deleting every daily bar dated >= acceptance date, every minute bar not
    complete by acceptance and every filing accepted after it."""
    from src.research.bars import load_minute
    from src.research.ml.features import FEATURE_COLS, event_features

    df = load()
    p = DailyPanel()
    spy = p.get("SPY")
    fa = pd.read_parquet(os.path.join("data", "research", "filings_all.parquet"))
    fa["t"] = fa["acceptance_dt"].dt.tz_convert(E.ET).dt.tz_localize(None)
    fa = fa.sort_values("t")
    smp = df.sample(n_sample, random_state=seed)
    ev = pd.read_parquet(os.path.join("data", "research", "events.parquet"))
    from src.research.ml.dataset import owned_after
    from src.research.ml.features import other_officer_flag

    ev = ev[ev["event_id"].isin(smp["event_id"])]
    rows = pd.read_parquet(os.path.join("data", "raw", "openinsider_rows.parquet"))
    ev = ev.merge(
        owned_after(rows), on=["accession", "ticker", "insider_key"], how="left"
    )
    ev["is_other_officer"] = other_officer_flag(
        ev["title"], ev["is_ceo"], ev["is_cfo"], ev["is_pres"]
    ).to_numpy()
    n_bad, details = 0, []
    for r in ev.itertuples(index=False):
        t_acc = r.acceptance_dt
        tn = np.datetime64(t_acc.tz_localize(None), "ns")
        j = p.td_before(r.acc_date)
        cut = j + 1  # first index dated >= acceptance date
        d = {
            k: (
                np.r_[v[:cut], np.full(len(v) - cut, np.nan)]
                if isinstance(v, np.ndarray)
                else v
            )
            for k, v in p.get(r.ticker).items()
        }
        s_tr = {
            k: (
                np.r_[v[:cut], np.full(len(v) - cut, np.nan)]
                if isinstance(v, np.ndarray)
                else v
            )
            for k, v in spy.items()
        }
        mb = load_minute(r.acc_date)
        b = None
        if mb is not None:
            b = mb[mb["sym"] == r.ticker].sort_values("t").reset_index(drop=True)
            b = b[b["t"] + pd.Timedelta(minutes=1) <= t_acc].reset_index(drop=True)
        f_ = fa[fa["t"] <= tn]
        ins = f_.loc[f_["insider_key"] == r.insider_key, "t"].to_numpy("datetime64[ns]")
        iss = f_[f_["ticker"] == r.ticker]
        feats = event_features(
            r._asdict(),
            d,
            s_tr,
            j,
            b,
            ins,
            iss["t"].to_numpy("datetime64[ns]"),
            iss["insider_key"].to_numpy(),
        )
        ref = df.loc[df["event_id"] == r.event_id, FEATURE_COLS].iloc[0]
        a = np.array([feats[c] for c in FEATURE_COLS], float)
        bref = ref.to_numpy(float)
        same = np.isclose(a, bref, equal_nan=True, rtol=1e-6, atol=1e-9)
        if not same.all():
            n_bad += 1
            details.append(
                {
                    "event_id": int(r.event_id),
                    "cols": [c for c, s in zip(FEATURE_COLS, same) if not s],
                }
            )
    out = {"n_checked": len(ev), "n_mismatch": n_bad, "mismatches": details[:20]}
    with open(os.path.join(OUT, "leakcheck.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(out)


def stage_eval():
    df = load()
    is_df = df[~df["holdout"] & df["has_label"]]
    panel = DailyPanel()
    spy = panel.get("SPY")
    spy_ret = pd.Series(
        np.r_[np.nan, spy["ac"][1:] / spy["ac"][:-1] - 1], index=panel.cal
    )
    a, b = E.OOS_START, E.OOS_END
    oos = is_df[
        (is_df["acceptance_dt"] >= pd.Timestamp(a, tz=E.ET))
        & (is_df["acceptance_dt"] < pd.Timestamp(b, tz=E.ET))
    ]
    rows, years, daily = [], [], {}

    def add(label, tr, kind, model="", policy=""):
        res = E.run_port(tr, panel, a, b)
        ps = E.port_summary(res, spy_ret, len(tr))
        es = E.event_stats(tr)
        rows.append(
            {
                "config": label,
                "kind": kind,
                "model": model,
                "policy": policy,
                **{f"ev_{k}": v for k, v in es.items()},
                **ps,
            }
        )
        y = E.per_year(tr, res)
        y.insert(0, "config", label)
        years.append(y)
        daily[label] = res["ret"].dropna()
        return ps

    rule = oos[oos["in_rule"]]
    rule_ps = add("RULE (CEO/CFO)", rule, "baseline")
    add("U1 all (reference)", oos[oos["in_u1"]], "reference")
    rank_rows, frac_rows = [], []
    for m in MAIN_MODELS + SUPP_MODELS:
        fp = score_path(m)
        if not os.path.exists(fp):
            print("missing scores for", m)
            continue
        sc = pd.read_parquet(fp)
        if len(sc) != len(oos) or sc[["thr_p1", "thr_p2"]].isna().any().any():
            raise RuntimeError(
                f"{m}: scored {len(sc)} of {len(oos)} OOS events or NaN thr"
            )
        for p in POLICIES:
            sel = W.select(oos, sc, p)
            add(f"{m} {p}", sel, "main" if m in MAIN_MODELS else "supplementary", m, p)
            base = oos["in_u1"] if p == "P1" else oos["in_rule"]
            per_ev = oos.merge(sc[["event_id", "period"]], on="event_id")
            for per, g in per_ev[base.to_numpy()].groupby("period"):
                frac_rows.append(
                    {
                        "model": m,
                        "policy": p,
                        "period": per,
                        "eligible": len(g),
                        "selected": int(g["event_id"].isin(sel["event_id"]).sum()),
                    }
                )
        mm = oos.merge(sc, on="event_id")
        u = mm[mm["in_u1"]]
        r = mm[mm["in_rule"]]
        rank_rows.append(
            {
                "model": m,
                "subset": "U1",
                **E.rank_metrics(u["score"].to_numpy(), u["net_ex"].to_numpy()),
                "n": len(u),
            }
        )
        rank_rows.append(
            {
                "model": m,
                "subset": "RULE",
                **E.rank_metrics(r["score"].to_numpy(), r["net_ex"].to_numpy()),
                "n": len(r),
            }
        )
        for per, g in u.groupby("period"):
            rank_rows.append(
                {
                    "model": m,
                    "subset": f"U1 {per}",
                    **E.rank_metrics(g["score"].to_numpy(), g["net_ex"].to_numpy()),
                    "n": len(g),
                }
            )
    # placebos: labels shuffled within each training year. Pre-registered: TabPFN
    # P1 (>= 5 seeds). Added before any result was viewed (review finding): the same
    # shuffled-label runs for every main (model, policy), so each config has its own
    # null.
    plac = []
    for fp in sorted(os.listdir(SC)):
        if not fp.startswith("placebo_"):
            continue
        m = fp[len("placebo_") :].rsplit("_s", 1)[0]
        seed = fp.rsplit("_s", 1)[1].split(".")[0]
        sc = pd.read_parquet(os.path.join(SC, fp))
        for p in POLICIES:
            sel = W.select(oos, sc, p)
            res = E.run_port(sel, panel, a, b)
            ps = E.port_summary(res, spy_ret, len(sel))
            mm = oos.merge(sc, on="event_id")
            mm = mm[mm["in_u1"]]
            plac.append(
                {
                    "config": f"{m} {p}",
                    "seed": seed,
                    "n": len(sel),
                    "sharpe": ps.get("sharpe", np.nan),
                    "mean_bps": sel["net_ex"].mean() * 1e4,
                    **E.rank_metrics(mm["score"].to_numpy(), mm["net_ex"].to_numpy()),
                }
            )
    plac = pd.DataFrame(plac)
    tab = pd.DataFrame(rows)
    yrs = pd.concat(years, ignore_index=True)
    ranks = pd.DataFrame(rank_rows)
    fracs = pd.DataFrame(frac_rows)
    fracs["frac"] = fracs["selected"] / fracs["eligible"]
    # DSR over every non-placebo config evaluated (rule, U1 reference, 6 main, 2 supp.)
    dsr = E.dsr_table(daily)
    tab = tab.merge(dsr[["config", "dsr_prob"]], on="config", how="left")
    # success criterion (fixed before results):
    #  d_sharpe >= 0.20; sub-period Sharpe above the rule's in >= 2 of 3 periods
    #  (stricter than "positive": the rule's sub-period SRs are all > 0); P1 trades
    #  >= 1.3x rule; placebo fails = own-placebo median Sharpe < rule + 0.20 AND the
    #  config's Sharpe exceeds every placebo seed.
    rule_sr, rule_n = rule_ps["sharpe"], rule_ps["trades"]
    verdict = []
    for r in rows:
        if r["kind"] != "main":
            continue
        sr = r.get("sharpe", np.nan)
        d_sr = sr - rule_sr
        pos = sum(
            1
            for lab, _, _ in E.SUB_PERIODS
            if r.get(f"SR_{lab}", np.nan) > rule_ps.get(f"SR_{lab}", np.inf)
        )
        pos_abs = sum(
            1 for lab, _, _ in E.SUB_PERIODS if r.get(f"SR_{lab}", np.nan) > 0
        )
        cnt_ok = (
            True if r["policy"] == "P2" else r.get("trades", 0) >= COUNT_MULT * rule_n
        )
        pl = plac[plac["config"] == r["config"]] if len(plac) else plac
        pl_med = float(pl["sharpe"].median()) if len(pl) else np.nan
        pl_max = float(pl["sharpe"].max()) if len(pl) else np.nan
        placebo_fails = bool(
            len(pl) >= 5 and pl_med < rule_sr + SHARPE_MARGIN and sr > pl_max
        )
        ok = bool(d_sr >= SHARPE_MARGIN and pos >= 2 and cnt_ok and placebo_fails)
        verdict.append(
            {
                "config": r["config"],
                "sharpe": sr,
                "d_sharpe": d_sr,
                "periods_beat_rule": pos,
                "periods_positive": pos_abs,
                "count_ratio": r.get("trades", 0) / rule_n,
                "count_ok": cnt_ok,
                "sharpe_ok": d_sr >= SHARPE_MARGIN,
                "placebo_n": len(pl),
                "placebo_median_sr": pl_med,
                "placebo_max_sr": pl_max,
                "placebo_fails": placebo_fails,
                "SUCCESS": ok,
            }
        )
    verdict = pd.DataFrame(verdict)
    for name, t in [
        ("oos_comparison", tab),
        ("per_year", yrs),
        ("rank_metrics", ranks),
        ("placebo", plac),
        ("dsr", dsr),
        ("verdict", verdict),
        ("selection_fraction", fracs),
    ]:
        t.to_csv(os.path.join(OUT, f"{name}.csv"), index=False)
    winners = verdict[verdict["SUCCESS"]] if len(verdict) else verdict
    tp = plac[plac["config"] == "TabPFN P1"] if len(plac) else plac
    state = {
        "rule_sharpe": rule_sr,
        "rule_trades": int(rule_n),
        "tabpfn_p1_placebo_median_sharpe": (
            float(tp["sharpe"].median()) if len(tp) else None
        ),
        "n_dsr_trials": int(len(dsr)),
        "triggered": bool(len(winners)),
        "holdout_config": (
            winners.sort_values("d_sharpe", ascending=False)["config"].iloc[0]
            if len(winners)
            else None
        ),
    }
    with open(os.path.join(OUT, "verdict.json"), "w") as fh:
        json.dump(state, fh, indent=1, default=float)
    pd.set_option("display.width", 250)
    print(tab.round(3).to_string())
    print(verdict.round(3).to_string())
    print(plac.round(3).to_string())
    print(ranks.round(3).to_string())
    print(dsr.round(3).to_string())
    print(fracs.groupby(["model", "policy"])["frac"].describe().round(3).to_string())
    print(state)


def stage_holdout():
    with open(os.path.join(OUT, "verdict.json")) as fh:
        st = json.load(fh)
    if not st.get("triggered"):
        print(
            "Hold-out NOT triggered (no config met the success criterion). Rule stands."
        )
        return
    model, policy = st["holdout_config"].split(" ")
    df = load()
    lab = df[df["has_label"]]
    cal = DailyPanel().cal
    sc = W.run_model(lab, model, cal, periods=[W.HOLDOUT_PERIOD])
    sc.to_parquet(os.path.join(SC, f"holdout_{model}.parquet"), index=False)
    ho = lab[lab["holdout"]]
    sel = W.select(ho, sc, policy)
    rule = ho[ho["in_rule"]]
    panel = DailyPanel()
    out = []
    for name, tr in [("RULE", rule), (st["holdout_config"], sel)]:
        res = E.run_port(tr, panel, W.HOLDOUT_PERIOD[0], W.HOLDOUT_PERIOD[1])
        r = res["ret"].dropna()
        out.append(
            {
                "config": name,
                **E.event_stats(tr),
                "sharpe": (
                    r.mean() / r.std(ddof=1) * np.sqrt(252) if len(r) > 20 else np.nan
                ),
                "ret": float((1 + r).prod() - 1),
            }
        )
    pd.DataFrame(out).to_csv(os.path.join(OUT, "holdout.csv"), index=False)
    print(pd.DataFrame(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "stage", choices=["scores", "placebo", "leakcheck", "eval", "holdout"]
    )
    ap.add_argument("--models", nargs="*", default=MAIN_MODELS + SUPP_MODELS)
    ap.add_argument("--seeds", nargs="*", type=int, default=[1, 2, 3, 4, 5])
    a = ap.parse_args()
    if a.stage == "scores":
        stage_scores(a.models)
    elif a.stage == "placebo":
        stage_scores(
            a.models if a.models != MAIN_MODELS + SUPP_MODELS else MAIN_MODELS[::-1],
            shuffle_seeds=a.seeds,
        )
    elif a.stage == "leakcheck":
        stage_leakcheck()
    elif a.stage == "eval":
        stage_eval()
    else:
        stage_holdout()


if __name__ == "__main__":
    main()

"""Build the ETF sleeves, benchmarks, risk-free series, long-history proxies and
the long-history stress table of the idle-cash study (docs/PREREG_IDLE_CASH.md).

    python scripts/research/idle_cash/build_etf_sleeves.py fetch     # downloads
    python scripts/research/idle_cash/build_etf_sleeves.py build     # sleeves + csv

Raw downloads go to CACHE/raw_etf/<source>_<stamp>/ (each in its own folder, parsed
as data only). Outputs: CACHE/sleeves/{S1,S2a,S2b,S3b,SPY,B6040}.parquet,
{S1,S2a,S2b,S3a,S3b,SPY,B6040}_long.parquet, rf.parquet;
results/idle_cash/etf_validation.csv, etf_repairs.csv, stress_long.csv,
proxy_sources.csv, proxy_quality.csv.

ETF prices: Yahoo split-adjusted OHLC + cash distributions (yfinance
``auto_adjust=False, actions=True``), turned into total returns by
``etf_sleeves.tr_from_raw`` - the same multiplicative adjustment Yahoo's
auto-adjusted closes use, but with the distribution list explicit so that the few
distributions Yahoo is missing (found against Alpaca all-adjusted closes by
``etf_sleeves.infer_missing_cash``) can be added and listed in etf_repairs.csv.
"""

from __future__ import annotations

import glob
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from src.research import etf_sleeves as E  # noqa: E402
from src.research.edgar8k import main_checkout  # noqa: E402

CACHE = E.cache_root()
RAW = CACHE / "raw_etf"
OUT = CACHE / "sleeves"
RES = ROOT / "results" / "idle_cash"
STAMP = "20261207"
END = "2026-12-02"  # last date with data across the study
LONG_START = "1990-01-02"
SHORT_START = "2005-01-03"  # ETF-only sleeves: history for signals before 2016
OUT_START = "2016-01-04"

ETFS = ["SPY", "EFA", "IEF", "VNQ", "GLD", "DBC", "MTUM", "QUAL", "BIL", "SGOV"]
PROXY_TICKERS = ["VTMGX", "VDMIX", "VGTSX", "VFITX", "VGSIQ", "VGSIX", "VGSLX"]
INDEX_TICKERS = ["^SPGSCI"]
# BIL sold / SGOV bought at this close: SGOV's first daily bar (yfinance and
# Alpaca) is 2020-06-01, so the earliest feasible switch is that day's close;
# SGOV returns are earned from 2020-06-02.
SWITCH_DAY = pd.Timestamp("2020-06-01")
SWITCH = {SWITCH_DAY: (E.TBILL, (E.COST_BPS["BIL"] + E.COST_BPS["SGOV"]) / 1e4)}
WINDOWS = {
    "dotcom": ("2000-03-24", "2002-10-09"),
    "gfc": ("2007-10-09", "2009-03-09"),
    "covid": ("2020-02-19", "2020-03-23"),
    "y2022": ("2022-01-03", "2022-12-30"),
}
SLEEVES = ["S1", "S2a", "S2b", "S3b", "SPY", "B6040"]


def yf_dir() -> Path:
    return RAW / f"yfinance_{STAMP}"  # auto-adjusted (prereg-literal, validation)


def yf_raw_dir() -> Path:
    return RAW / f"yfinance_raw_{STAMP}"  # split-adjusted + actions (primary)


def alpaca_dir() -> Path:
    return RAW / f"alpaca_all_{STAMP}"


def stooq_root() -> Path:
    return main_checkout() / "data" / "stooq_database"


# ----------------------------------------------------------------------------- fetch
def fetch() -> None:
    import requests

    RAW.mkdir(parents=True, exist_ok=True)
    tickers = ETFS + PROXY_TICKERS + INDEX_TICKERS
    for d, adj in ((yf_dir(), True), (yf_raw_dir(), False)):
        if not (d / "_done.txt").exists():
            got = E.fetch_yf(tickers, "1990-01-01", "2026-12-03", d, auto_adjust=adj)
            (d / "_done.txt").write_text("\n".join(got))
            print(f"yfinance auto_adjust={adj}:", got, flush=True)
    fd = RAW / f"fred_dtb3_{STAMP}"
    if not (fd / "DTB3.csv").exists():
        fd.mkdir(parents=True, exist_ok=True)
        r = requests.get(E.FRED_DTB3_URL, timeout=60)
        r.raise_for_status()
        (fd / "DTB3.csv").write_bytes(r.content)
        print("FRED DTB3", len(r.content), "bytes", flush=True)
    for key, fname in E.FRENCH_FILES.items():
        dd = RAW / f"french_{key}_{STAMP}"
        if not (dd / fname).exists():
            dd.mkdir(parents=True, exist_ok=True)
            r = requests.get(E.FRENCH_BASE + fname, timeout=120)
            r.raise_for_status()
            (dd / fname).write_bytes(r.content)
            print("French", fname, len(r.content), "bytes", flush=True)
    gd = RAW / "stooq_xauusd_local"
    if not (gd / "xauusd.txt").exists():
        gd.mkdir(parents=True, exist_ok=True)
        src = stooq_root() / "world/currencies/major/xauusd.txt"
        shutil.copyfile(src, gd / "xauusd.txt")
    fetch_alpaca()


def fetch_alpaca() -> None:
    from dotenv import load_dotenv

    from src.research.bars import ET, AlpacaBars

    d = alpaca_dir()
    if (d / "_done.txt").exists():
        return
    d.mkdir(parents=True, exist_ok=True)
    load_dotenv(main_checkout() / ".env")
    client = AlpacaBars(per_minute=90)
    df = client.get(ETFS, OUT_START, "2026-12-03T00:00:00Z", "1Day", "all")
    for sym, g in df.groupby("sym"):
        g = g.copy()
        g["date"] = g["t"].dt.tz_convert(ET).dt.tz_localize(None).dt.normalize()
        g.drop(columns=["sym"]).sort_values("date").to_parquet(
            d / f"{sym}.parquet", index=False
        )
    (d / "_done.txt").write_text(f"requests={client.n_requests}\n")
    print("Alpaca all-adjusted:", sorted(df["sym"].unique()), flush=True)


# ----------------------------------------------------------------------------- load
def alpaca_ret(t: str) -> pd.Series | None:
    fp = alpaca_dir() / f"{t}.parquet"
    if not fp.exists():
        return None
    a = pd.read_parquet(fp).set_index("date")["c"]
    a = a[a.index <= pd.Timestamp(END)]
    return a.pct_change(fill_method=None)


def load_tr() -> tuple[dict, pd.DataFrame]:
    """Total-return frames (ret, mid, level) per ticker on Yahoo's own dates, with
    the inferred missing distributions added (ETFs only, 2016+)."""
    tr, repairs = {}, []
    for t in ETFS + PROXY_TICKERS + INDEX_TICKERS:
        raw = E.load_yf(yf_raw_dir(), t)
        if raw is None:
            continue
        raw = raw[raw.index <= pd.Timestamp(END)].copy()
        if "dividends" not in raw.columns:
            raw["dividends"] = 0.0
        ref = alpaca_ret(t) if t in ETFS else None
        if ref is not None:
            fix = E.infer_missing_cash(raw, ref)
            for day, amt in fix.items():
                prev = raw["close"].shift(1)[day]
                repairs.append(
                    {
                        "etf": t,
                        "date": day.date(),
                        "added_cash_per_share": round(amt, 5),
                        "added_bps": round(amt / prev * 1e4, 2),
                    }
                )
                raw.loc[day, "dividends"] += amt
        tr[t] = E.tr_from_raw(raw)
    return tr, pd.DataFrame(repairs)


def on_cal(tr: dict, cal) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """ret / mid / level on the NYSE calendar (sessions Yahoo lacks stay NaN)."""
    R = pd.DataFrame({t: f["ret"].reindex(cal) for t, f in tr.items()})
    M = pd.DataFrame({t: f["mid"].reindex(cal) for t, f in tr.items()})
    L = pd.DataFrame({t: f["level"].reindex(cal) for t, f in tr.items()})
    return R, M, L


def tbill_series(R: pd.DataFrame, M: pd.DataFrame | None = None):
    """S1 instrument: BIL through SWITCH_DAY, SGOV from the next session."""
    use_sgov = R.index > SWITCH_DAY
    r = R["BIL"].where(~use_sgov, R["SGOV"])
    m = M["BIL"].where(~use_sgov, M["SGOV"]) if M is not None else None
    return r, m


def first_full_signal(targets: pd.DataFrame, rets: pd.DataFrame) -> pd.DataFrame:
    """Keep signal dates on or after every target asset's first valid return."""
    firsts = rets[targets.columns].apply(lambda s: s.first_valid_index())
    if firsts.isna().any():
        raise ValueError(f"asset without data: {list(firsts[firsts.isna()].index)}")
    return targets[targets.index >= max(firsts)]


def sleeve_targets(
    kind: str, lv: pd.DataFrame, tb_level: pd.Series, sig_dates, optional=()
) -> pd.DataFrame:
    assets = list(E.S2_ASSETS)
    if kind == "S2a":
        sig = E.faber_sma_signal(lv[assets], sig_dates)
        return E.trend_weights(sig, optional=optional)
    if kind == "S2b":
        sig = E.abs_momentum_signal(lv[assets], tb_level, sig_dates)
        return E.trend_weights(sig, optional=optional)
    fixed = {
        "S1": {E.TBILL: 1.0},
        "S3b": {"MTUM": 0.5, "QUAL": 0.5},
        "SPY": {"SPY": 1.0},
        "B6040": {"SPY": 0.6, "IEF": 0.4},
        "S3a": {"FR_MOM": 0.5, "FR_OP": 0.5},
    }[kind]
    return E.fixed_weights(fixed, sig_dates)


# ----------------------------------------------------------------------------- build
def build_short(cal_all, tr: dict) -> dict:
    cal = cal_all[cal_all >= pd.Timestamp(SHORT_START)]
    R, M, _ = on_cal({t: tr[t] for t in ETFS}, cal)
    R[E.TBILL], M[E.TBILL] = tbill_series(R, M)
    lv = pd.DataFrame({c: E.level_from_returns(R[c]) for c in R.columns}).reindex(cal)
    sig_dates = E.month_end_dates(cal)
    out = {}
    for sid in SLEEVES:
        tg = first_full_signal(sleeve_targets(sid, lv, lv[E.TBILL], sig_dates), R)
        out[sid] = E.build_sleeve(R, tg, E.COST_BPS, mid=M, switches=SWITCH)
    return out


def french_series(cal) -> dict:
    out = {}
    for key, col, nm in [("mom10", "Hi PRIOR", "mom"), ("op", "Hi 20", "op")]:
        fname = E.FRENCH_FILES[key]
        raw = (RAW / f"french_{key}_{STAMP}" / fname).read_bytes()
        s = E.parse_french_daily(raw, col)
        s = s[(s.index >= cal[0]) & (s.index <= cal[-1])]
        span = cal[(cal >= s.index[0]) & (cal <= s.index[-1])]
        miss, extra = span.difference(s.index), s.index.difference(cal)
        if len(miss) or len(extra):
            print(f"French {nm}: {len(miss)} missing, {len(extra)} extra", flush=True)
        out[nm] = s.reindex(cal)
    return out


def build_long_assets(cal, rf, tr: dict):
    """Spliced daily asset returns on the NYSE calendar + source segments."""
    R, _, _ = on_cal(tr, cal)
    sources = []

    def splice(name, proxies):
        primary = R[name] if name in R else pd.Series(float("nan"), index=cal)
        s, seg = E.splice_returns(primary, proxies, name)
        for x in seg:
            sources.append({"asset": name, **x})
        return s

    def avail(tickers):
        return [(t, R[t]) for t in tickers if t in R]

    gold = E.parse_stooq((RAW / "stooq_xauusd_local" / "xauusd.txt").read_text())
    fr = french_series(cal)
    long = pd.DataFrame(index=cal)
    tb, _ = tbill_series(R)
    s, seg = E.splice_returns(tb, [("DTB3", rf)], "BIL->SGOV")
    sources += [{"asset": E.TBILL, **x} for x in seg]
    long[E.TBILL] = s
    long["SPY"] = splice("SPY", [])
    long["EFA"] = splice("EFA", avail(["VTMGX", "VDMIX", "VGTSX"]))
    long["IEF"] = splice("IEF", avail(["VFITX"]))
    long["VNQ"] = splice("VNQ", avail(["VGSIQ", "VGSIX", "VGSLX"]))
    long["GLD"] = splice(
        "GLD", [("stooq xauusd spot", E.returns_on_calendar(gold, cal))]
    )
    long["DBC"] = splice("DBC", avail(["^SPGSCI"]))
    long["MTUM"] = splice("MTUM", [("French 10 mom Hi PRIOR VW", fr["mom"])])
    long["QUAL"] = splice("QUAL", [("French OP Hi 20 VW", fr["op"])])
    long["FR_MOM"] = fr["mom"]
    long["FR_OP"] = fr["op"]
    for c in ("FR_MOM", "FR_OP"):
        sources.append(
            {
                "asset": c,
                "source": "French "
                + ("10 mom Hi PRIOR VW" if c == "FR_MOM" else "OP Hi 20 VW"),
                "start": long[c].first_valid_index(),
                "end": long[c].last_valid_index(),
            }
        )
    return long, pd.DataFrame(sources), R, fr, gold


def build_long_sleeves(cal, L: pd.DataFrame) -> dict:
    lv = pd.DataFrame({c: E.level_from_returns(L[c]) for c in L.columns}).reindex(cal)
    sig_dates = E.month_end_dates(cal)
    costs = {**E.COST_BPS, "FR_MOM": 5.0, "FR_OP": 5.0}
    optional = () if L["DBC"].first_valid_index() is not None else ("DBC",)
    out = {}
    for sid in SLEEVES + ["S3a"]:
        tg = sleeve_targets(sid, lv, lv[E.TBILL], sig_dates, optional=optional)
        tg = first_full_signal(tg, L)
        last = min(L[c].last_valid_index() for c in tg.columns)
        s = E.build_sleeve(L[L.index <= last], tg, costs, switches=SWITCH)
        out[sid] = s[["ret"]]
    return out


# ----------------------------------------------------------------------------- reports
def _ann_gap(a: pd.Series, b: pd.Series) -> pd.Series:
    ya = (1 + a).groupby(a.index.year).prod() - 1
    yb = (1 + b).groupby(b.index.year).prod() - 1
    return (ya - yb) * 1e4


def validation(tr: dict) -> pd.DataFrame:
    """yfinance vs Alpaca SIP all-adjusted (prereg §3: daily corr >= 0.999 and
    |annual gap| <= 20 bps), for Yahoo auto-adjusted closes (literal) and for the
    repaired total-return series used; plus stooq (local, dividend-adjusted only
    through 2020 in this copy) as a third source to tell which side is off."""
    rows = []
    for t in ETFS:
        ra_full = alpaca_ret(t)
        auto = E.load_yf(yf_dir(), t)["close"]
        ry_auto_full = auto.pct_change(fill_method=None)
        ry_fix_full = tr[t]["ret"]
        idx = ra_full.dropna().index.intersection(ry_fix_full.dropna().index)
        idx = idx[(idx > pd.Timestamp(OUT_START)) & (idx <= pd.Timestamp(END))]
        ra, ry_auto, ry_fix = (
            ra_full.reindex(idx),
            ry_auto_full.reindex(idx),
            ry_fix_full.reindex(idx),
        )
        g_auto = _ann_gap(ra, ry_auto).abs()
        g_fix = _ann_gap(ra, ry_fix).abs()
        mar20 = (idx >= pd.Timestamp("2020-03-01")) & (
            idx <= pd.Timestamp("2020-04-30")
        )
        row = {
            "etf": t,
            "start": idx[0].date(),
            "end": idx[-1].date(),
            "n_days": len(idx),
            "corr_yf_auto": round(float(ra.corr(ry_auto)), 6),
            "max_ann_gap_bps_yf_auto": round(float(g_auto.max()), 1),
            "worst_year_yf_auto": int(g_auto.idxmax()),
            "pass_prereg_yf_auto": bool(
                ra.corr(ry_auto) >= 0.999 and g_auto.max() <= 20
            ),
            "corr_used": round(float(ra.corr(ry_fix)), 6),
            "max_ann_gap_bps_used": round(float(g_fix.max()), 1),
            "worst_year_used": int(g_fix.idxmax()),
            "pass_prereg_used": bool(ra.corr(ry_fix) >= 0.999 and g_fix.max() <= 20),
            "corr_used_ex_marapr2020": round(float(ra[~mar20].corr(ry_fix[~mar20])), 6),
        }
        fs = glob.glob(str(stooq_root() / "us" / "*" / "*" / f"{t.lower()}.us.txt"))
        if fs:
            s = E.parse_stooq(Path(fs[0]).read_text())
            rs = s.pct_change(fill_method=None)
            j = idx[idx <= pd.Timestamp("2020-12-31")].intersection(rs.dropna().index)
            if len(j) > 250:
                gs = _ann_gap(rs.reindex(j), ry_fix.reindex(j)).abs()
                ga = _ann_gap(rs.reindex(j), ra.reindex(j)).abs()
                row.update(
                    {
                        "stooq_corr_used_2016_20": round(
                            float(rs.reindex(j).corr(ry_fix.reindex(j))), 6
                        ),
                        "stooq_max_gap_bps_used_2016_20": round(float(gs.max()), 1),
                        "stooq_corr_alpaca_2016_20": round(
                            float(rs.reindex(j).corr(ra.reindex(j))), 6
                        ),
                        "stooq_max_gap_bps_alpaca_2016_20": round(float(ga.max()), 1),
                    }
                )
        rows.append(row)
    return pd.DataFrame(rows)


def proxy_quality(R: pd.DataFrame, fr: dict, gold: pd.Series, rf, cal) -> pd.DataFrame:
    """Overlap check of every proxy vs the ETF it stands in for."""
    pairs = {
        "EFA": ["VTMGX", "VDMIX", "VGTSX"],
        "IEF": ["VFITX"],
        "VNQ": ["VGSIQ", "VGSIX", "VGSLX"],
        "DBC": ["^SPGSCI"],
        "MTUM": ["FR_MOM"],
        "QUAL": ["FR_OP"],
        "GLD": ["XAUUSD"],
        "BIL": ["DTB3"],
    }
    extra = {
        "FR_MOM": fr["mom"],
        "FR_OP": fr["op"],
        "XAUUSD": E.returns_on_calendar(gold, cal),
        "DTB3": rf,
    }
    rows = []
    for etf, pxs in pairs.items():
        for p in pxs:
            px = extra.get(p, R[p] if p in R else None)
            if px is None:
                rows.append({"etf": etf, "proxy": p, "note": "not on Yahoo"})
                continue
            both = pd.DataFrame({"e": R[etf], "p": px}).dropna()
            mo = (1 + both).groupby(both.index.to_period("M")).prod() - 1
            yrs = len(both) / 252
            ann = (1 + both).prod() ** (1 / yrs) - 1
            rows.append(
                {
                    "etf": etf,
                    "proxy": p,
                    "proxy_first": px.first_valid_index().date(),
                    "overlap_start": both.index[0].date(),
                    "overlap_end": both.index[-1].date(),
                    "monthly_corr": round(float(mo["e"].corr(mo["p"])), 4),
                    "daily_corr": round(float(both["e"].corr(both["p"])), 4),
                    "ann_ret_etf": round(float(ann["e"]), 4),
                    "ann_ret_proxy": round(float(ann["p"]), 4),
                }
            )
    return pd.DataFrame(rows)


def stress(long_sleeves: dict, rf: pd.Series) -> pd.DataFrame:
    common = max(s["ret"].first_valid_index() for s in long_sleeves.values())
    rows = []
    for sid, s in long_sleeves.items():
        r = s["ret"].dropna()
        for w in (1.0, 0.75, 0.60):
            comb = w * r + (1 - w) * rf.reindex(r.index).fillna(0.0)
            p = E.perf(comb, rf)
            pc = E.perf(comb[comb.index > common], rf)
            row = {"sleeve": sid, "w_R": w, "start": p["start"], "end": p["end"]}
            for k in ("cagr", "vol", "sharpe", "maxdd"):
                row[k] = round(p[k], 4)
            row["common_start"] = pc["start"]
            for k in ("cagr", "sharpe", "maxdd"):
                row[f"{k}_common"] = round(pc[k], 4)
            for name, (a, b) in WINDOWS.items():
                ret, dd = E.window_stats(comb, a, b)
                row[f"{name}_ret"] = round(ret, 4)
                row[f"{name}_maxdd"] = round(dd, 4)
            rows.append(row)
    return pd.DataFrame(rows)


def check_calendar(tr: dict, cal) -> None:
    cal16 = cal[cal >= pd.Timestamp(OUT_START)]
    for t in ETFS:
        seen = tr[t].index
        span = cal16[cal16 >= seen[0]]
        miss, extra = span.difference(seen), seen[seen >= span[0]].difference(cal16)
        if len(miss) or len(extra):
            raise SystemExit(f"{t}: {len(miss)} sessions missing, {len(extra)} extra")


def build() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    cal = E.nyse_sessions(LONG_START, END)
    dtb3 = E.parse_dtb3((RAW / f"fred_dtb3_{STAMP}" / "DTB3.csv").read_text())
    rf = E.dtb3_to_daily_rf(dtb3, cal)
    rf.to_frame().rename_axis("date").to_parquet(OUT / "rf.parquet")
    tr, repairs = load_tr()
    missing = [t for t in ETFS if t not in tr]
    if missing:
        raise SystemExit(f"missing ETF data: {missing}")
    check_calendar(tr, cal)
    repairs.to_csv(RES / "etf_repairs.csv", index=False)

    for sid, s in build_short(cal, tr).items():
        s = s[s.index >= pd.Timestamp(OUT_START)]
        s.rename_axis("date").to_parquet(OUT / f"{sid}.parquet")
        n = len(s)
        print(
            f"{sid}: {s.index[0].date()}..{s.index[-1].date()} n={n} "
            f"ann_ret={(1 + s['ret']).prod() ** (252 / n) - 1:.4f} "
            f"cost_bps_yr={s['cost'].sum() / n * 252 * 1e4:.2f} "
            f"turnover_yr={s['turnover'].sum() / n * 252:.2f} "
            f"mean_w_rf={s['w_rf'].mean():.3f}",
            flush=True,
        )

    L, sources, R, fr, gold = build_long_assets(cal, rf, tr)
    long_sleeves = build_long_sleeves(cal, L)
    for sid, s in long_sleeves.items():
        s.rename_axis("date").to_parquet(OUT / f"{sid}_long.parquet")

    for c in ("start", "end"):
        sources[c] = pd.to_datetime(sources[c]).dt.date
    sources.to_csv(RES / "proxy_sources.csv", index=False)
    q = proxy_quality(R, fr, gold, rf, cal)
    q.to_csv(RES / "proxy_quality.csv", index=False)
    v = validation(tr)
    v.to_csv(RES / "etf_validation.csv", index=False)
    st = stress(long_sleeves, rf)
    st.to_csv(RES / "stress_long.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(repairs, sources, q, v, st, sep="\n")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "build"
    if cmd == "fetch":
        fetch()
    elif cmd == "build":
        build()
    else:
        raise SystemExit(__doc__)

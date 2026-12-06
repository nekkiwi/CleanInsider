"""Idle-cash study: variant A plus a sleeve in one account (RESEARCH ONLY).

Spec: docs/PREREG_IDLE_CASH.md (sections 1, 4, 5, 7). Nothing here touches the live
system; variant A's trade list is an input and is identical for every sleeve, only
its funding differs.

Account layers (all in dollars, daily, closes of the NYSE calendar):

* cash buffer B (earns 0),
* T-bill tier (the S1 instrument),
* risky sleeve (S2/S3/benchmarks) at target weight w_R, reset on the sleeve's
  ``rebal`` days at the close,
* open A positions (10 % of the previous close's total equity per entry), and, under
  funding rule F-c, a margin debit.

Day t, in order:

1. intraday, A entries in acceptance order: A's own caps (max 10 open, A gross
   <= 100 % of prior-close equity) give the requested size; it is funded from cash,
   then (F-b) by selling the T-bill tier, then the risky sleeve, at the day's
   ``ret_mid`` fill proxy minus the per-side flow cost (risky: + 5 bps delay
   penalty). F-a: cash only, the rest is unfunded. F-c: the rest is a margin debit;
2. close: sleeve tiers marked at the close, A positions marked to adjusted closes,
   A exits return cash (proceeds unsettled until T+2 / T+1);
3. F-c: one day of interest (rf + 2.5 %/yr) on the debit, which is then repaid from
   cash, then by selling the T-bill tier, then the risky sleeve (close, flow cost);
4. rebal day: risky sleeve reset to w_R x equity (sales -> cash; purchases from cash
   above the floor, then the T-bill tier);
5. T-bill tier present: cash below B x equity is restored from the T-bill tier; cash
   above (B + 5 %) x equity is invested in the T-bill tier down to B.

Interpretations (stated, not in the prereg text): the hysteresis invests down to B
(not to B + 5 %); a rebalance purchase never takes cash below B (F-b) / 0 (F-a,
F-c), so with much A capital in use the risky sleeve stays below w_R until the next
rebalance; costs x2 doubles the sleeve's internal cost, every flow cost and the
5 bps delay penalty, but not A's costs or the margin spread; a purchase of X
dollars buys X / (1 + c) of value, a sale of value V returns V (1 - c).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd
from scipy import stats

from src.research.backtest_v2 import RTH_COST, deflated_sharpe

START = pd.Timestamp("2016-02-01")
END = pd.Timestamp("2026-12-02")
IS = (pd.Timestamp("2016-02-01"), pd.Timestamp("2023-12-29"))
HO = (pd.Timestamp("2024-01-02"), pd.Timestamp("2026-12-02"))
T1_DATE = pd.Timestamp("2024-05-28")  # US equities settle T+1 for trades from here
TOL = 1e-9
SLEEVE_COLS = ("ret", "ret_mid", "cost", "turnover", "flow_cost", "w_rf", "rebal")


# ------------------------------------------------------------------ inputs
def load_a_trades(path: str) -> pd.DataFrame:
    """Variant A trades: the pre-registered rule rows of tpsl_grid_trades.parquet.

    Costs mirror scripts/research/tpsl_grid.portfolio(): entry cost ``c_in`` (7 bps)
    via shares = alloc / (e_adj (1 + c_in)), exit cost ``c_out`` = RTH_COST (7 bps)
    via proceeds = shares x_adj (1 - c_out); net ~ gross - c_in - c_out.
    """
    t = pd.read_parquet(path)
    m = (t["mode"] == "base") & (t["tp"] == 0.05) & (t["sl"] == 0.05)
    a = t[m & (t["hold"] == 5)].copy()
    a["c_out"] = RTH_COST
    a = a.sort_values(["entry_idx", "entry_ts"]).reset_index(drop=True)
    cols = [
        "event_id", "ticker", "acceptance_dt", "entry_idx", "entry_ts", "exit_idx",
        "e_adj", "x_adj", "gross", "c_in", "c_out", "exit_reason", "is_ho",
    ]  # fmt: skip
    return a[cols]


def a_inputs(
    trades: pd.DataFrame, cal: pd.DatetimeIndex, ac_lookup, start=START, end=END
) -> tuple[pd.DatetimeIndex, pd.DataFrame, dict]:
    """Slice the panel calendar to [day before start, end] and map A trades onto it.

    Returns (dates, trades with entry_pos/exit_pos, marks {ticker: adjusted closes
    aligned with dates}). dates[0] is the initialisation close (no return).
    """
    i0 = int(cal.searchsorted(pd.Timestamp(start), "left")) - 1
    i1 = int(cal.searchsorted(pd.Timestamp(end), "right")) - 1
    if i0 < 0:
        raise ValueError("calendar must contain a trading day before start")
    dates = cal[i0 : i1 + 1]
    tr = trades[(trades["entry_idx"] > i0) & (trades["entry_idx"] <= i1)].copy()
    tr["entry_pos"] = tr["entry_idx"] - i0
    tr["exit_pos"] = tr["exit_idx"] - i0
    marks = {}
    for sym in tr["ticker"].unique():
        marks[sym] = np.asarray(ac_lookup(sym), float)[i0 : i1 + 1]
    return dates, tr.reset_index(drop=True), marks


@dataclass
class Sleeve:
    """One sleeve file (CACHE/sleeves/<ID>.parquet) aligned to the sim dates."""

    name: str
    ret: np.ndarray
    ret_mid: np.ndarray
    cost: np.ndarray
    turnover: np.ndarray
    flow_cost: np.ndarray
    rebal: np.ndarray
    n_missing: int = 0

    @classmethod
    def from_frame(cls, df: pd.DataFrame, dates: pd.DatetimeIndex, name: str):
        df = df.copy()
        df.index = pd.DatetimeIndex(df.index).normalize()
        df = df[~df.index.duplicated(keep="last")]
        x = df.reindex(dates)
        miss = int(x["ret"].isna().sum())
        ret = x["ret"].fillna(0.0).to_numpy(float)
        mid = x["ret_mid"].to_numpy(float) if "ret_mid" in x else ret.copy()
        mid = np.where(np.isfinite(mid), mid, ret)
        fc = x["flow_cost"].ffill().bfill().fillna(0.0).to_numpy(float)
        return cls(
            name,
            ret,
            mid,
            x["cost"].fillna(0.0).to_numpy(float),
            x["turnover"].fillna(0.0).to_numpy(float),
            fc,
            x["rebal"].astype(float).fillna(0.0).to_numpy() > 0,
            miss,
        )

    def scaled(self, cost_mult: float) -> Sleeve:
        """Costs x k: ret - (k - 1) cost, internal and flow costs x k."""
        if cost_mult == 1.0:
            return self
        k = cost_mult
        return replace(
            self,
            ret=self.ret - (k - 1) * self.cost,
            cost=self.cost * k,
            flow_cost=self.flow_cost * k,
        )

    def px(self) -> np.ndarray:
        """Price index, 1.0 at dates[0]."""
        r = self.ret.copy()
        r[0] = 0.0
        return np.cumprod(1.0 + r)


def constant_sleeve(name: str, n: int, ret=0.0, flow_cost=0.0, rebal=None) -> Sleeve:
    """Synthetic sleeve (tests): constant daily return, no internal trading."""
    r = np.full(n, float(ret)) if np.isscalar(ret) else np.asarray(ret, float)
    rb = np.zeros(n, bool) if rebal is None else np.asarray(rebal, bool)
    return Sleeve(
        name, r, r.copy(), np.zeros(n), np.zeros(n), np.full(n, float(flow_cost)), rb
    )


# ------------------------------------------------------------------ simulator
@dataclass
class SimConfig:
    name: str = "A+S0"
    w_r: float = 0.60
    buffer: float = 0.10
    funding: str = "b"  # 'a' pure buffer | 'b' buffer + same-day sales | 'c' margin
    hysteresis: float = 0.05
    delay_penalty: float = 0.0005
    margin_spread: float = 0.025
    slot: float = 0.10
    max_pos: int = 10
    gross_cap: float = 1.0
    min_alloc: float = 0.01
    cost_mult: float = 1.0
    start_nav: float = 100_000.0
    rebal_cash_floor: float | None = None  # default: buffer (F-b), 0 (F-a, F-c)

    def floor(self) -> float:
        if self.rebal_cash_floor is not None:
            return self.rebal_cash_floor
        return self.buffer if self.funding == "b" else 0.0


def settle_pos(t: int, dates: pd.DatetimeIndex) -> int:
    """Trading-day index on which a sale executed on dates[t] settles."""
    return t + (2 if dates[t] < T1_DATE else 1)


class Cash:
    """Cash balance with unsettled sale proceeds tracked as (settle_pos, amount)."""

    def __init__(self, amount: float):
        self.bal = float(amount)
        self.lots: list[list] = []

    def expire(self, t: int) -> None:
        self.lots = [lot for lot in self.lots if lot[0] > t and lot[1] > TOL]

    def deposit(self, amt: float, settle: int | None = None) -> None:
        self.bal += amt
        if settle is not None and amt > 0:
            self.lots.append([settle, amt])
            self.lots.sort(key=lambda x: x[0])

    def withdraw(self, amt: float) -> int:
        """Spend settled cash first, then unsettled lots (earliest first). Returns the
        latest settle_pos of unsettled proceeds consumed (-1 if none)."""
        amt = min(amt, self.bal)
        self.bal -= amt
        unsettled = sum(lot[1] for lot in self.lots)
        settled = max(0.0, self.bal + amt - unsettled)
        rest = amt - min(amt, settled)
        latest = -1
        for lot in self.lots:
            if rest <= TOL:
                break
            take = min(rest, lot[1])
            lot[1] -= take
            rest -= take
            latest = max(latest, lot[0])
        self.lots = [lot for lot in self.lots if lot[1] > TOL]
        return latest


@dataclass
class SimResult:
    config: SimConfig
    daily: pd.DataFrame
    signals: pd.DataFrame
    totals: dict = field(default_factory=dict)


class _Tier:
    """A sleeve holding tracked in units of its price index."""

    def __init__(self, sl: Sleeve | None, extra_sale_cost: float = 0.0):
        self.sl = sl
        self.units = 0.0
        self.px = sl.px() if sl is not None else None
        self.extra = extra_sale_cost
        self.flow_cost_usd = 0.0
        self.flow_traded = 0.0

    def value(self, t: int) -> float:
        return self.units * self.px[t] if self.sl is not None else 0.0

    def buy(self, t: int, dollars: float) -> None:
        if self.sl is None or dollars <= TOL:
            return
        c = self.sl.flow_cost[t]
        self.units += dollars / (1 + c) / self.px[t]
        self.flow_cost_usd += dollars - dollars / (1 + c)
        self.flow_traded += dollars

    def sell_close(self, t: int, net: float) -> float:
        """Sell at the close to raise `net` dollars (capped). Returns proceeds."""
        if self.sl is None or net <= TOL or self.units <= 0:
            return 0.0
        c = self.sl.flow_cost[t]
        per = self.px[t] * (1 - c)
        u = min(self.units, net / per)
        self.units -= u
        self.flow_cost_usd += u * self.px[t] * c
        self.flow_traded += u * self.px[t]
        return u * per

    def sell_mid(self, t: int, net: float) -> float:
        """Intraday market sale at the ret_mid fill proxy minus cost (+ penalty)."""
        if self.sl is None or net <= TOL or self.units <= 0:
            return 0.0
        mid = self.px[t - 1] * (1 + self.sl.ret_mid[t])
        c = self.sl.flow_cost[t] + self.extra
        per = mid * (1 - c)
        u = min(self.units, net / per)
        self.units -= u
        self.flow_cost_usd += u * mid * c
        self.flow_traded += u * mid
        return u * per


def simulate(
    dates: pd.DatetimeIndex,
    trades: pd.DataFrame,
    marks: dict,
    cfg: SimConfig,
    tbill: Sleeve | None = None,
    risky: Sleeve | None = None,
    rf: np.ndarray | None = None,
) -> SimResult:
    """Combined-account daily simulation (docs/PREREG_IDLE_CASH.md section 4).

    trades: entry_pos, exit_pos (indices into dates), entry_ts, e_adj, x_adj, c_in,
    c_out, ticker, event_id. dates[0] is the initialisation close.
    """
    n = len(dates)
    rf = np.zeros(n) if rf is None else np.nan_to_num(np.asarray(rf, float))
    tb_sl = tbill.scaled(cfg.cost_mult) if tbill is not None else None
    rk_sl = risky.scaled(cfg.cost_mult) if risky is not None else None
    tb = _Tier(tb_sl)
    rk = _Tier(rk_sl, extra_sale_cost=cfg.delay_penalty * cfg.cost_mult)
    has_tb, has_rk = tb_sl is not None, rk_sl is not None
    if cfg.funding not in ("a", "b", "c"):
        raise ValueError(f"unknown funding rule {cfg.funding!r}")

    # initialisation at the close of dates[0]
    nav0 = cfg.start_nav
    cash = Cash(nav0)
    if has_rk and cfg.w_r > 0:
        x = cfg.w_r * nav0
        cash.withdraw(x)
        rk.buy(0, x)
    if has_tb:
        x = max(0.0, cash.bal - cfg.buffer * nav0)
        cash.withdraw(x)
        tb.buy(0, x)
    debit = 0.0
    pos: list[dict] = []
    by_day: dict[int, list] = {}
    if len(trades):
        tr = trades.sort_values(["entry_pos", "entry_ts"])
        for r in tr.itertuples(index=False):
            by_day.setdefault(int(r.entry_pos), []).append(r)

    cols = [
        "nav", "cash", "tbill", "risky", "a_val", "debit", "ret", "a_pnl",
        "rk_flow_traded", "tb_flow_traded", "rk_int_traded", "cost_usd",
        "interest_usd", "n_pos",
    ]  # fmt: skip
    out = np.full((n, len(cols)), np.nan)
    eq0 = cash.bal + tb.value(0) + rk.value(0)
    out[0] = [
        eq0, cash.bal, tb.value(0), rk.value(0), 0.0, 0.0, np.nan, np.nan,
        rk.flow_traded, tb.flow_traded, 0.0, rk.flow_cost_usd + tb.flow_cost_usd,
        0.0, 0.0,
    ]  # fmt: skip
    eq_prev = eq0
    sig_rows = []
    interest_tot = 0.0
    for t in range(1, n):
        cash.expire(t)
        rk_cost0 = rk.flow_cost_usd + tb.flow_cost_usd
        rk_tr0, tb_tr0 = rk.flow_traded, tb.flow_traded
        rk_units_prev = rk.units
        # ---- 1. intraday A entries
        for r in by_day.get(t, []):
            rec = {
                "event_id": r.event_id, "pos": t, "date": dates[t],
                "taken": False, "cap_limited": False, "unfunded": False,
                "partial": False, "req": 0.0, "alloc": 0.0, "eq_prev": eq_prev,
                "tb_sale": False, "rk_sale": False, "unsettled": False,
                "gfv_risk": False, "debit_used": 0.0, "short_capbound": False,
            }  # fmt: skip
            sig_rows.append(rec)
            if len(pos) >= cfg.max_pos:
                rec["cap_limited"] = True
                continue
            room = cfg.gross_cap * eq_prev - sum(p["val"] for p in pos)
            req = min(cfg.slot * eq_prev, room)
            rec["cap_limited"] = req < cfg.slot * eq_prev - TOL * eq_prev
            if req < cfg.min_alloc * eq_prev:
                rec["cap_limited"] = True
                continue
            rec["req"] = req
            need = req
            latest = -1
            if cfg.funding == "b":
                short = need - cash.bal
                if short > TOL and has_tb:
                    got = tb.sell_mid(t, short)
                    if got > 0:
                        rec["tb_sale"] = True
                        cash.deposit(got, settle_pos(t, dates))
                short = need - cash.bal
                if short > TOL and has_rk:
                    got = rk.sell_mid(t, short)
                    if got > 0:
                        rec["rk_sale"] = True
                        cash.deposit(got, settle_pos(t, dates))
            use = min(cash.bal, need)
            if use > 0:
                latest = cash.withdraw(use)
            need -= use
            if cfg.funding == "c" and need > TOL:
                debit += need
                rec["debit_used"] = need
                need = 0.0
            funded = req - need
            if need > TOL * max(1.0, eq_prev):
                # A's gross cap already cut the request and every sellable layer is
                # gone: the account is fully in A and the shortfall is sale costs /
                # the intraday move of what was sold -> not a funding failure.
                gone = cfg.funding == "b" and tb.units <= 0 and rk.units <= 0
                if rec["cap_limited"] and gone:
                    rec["short_capbound"] = True
                else:
                    rec["unfunded"] = True
                    rec["partial"] = funded >= cfg.min_alloc * eq_prev
            if funded < cfg.min_alloc * eq_prev:
                if use > 0:  # no trade: the cash stays (F-c never gets here)
                    cash.deposit(use)
                continue
            sh = funded / (r.e_adj * (1 + r.c_in))
            exit_pos = int(r.exit_pos)
            rec.update(
                taken=True,
                alloc=funded,
                unsettled=latest > t,
                gfv_risk=latest > exit_pos,
            )
            pos.append(
                {
                    "sh": sh,
                    "val": sh * r.e_adj,
                    "base": funded,
                    "exit": exit_pos,
                    "x": float(r.x_adj),
                    "c_out": float(r.c_out),
                    "ac": marks[r.ticker],
                }
            )
        # ---- 2. close: marks and A exits
        pnl = 0.0
        keep = []
        for p in pos:
            px = p["ac"][t] if t < len(p["ac"]) else np.nan
            if np.isfinite(px):
                p["val"] = p["sh"] * px
            if p["exit"] == t:
                proceeds = p["sh"] * p["x"] * (1 - p["c_out"])
                cash.deposit(proceeds, settle_pos(t, dates))
                pnl += proceeds - p["base"]
            else:
                pnl += p["val"] - p["base"]
                p["base"] = p["val"]
                keep.append(p)
        pos = keep
        a_val = sum(p["val"] for p in pos)
        # ---- 3. margin interest and repayment (F-c)
        interest = 0.0
        if debit > TOL:
            interest = debit * (rf[t] + cfg.margin_spread / 252.0)
            debit += interest
            interest_tot += interest
            pay = min(cash.bal, debit)
            cash.withdraw(pay)
            debit -= pay
            if debit > TOL:
                debit -= tb.sell_close(t, debit)
            if debit > TOL:
                debit -= rk.sell_close(t, debit)
            debit = max(debit, 0.0)
        # ---- 4. monthly reset of the risky sleeve
        if has_rk and rk_sl.rebal[t]:
            eq = cash.bal + tb.value(t) + rk.value(t) + a_val - debit
            target = cfg.w_r * eq
            rv = rk.value(t)
            if rv > target + TOL * eq:
                got = rk.sell_close(t, (rv - target) * (1 - rk_sl.flow_cost[t]))
                cash.deposit(got, settle_pos(t, dates))
            elif rv < target - TOL * eq:
                want = (target - rv) * (1 + rk_sl.flow_cost[t])
                spare = max(0.0, cash.bal - cfg.floor() * eq)
                if want > spare and has_tb:
                    got = tb.sell_close(t, want - spare)
                    cash.deposit(got, settle_pos(t, dates))
                    spare = max(0.0, cash.bal - cfg.floor() * eq)
                x = min(want, spare)
                if x > TOL:
                    cash.withdraw(x)
                    rk.buy(t, x)
        # ---- 5. end-of-day cash buffer / T-bill sweep
        if has_tb:
            eq = cash.bal + tb.value(t) + rk.value(t) + a_val - debit
            lo, hi = cfg.buffer * eq, (cfg.buffer + cfg.hysteresis) * eq
            if cash.bal < lo - TOL * eq:
                got = tb.sell_close(t, lo - cash.bal)
                cash.deposit(got, settle_pos(t, dates))
            elif cash.bal > hi + TOL * eq:
                x = cash.bal - lo
                cash.withdraw(x)
                tb.buy(t, x)
        tv, rv = tb.value(t), rk.value(t)
        nav = cash.bal + tv + rv + a_val - debit
        int_cost = 0.0
        int_traded = 0.0
        if has_rk:
            int_traded = rk_sl.turnover[t] * rk_units_prev * rk.px[t - 1]
            int_cost += rk_sl.cost[t] * rk_units_prev * rk.px[t - 1]
        if has_tb:
            int_cost += tb_sl.cost[t] * tb.units * tb.px[t - 1]
        cost_usd = rk.flow_cost_usd + tb.flow_cost_usd - rk_cost0 + int_cost
        out[t] = [
            nav, cash.bal, tv, rv, a_val, debit, nav / eq_prev - 1, pnl / eq_prev,
            rk.flow_traded - rk_tr0, tb.flow_traded - tb_tr0, int_traded, cost_usd,
            interest, len(pos),
        ]  # fmt: skip
        eq_prev = nav
    daily = pd.DataFrame(out, index=dates, columns=cols)
    daily["rf"] = rf
    daily["rk_ret"] = rk_sl.ret if has_rk else np.nan
    daily["tb_ret"] = tb_sl.ret if has_tb else np.nan
    sig = pd.DataFrame(sig_rows)
    if sig.empty:
        sig = pd.DataFrame(
            columns=["event_id", "pos", "date", "taken", "unfunded", "gfv_risk"]
        )
    return SimResult(cfg, daily, sig, {"interest_usd": interest_tot})


# ------------------------------------------------------------------ metrics
def _slice(s: pd.Series, period) -> pd.Series:
    a, b = period
    return s[(s.index >= a) & (s.index <= b)]


def metrics(ret: pd.Series, rf: pd.Series | None = None) -> dict:
    """CAGR (252-day years), vol, Sharpe of daily excess over rf, MaxDD (<= 0),
    Calmar = CAGR / |MaxDD|, skew / kurtosis (non-excess) of the excess series."""
    r = ret.dropna()
    if len(r) < 20:
        return {"n_days": len(r)}
    x = r - (rf.reindex(r.index).fillna(0.0) if rf is not None else 0.0)
    eq = (1 + r).cumprod()
    yrs = len(r) / 252.0
    cagr = eq.iloc[-1] ** (1 / yrs) - 1 if eq.iloc[-1] > 0 else -1.0
    sd = x.std(ddof=1)
    mdd = float(min(0.0, (eq / eq.cummax() - 1).min()))
    return {
        "cagr": float(cagr),
        "vol": float(r.std(ddof=1) * math.sqrt(252)),
        "sharpe": float(x.mean() / sd * math.sqrt(252)) if sd > 0 else np.nan,
        "maxdd": mdd,
        "calmar": float(cagr / abs(mdd)) if mdd < 0 else np.nan,
        "n_days": len(r),
        "skew": float(stats.skew(x)),
        "kurt": float(stats.kurtosis(x, fisher=False)),
    }


def period_metrics(daily: pd.DataFrame, period) -> dict:
    d = daily.loc[(daily.index >= period[0]) & (daily.index <= period[1])]
    m = metrics(d["ret"], d["rf"])
    sl = d["rk_ret"] if d["rk_ret"].notna().any() else d["tb_ret"]
    ok = sl.notna() & d["a_pnl"].notna()
    m["corr_sleeve_a"] = (
        float(np.corrcoef(sl[ok], d["a_pnl"][ok])[0, 1]) if ok.sum() > 20 else np.nan
    )
    yrs = len(d) / 252.0
    prev = daily["nav"].shift(1).reindex(d.index)
    m["rk_turnover_flow_ann"] = float((d["rk_flow_traded"] / prev).sum() / yrs)
    m["rk_turnover_int_ann"] = float((d["rk_int_traded"] / prev).sum() / yrs)
    m["tb_turnover_ann"] = float((d["tb_flow_traded"] / prev).sum() / yrs)
    m["cost_bps_yr"] = float((d["cost_usd"] / prev).sum() / yrs * 1e4)
    m["interest_bps_yr"] = float((d["interest_usd"] / prev).sum() / yrs * 1e4)
    m["avg_cash"] = float((d["cash"] / d["nav"]).mean())
    m["avg_tbill"] = float((d["tbill"] / d["nav"]).mean())
    m["avg_risky"] = float((d["risky"] / d["nav"]).mean())
    m["avg_a"] = float((d["a_val"] / d["nav"]).mean())
    return m


def funding_stats(sig: pd.DataFrame, period) -> dict:
    s = sig[(sig["date"] >= period[0]) & (sig["date"] <= period[1])]
    n = len(s)
    out = {"n_signals": n}
    keys = ("taken", "cap_limited", "unfunded", "partial", "short_capbound")
    for k in keys + ("tb_sale", "rk_sale"):
        out[f"n_{k}"] = int(s[k].sum()) if n else 0
    out["n_unsettled_funded"] = int(s["unsettled"].sum()) if n else 0
    out["n_gfv_risk"] = int(s["gfv_risk"].sum()) if n else 0
    out["pct_unfunded"] = out["n_unfunded"] / n if n else np.nan
    return out


def by_year(daily: pd.DataFrame) -> pd.DataFrame:
    rows = []
    d = daily.iloc[1:]
    for y, g in d.groupby(d.index.year):
        eq = (1 + g["ret"]).cumprod()
        x = g["ret"] - g["rf"]
        rows.append(
            {
                "year": int(y),
                "ret": float(eq.iloc[-1] - 1),
                "sharpe": (
                    float(x.mean() / x.std(ddof=1) * math.sqrt(252))
                    if len(g) > 20 and x.std(ddof=1) > 0
                    else np.nan
                ),
                "maxdd": float(min(0.0, (eq / eq.cummax() - 1).min())),
                "a_pnl": float(g["a_pnl"].sum()),
            }
        )
    return pd.DataFrame(rows)


def trade_list_match(sig_x: pd.DataFrame, sig_ref: pd.DataFrame) -> dict:
    """Is A's taken-trade set identical to the reference (A + S1)?"""
    tx = set(sig_x.loc[sig_x["taken"], "event_id"])
    tr = set(sig_ref.loc[sig_ref["taken"], "event_id"])
    m = sig_x.set_index("event_id")["alloc"] / sig_x.set_index("event_id")["eq_prev"]
    r = (
        sig_ref.set_index("event_id")["alloc"]
        / sig_ref.set_index("event_id")["eq_prev"]
    )
    common = m.index.intersection(r.index)
    return {
        "match": tx == tr,
        "only_x": len(tx - tr),
        "only_ref": len(tr - tx),
        "max_size_diff": float((m.loc[common] - r.loc[common]).abs().max()),
    }


# ------------------------------------------------------------------ inference
def stationary_idx(n: int, b: int, block: float, rng) -> np.ndarray:
    """Politis-Romano stationary bootstrap indices, shape (b, n) (as tpsl_grid)."""
    idx = np.empty((b, n), dtype=np.int64)
    idx[:, 0] = rng.integers(0, n, b)
    new = rng.random((b, n)) < 1.0 / block
    jump = rng.integers(0, n, (b, n))
    for t in range(1, n):
        idx[:, t] = np.where(new[:, t], jump[:, t], (idx[:, t - 1] + 1) % n)
    return idx


def _sharpe_rows(x: np.ndarray) -> np.ndarray:
    sd = x.std(1, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return x.mean(1) / sd * math.sqrt(252)


def paired_delta_sharpe(
    base: pd.Series,
    others: dict,
    block: float = 21,
    draws: int = 10_000,
    seed: int = 7,
    chunk: int = 1_000,
) -> dict:
    """Paired stationary block bootstrap of Sharpe(other) - Sharpe(base) on daily
    excess returns, all series resampled with the same day indices. p = share of
    draws with delta <= 0. Returns {name: (delta, p, ci_lo, ci_hi)}."""
    df = pd.DataFrame({"__base": base, **others}).dropna(how="any")
    if df.empty:
        return {k: (np.nan, np.nan, np.nan, np.nan) for k in others}
    rng = np.random.default_rng(seed)
    arr = {c: df[c].to_numpy(float) for c in df.columns}
    full = {c: arr[c].mean() / arr[c].std(ddof=1) * math.sqrt(252) for c in df.columns}
    deltas = {k: [] for k in others}
    done = 0
    while done < draws:
        b = min(chunk, draws - done)
        idx = stationary_idx(len(df), b, block, rng)
        sb = _sharpe_rows(arr["__base"][idx])
        for k in others:
            deltas[k].append(_sharpe_rows(arr[k][idx]) - sb)
        done += b
    out = {}
    for k in others:
        d = np.concatenate(deltas[k])
        lo, hi = np.percentile(d, [2.5, 97.5])
        out[k] = (full[k] - full["__base"], float((d <= 0).mean()), lo, hi)
    return out


def holm(pvals: dict, alpha: float = 0.10, m: int | None = None) -> dict:
    """Holm step-down. Missing p (None/NaN) counts as 1.0 (conservative); m defaults
    to the number of hypotheses. Returns {name: (reject, adjusted p)}."""
    p = {
        k: (1.0 if v is None or not np.isfinite(v) else float(v))
        for k, v in pvals.items()
    }
    m = m or len(p)
    order = sorted(p, key=lambda k: p[k])
    out, stop, run = {}, False, 0.0
    for i, k in enumerate(order):
        adj = min(1.0, (m - i) * p[k])
        run = max(run, adj)
        if not stop and p[k] <= alpha / (m - i):
            out[k] = (True, run)
        else:
            stop = True
            out[k] = (False, run)
    return out


def dsr_table(excess: dict, n_trials: int = 5) -> dict:
    """Deflated Sharpe probability of each standalone IS excess series; trial
    dispersion from the daily Sharpes of the supplied series (N = n_trials)."""
    srs = {}
    for k, x in excess.items():
        x = x.dropna()
        srs[k] = (x.mean() / x.std(ddof=1), x)
    trials = np.array([v[0] for v in srs.values()])
    out = {}
    for k, (sr, x) in srs.items():
        if len(trials) < 2:
            out[k] = (np.nan, np.nan, sr * math.sqrt(252), len(trials))
            continue
        pr, sr0 = deflated_sharpe(
            sr,
            trials,
            len(x),
            float(stats.skew(x)),
            float(stats.kurtosis(x, fisher=False)),
        )
        out[k] = (pr, sr0 * math.sqrt(252), sr * math.sqrt(252), len(trials))
    return out


# ------------------------------------------------------------------ verdicts
def _and3(*xs):
    """Kleene AND: False if any False, None if any None, else True (numpy bools
    are accepted)."""
    xs = [None if x is None else bool(x) for x in xs]
    if any(x is False for x in xs):
        return False
    if any(x is None for x in xs):
        return None
    return True


def verdict_s1(m: dict) -> tuple[str, dict]:
    """Prereg section 7, S1. m keys: unfunded_is, unfunded_ho, cagr_s1_is, cagr_s0_is,
    cagr_s1_ho, cagr_s0_ho, maxdd_s1, maxdd_s0 (full run, <= 0)."""
    g = {
        "unfunded0": m["unfunded_is"] == 0 and m["unfunded_ho"] == 0,
        "cagr_is": m["cagr_s1_is"] > m["cagr_s0_is"],
        "cagr_ho": m["cagr_s1_ho"] > m["cagr_s0_ho"],
        "maxdd": abs(m["maxdd_s1"]) <= abs(m["maxdd_s0"]) + 0.01,
    }
    return ("GO" if all(g.values()) else "NO-GO"), g


def _opt(x, f):
    if x is None or (isinstance(x, (float, np.floating)) and not np.isfinite(x)):
        return None
    return bool(f(x))


def verdict_risky(m: dict) -> tuple[str, dict]:
    """Prereg section 7, risky configs. m keys (None = pending):
    unfunded_is, unfunded_ho, trade_list_match, d_sharpe_is, holm_reject,
    d_sharpe_ho, maxdd_is (<= 0), maxdd_spy_is (<= 0), lh_dd_2000, lh_dd_2007
    (<= 0, long-history combined proxy), feasible (S3a only; None if n/a or
    pending, pass is_s3a=True to require it)."""
    g1 = _and3(
        _opt(m.get("unfunded_is"), lambda v: v == 0),
        _opt(m.get("unfunded_ho"), lambda v: v == 0),
        _opt(m.get("trade_list_match"), bool),
    )
    pos_is = _opt(m.get("d_sharpe_is"), lambda v: v > 0)
    g2 = _and3(pos_is, _opt(m.get("holm_reject"), bool))
    g3 = _opt(m.get("d_sharpe_ho"), lambda v: v > 0)
    dd_is = m.get("maxdd_is")
    g4 = _and3(
        _opt(dd_is, lambda v: abs(v) <= 0.25),
        (
            None
            if dd_is is None or m.get("maxdd_spy_is") is None
            else abs(dd_is) <= abs(m["maxdd_spy_is"]) + 1e-12
        ),
        _opt(m.get("lh_dd_2000"), lambda v: abs(v) <= 0.30),
        _opt(m.get("lh_dd_2007"), lambda v: abs(v) <= 0.30),
    )
    gates = {"G1": g1, "G2": g2, "G3": g3, "G4": g4}
    if m.get("is_s3a"):
        feas = m.get("feasible")
        gates["feasible"] = feas
        if feas is False:
            return "INCONCLUSIVE", gates
        if feas is None:
            return "PENDING", gates
    go = _and3(g1, g2, g3, g4)
    inc = _and3(g1, g4, pos_is, g3, None if g2 is None else (not g2))
    if go is True:
        return "GO", gates
    if inc is True:
        return "INCONCLUSIVE", gates
    if go is False and inc is False:
        return "NO-GO", gates
    return "PENDING", gates


def recommend(results: dict) -> str | None:
    """Among GO configs, highest IS delta-Sharpe (HO delta as tie-break).
    results: {name: (verdict, d_sharpe_is, d_sharpe_ho)}."""
    go = [(v[1], v[2], k) for k, v in results.items() if v[0] == "GO"]
    return max(go)[2] if go else None

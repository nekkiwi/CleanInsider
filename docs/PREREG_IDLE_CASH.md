# Pre-registration: idle-cash sleeve next to variant A

Written and committed 2026-12-07 **before any sleeve return, combined-account return or
benchmark return of this study was computed**. The git commit that adds this file is the
proof of order. Only outcome-free facts were inspected beforehand: variant A's own trade
list (already published research), its position-count distribution, the live config's
existing (disabled) T-bill cash sweep, and file schemas. Implementation:
`src/research/idle_cash.py` (combined-account simulator), `src/research/xbrl_pit.py`
(point-in-time XBRL loaders), `scripts/research/idle_cash/` (data + sleeves + study).
Tables: `results/idle_cash/tables.md` (+ small CSVs).

**Question.** Variant A holds about 1.4 positions on average at 10 % of equity each, so
roughly 85 % of the account is idle. Which simple, documented sleeve should hold the idle
capital, and does it improve the combined account (A + sleeve) versus A + T-bills,
without hurting A? This is **not** a new alpha search. Nothing here changes variant A,
`config/live.yaml`, or `src/live/`. A winning sleeve gets a design note only.

## 1. Variant A as an input (fixed)

- Trades: `data/research/tpsl_grid_trades.parquet`, rows `mode == "base"`, `tp == 0.05`,
  `sl == 0.05`, `hold == 5` (the pre-registered A rule on minute bars): 895 in-sample
  trades (acceptance 2016-02-01 … 2026-05-22) + 35 hold-out trades (to 2026-11-23).
  Entry/exit prices `e_adj`/`x_adj`, exit day `exit_idx`, costs as in that file.
- Daily marks of open A positions: Alpaca SIP split+dividend adjusted closes
  (`src.research.market.DailyPanel`), entry at `e_adj` on the entry day, exit at `x_adj`
  on the exit day.
- **Reproduction gate.** Before any sleeve is run, the A-only account (A + cash, 10 %
  sizing) must reproduce the A portfolio figures already published by
  `scripts/research/tpsl_grid.py` / `shadow_expectations.py` (CAGR and Sharpe within
  10 % relative). If it cannot, the study stops and says so.
- Sizing in the combined account: each A entry = 10 % of **total** account equity at the
  previous close (the live rule: equity includes the sleeve). A's own caps apply:
  max 10 open A positions, A gross ≤ 100 % (sleeve holdings do not count toward A's cap,
  as for the existing `cash_sweep`). The A trade list is identical across sleeves; only
  funding differs.
- Known A facts (all trades): mean concurrent positions 1.43, p90 4, p95 5, p99 7, max 12;
  new entries per entry-day: 1 (543 days), 2 (113), 3 (32), 4 (5), 5 (6), 7 (1), 8 (1).

## 2. Sleeves (exactly these; K = 4 risky configs + S1)

| id | sleeve | exact rule |
|---|---|---|
| S0 | cash | uninvested, earns 0 (baseline) |
| S1 | T-bill ETF | SGOV from 2020-06-01; BIL before. Buy-and-hold |
| S2a | trend, Faber 10-month SMA | 1/6 each of SPY, EFA, IEF, VNQ, GLD, DBC. At the last trading day's close of each month, an asset whose total-return month-end close is above its 10-month SMA of month-end closes is held; otherwise its 1/6 goes to the T-bill ETF. Trades at the **next** trading day's close (MOC) |
| S2b | trend, 12-month absolute momentum | same 6 assets, equal weight; asset held if its 12-month total return (month-end to month-end) exceeds the T-bill ETF's 12-month total return; otherwise its 1/6 goes to T-bills. Same timing |
| S3a | long-only stock factor | PIT top-1,000 US common stocks by market cap (delisted included); composite = mean of cross-sectional percentile ranks of 12-1 momentum and gross profitability (GP / total assets); hold the top decile equal weight; monthly rebalance, same timing |
| S3b | factor-ETF twin | 50 % MTUM + 50 % QUAL, rebalanced monthly to 50/50, same timing |

**Benchmarks (not candidates, no verdict):** SPY buy-and-hold and 60/40 SPY/IEF
(monthly rebalance), each reported (i) standalone and (ii) as the risky sleeve inside
the combined account (A + SPY-sleeve, A + 60/40-sleeve) under the same funding rule.

### S3a details (strict point-in-time)
- **Rebalance date t** = last trading day of the month; every input uses data available
  at or before t's close; trades at t+1's close.
- **Ticker ↔ CIK:** `src.research.ticker_pit.TickerPIT.ticker_at(cik, t)` (observations
  strictly before t, 730-day lookback). Prices: Alpaca SIP daily (raw + adjusted).
- **Shares outstanding:** latest XBRL `dei:EntityCommonStockSharesOutstanding` (fallback
  `us-gaap:CommonStockSharesOutstanding`) from SEC bulk `companyfacts.zip`, with the
  fact's **`filed` date strictly before t** and its period end ≤ 400 days before t;
  split-adjusted to t with the Alpaca raw/adjusted close ratio (as H5 in
  `docs/PREREG_HYPOTHESES.md`). Market cap = shares × raw close at t.
- **Eligibility:** raw close ≥ $5, ≥ 15 valid sessions in the last 20, 20-day median
  $-volume ≥ $5M. Market-cap universe = top 1,000 of these by market cap; the names in
  it with both signals present are ranked (top decile of that ranked set is held).
- **12-1 momentum:** adjusted close at t−21 trading days ÷ adjusted close at t−252 − 1
  (≥ 200 valid closes in the window).
- **Gross profitability:** from the latest annual report (form 10-K / 10-K/A, `fp = FY`,
  duration 350–380 days) whose facts are **filed strictly before t** and whose fiscal
  year ended ≤ 548 days before t: `GrossProfit`, else `Revenues` (or
  `RevenueFromContractWithCustomerExcludingAssessedTax`, `SalesRevenueNet`) −
  `CostOfRevenue` (or `CostOfGoodsAndServicesSold`, `CostOfGoodsSold`), divided by
  `Assets` at that fiscal year end (same filing). If a later filing restates a value,
  the value used at t is the one filed before t (no back-filling). Names without gross
  profit (most financials) are excluded, as in Novy-Marx (2013).
- **Data guards:** drop a name-month if any day in the prior 252 has |adjusted log-return|
  > 0.4 with |raw log-return| < 0.1 (adjustment artifact); drop if market cap moves
  > 5× between consecutive month-ends with < 20 % price move (share-count / ticker
  mismatch).
- **Delistings:** a holding whose prices end mid-month is held at its last close and
  turns to cash. Sensitivity: −30 % delisting return when the last raw close is < $5.
- **Costs:** per side 10 bps + half-spread proxy `clip(30 / sqrt(adv20 / $1M), 2, 50)`
  bps (the repo's standard).
- **Feasibility gate (S3a is INCONCLUSIVE, not faked, if any fails):**
  1. median monthly count of names in the market-cap universe that also have both
     signals ≥ 700 over 2016-01 … 2026-11;
  2. of the PIT market-cap top-1,000 at 2016-01-29, ≥ 15 % have no Alpaca bar after 2026-06-30
     (proof that names which later disappeared are in the universe);
  3. ≥ 16 of these 20 large caps that delisted 2016–2024 are in the market-cap universe
     (top 1,000 by PIT market cap after the price / liquidity filters, before the
     signal-availability requirement) at some month-end of their last full year listed,
     with prices until delisting: CELG, AGN, MON, TWX, RHT,
     TWTR, XLNX, ATVI, TIF, APC, AET, COL, ESRX, YHOO, S, MYL, CTXS, VMW, SIVB, FRC.

## 3. Data

- **ETF prices:** yfinance auto-adjusted (total-return) daily closes, primary for all ETF
  sleeves and benchmarks (they need pre-2016 history for the 10/12-month signals);
  validated against Alpaca SIP adjusted closes 2016+ (daily-return correlation ≥ 0.999,
  annual-return gap ≤ 20 bps per ETF; failures are reported). Fallback: stooq.
- **Risk-free rate:** FRED `DTB3` (3-month T-bill, discount basis → daily accrual);
  fallback: BIL daily total return. Sharpe ratios use daily returns **in excess of** this
  rate.
- **Long-history proxies** (sleeve-only stress, see §6), spliced before ETF inception by
  return chaining, in order of preference: SPY (real, 1993); EFA ← VTMGX, else VDMIX,
  else VGTSX; IEF ← VFITX; VNQ ← VGSIQ (VGSLX); GLD ← gold spot (stooq `xauusd`); DBC ←
  S&P GSCI index (`^SPGSCI`), else dropped; BIL ← DTB3; MTUM/QUAL and S3a ← Ken French
  library: 50/50 of "10 portfolios formed on prior (12-2) return", top decile, and
  "portfolios formed on operating profitability", top quintile (value-weighted). Missing
  proxies are dropped with the weight re-spread equally, and this is stated.
- **SEC:** one bulk `companyfacts.zip` download, User-Agent from env `SEC_USER_AGENT` if
  set, else the repo's placeholder UA; ≤ 5 requests/s. Alpaca ≤ 100 requests/min, cached
  under `data/research_idle_cash/`.

## 4. Combined-account simulator (fixed mechanics)

Start $100k on 2016-02-01, daily to 2026-12-02. Three layers: **cash buffer**, **T-bill
tier** (S1 instrument) and **risky sleeve** (S2/S3/benchmarks; absent for S0/S1).
- **Risky sleeve target weight w_R = 60 % of equity**, reset at each monthly rebalance
  (together with the sleeve's own internal rebalance). Sensitivity (reported, not a
  gate): w_R = 75 %.
- **Cash buffer B = 10 %** (one A slot). The T-bill tier holds the rest:
  1 − w_R − B − A's capital in use. For S1, w_R = 0; for S0 everything is cash.
- **Intraday order on day t:** A entries (each 10 % of the previous close's equity) are
  funded from cash, then by a market sale of the T-bill tier, then by a market sale of the
  risky sleeve. Intraday sales fill at the day's adjusted (open + close) / 2 minus cost
  (5 bps delay penalty added for the risky sleeve). A exits return cash at the close.
- **End of day:** restore cash to B from the T-bill tier, or invest cash above B + 5 %
  into the T-bill tier. The risky sleeve is topped back to w_R only at the next monthly
  rebalance.
- **ETF trading costs per side:** 2 bps SGOV, BIL, SPY, IEF, EFA; 5 bps VNQ, GLD, DBC,
  MTUM, QUAL. Stocks: §2. Cash earns 0 (Alpaca's default). Sensitivity: all costs ×2.
- **Funding rules.** Primary: **F-b** (above: buffer + same-day market sale; margin-type
  account, so sale proceeds are usable at once; no borrowing). Reported sensitivities:
  - **F-a** pure buffer, no intraday sales; A entries above cash are unfunded.
    Buffers B = 40 % (10 % × p99 of A's daily new entries) and B = 70 % (10 % × p99 of
    A's concurrent positions); w_R = 1 − B, no T-bill tier.
  - **F-c** margin: B = 0, w_R + T-bill = 100 %, A entries on margin; debit balances pay
    the risk-free rate + 2.5 %/yr and are repaid at the close by selling the T-bill tier,
    then the risky sleeve.
- **Per sleeve and rule, reported:** CAGR, vol, Sharpe (excess of DTB3), MaxDD, Calmar;
  correlation of daily sleeve returns with A's daily P&L; unfunded A signals (count, %);
  signals needing an intraday T-bill sale / risky-sleeve sale; cash-account check (signals
  funded by unsettled proceeds, T+2 before 2024-05-28 and T+1 after, whose A position was
  closed before those proceeds settled = good-faith-violation risk); sleeve turnover
  (one-way, annualised) and total costs (bps/yr of equity); results by calendar year.

## 5. Periods

- **In-sample (IS):** 2016-02-01 … 2023-12-29. **Hold-out (HO):** 2024-01-02 …
  2026-12-02 (both split the same continuous simulation).
- Note: A's own rule was designed on data to 2026-05-22; that is A's in-sample, not the
  sleeves'. The sleeves have no fitted parameters; the split guards the sleeve choice.

## 6. Long-history stress (sleeve only; A did not exist)

Combined-account proxy = w_R × sleeve + (1 − w_R) × T-bill, daily, from the earliest
date all of a sleeve's proxies exist (target: 1999 or earlier). Windows: 2000-03-24 …
2002-10-09, 2007-10-09 … 2009-03-09, 2020-02-19 … 2020-03-23, 2022-01-03 … 2022-12-30.
Reported: return and MaxDD in each window, full-history CAGR / Sharpe / MaxDD, vs SPY and
60/40. Sanity: S3a's 2016+ monthly returns vs its Ken French proxy (correlation, mean).

## 7. Decision rule (declared now)

Primary metric: combined-account **Sharpe** (daily, excess of DTB3) and **MaxDD**,
A + X versus A + S1, under F-b, w_R = 60 %.

**S1 (T-bill) is GO** if: unfunded A signals = 0 in IS and HO; CAGR(A+S1) > CAGR(A+S0)
in IS and in HO; MaxDD(A+S1) ≤ MaxDD(A+S0) + 1 pp. Otherwise NO-GO.

**Risky configs (S2a, S2b, S3a, S3b)** — gates:
- **G1 funding:** 0 unfunded A signals in IS and HO under F-b, and A's trade list unchanged
  versus A + S1.
- **G2 IS Sharpe:** ΔSharpe = Sharpe(A+X) − Sharpe(A+S1) > 0 over IS, significant by a
  paired stationary block bootstrap (mean block 21 days, 10,000 draws, seed 7):
  p = share of draws with Δ ≤ 0; **Holm** correction across the 4 risky configs at a
  family-wise level of 0.10.
- **G3 HO:** ΔSharpe > 0 over HO.
- **G4 drawdown:** IS MaxDD(A+X) ≤ 25 % and ≤ MaxDD(A + SPY-sleeve); long-history
  combined proxy (§6) drawdown ≤ 30 % in both the 2000–02 and the 2007–09 windows.

**Verdicts:** GO = G1–G4 all hold. INCONCLUSIVE = G1 and G4 hold and ΔSharpe > 0 in both
IS and HO, but G2 fails; or S3a's feasibility gate fails. NO-GO = otherwise. If several
risky configs are GO, the recommended one has the highest IS ΔSharpe (HO as tie-break).

**Multiple testing.** Holm (G2) is the gate. Also reported, not a gate: the deflated
Sharpe probability (Bailey–López de Prado, `backtest_v2.deflated_sharpe`) of each
sleeve's standalone IS excess-return series with N = 5 (S1 + 4 risky), trial dispersion
from those 5. The insider-alpha trial count (~1,650) is not used: the sleeves are
literature rules, not searched on insider data.

**Not gates, reported:** w_R = 75 %, costs ×2, F-a and F-c, S3a −30 % delisting,
A + SPY-sleeve and A + 60/40-sleeve, by-year results, turnover-based tax note
(short-term realisations at ordinary rates for the trend and factor sleeves).

## 8. Red team (after results, before the report)

A separate review attacks: look-ahead (XBRL `filed` dates, restatements, ticker reuse,
adjusted-price revisions, signal/trade timing), survivorship (delisted names, ETF
splice), cost and tax realism, the margin-account assumption, regime dependence (2016–2026
US bull market vs 2000–02 and 2008), and any deviation from this document. Every
deviation is listed in the tables file.

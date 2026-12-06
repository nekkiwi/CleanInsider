# Pre-registration: out-of-RTH Form 4 purchases traded with extended-hours limit orders

Written and committed 2026-12-04 **before any return of any configuration below was
computed**. The git commit that adds this file is the proof of order. Implementation:
`scripts/research/ext_hours/`. Report: `results/ext_hours/report.md`.

Only outcome-free facts were inspected beforehand: schemas of `data/research/events.parquet`
and the SIP minute store, event counts by acceptance session and year, and the fact that
the minute store holds 04:00–20:00 ET bars (window: acceptance day 04:00 ET → next trading
day 10:30 ET). The Alpaca order rules were checked in the current docs (2026-12-04):
extended-hours orders must be `limit` with TIF `day`/`gtc`; no market, stop, stop-limit,
trailing or bracket/OCO orders; sessions pre-market 04:00–09:30, after-hours 16:00–20:00,
and an overnight session 20:00–04:00 (not in SIP data, so not testable here).

**Not blind.** The latency study (`results/latency_study.md`) already reported, for the
same liquid CEO/CFO universe, that after-hours (AH) filings earn ≈ 0 net at the next open
(+1 bps, n = 2,757 IS) while the "immediately fillable" AH subset (≥ $100k in t+1..t+5 min,
VWAP fill, 25 bps ext cost) earned +75 bps (t 1.7, n = 269), and that pre-market filings
earn +83 bps (t 2.0, n = 482) at the next open. This study asks a different, narrower
question with a new fill model: can a **limit order with honest fills** capture it?
About 1,650 configurations were tried before this study; this one adds K = 24.

## 1. Events (point-in-time)

- Source: `data/research/events.parquet` (row-level OpenInsider, acceptance timestamps to
  the second). Filter = variant A's filters except the session: `r_liquid_ceocfo`
  (original Form 4, ≥ 1 code-P purchase, value ≥ $10k, filer title CEO/CFO via
  `src/common/insider_roles.py`, last raw close ≥ $10 and 20-day median $-vol ≥ $5M from
  daily bars strictly before the acceptance date). Amended filings never trigger.
- **Session groups** (ET; exchange calendar `src/live/market_calendar.py`, half days honoured):
  - **AH:** trading day D, acceptance in [RTH close, AH end − 10 min). AH end = 20:00
    (17:00 on early-close days). Order placed at acceptance + L in the AH session of D.
  - **PRE:** two subgroups, pooled for the decision, reported separately:
    - *pre-market:* trading day D, acceptance in [04:00, 09:20). Order placed at
      acceptance + L in the pre-market of D.
    - *overnight:* acceptance in [AH end − 10 min, 24:00) of a trading day, any time on a
      non-trading day, or [00:00, 04:00). Order placed at 04:00:00 ET of the next trading
      day S (the overnight session exists at Alpaca but SIP has no overnight prints).
  - Excluded: [09:20, 09:30) and [15:50, RTH close) (neither A nor an ext-hours order).
- **Issuer cooldown:** 5 trading days within the out-of-RTH set; any qualifying filing
  blocks, filled or not (as A). Session anchor = the trading day of the order.
- **Data guards** (applied to every config alike): drop the event if prior raw close /
  insider price ∉ [0.5, 2]; drop trades hit by the latency study's factor-jump
  (adjustment-artefact) guard, reusing its rule.
- Survivorship: OpenInsider keeps delisted issuers and Alpaca serves delisted symbols. If
  prices end before the exit, exit at the last available close (reported count).

## 2. Entry model (the thing under test)

- **Latency** L = 2 min after acceptance (live detection is ≈ 1 min; conservative).
  Overnight subgroup: decision at 04:00:00.
- **Reference price** = close of the last complete SIP minute bar before the decision
  time (bars with start < floor-minute(decision)), searching back to the last RTH close;
  fallback the last raw daily close before the acceptance date. Bars carry SIP prints
  incl. extended hours; no quotes are available, so the limit is set off the last trade.
- **Limit** = reference × (1 + k/10⁴). Target notional $10,000 (10% of a $100k paper
  account); target shares = floor($10,000 / limit).
- **Fills (conservative):** only bars with start ≥ ceil-minute(decision) and start <
  cancel time count. A bar fills iff its **low < limit (strict trade-through)** and its
  volume > 0. Shares filled per bar ≤ floor(10% × bar volume); fills accumulate across
  bars until the target or cancel. **Fill price = the limit** (upper bound for a
  marketable limit; no price improvement credited). Unfilled shares are cancelled.
- **Cancel** at min(decision + N min, session end − 1 min), session end = 09:30 for
  PRE, AH end for AH. No order survives into RTH.
- **Grid (exactly):** k ∈ {0, 25, 50, 100} bps × N ∈ {10, 60, session-end} min, per
  group = 12 configs × 2 groups = **K = 24**.
- **Primary config (pre-declared, both groups):** k = 50 bps, N = 60 min.

## 3. Exit model (as A, constrained by Alpaca)

- No protection while the fill sits in extended hours. S1 = the first RTH session after
  the fill (same day for PRE fills).
- At S1's open an OCO is placed from the **fill price**: TP +5%, SL −5%.
  - Gap: S1 open ≤ SL → exit at S1 open (stop through the gap). S1 open ≥ TP → exit at
    TP (no gap credit).
  - S1 and later days (RTH-only daily bars): if high ≥ TP and low ≤ SL on the same day,
    **SL wins**; a stop on a gap day fills at min(SL, open).
  - Time exit: close of trading day **S1 + 5** (A: 5th trading day after entry).
- Prices in total-return units with the same adjustment convention as
  `src/research/backtest_v2.py` / the latency study.

## 4. Costs

- Entry: fill at the limit (crossing cost already inside k) **+ 5 bps** fees/slippage.
- Exit (RTH): 7 bps one-way (latency-study RTH cost); stop exits are stop-market fills at
  the modelled price − 7 bps.
- Sensitivities (reported; ×2 is part of G4): all costs ×2; and a stress adding the
  latency study's 25 bps ext cost to the entry on top of the limit.

## 5. Counterfactuals and references

- **Next open (NO):** the same events, buy at S1's raw daily open + 7 bps, the same OCO
  from that price, the same time exit (close of S1 + 5). Fills 100%.
- **Fall-through (FALL):** ext-hours fill as above, unfilled remainder bought at S1 open
  (reported, not tested).
- **RTH reference (descriptive only):** variant A's RTH events through the same simulator
  with k = 25, N = 10, L = 2; plus A's pre-registered expectation (+64 bps net excess per
  trade).

## 6. Metrics

- **Net excess** per trade = net total return − SPY total return over the same window
  (SPY at the last SIP minute close ≤ fill time → SPY at the trade's exit, mirroring the
  backtest_v2 benchmark convention for intraday exits).
- Per config and group: signals N_sig, **any-fill rate**, **notional fill rate**
  (Σ filled $ / Σ target $), N_filled, **mean net excess per filled trade** weighted by
  filled fraction, median, hit rate, raw net mean, `t_cl` (clustered by non-overlapping
  5-trading-day blocks of S1, as the latency study), **block-bootstrap 95% CI** (resample
  S1 calendar weeks, 10,000 draws, seed 20261204), trades/year, and the paired difference
  vs NO on the filled events, Δ = r_ext − r_NO (fill-weighted).
- **Periods:** IS = acceptance 2016-01-04 … 2026-05-22 (exits ≤ 2026-05-22). IS
  sub-periods 2016–2020, 2021–2023, 2024-01-01 … 2026-05-22. HO = 2026-05-23 … 2026-12-02
  (exits ≤ 2026-12-02); already burned by earlier studies, descriptive plus one veto.

## 7. Family-wise correction

- **Primary family** = the two primary configs (AH, PRE). Holm at α = 0.05 one-sided on
  `t_cl` of the mean net excess: the larger t must reach 1.96, the other then 1.645.
- **Secondary** = all 24 configs, Holm-adjusted p reported; they cannot rescue a
  primary failure (except via G6, which only ever adds a requirement).

## 8. Verdict criteria (per group, IS, primary config; all must hold for GO)

- **G1 sample:** N_filled ≥ 100 and any-fill rate ≥ 20%.
- **G2 edge:** mean net excess > 0 and passes the Holm threshold of §7.
- **G3 vs next open:** paired Δ > 0 with block-bootstrap 90% CI lower bound > 0.
- **G4 size:** mean net excess ≥ +30 bps at ×1 costs and > 0 at ×2 costs.
- **G5 time:** mean net excess > 0 in ≥ 2 of the 3 IS sub-periods; HO veto if HO mean < 0
  with t_cl < −1.0.
- **G6 plateau:** the k-neighbours (k = 25 and k = 100, N = 60) both have mean > 0.

**GO** = at least one group passes G1–G6. **INCONCLUSIVE** = no GO, but some group has
mean ≥ +30 bps with t_cl ≥ 1.0 and passes G4–G6, or fails only G1 on sample size.
**NO-GO** otherwise. If GO, shadow variant D uses exactly the passing group's primary
config (no re-selection); if both pass, D covers both groups with the same k and N.

## 9. Not allowed after this commit

- Changing the grid, primary config, latency, volume cap, fill rule, notional, exits,
  costs, periods, guards, correction or criteria; adding configs or groups; picking the
  best cell. Bugs may be fixed; every fix is listed in the report with its effect.

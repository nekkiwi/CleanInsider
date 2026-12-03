# Forward Paper Test, Variant B — Pre-Registration (frozen 2026-12-03)

Frozen BEFORE any forward data for variant B is observed. Do not change the rule, the
parameters, the stop rule or the A-vs-B comparison during the test. Any change ends this
test and starts a new one with a new pre-registration. Variant A
([PREREGISTRATION.md](PREREGISTRATION.md)) is unaffected by this document.

## Rule and execution: identical to variant A except one parameter
Variant B is variant A's frozen spec (`docs/PREREGISTRATION.md`) in every respect: the same
filings, CEO/CFO role filter, $10k purchase-value filter, $10 / $5M universe, 5-trading-day
issuer cooldown, RTH acceptance window (09:30–15:49 ET, 12:49 on early closes), entry on
detection with a marketable limit at ask + 10 bps (cap 50 bps) cancelled at acceptance
+ 10 min, 5th-trading-day time exit near the close, 10% of equity per position, gross
≤ 100%, no leverage, and the same risk limits.

**Single difference — exit brackets:** OCO from the actual fill price with
**take-profit +4% / stop-loss −4%** (A: +5% / −5%).

This is a one-variable A/B test, so a difference between A and B can be attributed to the
bracket width. B runs in its OWN Alpaca paper account (`config/live_b.yaml`), so the two
variants never share capacity, positions or orders.

## Expectations (in-sample 2016-01-04 → 2026-05-22, d5, RTH, no volume gate)
Computed with the same frozen trade construction as A (RTH-accepted liquid CEO/CFO filings,
entry = VWAP of the minute bars in [ceil(acceptance + 5 min), +5 min), conservative daily-bar
TP/SL via `src/research/backtest_v2.tpsl_exit(tp=0.04, sl=-0.04)`, 7 bps/side cost,
factor-guard); reproduce with `python scripts/research/variant_b_expectations.py`.
The hold-out (≥ 2026-05-23) was not looked at: those events are dropped before any trade
is built. The same construction
reproduces A's published numbers exactly (64.0 / 373.1 / 119.4 bps, 59.3%, 7.18/month,
Sharpe 1.23, CAGR 6.2%, MaxDD −10.8%).

| | Variant B (±4%) | Variant A (±5%) |
|---|---|---|
| Trades (IS) | 895 | 895 |
| Net excess vs SPY, mean | **+63 bps** | +64 bps |
| SD | 319 bps | 373 bps |
| Median | +148 bps | +119 bps |
| Hit rate | 61% | 59% |
| Raw net mean | +73 bps | +72 bps |
| Trades / month | ≈7.2 | ≈7.2 |
| Mean holding (trading days) | 2.65 | 3.18 |
| Exit mix (tp / sl / time) | 47% / 28% / 24% | 39% / 24% / 37% |
| Portfolio Sharpe (10%/name) | **≈1.5** | ≈1.2 |
| CAGR | ≈6.4% | ≈6.2% |
| MaxDD | ≈−9% | ≈−11% |
| Sharpe 2016–2020 / 2021–2023 / 2024–2026 | 1.48 / 1.39 / 1.80 | 1.21 / 1.01 / 1.64 |

The same per-trade mean with a lower SD and shorter holding means B's expected advantage is
risk-adjusted (Sharpe, drawdown), not a higher mean. Like A, B's configuration is a post-hoc
neighbour of a selected config; this forward test is what makes it evidence.

## Monitoring & stop rules (B's own; same structure as A)
- **Implementation check:** identical to A — after 30 trades, halt if median entry shortfall
  vs the 5-minute VWAP after acceptance + 5 min exceeds 15 bps, or if fewer than 70% of
  signals fill.
- **Sequential edge test** on mean net excess vs SPY per closed B trade (exit order),
  checked at N = 40 / 80 / 120 / 160 / 200: **stop if mean < −30 / −11 / −2 / +3 / +6 bps.**
  Pass at N = 200 if t ≥ 1.645.
  - Derivation mirrors A exactly: boundary = μ₁ − 1.2816 · SD / √N, rounded to whole bps,
    with μ₁ = 35 bps (half the IS mean, rounded as in A: A 0.5 × 64.0 = 32.0 → 35;
    B 0.5 × 63.2 = 31.6 → 35) and SD = B's IS SD of 319 bps (A used 373).
    N = 40: 35 − 64.6 = −29.6 → −30; N = 80: −10.7 → −11; N = 120: −2.3 → −2;
    N = 160: +2.7 → +3; N = 200: +6.1 → +6.
  - Bootstrap operating characteristics (20,000 resamples of B's IS trades, same method as
    A): no edge → 72% stopped by N = 200, 5.4% false pass; true IS edge → 85% pass,
    6% stopped; half edge (35 bps) → 44% pass. (A, same script: 65% / 5.1% / 76%.)
- Implemented in `src/live/prereg.py` (`SEQUENTIAL_LOOKS_B`, `PREREG_SPECS["B"]`); a crossed
  boundary trips B's kill switch only (control branch `live-control-b`), never A's.
- N = 200 takes ~28 months; early looks mainly catch implementation failures. A decision on
  real capital before N = 200 is a judgment call, not a statistical pass.

## Pre-registered A-vs-B comparison
- **Sample:** filings BOTH variants traded — a closed A trade and a closed B trade on the
  same SEC accession. Trades only one variant took (capacity, fills, kill switch) are
  excluded from the comparison and reported as counts.
- **Exits differ:** B's tighter brackets can close the same filing earlier (or at a
  different level) than A, so the two legs of a pair can have different holding periods;
  each leg's net excess is measured vs SPY over its OWN holding window. That is part of what
  is compared.
- **Primary metric:** mean of the paired difference d = (B net excess) − (A net excess).
- **Test:** paired t, two-sided, overall α = 0.05, evaluated at **N = 100 and N = 200**
  complete pairs (ordered by the later of the two exits) with O'Brien–Fleming boundaries
  **|t| ≥ 2.797 at N = 100, |t| ≥ 1.977 at N = 200**. Significant at a look = stop the
  comparison with "B better/worse than A"; otherwise "no significant difference" at N = 200.
- **IS expectation for the pairs:** mean d = −0.7 bps, SD of d = 188 bps, t ≈ −0.1
  (895 pairs; 27% of pairs identical, corr(A, B) = 0.86). SE of the mean: 18.8 bps at
  N = 100, 13.3 bps at N = 200. Minimum detectable difference (80% power): ≈53 bps at
  N = 100, ≈37 bps at N = 200. Bootstrap power for a true +30 bps difference: 37% at
  N = 100, 63% at N = 200. **The comparison is expected NOT to separate the variants on
  mean excess**; a significant result would mean a large forward difference the backtest
  did not predict. The risk-adjusted difference (Sharpe/drawdown) is reported descriptively
  from each variant's own account, not tested.
- Report: `python run_live.py ab-report --a-db <A live.db> --b-db <B live.db>` on the two
  decrypted state snapshots (`src/live/ab_compare.py`).

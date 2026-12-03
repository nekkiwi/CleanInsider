# Shadow Variant C — Pre-Registration (frozen 2026-12-03)

Frozen BEFORE any forward data for variant C is observed (variant A had 0 closed trades
when this was written). Do not change the rule, the parameters, the fill model, the stop
rule or the comparison during the test. Any change ends this test and starts a new one with
a new pre-registration. Variant A ([PREREGISTRATION.md](PREREGISTRATION.md)) is unaffected
by this document: C places no orders.

## Rule: identical to variant A except the exit brackets
C is variant A's frozen spec in every respect (filings, CEO/CFO filter, $10k purchase value,
$10 / $5M universe, 5-trading-day issuer cooldown, RTH acceptance window, entry on detection,
5th-trading-day time exit at close − 10 min, sizing, risk). **Single difference:** OCO from
the fill with **take-profit +4% / stop-loss −3%** (A: +5% / −5%; B: +4% / −4%).

## Mode: shadow on A's realised fills
C is never traded. `src/live/shadow.py` replays every closed variant-A trade from A's ACTUAL
entry fill (price and time) on historical Alpaca SIP 1-minute bars (only bars ≥ 16 min old,
free plan). Unfilled / cancelled A entries have no shadow. Fill model (conservative,
consistent with `backtest_v2.tpsl_exit`):

- levels = round(entry × 1.04, 2) / round(entry × 0.97, 2), as the live OCO;
- only regular-hours bars starting at/after the entry fill minute trigger (Alpaca OCO legs do
  not execute in extended hours);
- per bar: low ≤ stop → fill at min(stop, bar open) − 7 bps (an open through the stop, e.g.
  the overnight gap at the first RTH bar, fills at the open); else high ≥ TP → fill at the TP
  LIMIT (also when the bar opened above it); a bar touching both → stop;
- time exit at A's time-exit moment (session close − 10 min on A's planned exit session,
  half days via the exchange calendar): if A itself time-exited that session the shadow uses
  A's actual exit fill and time (parity), else the open of the first RTH bar at/after the
  moment − 7 bps;
- an A exit that is not TP/SL/time (operator flatten) closes a still-open shadow at A's fill;
- net excess vs SPY computed exactly as A's own tracker (`prereg.trade_excess`: SPY 1-min bar
  price at the entry and exit times; price return, no dividend adjustment — same as A).

A shadow trade counts once A's trade is closed, the shadow window has ended and its bars are
≥ 15 min old.

## Expectations (in-sample 2016-01-04 → 2026-05-22, shadow-evaluator conventions)
Recomputed with the shadow evaluator itself (`python scripts/research/shadow_expectations.py`):
same 895 frozen A trades (d5 VWAP entry + 7 bps as the "fill", raw SIP minute path walked to
the 5th session). This differs from the grid study's conventions (daily-bar TP/SL, 7 bps on
every exit incl. TP, gaps over TP at the open, split/dividend-adjusted prices, total-return
SPY), so the numbers differ slightly; the evaluator reproduces A (+5/−5) at 64.6 / 365 bps,
Sharpe 1.23 (grid: 64.0 / 373, 1.23). The hold-out (≥ 2026-05-23) was not used.

| | C (+4/−3) shadow conv. | C grid study | B (+4/−4) shadow conv. | A (+5/−5) shadow conv. |
|---|---|---|---|---|
| Trades (IS) | 895 | 895 | 895 | 895 |
| Net excess vs SPY, mean | **+62.1 bps** | +62.3 | +62.8 | +64.6 |
| SD | **295 bps** | 303 | 316 | 365 |
| Median | +104 bps | +124 | +140 | +117 |
| Hit rate | 57% | 58% | 60% | 59% |
| Exit mix tp / sl / time | 44% / 36% / 20% | 46% / 35% / 19% | 47% / 29% / 25% | 39% / 24% / 38% |
| Mean holding (trading days) | 2.40 | 2.4 | 2.65 | 3.19 |
| Portfolio Sharpe (10%/name) | **1.74** | 1.79 | 1.47 | 1.23 |
| CAGR / MaxDD | 6.4% / −3.8% | — / −5% | 6.0% / −7.3% | 6.2% / −10.0% |
| Sharpe 2016–20 / 21–23 / 24–26 | 1.66 / 1.86 / 1.79 | 1.75 / 1.79 / 1.93 | 1.46 / 1.55 / 1.42 | 1.26 / 1.06 / 1.43 |

(10% of C's stop exits are gaps through the stop filled at the open.)

**Selection caveat.** C was chosen POST HOC from a 147-config TP × SL grid
(`results/tpsl_grid.md`, branch `research/tpsl-grid`). Deflated Sharpe (pooled with the
1,470 latency-study trials) 0.969; Hansen SPA_c does not reject "no config beats B"
(p = 0.15 / 0.29). The grid arg-max +4/−2 was NOT chosen: it sits on the grid edge (2% was
the tightest stop tested), stops out 46% of trades (10% on the entry day) and is the most
exposed to stop-fill microstructure; +4/−3 is interior to the plateau, the most uniform across
sub-periods and survives realistic stop fills. The gain is **variance truncation, not mean**:
C's mean is within noise of A's and B's. Treat C as a volatility/drawdown preference.

## Monitoring & stop rule (C's own)
- **Sequential edge test** on mean shadow net excess per C trade (shadow exit order) at
  N = 40 / 80 / 120 / 160 / 200: **stop if mean < −25 / −7 / +1 / +5 / +8 bps.** Pass at
  N = 200 if t ≥ 1.645.
  - Built like A and B: boundary = μ₁ − 1.2816 · SD / √N, rounded to whole bps. μ₁ = 35 bps
    (half the IS mean rounded as in A/B: 0.5 × 62.1 = 31.1 → 35); 1.2816 = z₀.₉₀, i.e. at each
    look the boundary is the 10th percentile of the sample mean if the true edge were μ₁;
    SD = 295 bps (C's IS SD under the shadow conventions; the grid's 303 would give
    −26/−8/0/+4/+8). N = 40: 35 − 59.7 = −24.7 → −25; N = 80: −7.2 → −7; N = 120: +0.5 → +1;
    N = 160: +5.2 → +5; N = 200: +8.3 → +8.
  - Bootstrap operating characteristics (20,000 resamples of C's IS shadow trades): no edge →
    76% stopped by N = 200, 4.8% false pass; true IS edge → 88% pass, 4.9% stopped; half edge
    (35 bps) → 49% pass.
  - Implemented in `src/live/prereg.py` (`SEQUENTIAL_LOOKS_C`, `PREREG_SPECS["C"]`). A crossed
    boundary ends C's evaluation (reported by `shadow-report`); it never touches A's kill
    switch.
- **Implementation check:** not applicable (entries are A's own fills; A's implementation
  check covers them). Replaced by the calibration rule below.
- **Shadow calibration (part of the decision).** The same evaluator run at A's own ±5% is
  compared with A's realised trades (natural exits): exit-reason match rate, mean |Δ| and mean
  signed Δ (model − actual net excess) = the shadow model's fill bias. It is shown next to
  every shadow number. **If |mean signed Δ| > 15 bps after ≥ 30 calibration trades, all shadow
  results (B and C) are flagged UNRELIABLE** and no decision may be based on them until the
  model is fixed under a new pre-registration.

## Pre-registered paired comparisons (B − A and C − A)
- **Sample:** every closed A trade (entries identical by construction; no capacity or fill
  differences). d = (shadow variant net excess) − (A's actual net excess) on the same trade;
  pairs ordered by the later of the two exits.
- **Test:** paired t, two-sided. B − A and C − A form one family at **α = 0.05**, Bonferroni
  **α = 0.025 per comparison**, each with O'Brien–Fleming looks at N = 100 and N = 200:
  **|t| ≥ 3.183 at N = 100, |t| ≥ 2.251 at N = 200** (exact 3.1826 / 2.2505 for two equal
  looks, correlation √½, normal approximation; nominal two-sided p 0.0015 / 0.0244). Rounded
  up. Significant at a look = stop that comparison with "better/worse than A"; otherwise "no
  significant difference" at N = 200. Implemented in `src/live/ab_compare.py`
  (`AB_LOOKS`, `paired_decision`).
- **IS expectation (shadow conventions):** C − A mean d = −2.5 bps, SD 214 bps, t −0.35
  (895 pairs; 20% identical, corr 0.81); B − A −1.8 bps, SD 172, t −0.31 (26% identical, corr
  0.88). SE of the mean: C 21.4 / 15.1 bps and B 17.2 / 12.2 bps at N = 100 / 200.
- **Minimum detectable difference** (80% power): design over both looks at N = 200:
  C ≈ 47 bps, B ≈ 38 bps (3.089 · SD/√200); to stop already at N = 100: C ≈ 86 bps, B ≈ 69 bps.
  Bootstrap power for a true +30 bps difference: C 41%, B 61%; bootstrap size under d = 0:
  2.6% / 2.8% (target 2.5%).
- **A non-separation on mean is the expected outcome**: the brackets' IS gains are variance
  truncation (lower SD, shallower drawdowns), not a higher mean. The risk-adjusted difference
  is reported descriptively (SD, hit rate, exit mix), not tested.
- Report: `python run_live.py shadow-report [--db <A live.db>] [--variants B,C] [--json]`;
  one summary line in A's daily report.

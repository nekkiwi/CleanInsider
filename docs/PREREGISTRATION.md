# Forward Paper Test — Pre-Registration (frozen 2026-12-03)

Frozen BEFORE any forward data is observed. Do not change rule, parameters, or the stop rule
during the test. Any change ends this test and starts a new one with a new pre-registration.

Evidence: `results/latency_study.md` (Phase R), `results/skeptic_report.md` (adversarial
review: no look-ahead, placebo P≈0, plateau neighbourhood, bootstrap Sharpe CI 0.81–2.08).
The configuration was selected post hoc from 1,470 in-sample configs (deflated-Sharpe prob
0.93–0.98) — this forward test is what turns it into evidence.

## Rule
- **Filings:** original (non-amended) SEC Form 4, ≥1 open-market purchase (code `P`),
  total purchase value ≥ $10,000.
- **Insider:** filer's own officer title matches the CEO/CFO regex in
  `src/research/events.py` (identical logic in live).
- **Universe:** last raw daily close ≥ $10 and 20-day median close×volume ≥ $5M, both from
  daily bars strictly before the acceptance date.
- **No** cluster requirement, **no** 10b5-1 exclusion (not in the backtest).
- **Issuer cooldown:** 5 trading days; any qualifying filing blocks, filled or not.
- **Session:** EDGAR acceptance 09:30–15:49 ET (12:49 on early-close days). Pre-market and
  after-hours filings are ignored.

## Execution
- Entry: on detection (typically ~1 min after acceptance), marketable limit at ask + 10 bps
  (cap 50 bps; IEX quote, fallback last trade/minute bar). Cancel if unfilled at
  acceptance + 10 min. Backtest expectation uses the slower d5 entry (conservative).
- Exit: OCO from the actual fill price, TP +5% / SL −5%; otherwise sell near the close on
  the 5th trading day after entry (calendar-aware).
- Sizing: 10% of equity per position, gross ≤ 100%, no leverage. Paper account.

## Expectations (in-sample, d5, RTH, no volume gate)
Per trade: net excess vs SPY +64 bps (SD 373, median +119), raw net +72 bps, hit 59%.
≈7.2 trades/month. Portfolio Sharpe ≈1.2, CAGR ≈6%, MaxDD ≈−11%.

## Monitoring & stop rules
- **Implementation check:** after 30 trades, halt if median entry shortfall vs the
  5-minute VWAP after acceptance+5 min exceeds 15 bps, or if fewer than 70% of signals fill.
- **Sequential edge test** on mean net excess vs SPY per closed trade, checked at
  N = 40 / 80 / 120 / 160 / 200: stop if mean < −41 / −18 / −9 / −3 / +1 bps.
  Pass at N = 200 if t ≥ 1.645. (Bootstrap OC: no edge → 65% stopped, 5% false pass;
  true IS edge → 76% pass.)
- N = 200 takes ~28 months, so early checks mainly catch implementation failures.
  A decision on real capital before N = 200 is a judgment call, not a statistical pass;
  if made, start at small size.

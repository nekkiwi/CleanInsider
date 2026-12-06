# Schedule 13D intraday study: report

**Verdict: NO-GO.** This follows mechanically from the pre-registration (`docs/PREREG_13D.md`,
commit e87867f, made before any return was computed). No filter passes the gates, so no
shadow or paper variant is proposed.

Evidence: [`tables.md`](tables.md) (gate table, train/holdout/full, cost multiples, reaction
path, grid), [`red_team.md`](red_team.md) and [`event_counts.md`](event_counts.md). Per-config
CSVs are in this directory. Code: `src/research/` (13D index, fetch and parsers) and
`scripts/research/13d/run_13d_study.py`.

## Question

Do Schedule 13D filings give a tradeable, net-of-cost, out-of-sample return when bought
at detection after EDGAR acceptance, using v2's machinery?

## Design (pre-registered)

- **Events:** initial 13Ds (and, for F4, amendments) from 2016 on, with exact EDGAR
  acceptance times. The subject company is mapped to a point-in-time ticker, and v2's
  liquidity filters apply ($10 price, $5M median dollar volume). Train runs until
  2022-01-01; the holdout starts on that date.
- **Primary config:**
  - **Entry:** 5 min after acceptance. Signals that cannot fill are skipped.
  - **Exit:** OCO ±5 %, otherwise day 5.
  - **Costs:** 7 bps per side in regular hours, 25 bps in extended hours.
- **Metric:** net excess return vs SPY total return. `t_cl` clusters by 5-trading-day
  blocks. Holm(6) correction across the filters; the 144-config grid is a secondary family.
- **Gates:**
  - G1: train mean > 0 and t ≥ 2.
  - G2: holdout mean > 0 and Holm p < 0.05.
  - G3: at least 40 holdout trades.
  - G4: the full bootstrap CI is above 0, and the mean stays positive at ×2 costs.
  - G5: the result beats the placebo test's 95th percentile.
  - G6: fill rate ≥ 40 %.

| Filter | Definition |
|---|---|
| F0 | all liquid initial 13Ds |
| F1 | F0 and the filer is a known activist |
| F2 | F0 and Item 4 mentions campaign keywords (board, strategic alternatives, sale) |
| F3 | F0 and the stake is ≥ 10 % |
| F4 | amendment by a known activist with campaign language (escalation) |
| F5 | F1 and campaign keywords |

## Results (primary config)

| Filter | Events | Filled (rate) | Train bps (t) | Holdout bps (n) | Holm p | Full bps [95 % CI] | Gates passed |
|---|---|---|---|---|---|---|---|
| F0 | 1,207 | 289 (24 %) | −69 (−2.40) | +58 (94) | 0.68 | −28 [−83, +29] | G3 |
| F1 | 119 | 51 (43 %) | +3 (0.04) | +331 (15) | 0.34 | +99 [−43, +268] | G6 |
| F2 | 337 | 82 (24 %) | −84 (−1.70) | +455 (20) | 0.11 | +48 [−79, +188] | — |
| F3 | 420 | 68 (16 %) | −88 (−1.44) | +60 (22) | 0.68 | −40 [−139, +59] | — |
| F4 | 177 | 38 (21 %) | +9 (0.12) | +27 (10) | 0.68 | +14 [−127, +152] | — |
| F5 | 62 | 33 (53 %) | −74 (−1.09) | +500 (6) | 0.68 | +30 [−154, +275] | G6 |

None of the 144 grid configs passes Holm. The best one has a deflated-Sharpe probability
of 0.76.

## Why it fails

- **The price move happens before you can trade.** Most of the 13D move is done within
  5 minutes of acceptance.
- **Most filings arrive after the close.** 62 % of liquid 13Ds are accepted outside
  regular hours. Only 8 % of those can be filled at +5 min, compared with 93 % in regular hours.
- **Non-activist 13Ds jump and then fade.** F0's train loss is real: gross excess is
  already −50 bps before costs.

## Post-hoc lead (not evidence)

Known-activist 13Ds (F1) keep drifting for days. With entry at +1 min and a 5-day hold,
the result is n = 55, +303 bps, t 3.5. But:
- the top 5 trades make up 51 % of the result;
- at +5 min entry, train drops to t 1.2;
- it fails the pre-registered placebo test;
- there are only about 11 events a year.

It is not actionable. It could only be revisited with a new pre-registration on forward data.

## Caveats (red team)

- **Reused symbols.** 16 events (1.2 %) used another company's Alpaca prices because the
  symbol was later reassigned (e.g. AXON, CZR, GEN). The result files are not corrected.
  The red team measured the effect as small, and the verdict is unchanged.
- **Ticker coverage.** Only 62 % of initial 13Ds got a point-in-time ticker. Foreign
  issuers, IPOs and SPACs drop out.
- **Small holdout.** For the activist filters, the holdout N is very small (6–20 trades).
- **SEC user agent.** SEC requests (about 3,630, ≤ 2/s) went out with the repo's
  placeholder User-Agent, because `SEC_USER_AGENT` was not set locally. Set it before
  any further SEC work.

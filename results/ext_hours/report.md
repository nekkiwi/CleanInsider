# Extended-hours limit orders on out-of-RTH Form 4 purchases: report

**Verdict: NO-GO.** This follows mechanically from the pre-registration (`docs/PREREG_EXT_HOURS.md`,
commit 68957d2, fixed before any return was computed). Shadow variant D was therefore
not designed or implemented.

Full tables: [`tables.md`](tables.md). Red-team data audit: [`redteam_data.md`](redteam_data.md).
Machine-readable: `grid.csv`, `primary.csv`, `verdict.csv`. Code: `scripts/research/ext_hours/`.

## Question

Variant A trades only filings accepted 09:30–15:49 ET. The latency study found that filings
accepted outside regular hours earn about 0 net when entered at the next open. Can an
extended-hours **limit** order placed minutes after acceptance (after-hours 16:00–20:00 ET =
AH; pre-market / overnight = PRE) capture an edge that the next-open entry misses?

## Design (primary config, pre-registered)

- Same event filters as A: liquid, CEO/CFO, purchase ≥ $10k. The window runs 2016-01 to 2026-05
  in-sample (IS); the hold-out (HO) is 2026-05 to 2026-12.
- Entry: detection = acceptance + 2 min. Limit = last SIP print + 50 bps, cancelled after
  60 min. Target $10k.
- Fill model: a fill happens only when a later minute bar's low is strictly below the limit, at
  the limit price, capped at 10 % of that bar's volume. Partial fills are counted honestly.
- Exits: OCO ±5 % armed from the next RTH open, because brackets do not work in extended
  hours. A gap through either level fills at the open. Otherwise the trade exits at the
  close of S1+5.
- Returns are net of costs and in excess of SPY. t_cl clusters by 5-trading-day blocks, and
  the CIs come from a weekly block bootstrap. Holm correction is applied across AH/PRE, plus
  a secondary family of 24 grid configs (k ∈ {0, 25, 50, 100} bps × cancel after 10 min,
  60 min or at session end).

## Results

| | AH | PRE |
|---|---|---|
| Signals (IS) | 2,724 | 717 |
| Any fill / notional fill | 41 % / 21 % | 32 % / 18 % |
| N filled | 1,125 | 228 |
| Mean net excess per filled trade | +22.5 bps | +30.3 bps |
| t_cl (Holm needs ≥ 1.96 / 1.645) | 1.37 | 0.76 |
| 95 % CI | −9 … +55 | −47 … +107 |
| Gain vs next-open entry, same events (90 % CI) | +5 (−12 … +22) | +5 (−37 … +46) |
| Next-open entry, all signals | −3 bps | +27 bps |
| Costs ×2 / +25 bps entry stress | +10.5 / −2.5 | +18.3 / +5.3 |
| Hold-out | +107 bps, t 2.5, n 91 | −102 bps, t −1.05, n 25 |

Reference: A's RTH events run through the same simulator give **+40 bps, t 3.2, 94 % fill**.

Gates failed:
- **AH:** significance (G2), gain vs next-open (G3), size < +30 bps (G4), and plateau (G6:
  k = 100 is negative).
- **PRE:** G2, G3, G5 (hold-out veto) and G6.

**Off-plan observation, not a finding.** AH with k = 0–25 bps shows +45 to +56 bps
(t 2.3–2.8), and its hold-out is also strong (+130 to +146 bps). It does not survive
Holm-24: the best adjusted p is 0.063. It is also where the fill model is most
optimistic: passive limits that fill only on a single print. Treat it as a hypothesis
for a possible future, separately pre-registered study, not as evidence.

## Why it fails

- **Fills.** 40–58 % of AH signals see no print at all in the order window, and a further
  14–36 % trade away above the limit. Only about 21 % of the target notional fills within
  60 min.
- **The fills you do get are the adverse ones.** The more aggressive the limit (k = 100), the
  worse the return. Passive limits fill mainly when the price drifts back down.
- **No timing gain.** Where both are measurable, the extended-hours fill beats the
  next-open entry by only about 5 bps.

## Caveats (red team)

- **Prints are not quotes.** 37 % of the AH bars that trigger a fill contain a single print.
  No NBBO check was run.
- **Capacity is tiny.** About 21 % notional fill at $10k, and less at $50k.
- **Liquidity is non-stationary.** AH events with no bar within 60 min fell from about 60 %
  (2017) to about 20 % (2026). This may explain the stronger recent AH numbers.
- **PRE's reference price** falls back to the stale prior RTH close for about 51 % of
  pre-market events, because the minute store starts at 04:00 ET.
- **Live feed mismatch.** Alpaca's free real-time feed is IEX-only and cannot reproduce the
  SIP reference price in extended hours.
- **Paper fills ignore size.** A paper variant D would overstate fills, so it is not a
  faithful test either.

## Next steps

None recommended for the live system. If the AH k = 0–25 pattern is revisited, it needs:
- its own pre-registration on fresh data, that is, hold-out only from 2026-12 on;
- an NBBO-based fill model, using SIP quotes ≥ 15 min old.

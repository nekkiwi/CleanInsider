# 8-K study: buyback authorisations and CEO/CFO departures (report)

**Verdicts (pre-registered, mechanical; `docs/PREREG_8K.md`, commit 2f0a96f):**
- **Buybacks: INCONCLUSIVE.** No config passes, and B2/B3 have too few in-sample events
  for a formal NO-GO.
- **Departures: INCONCLUSIVE.** No config passes. The abrupt-departure classifier failed
  its precision gate, and the event counts are small.

In substance, both point to **NO-GO for regular-hours trading**. No shadow or paper variant
is proposed.

Evidence: [`study.md`](study.md) (all 35 configs, sub-periods, portfolio, latency, reaction
paths, RTH share, extended-hours fills) and [`precision.md`](precision.md) (hand-checked
classifier precision). CSVs are in this directory. The classifiers were frozen in 5029367
and the results committed in 83754f3.

## Design

- **Events:** 8-Ks from 2016 to 2026-11 with exact EDGAR acceptance times and
  point-in-time tickers. v2's liquidity filters apply.
- **Classes:**
  - **Buyback:** new or increased authorisation, from the text of Item 8.01/7.01/2.02
    and EX-99. Cases with and without an earnings release are kept separate.
  - **Departure:** Item 5.02, CEO/CFO, classified as planned vs abrupt.
- **Configs and costs:**
  - 35 configs in total.
  - Entry at detection (+5 min). Exits: sided OCO ±5 % with a 5-day hold, plus
    alternatives.
  - Short legs are costed for departures; borrow locates are not modelled.
- **Statistics:** Holm family-wise correction, block bootstrap.

## Classifier quality (hand-checked)

| Class | Precision | Recall |
|---|---|---|
| CEO/CFO departure | 90 % | ~80 % |
| Abrupt departure | **72.5 % (gate 75 %: FAIL)** | – |
| Planned departure | 97.5 % (red-team check on traded events: 55–70 %) | – |
| Buyback authorisation | 88 % | ~86 % |
| Earnings-bundled label | 98 % | – |

## Results

**Buybacks**
- **Timing:** only 11 % are filed in regular hours.
- **B1 (standalone authorisation, long, OCO ±5 % / 5-day), IS n=102:** +23 bps net
  excess per trade, t 0.69, CI −42 … +88. Holdout n=39: −3 bps.
- **The move is gone before detection:** +5 bps at 5 min, +38 bps at the close. The latency
  curve is flat: +30 / +15 / +20 bps at 1 / 5 / 30 min.
- **Events first reported in the 8-K:** B1 is −28 bps on these. The positive part comes
  from news already out via the wire.
- **After-hours authorisations:** +59 bps by the next open, but only about 8 % can be
  filled in extended hours.

**Departures**
- **Timing:** only about 6 % are filed in regular hours.
- **Planned departures, short (best config), IS n=85:** +79 bps, t 2.44, Holm p 0.26.
  Holdout n=18: +30 bps.
- **The red team rejects it:**
  - The result drops to +36 bps without the earnings-window rule, because that rule uses
    future filings.
  - It drops to +44 bps without the top 5 trades.
  - Many filings repeat news from an earlier 8-K.
- **Abrupt departures, short:** IS +89 bps (n=37), holdout +319 bps (n=8). The classifier
  failed its precision gate and N is tiny, so this is not evidence.

**Fill rate** at 5-minute detection is 72–83 % in regular hours.

## Caveats

- Short-borrow availability, locates and SSR are not modelled.
- The latency of a live 8-K feed (atom feed + body fetch + classification) is untested.
- SEC requests (about 14k) went out with a placeholder User-Agent, because
  `SEC_USER_AGENT` was not set locally. Set it before any further SEC work.
- The body fetcher was stopped once the needed bodies were cached. It resumes with
  `scripts/research/8k/fetch_bodies.py run`.

## Possible follow-up (needs a new pre-registration)

An after-hours buyback study with extended-hours entry and a filter for repeated news.
Given the 8 % extended-hours fill rate, and the extended-hours study's NO-GO for Form 4,
the prior for it is weak.
